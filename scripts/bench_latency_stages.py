"""Per-window processing time of each stage of the pipeline (batch size 1).

Self-contained: needs only csv/eeg_window_features_aura.csv. It measures
processing time on the machine where it runs, not end-to-end system latency
(acquisition, Lab Streaming Layer transport, rendering, and haptic servo are
not included). Signals are synthetic; timings do not depend on their content.

Stages:
  online_index        Equations (1), (2), (4), (5) as in the simulator: 2 s at
                      250 Hz, 6 channels, mean removal, Hann, N = 512 FFT,
                      theta/alpha band sums, quality check (NumPy reference).
  offline_features    218-feature extraction of one 4 s, 8-channel window.
  calibration         per-subject z-scoring against rest statistics.
  rf_infer_njobs1     hierarchical random forest (2 x 120 trees), one window,
                      single thread (deployment setting).
  rf_infer_njobsall   same with n_jobs=-1, the setting used for training in
                      the analysis scripts (thread start-up dominates).
  policy_step         one step of the rule-based controller.
  udp_hop             loopback datagram, as used to pass a score to Unity.

Usage: python scripts/bench_latency_stages.py

Complements bench_latency.py (the source of the values in the chapter, measured
on an Apple M1 Pro): it adds feature extraction and single-thread inference.
"""
from __future__ import annotations

import json, platform, socket, statistics as st, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from eeg_make_window_features_aura import compute_window_features  # noqa: E402
from adaptive_replay import AdaptivePolicy, PolicyConfig            # noqa: E402

REPEATS = 300
FS = 250
META = {"file_name", "subject_id", "task_type", "condition_4", "load_3", "load_2",
        "window_start_idx", "window_end_idx", "y"}
YD_MAP = {"natural": 0, "normal": 0, "low": 1, "mid": 1, "high": 2}


def cpu_name() -> str:
    if platform.system() == "Darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def timeit(fn, n=REPEATS) -> dict:
    fn()  # warm up
    s = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); s.append((time.perf_counter() - t0) * 1e3)
    s.sort()
    return {"mean": st.mean(s), "p50": s[len(s) // 2], "p95": s[int(len(s) * 0.95)], "max": s[-1]}


def online_index(win: np.ndarray, n_fft: int = 512) -> float | None:
    """win: (L, 6) microvolts, columns F3 Fz F4 P3 Pz P4."""
    x = win - win.mean(axis=0)
    if np.abs(x).max() > 150 or (x.std(axis=0) < 0.5).any():
        return None
    L = x.shape[0]
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(L) / (L - 1))
    P = np.abs(np.fft.rfft(x * w[:, None], n=n_fft, axis=0)) ** 2
    df = FS / n_fft
    th = P[int(np.ceil(4 / df)):int(np.floor(8 / df))].sum(axis=0)
    al = P[int(np.ceil(8 / df)):int(np.floor(13 / df))].sum(axis=0)
    return float(th[:3].mean() / al[3:].mean())


def main():
    rng = np.random.default_rng(0)
    res = {"cpu": cpu_name(), "python": platform.python_version(), "repeats": REPEATS, "unit": "ms"}

    win2 = rng.normal(0, 10, (2 * FS, 6))
    res["online_index"] = timeit(lambda: online_index(win2))

    win4 = rng.normal(0, 10, (4 * FS, 8))
    res["offline_features"] = timeit(lambda: compute_window_features(win4), n=100)

    df = pd.read_csv(ROOT / "csv" / "eeg_window_features_aura.csv")
    df = df[df.condition_4.isin(YD_MAP)].copy()
    df["y"] = df.condition_4.map(YD_MAP).astype(int)
    cols = [c for c in df.columns if c not in META and pd.api.types.is_numeric_dtype(df[c])
            and not c.startswith("asym_")]
    res["n_features"] = len(cols)
    X = np.nan_to_num(df[cols].to_numpy(float)); y = df["y"].to_numpy()
    mu, sd = X.mean(0), np.where(X.std(0) < 1e-9, 1.0, X.std(0))
    Xc = (X - mu) / sd
    one = X[:1]
    res["calibration"] = timeit(lambda: (one - mu) / sd)

    def fit(n_jobs):
        s1 = RandomForestClassifier(120, class_weight="balanced", n_jobs=n_jobs, random_state=42).fit(Xc, (y > 0).astype(int))
        m = y > 0
        s2 = RandomForestClassifier(120, class_weight="balanced", n_jobs=n_jobs, random_state=42).fit(Xc[m], y[m])
        return s1, s2

    s1, s2 = fit(-1)
    xc = Xc[:1]
    def hier():
        if s1.predict(xc)[0] == 1:
            s2.predict(xc)
    res["rf_infer_njobsall"] = timeit(hier, n=100)
    for m in (s1, s2):
        m.set_params(n_jobs=1)
    res["rf_infer_njobs1"] = timeit(hier, n=100)

    pol = AdaptivePolicy(PolicyConfig()); k = [0]
    def pstep():
        k[0] += 1; pol.step(k[0] * 0.5, float(rng.uniform(0, 2.5)), True)
    res["policy_step"] = timeit(pstep)

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", 0)); rx.settimeout(1.0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); port = rx.getsockname()[1]
    res["udp_hop"] = timeit(lambda: (tx.sendto(b"1.372", ("127.0.0.1", port)), rx.recv(64)))
    rx.close(); tx.close()

    res["online_chain_p95"] = res["online_index"]["p95"] + res["policy_step"]["p95"]
    res["offline_chain_p95"] = (res["offline_features"]["p95"] + res["calibration"]["p95"]
                                + res["rf_infer_njobs1"]["p95"] + res["policy_step"]["p95"]
                                + res["udp_hop"]["p95"])
    for k_, v in res.items():
        print(f"{k_:20s} {v}")
    out = ROOT / "csv" / "latency_stages.json"
    out.write_text(json.dumps(res, indent=2)); print("[json]", out)


if __name__ == "__main__":
    main()
