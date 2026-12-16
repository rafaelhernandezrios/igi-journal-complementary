"""Robustness tests of the adaptive-difficulty controller (software replay).

Input: csv/ordinal_predictions_reserved_218.csv (LOSO, reserved-baseline
calibration). Each participant's windows are arranged in the ramp
rest -> low -> mid -> high -> rest used by adaptive_replay.py, and the default
policy (PolicyConfig) is driven under five stress conditions requested by the
IGI reviewer (comment 6):

  1. reference        estimates as recorded; no performance signal
  2. signal loss      30% of windows dropped in bursts of 10 s (the trainer
                      sends no score for a rejected window, so the step is skipped)
  3. contradictory    (a) performance failing throughout; (b) performance
                      coping throughout; (c) failing only during the high block
  4. abrupt change    share of the high block spent in the 'overload' zone (and of
                      the other blocks, as false alarms), and latency from the
                      return to rest to the first 'low' zone
  5. persistent error estimates shifted by +0.3 or -0.3 (systematic over- or
                      under-estimation) and with doubled deviation from the
                      participant mean (noisier estimator)

Plus one design variant that the contradictory test motivates:
  6. performance-only relief: failing performance for >= 20 s lowers
     difficulty even when EEG reads 'optimal' (not in the trainer yet).

Output: csv/controller_robustness.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import adaptive_replay as R  # noqa: E402

OUT = ROOT / "csv" / "controller_robustness.json"
STEP = R.STRIDE_SEC


def drive(raw, truth, cfg, perf=None, keep=None, perf_only_relief=False):
    """perf: array of True/False/None per window; keep: bool mask (False = no score)."""
    pol = R.AdaptivePolicy(cfg)
    n = len(raw)
    perf = [None] * n if perf is None else perf
    keep = np.ones(n, bool) if keep is None else keep
    fail_run, last_relief = 0, -1e9
    zones, ds, ups, downs, holds = [], [], 0, 0, 0
    for i in range(n):
        t = i * STEP
        fail_run = fail_run + 1 if perf[i] is False else 0
        if keep[i]:
            r = pol.step(t, float(raw[i]), perf_ok=perf[i])
            a = r["action"]
            ups += a == "up"; downs += a == "down"; holds += a == "hold_productive"
        if (perf_only_relief and fail_run * STEP >= 20 and pol.s.zone != R.ALTA
                and t - pol.s.last_action_t >= cfg.refractory_sec and t - last_relief >= cfg.refractory_sec):
            pol.s.d = max(0.0, pol.s.d - cfg.step_down)
            pol.s.last_action_t = last_relief = t
            downs += 1
        zones.append(pol.s.zone); ds.append(pol.s.d)
    zones, ds = np.array(zones), np.array(ds)
    want = np.array([R.TRUE_ZONE[c] for c in truth])
    dur = n * STEP / 60
    high = np.where(truth == R.HIGH)[0]

    def first(zone, start):
        idx = np.where(zones[start:] == zone)[0]
        return float(idx[0] * STEP) if len(idx) else None
    rest_back = np.where((truth == R.REST) & (np.arange(n) > (high[-1] if len(high) else 0)))[0]
    return {
        "agreement": float(np.mean(zones[keep] == want[keep])),
        "ups_per_min": ups / dur, "downs_per_min": downs / dur, "holds_per_min": holds / dur,
        "d_final": float(ds[-1]), "d_min": float(ds.min()), "d_max": float(ds.max()),
        "d_mean_high_block": float(ds[high].mean()) if len(high) else None,
        "overload_frac_high_block": float(np.mean(zones[high] == R.ALTA)) if len(high) else None,
        "overload_frac_other_blocks": float(np.mean(zones[truth != R.HIGH] == R.ALTA)),
        "lat_low_after_return_s": first(R.BAJA, rest_back[0]) if len(rest_back) else None,
    }


def summarise(rows):
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows if r[k] is not None]
        out[k] = {"mean": float(np.mean(v)) if v else None,
                  "median": float(np.median(v)) if v else None, "n": len(v)}
    return out


def main():
    df = pd.read_csv(ROOT / "csv" / "ordinal_predictions_reserved_218.csv")
    df["subject_id"] = df.subject_id.astype(int); df["y_true"] = df.y_true.astype(int)
    cfg = R.PolicyConfig()
    rng = np.random.default_rng(0)
    res = {k: [] for k in ["reference", "signal_loss_30pct", "perf_failing_always", "perf_coping_always",
                           "perf_failing_in_high_block", "bias_plus_0.3", "bias_minus_0.3", "noise_x2",
                           "perf_only_relief_failing_in_high_block"]}
    for sid, g in df.groupby("subject_id"):
        raw, truth = R.build_ramp(g)
        n = len(raw)
        res["reference"].append(drive(raw, truth, cfg))
        keep = np.ones(n, bool)
        burst = int(10 / STEP)
        while keep.mean() > 0.70:
            s = rng.integers(0, n - burst); keep[s:s + burst] = False
        res["signal_loss_30pct"].append(drive(raw, truth, cfg, keep=keep))
        res["perf_failing_always"].append(drive(raw, truth, cfg, perf=[False] * n))
        res["perf_coping_always"].append(drive(raw, truth, cfg, perf=[True] * n))
        fh = [False if c == R.HIGH else True for c in truth]
        res["perf_failing_in_high_block"].append(drive(raw, truth, cfg, perf=fh))
        res["perf_only_relief_failing_in_high_block"].append(
            drive(raw, truth, cfg, perf=fh, perf_only_relief=True))
        res["bias_plus_0.3"].append(drive(raw + 0.3, truth, cfg))
        res["bias_minus_0.3"].append(drive(raw - 0.3, truth, cfg))
        res["noise_x2"].append(drive(raw.mean() + 2 * (raw - raw.mean()), truth, cfg))
    out = {k: summarise(v) for k, v in res.items()}
    OUT.write_text(json.dumps(out, indent=2))
    keys = ["agreement", "ups_per_min", "downs_per_min", "holds_per_min", "d_final", "d_min",
            "d_mean_high_block", "overload_frac_high_block", "overload_frac_other_blocks", "lat_low_after_return_s"]
    print(f"{'condition':42s}" + "".join(f"{k[:14]:>15s}" for k in keys))
    for c, s in out.items():
        print(f"{c:42s}" + "".join(
            f"{(s[k]['median'] if 'lat' in k else s[k]['mean']) if s[k]['mean'] is not None else float('nan'):15.2f}"
            for k in keys) )


if __name__ == "__main__":
    main()
