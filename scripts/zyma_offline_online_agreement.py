"""Agreement between the offline index (chapter Eq. 3) and the online index
computed by the simulator (Eq. 4, AuraLsl.cs) on the same EEG recordings.

Data: PhysioNet eegmat (Zyma et al., 2019), 36 subjects, rest (eyes closed,
~180 s) and mental subtraction (~60 s), 500 Hz, resampled to 250 Hz to match
the simulator's sampling rate.

Offline reference (Eq. 3): linear detrend, 1-40 Hz band-pass (4th-order
Butterworth, zero phase), 50 Hz notch, 4 s windows every 2 s, Welch power
(2 s Hann segments, 50% overlap), I = mean_F ln P(theta) - mean_P ln P(alpha),
F = {F3, Fz, F4}, P = {P3, Pz, P4}. Per-subject calibration: I minus the
mean I of the subject's rest windows.

Online (Eq. 4), a line-by-line port of AuraLsl.Analizar(): 2 s windows every
0.5 s on the unfiltered stream, mean removal, Hann, zero-padding to the next
power of two (N = 512), radix-2 FFT, band power summed over bins
ceil(f_lo/df) <= k < floor(f_hi/df), linear average over channels,
R = theta_F / alpha_P, window rejected if any used channel has
max|x - mean| > 150 uV or SD < 0.5 uV, S = R / mean(R over valid rest windows).

Outputs: csv/zyma_offline_online_agreement.json and a per-subject CSV.
Run from the repository root: python scripts/zyma_offline_online_agreement.py
"""
import json
import re
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, detrend, filtfilt, iirnotch, resample_poly, welch
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
EDF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "raw_data" / "Zyma"
OUT = ROOT / "csv" / "zyma_offline_online_agreement.json"
OUT_SUBJ = ROOT / "csv" / "zyma_offline_online_agreement_subjects.csv"
FS = 250.0
FRONT, PAR = ["F3", "Fz", "F4"], ["P3", "Pz", "P4"]
THETA, ALPHA = (4.0, 8.0), (8.0, 13.0)


def load(path):
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    names = [c.replace("EEG ", "") for c in raw.ch_names]
    x = raw.get_data() * 1e6  # volts -> microvolts
    x = resample_poly(x, 1, 2, axis=1)  # 500 -> 250 Hz
    return {n: x[i] for i, n in enumerate(names)}


# ---------------------------------------------------------------- online
def online_band(seg, band, nfft):
    n = len(seg)
    x = seg - seg.mean()
    max_abs, sd = np.max(np.abs(x)), np.sqrt(np.mean(x ** 2))
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
    X = np.fft.fft(np.concatenate([x * w, np.zeros(nfft - n)]))
    df = FS / nfft
    k0, k1 = int(np.ceil(band[0] / df)), int(np.floor(band[1] / df))
    k = np.arange(max(1, k0), min(k1, nfft // 2))
    return float(np.sum(np.abs(X[k]) ** 2)), max_abs, sd


def online_windows(ch, front=FRONT, par=PAR, win=2.0, step=0.5, amp_max=150.0, sd_min=0.5,
                   log_avg=False):
    n = int(round(FS * win)); hop = int(round(FS * step))
    nfft = 1 << (n - 1).bit_length()
    L = len(ch[front[0]])
    out = []
    for s in range(0, L - n + 1, hop):
        valid, th, al = True, [], []
        for c in front:
            p, m, sd = online_band(ch[c][s:s + n], THETA, nfft)
            th.append(p); valid &= (m <= amp_max) and (sd >= sd_min)
        for c in par:
            p, m, sd = online_band(ch[c][s:s + n], ALPHA, nfft)
            al.append(p); valid &= (m <= amp_max) and (sd >= sd_min)
        if log_avg:
            r = np.exp(np.mean(np.log(th)) - np.mean(np.log(al)))
        else:
            r = np.mean(th) / np.mean(al)
        out.append(((s + n / 2) / FS, r, bool(valid and np.mean(al) > 1e-9)))
    return pd.DataFrame(out, columns=["t", "R", "valid"])


# ---------------------------------------------------------------- offline
B_BP = butter(4, [1.0, 40.0], btype="band", fs=FS)
B_N = iirnotch(50.0, 30.0, fs=FS)


def offline_prep(x):
    x = detrend(x)
    x = filtfilt(*B_BP, x)
    return filtfilt(*B_N, x)


def welch_band(x, band):
    f, p = welch(x, fs=FS, nperseg=int(2 * FS), noverlap=int(FS), window="hann")
    m = (f >= band[0]) & (f < band[1])
    return float(np.trapezoid(p[m], f[m]))


def offline_windows(ch, win=4.0, step=2.0):
    pre = {c: offline_prep(ch[c]) for c in FRONT + PAR}
    n = int(FS * win); hop = int(FS * step)
    L = len(pre[FRONT[0]])
    out = []
    for s in range(0, L - n + 1, hop):
        lt = np.mean([np.log(welch_band(pre[c][s:s + n], THETA)) for c in FRONT])
        la = np.mean([np.log(welch_band(pre[c][s:s + n], ALPHA)) for c in PAR])
        out.append(((s + n / 2) / FS, lt - la))
    return pd.DataFrame(out, columns=["t", "I"])


# ---------------------------------------------------------------- per subject
def subject_effects(rest, task, **kw):
    """Online effect for one subject: ln of mean task score over valid windows,
    with the baseline taken from the first `base_sec` seconds of rest."""
    base_sec = kw.pop("base_sec", None)
    r = online_windows(rest, **kw); t = online_windows(task, **kw)
    rb = r if base_sec is None else r[r.t <= base_sec]
    rv, tv = rb[rb.valid], t[t.valid]
    if len(rv) < 10 or len(tv) < 5:
        return np.nan, len(r[r.valid]) / len(r), len(t[t.valid]) / len(t)
    R0 = rv.R.mean()
    return (float(np.log((tv.R / R0).mean())),
            float(r.valid.mean()), float(t.valid.mean()))


def main():
    subs = sorted({int(m.group(1)) for f in EDF.glob("Subject*_1.edf")
                   if (m := re.match(r"Subject(\d+)_1", f.name))})
    rows, win_rho = [], []
    sens = {}
    variants = {
        "reference (2 s, 0.5 s step, regional, linear, 150 uV, full rest)": {},
        "log average (Eq. 3 form)": {"log_avg": True},
        "window 1 s": {"win": 1.0},
        "window 4 s": {"win": 4.0},
        "Fz/Pz only": {"front": ["Fz"], "par": ["Pz"]},
        "threshold 100 uV": {"amp_max": 100.0},
        "threshold 200 uV": {"amp_max": 200.0},
        "baseline first 60 s": {"base_sec": 60.0},
        "baseline first 120 s": {"base_sec": 120.0},
    }
    for v in variants:
        sens[v] = []
    for s in subs:
        rest = load(EDF / f"Subject{s:02d}_1.edf"); task = load(EDF / f"Subject{s:02d}_2.edf")
        # offline
        orr, ot = offline_windows(rest), offline_windows(task)
        off_eff = float(ot.I.mean() - orr.I.mean())
        # online reference + window-level agreement on the task+rest stream
        on_r, on_t = online_windows(rest), online_windows(task)
        R0 = on_r[on_r.valid].R.mean()
        on_eff = float(np.log((on_t[on_t.valid].R / R0).mean()))
        # window level: for each offline window, mean ln S of valid online windows
        # whose 2 s span lies inside the offline 4 s window
        rho_parts = []
        for o, on in ((orr, on_r), (ot, on_t)):
            v = on[on.valid].copy(); v["lnS"] = np.log(v.R / R0)
            m = [v[(v.t >= tc - 1.0) & (v.t <= tc + 1.0)].lnS.mean() for tc in o.t]
            rho_parts.append(pd.DataFrame({"I": o.I.values - orr.I.mean(), "lnS": m}))
        wl = pd.concat(rho_parts).dropna()
        rho = spearmanr(wl.I, wl.lnS)[0]
        win_rho.append(rho)
        rows.append({"subject": s, "offline_effect_ln": off_eff, "online_effect_ln": on_eff,
                     "window_level_spearman": rho,
                     "online_valid_rest": float(on_r.valid.mean()),
                     "online_valid_task": float(on_t.valid.mean())})
        for v, kw in variants.items():
            sens[v].append(subject_effects(rest, task, **dict(kw)))
        print(f"subject {s:02d}: offline {off_eff:+.3f}  online {on_eff:+.3f}  rho {rho:.2f}",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_SUBJ, index=False)
    off, on = df.offline_effect_ln.values, df.online_effect_ln.values
    res = {
        "n_subjects": len(df),
        "between_subject_spearman_effect": float(spearmanr(off, on)[0]),
        "sign_agreement": int(np.sum(np.sign(off) == np.sign(on))),
        "offline_increase_n": int(np.sum(off > 0)), "online_increase_n": int(np.sum(on > 0)),
        "offline_effect_median_ratio": float(np.exp(np.median(off))),
        "online_effect_median_ratio": float(np.exp(np.median(on))),
        "paired_diff_ln_median": float(np.median(on - off)),
        "paired_diff_wilcoxon_p": float(wilcoxon(on, off).pvalue),
        "window_level_spearman_median": float(np.median(win_rho)),
        "window_level_spearman_iqr": [float(np.percentile(win_rho, 25)), float(np.percentile(win_rho, 75))],
        "online_valid_fraction_rest_median": float(df.online_valid_rest.median()),
        "online_valid_fraction_task_median": float(df.online_valid_task.median()),
        "sensitivity": {},
    }
    ref = np.array([x[0] for x in sens[list(variants)[0]]])
    for v, vals in sens.items():
        e = np.array([x[0] for x in vals])
        ok = ~np.isnan(e)
        res["sensitivity"][v] = {
            "n_subjects_with_score": int(ok.sum()),
            "median_ratio_task_vs_rest": float(np.exp(np.nanmedian(e))),
            "n_increase": int(np.sum(e[ok] > 0)),
            "spearman_vs_reference": float(spearmanr(e[ok], ref[ok])[0]),
            "spearman_vs_offline": float(spearmanr(e[ok], off[ok])[0]),
            "valid_rest_median": float(np.median([x[1] for x in vals])),
            "valid_task_median": float(np.median([x[2] for x in vals])),
        }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
