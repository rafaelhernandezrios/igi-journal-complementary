"""Figure 2 (v16): example participant with 95% bootstrap intervals over Welch segments."""
import mne, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, welch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = str(ROOT / "raw_data" / "Zyma") + "/"
FS = 500.0; rng = np.random.default_rng(0); NB = 2000

def chan(f, ch):
    r = mne.io.read_raw_edf(R + f, preload=True, verbose=False)
    x = r.get_data(picks=["EEG " + ch])[0] * 1e6
    b, a = butter(4, [1, 40], btype="band", fs=FS); x = filtfilt(b, a, x)
    b, a = iirnotch(50, 30, fs=FS); return filtfilt(b, a, x)

def segs(x):
    n = int(4 * FS); s = int(2 * FS)
    f, _ = welch(x[:n], fs=FS, nperseg=n)
    P = np.array([welch(x[i:i + n], fs=FS, nperseg=n, noverlap=0)[1] for i in range(0, len(x) - n + 1, s)])
    return f, P  # mean over rows == Welch with 50% overlap

def bp(f, p, lo, hi):
    m = (f >= lo) & (f < hi); return np.trapezoid(p[..., m], f[m], axis=-1)

def boot_mean(P):
    idx = rng.integers(0, len(P), (NB, len(P))); return P[idx].mean(axis=1)

out = {}
for ch, (lo, hi), name in [("Pz", (8, 13), "alpha"), ("Fz", (4, 8), "theta")]:
    xr, xt = chan("Subject00_1.edf", ch), chan("Subject00_2.edf", ch)
    f, Pr = segs(xr); _, Pt = segs(xt)
    Br, Bt = boot_mean(Pr), boot_mean(Pt)
    ratio = bp(f, Pt.mean(0), lo, hi) / bp(f, Pr.mean(0), lo, hi)
    rb = bp(f, Bt, lo, hi) / bp(f, Br, lo, hi)
    out[ch] = dict(f=f, Pr=Pr, Pt=Pt, Br=Br, Bt=Bt, ratio=ratio, ci=np.percentile(rb, [2.5, 97.5]),
                   name=name, band=(lo, hi), xr=xr, xt=xt, nr=len(Pr), nt=len(Pt))
    print(ch, name, round(ratio, 3), np.round(out[ch]["ci"], 2), len(Pr), len(Pt))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig = plt.figure(figsize=(10.5, 5.6), dpi=300)
gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1], wspace=0.38, hspace=0.45)
t0 = 0; n8 = int(8 * FS); tt = np.arange(n8) / FS
for i, (x, lab) in enumerate([(out["Pz"]["xr"], "Rest (eyes closed)"), (out["Pz"]["xt"], "Mental subtraction")]):
    ax = fig.add_subplot(gs[i, 0]); ax.plot(tt, x[t0:t0 + n8], color="black", lw=0.6)
    ax.set_ylim(-80, 80); ax.set_ylabel("µV"); ax.text(0.01, 0.97, lab, transform=ax.transAxes, va="top", fontsize=9)
    if i == 0: ax.set_title("(a) Filtered signal at Pz, 8 s", loc="left", fontsize=10); ax.set_xticklabels([])
    else: ax.set_xlabel("Time (s)")
    ax.spines[["top", "right"]].set_visible(False)
for j, (ch, title) in enumerate([("Pz", "(b) Spectrum at Pz"), ("Fz", "(c) Spectrum at Fz")]):
    o = out[ch]; ax = fig.add_subplot(gs[:, 1 + j]); m = (o["f"] >= 1) & (o["f"] <= 40); f = o["f"][m]
    for P, B, col, lab in [(o["Pr"], o["Br"], "0.55", "Rest"), (o["Pt"], o["Bt"], "black", "Task")]:
        lo_, hi_ = np.percentile(B[:, m], [2.5, 97.5], axis=0)
        ax.fill_between(f, lo_, hi_, color=col, alpha=0.25, lw=0)
        ax.plot(f, P.mean(0)[m], color=col, lw=1.2, label=lab)
    ax.axvspan(*o["band"], color="0.88", zorder=0); ax.set_yscale("log"); ax.set_xlabel("Frequency (Hz)")
    ax.set_title(title, loc="left", fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.97, 0.97, f"{o['name']} ×{o['ratio']:.2f}\n95% CI {o['ci'][0]:.2f} to {o['ci'][1]:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.text(np.mean(o["band"]), 0.02, o["name"], transform=ax.get_xaxis_transform(), ha="center", fontsize=9)
    if j == 0: ax.set_ylabel("Power spectral density (µV²/Hz)"); ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.84))
fig.savefig(str(ROOT / "figures" / "Fig2_example") + ".png", bbox_inches="tight"); fig.savefig(str(ROOT / "figures" / "Fig2_example") + ".tif", bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
