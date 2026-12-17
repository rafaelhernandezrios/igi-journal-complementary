"""Figure 3 (v16): decomposition with 95% bootstrap CI of the median (from cli_decomposition.json)."""
import json, numpy as np, matplotlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open(ROOT / "csv" / "cli_decomposition.json"))
rng = np.random.default_rng(42); NB = 10000
def ci(r):
    r = np.asarray(r); b = np.median(r[rng.integers(0, len(r), (NB, len(r)))], axis=1)
    return np.percentile(b, [2.5, 97.5])
def pfmt(p): return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
panels = [("(a) Mental arithmetic, 36 participants,\n19 channels",
           [("Frontal theta (Fz)", d["eegmat"]["theta_Fz"]), ("Parietal alpha (Pz)", d["eegmat"]["alpha_Pz"])]),
          ("(b) Arithmetic and Stroop, 15 participants,\nfrontal montage without parietal electrodes",
           [("Frontal theta (Fz)", d["arithmetic_stroop"]["theta"]["Fz"]), ("Frontal alpha (Fz)", d["arithmetic_stroop"]["alpha"]["Fz"])])]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.6), dpi=300, sharey=True)
summary = {}
for ax, (title, items) in zip(axs, panels):
    for i, (lab, s) in enumerate(items):
        r = np.asarray(s["ratios"]); med = np.median(r); lo, hi = ci(r)
        summary[f"{title.split(',')[0]} {lab}"] = (round(med, 2), round(lo, 2), round(hi, 2), s["wilcoxon_p"])
        x = i + rng.uniform(-0.18, 0.18, len(r))
        ax.scatter(x, r, s=18, color="0.62" if i == 0 else "0.25", marker="o" if i == 0 else "s", zorder=2, lw=0)
        ax.hlines(med, i - 0.32, i + 0.32, color="black", lw=2, zorder=3)
        ax.errorbar(i + 0.38, med, yerr=[[med - lo], [hi - med]], fmt="D", color="black", ms=4, capsize=4, lw=1.2, zorder=3)
        ax.text(i, 0.032, f"median ×{med:.2f}\n95% CI {lo:.2f} to {hi:.2f}\n{pfmt(s['wilcoxon_p'])}; {s['n_up']} of {len(r)} rise",
                ha="center", va="bottom", fontsize=8)
    ax.axhline(1, ls="--", color="0.5", lw=1, zorder=1); ax.set_yscale("log"); ax.set_ylim(0.025, 9)
    ax.set_xticks([0, 1]); ax.set_xticklabels([l for l, _ in items]); ax.set_xlim(-0.6, 1.65)
    ax.set_title(title, fontsize=10); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Power: task ÷ rest (log scale)")
fig.tight_layout(); fig.savefig(str(ROOT / "figures" / "Fig3_decomposition") + ".png", bbox_inches="tight")
fig.savefig(str(ROOT / "figures" / "Fig3_decomposition") + ".tif", bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
for k, v in summary.items(): print(k.replace("\n", " "), v)
