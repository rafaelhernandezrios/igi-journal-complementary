"""Figure 5 of the chapter: per-participant precision of the ordinal
regressor in the controller replay, by what it declares, under the reserved-
baseline protocol (input: csv/ordinal_predictions_reserved_218.csv)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE)); import adaptive_replay as R
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
df = pd.read_csv(ROOT / "csv" / "ordinal_predictions_reserved_218.csv")
df["subject_id"] = df.subject_id.astype(int); df["y_true"] = df.y_true.astype(int)
per = R.run_all(df, R.PolicyConfig())
rest = np.array([v["baja_precision"] for v in per.values() if v["baja_precision"] is not None])
over = np.array([v["alta_precision"] for v in per.values() if v["alta_precision"] is not None])
n = len(per); never = n - len(over)
print("rest", rest.round(2), rest.mean()); print("over", over.round(2), over.mean(), "never", never)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(4.3, 2.9), dpi=300)
rng = np.random.default_rng(3)
for x, v, c, m in ((0, rest, "#9a9a9a", "o"), (1, over, "#404040", "s")):
    ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=c, marker=m, linewidths=0)
    ax.hlines(v.mean(), x - 0.3, x + 0.3, color="k", lw=1.6)
    ax.text(x + 0.36, v.mean(), f"mean {v.mean():.2f}", va="center", fontsize=6.5)
never_rest = n - len(rest)
ax.text(0.5, 1.04, f"Never declared: rest in {never_rest} of {n} participants, overload in {never} of {n}",
        ha="center", fontsize=6, color="#444444", transform=ax.transAxes)
ax.set_xticks([0, 1]); ax.set_xlim(-0.6, 1.9); ax.set_ylim(-0.03, 1.08)
ax.set_xticklabels([f"When it declares\n“rest” (n = {len(rest)})",
                    f"When it declares\n“overload” (n = {len(over)})"])
ax.set_ylabel("Precision per participant")
fig.tight_layout()
fig.savefig(out / "Fig5_replay_precision.png", dpi=300)
fig.savefig(out / "Fig5_replay_precision.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
