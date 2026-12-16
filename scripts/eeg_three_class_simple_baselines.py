"""Three-level LOSO under the reserved-baseline protocol: hierarchical RF
(Table 2 method) versus simple models on one or two features, with
participant-level bootstrap confidence intervals.

Same protocol as eeg_reserved_calibration_rerun.py (218 features; the
held-out subject's first half of rest calibrates and leaves the stream).
Simple baselines (multinomial logistic regression, class-balanced):
  - index only: theta_Fz_over_alpha_C4 (the only theta/alpha ratio this
    frontal-central montage allows)
  - two bands: frontal_mean_theta + frontal_mean_alpha
Bootstrap: 2000 resamples of participants (with replacement), pooled
macro-F1 and accuracy recomputed on each resample; 95% percentile CI.

Output: csv/three_class_simple_baselines.json, csv/three_class_predictions_reserved.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import eeg_three_class_loso as T  # noqa: E402
import eeg_reserved_calibration_rerun as RR  # noqa: E402

OUT = ROOT / "csv" / "three_class_simple_baselines.json"
PRED = ROOT / "csv" / "three_class_predictions_reserved.csv"
SIMPLE = {"index_only": ["theta_Fz_over_alpha_C4"],
          "two_bands": ["frontal_mean_theta", "frontal_mean_alpha"]}


def boot(y, p, sub, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    us = np.unique(sub)
    idx = {s: np.where(sub == s)[0] for s in us}
    f1s, accs = [], []
    for _ in range(n):
        pick = np.concatenate([idx[s] for s in rng.choice(us, len(us), replace=True)])
        f1s.append(f1_score(y[pick], p[pick], average="macro", zero_division=0))
        accs.append(accuracy_score(y[pick], p[pick]))
    return [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))], \
           [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def main():
    df = pd.read_csv(RR.CSV)
    df = df[df.condition_4.isin(RR.LEVEL4)].copy()
    df["y"] = df.condition_4.map(RR.LEVEL3)
    cols = [c for c in T.feature_cols(df) if not c.startswith("asym_")]
    subjects = sorted(df.subject_id.unique())
    preds = {k: [] for k in ["hier", *SIMPLE]}
    ys, subs = [], []
    for s in subjects:
        Xtr, tr, Xte, te = RR.calibrated_split(df, cols, s, "reserved")
        ytr = tr.condition_4.map(RR.LEVEL3).to_numpy(int)
        yte = te.condition_4.map(RR.LEVEL3).to_numpy(int)
        preds["hier"].extend(RR.predict_three("hier", Xtr, ytr, Xte))
        for k, fc in SIMPLE.items():
            j = [cols.index(c) for c in fc]
            sc = StandardScaler().fit(Xtr[:, j])
            m = LogisticRegression(max_iter=2000, class_weight="balanced")
            m.fit(sc.transform(Xtr[:, j]), ytr)
            preds[k].extend(m.predict(sc.transform(Xte[:, j])))
        ys.extend(yte); subs.extend([s] * len(yte))
        print(f"subject {s} done", flush=True)
    y, sub = np.array(ys), np.array(subs)
    res = {}
    for k, p in preds.items():
        p = np.array(p)
        r = RR.summarise_cls(y, p, sub)
        r["macro_f1_ci95"], r["acc_ci95"] = boot(y, p, sub)
        res[k] = r
    pd.DataFrame({"subject_id": sub, "y_true": y, **{k: np.array(v) for k, v in preds.items()}}
                 ).to_csv(PRED, index=False)
    OUT.write_text(json.dumps(res, indent=2))
    for k, r in res.items():
        print(k, round(r["acc"], 3), r["acc_ci95"], round(r["macro_f1"], 3), r["macro_f1_ci95"],
              r["recall"], r["precision"], r["subj_acc_mean"], r["subj_acc_std"])
        print("   cm", r["cm"])


if __name__ == "__main__":
    main()
