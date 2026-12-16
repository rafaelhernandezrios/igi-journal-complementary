"""Re-run of the three-level and ordinal LOSO estimators (and the controller
replay) under the RESERVED-baseline calibration protocol.

Why
---
eeg_three_class_loso.py and eeg_ordinal_loso.py z-score each held-out subject
against ALL of that subject's rest windows and then evaluate those same rest
windows. That is transductive: the calibration uses the test labels ("this
window is rest") and the rest windows end up centred at zero by construction,
which flatters rest recognition. The binary row of Table 2 already uses the
reserved protocol (eeg_protocol_table_218.py): the first half of the held-out
subject's rest (in time order) is used only to calibrate and is removed from
the evaluation stream. This script applies that same protocol to the other
rows so that the whole table shares one protocol.

Training subjects are still calibrated against all of their own rest (their
labels are legitimately available at training time). Models, hyperparameters
and seeds are identical to the original scripts. Both protocols are run here,
so the 'full' column also checks that the original numbers reproduce.

Feature set: by default the same 224 columns the original three-class and
ordinal scripts use (218 EEG features + 6 frontal-asymmetry features). With
--218 the asymmetry features are dropped, matching the 218-feature set the
chapter and the binary row describe. --reserved-only skips the 'full' run.

Outputs (csv/):
  reserved_calibration_rerun.json        all metrics, both protocols
  ordinal_predictions_reserved.csv       input for the replay (reserved)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.utils.class_weight import compute_sample_weight
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import eeg_three_class_loso as T  # noqa: E402
import adaptive_replay as R  # noqa: E402

CSV = ROOT / "csv" / "eeg_window_features_aura.csv"
OUT = ROOT / "csv" / "reserved_calibration_rerun.json"
PRED_OUT = ROOT / "csv" / "ordinal_predictions_reserved.csv"

LEVEL4 = {"normal": 0, "natural": 0, "low": 1, "mid": 2, "high": 3}
LEVEL3 = {"normal": 0, "natural": 0, "low": 1, "mid": 1, "high": 2}
REST = ("natural", "normal")


def calibrated_split(df, cols, s, protocol):
    """Return Xtr, train frame, Xte, test frame for held-out subject s."""
    parts, trs = [], []
    for _, g in df[df.subject_id != s].groupby("subject_id"):
        b = g[g.condition_4.isin(REST)]
        mu, sd = T.calib(b if len(b) >= 5 else g, cols)
        parts.append(T.safe_z(T.fmat(g, cols), mu, sd))
        trs.append(g)
    te = df[df.subject_id == s]
    b = te[te.condition_4.isin(REST)].sort_values("window_start_idx")
    if protocol == "full":
        cal, stream = b, te
    else:  # reserved: first half of rest calibrates, then leaves the stream
        cal = b.head(max(5, len(b) // 2))
        stream = te.drop(cal.index)
    mu, sd = T.calib(cal if len(cal) >= 5 else te, cols)
    Xte = T.safe_z(T.fmat(stream, cols), mu, sd)
    return np.vstack(parts), pd.concat(trs), Xte, stream


def three_class_models():
    return {
        "rf": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                             n_jobs=-1, random_state=42),
        "hgb": lambda: HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08,
                                                      max_leaf_nodes=31, min_samples_leaf=30,
                                                      random_state=42),
        "ordinal3": lambda: HistGradientBoostingRegressor(loss="absolute_error", max_iter=300,
                                                          learning_rate=0.06, max_leaf_nodes=31,
                                                          min_samples_leaf=30, random_state=42),
    }


def predict_three(name, Xtr, ytr, Xte):
    if name == "hier":
        rf = lambda: RandomForestClassifier(n_estimators=120, class_weight="balanced",
                                            n_jobs=-1, random_state=42)
        s1 = rf().fit(Xtr, (ytr > 0).astype(int))
        m = ytr > 0
        s2 = rf().fit(Xtr[m], ytr[m])
        p1 = s1.predict(Xte)
        pred = np.zeros(len(Xte), dtype=int)
        if (p1 == 1).any():
            pred[p1 == 1] = s2.predict(Xte[p1 == 1])
        return pred
    model = three_class_models()[name]()
    if name == "ordinal3":
        model.fit(Xtr, ytr.astype(float))
        return np.clip(np.round(model.predict(Xte)), 0, 2).astype(int)
    if name == "hgb":
        model.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
        return model.predict(Xte)
    return model.fit(Xtr, ytr).predict(Xte)


def summarise_cls(y, p, subj):
    y, p, subj = map(np.asarray, (y, p, subj))
    sacc = [accuracy_score(y[subj == s], p[subj == s]) for s in np.unique(subj)]
    maj = np.bincount(y).argmax()
    return {
        "acc": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "recall": dict(zip(T.CLASS_NAMES, recall_score(y, p, labels=[0, 1, 2], average=None,
                                                         zero_division=0).round(4).tolist())),
        "precision": dict(zip(T.CLASS_NAMES, precision_score(y, p, labels=[0, 1, 2], average=None,
                                                               zero_division=0).round(4).tolist())),
        "cm": confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
        "subj_acc_mean": float(np.mean(sacc)), "subj_acc_std": float(np.std(sacc)),
        "majority_baseline_acc": float(np.mean(y == maj)),
        "n_eval_windows": int(len(y)),
    }


def run(df, cols, subjects, protocol):
    res = {"three_class": {}, "ordinal4": {}}
    store = {k: ([], [], []) for k in ("rf", "hgb", "ordinal3", "hier")}
    oy, op, osub = [], [], []
    for s in subjects:
        Xtr, tr, Xte, te = calibrated_split(df, cols, s, protocol)
        y3tr = tr.condition_4.map(LEVEL3).to_numpy(int)
        y3te = te.condition_4.map(LEVEL3).to_numpy(int)
        for k in store:
            p = predict_three(k, Xtr, y3tr, Xte)
            store[k][0].extend(y3te); store[k][1].extend(p); store[k][2].extend([s] * len(p))
        # four-level ordinal regressor (feeds the controller replay)
        m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=600, learning_rate=0.05,
                                          max_leaf_nodes=63, min_samples_leaf=20, random_state=42)
        m.fit(Xtr, tr.condition_4.map(LEVEL4).to_numpy(float))
        oy.extend(te.condition_4.map(LEVEL4).to_numpy(int)); op.extend(m.predict(Xte))
        osub.extend([s] * len(Xte))
        print(f"  [{protocol}] subject {s} done ({len(Xte)} eval windows)", flush=True)
    for k, (y, p, sb) in store.items():
        res["three_class"][k] = summarise_cls(y, p, sb)
    oy, op, osub = np.array(oy), np.array(op), np.array(osub)
    rho = [spearmanr(oy[osub == s], op[osub == s])[0] for s in subjects]
    res["ordinal4"] = {
        "MAE": float(np.mean(np.abs(op - oy))),
        "spearman_per_subject_mean": float(np.mean(rho)),
        "spearman_per_subject_std": float(np.std(rho)),
        "n_positive_rho": int(np.sum(np.array(rho) > 0)),
        "mean_pred_by_level": {str(l): float(op[oy == l].mean()) for l in range(4)},
    }
    preds = pd.DataFrame({"subject_id": osub, "y_true": oy, "y_pred": op})
    return res, preds


def replay(preds):
    cfg = R.PolicyConfig()
    base = R.summarise(R.run_all(preds, cfg))
    none = R.summarise(R.run_all(preds, R.PolicyConfig(
        ema_lambda=0.0, hysteresis=0.0, persist_windows=1, refractory_sec=0.0)))
    return {"with_safeguards": base, "no_safeguards": none}


def main():
    df = pd.read_csv(CSV)
    df = df[df.condition_4.isin(LEVEL4)].copy()
    df["y"] = df.condition_4.map(LEVEL3)
    cols = T.feature_cols(df)
    if "--218" in sys.argv:  # drop the 6 frontal-asymmetry features (README/chapter set)
        cols = [c for c in cols if not c.startswith("asym_")]
    protocols = ("reserved",) if "--reserved-only" in sys.argv else ("full", "reserved")
    tag = "_218" if "--218" in sys.argv else ""
    out_json = OUT.with_name(OUT.stem + tag + ".json")
    pred_out = PRED_OUT.with_name(PRED_OUT.stem + tag + ".csv")
    subjects = sorted(df.subject_id.unique())
    print(f"windows={len(df)} features={len(cols)} subjects={len(subjects)}")

    out = {"csv": str(CSV.relative_to(ROOT)), "n_features": len(cols), "protocols": {}}
    for protocol in protocols:
        res, preds = run(df, cols, subjects, protocol)
        res["replay"] = replay(preds)
        out["protocols"][protocol] = res
        if protocol == "reserved":
            preds.to_csv(pred_out, index=False)
    out_json.write_text(json.dumps(out, indent=2))
    print("Saved ->", out_json, "and", pred_out)


if __name__ == "__main__":
    main()
