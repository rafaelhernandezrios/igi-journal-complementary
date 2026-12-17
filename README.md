# Supplementary material — Smart Universities and Simulation-Based Training

Code, derived data and results for the book chapter:

> Hernández Ríos, E. R., Domínguez Ramírez, O. A., Peñaloza, C., & Rodríguez Lugo, V. (in press). Smart universities and simulation-based training: A neuroadaptive decision-support framework based on cognitive load. In J. Ruiz Vanoye & O. Diaz Parra (Eds.), *Hybrid artificial intelligence systems for smart universities: Decision intelligence, automation and governance in higher education*. IGI Global.

The repository lets anyone reproduce every number the chapter reports from its own analyses: Table 3 (offline estimators), Figure 3 (decomposition of the index), Figure 5 and the controller replay, the controller stress tests, and the agreement between the offline and online computations of the index. It does not redistribute the raw EEG recordings, which are public and should be downloaded from their original repositories (see [Data](#data)).

## Contents

| Path | What it holds |
|---|---|
| `scripts/` | Analysis code (Python), one script per analysis. |
| `csv/` | Window features derived from the public datasets, and the results (JSON, CSV) behind the chapter's tables and figures. |
| `docs/features_218.csv` | Name, channel or region, and description of the 218 EEG features. |
| `docs/controller_parameters.md` | Parameters and rules of the online index and of the adaptive-difficulty controller. |
| `figures/` | Figure 5 as produced by the code. |
| `raw_data/` | Empty; instructions to download the raw recordings. |

## Data

| Dataset | Participants | Source | License |
|---|---|---|---|
| Mental arithmetic (Zyma et al., 2019) | 36 | PhysioNet, *EEG During Mental Arithmetic Tasks* v1.0.0 (`eegmat`), https://physionet.org/content/eegmat/1.0.0/ | Open Data Commons Attribution License v1.0 |
| Arithmetic and Stroop (Nirabi et al., 2025) | 15 | Mendeley Data, https://doi.org/10.17632/kt38js3jv7.1 | CC BY 4.0 |

`csv/zyma_window_features.csv` and `csv/eeg_window_features_aura.csv` are window features computed from these datasets and are redistributed under the same licenses, with attribution to the original authors:

- Zyma, I., Tukaev, S., Seleznov, I., Kiyono, K., Popov, A., Chernykh, M., & Shpenkov, O. (2019). Electroencephalograms during mental arithmetic task performance. *Data, 4*(1), Article 14. https://doi.org/10.3390/data4010014
- Nirabi, A., Abd Rahman, F., Habaebi, M. H., Sidek, K. A., & Yusoff, S. (2025). Cognitive load assessment through EEG: A dataset from arithmetic and Stroop tasks. *Data in Brief, 60*, Article 111477. https://doi.org/10.1016/j.dib.2025.111477

No recordings collected by the authors are included.

## Environment

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9 or later. **The scikit-learn version matters**: results of the tree-based models change with it (under the same protocol, the three-level hierarchical forest gives an accuracy of 0.521 with scikit-learn 1.6.1 and 0.509 with 1.9.1). The reported values were obtained with 1.6.1, pinned in `requirements.txt`. Random seeds are fixed in the code (`random_state=42`; bootstrap seed 0).

## Validation protocol

- Leave-one-participant-out: each participant is evaluated by a model trained on all the others.
- Per-subject calibration: training participants are standardized against all of their rest windows; the held-out participant is standardized against the **first half** of their rest (in time order), and those windows are removed from the evaluation stream (`reserved` protocol).
- No feature selection. Hyperparameters are fixed in the code, not tuned on the test participant. Scaling, where used, is fitted on the training folds only.
- Windows of 4 s with a 2 s step; 1–40 Hz band-pass, power-line notch, detrending; band power with Welch's method.

## Reproducing the chapter

Run every script from the repository root. The scripts that start from the window features in `csv/` do not need the raw data.

| Chapter item | Command | Output |
|---|---|---|
| Table 3, rest vs task, arithmetic and Stroop | `python scripts/eeg_protocol_table_218.py` (row `reserved`) | `csv/protocol_table_218.json` |
| Table 3, rest vs task, mental arithmetic | `python scripts/zyma_streaming_sweep.py` | printed to the console |
| Table 3, three levels (four tree-based models) and ordinal regression; controller replay | `python scripts/eeg_reserved_calibration_rerun.py --218` (about 25 min) | `csv/reserved_calibration_rerun_218.json`, `csv/ordinal_predictions_reserved_218.csv` |
| Table 3, simple models, confidence intervals, confusion matrices | `python scripts/eeg_three_class_simple_baselines.py` | `csv/three_class_simple_baselines.json`, `csv/three_class_predictions_reserved.csv` |
| Figure 2, example participant with 95% bootstrap intervals | `python scripts/fig2_example_spectra.py` (needs `raw_data/Zyma/Subject00_1.edf` and `_2.edf`) | `figures/Fig2_example.png` |
| Figure 3, decomposition of the index | `python scripts/cli_decomposition.py`, then `python scripts/fig3_decomposition_ci.py` | `csv/cli_decomposition.json`, `figures/Fig3_decomposition.png` |
| Figure 5 | `python scripts/fig5_replay_precision_reserved.py` | `figures/Fig5_replay_precision.png` |
| Controller stress tests | `python scripts/controller_robustness.py` | `csv/controller_robustness.json` |
| Offline vs online agreement and sensitivity analysis (needs the raw `eegmat` files) | `python scripts/zyma_offline_online_agreement.py` | `csv/zyma_offline_online_agreement.json`, `csv/zyma_offline_online_agreement_subjects.csv` |
| Processing time per window, one window at a time (not end-to-end latency) | `python scripts/bench_latency.py` (calibration, inference, controller step, UDP hop); feature extraction in `csv/latency_features.json` | `csv/latency_bench.json`, `csv/latency_features.json` (Apple M1 Pro; hardware-dependent) |
| Same, every stage including feature extraction and single-thread inference (complement) | `python scripts/bench_latency_stages.py` | `csv/latency_stages.json` (example run on one 2.1 GHz Intel Xeon core) |

To rebuild the window features from the raw data:

```
python scripts/eeg_convert_raw_to_clean.py        # arithmetic and Stroop: raw_data/*_Data -> csv/eeg_all_samples.csv
python scripts/eeg_make_window_features_aura.py   # -> csv/eeg_window_features_aura.csv
python scripts/zyma_make_features.py              # mental arithmetic: raw_data/Zyma -> csv/zyma_window_features.csv
```

`eeg_three_class_loso.py`, `eeg_ordinal_loso.py`, `csv/three_class_results.json` and `csv/ordinal_predictions.csv` correspond to the earlier protocol, in which the held-out participant's rest was used both to calibrate and to evaluate. They are kept so that the difference with the submitted version of the chapter can be checked; they are not the source of the values now reported.

## Key results

Three levels (arithmetic and Stroop, reserved protocol, pooled over 15 participants; majority-class baseline 0.46):

| Model | Accuracy | Macro F1 [95% CI] | Recall (low / optimal / overload) |
|---|---|---|---|
| Hierarchical random forest, 218 features | 0.50 | 0.44 [0.38, 0.49] | 0.39 / 0.81 / 0.15 |
| Logistic regression, frontal theta and alpha | 0.41 | 0.41 [0.36, 0.45] | 0.63 / 0.21 / 0.55 |
| Logistic regression, theta/alpha index only | 0.38 | 0.38 [0.33, 0.42] | 0.82 / 0.21 / 0.37 |

Confusion matrix of the hierarchical forest (rows: true level; columns: predicted; 4,533 windows):

| | Low | Optimal | Overload |
|---|---|---|---|
| **Low** | 323 | 449 | 64 |
| **Optimal** | 97 | 1,687 | 299 |
| **Overload** | 74 | 1,304 | 236 |

## Changes

- **v1.1.0** (December 2026): added `eeg_realtime_infer.py`, which `bench_latency.py` needs, and `csv/latency_features.json`; new `bench_latency_stages.py`, which times every stage including feature extraction and single-thread inference; scripts for Figures 2 and 3 with 95% bootstrap intervals; compatibility fix for NumPy versions without `np.trapz`. The stored `latency_bench.json` was produced with an earlier 224-feature file; re-running uses the 218-feature file.
- **v1.0.0** (December 2026): first release.

## Notes and limitations

- The arithmetic and Stroop recordings have no parietal electrodes. The channel order v1..v8 is mapped to Fp1, Fp2, F7, F3, Fz, F4, F8, C4 following the dataset documentation, whose description lists the last channel as "C2"; the analyses reported in the chapter use the frontal channels.
- The `eegmat` recordings are distributed already cleaned with independent component analysis, and their rest condition was recorded with eyes closed.
- The simulator (Unity, C#) is not part of this repository. The online computation of the index is reproduced line by line in `scripts/zyma_offline_online_agreement.py`, and the controller policy in `scripts/adaptive_replay.py` mirrors the simulator's controller.
- Some inline comments in the scripts are in Spanish.

## License

Code: MIT (see `LICENSE`). Derived data and results in `csv/`, `docs/` and `figures/`: CC BY 4.0, with attribution to the original datasets listed above.

## How to cite

See `CITATION.cff`.
