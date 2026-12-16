# Controller and online index parameters

Values as implemented in the trainer (`AdaptiveDifficultyController.cs`, `AuraLsl.cs`) and mirrored in `adaptive_replay.py`.

## Online index (Equations 1–5 of the chapter)

| Parameter | Value |
|---|---|
| Sampling rate | 250 Hz |
| Window / update | 2 s (500 samples, zero-padded to 512) every 0.5 s |
| Preprocessing | mean removal, Hann window; no band-pass filter |
| Bands | theta 4–8 Hz, alpha 8–13 Hz; bins with ceil(f_lo/df) ≤ k < floor(f_hi/df), df = 250/512 Hz |
| Frontal / parietal sets | F3, Fz, F4 / P3, Pz, P4 (linear average of power) |
| Index | R = mean theta power (frontal) / mean alpha power (parietal) |
| Normalization | S = R / mean R over valid windows of eyes-open rest (120 s; at least 10 valid windows) |
| Window rejection | any channel with max \|x − mean\| > 150 µV or SD < 0.5 µV; a rejected window produces no score |

## Decision rules

| Parameter | Value | Status |
|---|---|---|
| Smoothing | exponential moving average, λ = 0.6 | design choice |
| Zones | low < θ_lo ≤ optimal ≤ θ_hi < overload | θ_lo, θ_hi set per trainee from two 90 s calibration blocks (easy, hard); replay defaults 1.0 and 1.6 on the ordinal scale |
| Dead band (hysteresis) | 0.12 | design choice (20% of the optimal band in the replay) |
| Persistence | 3 consecutive windows in the new zone before acting | design choice |
| Refractory period | 10 s after each adjustment | design choice |
| Steps | +0.08 (raise), −0.15 (lower); difficulty d bounded to [0, 1], start 0.5 | design choice; lowering is faster than raising |
| Performance gate | errors counted over the last 20 s: no new error = coping; new error = failing; no history = no evidence | thresholds to be tuned with trainee data |
| Raise | only if zone = low and performance is not failing | |
| Lower | if zone = overload and performance is failing or there is no evidence; if coping, hold ("productive struggle") | |
| Proposed extension (not implemented) | 20 s of failing performance lowers d even if EEG reads optimal | motivated by `controller_robustness.json` |

## Parameters moved by d (piecewise-linear through the stock value at d = 0.5)

| Parameter | d = 0 (easiest) | d = 0.5 (stock) | d = 1 (hardest) | Class |
|---|---|---|---|---|
| Motion scale | 0.45 | 0.75 | 1.05 | continuous |
| Haptic guidance gain | 1.40 | 1.00 | 0.60 | continuous |
| Thread tension threshold | 1.45 | 1.12 | 0.95 | continuous |
| Puncture target radius (m) | 0.040 | 0.028 | 0.018 | boundary |
| Ring target radius (m) | 0.060 | 0.045 | 0.032 | boundary |
| Reference time (s) | 180 | 120 | 90 | boundary |
| Reference path length (m) | 18 | 12 | 9 | boundary |
| Error budget | 3 | 1 | 0 | boundary |

Continuous parameters change during an exercise with ramps; boundary parameters change only between exercises, so that scores remain comparable.
