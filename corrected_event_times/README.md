# Corrected DeFOG event times

30 December 2026

The public DeFOG archive (Salomon et al., Zenodo, doi:10.5281/zenodo.12565292) holds the first version of the event times. In part of the recordings these times are late by one constant per recording. The difference was reported and corrected on the contest platform in 2023, and the corrected files are the current contest files:
R. Holbrook, "Data update and rescore", Kaggle, 2023, https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction/discussion/406700.

## What was repeated

The development analyses on DeFOG were repeated with the corrected times by `s33_corrected_times.py`. Folds, seeds, features, selection rule and budget are those of the first analysis. The analysis is post hoc.

| Setting | Status |
|---|---|
| Frozen controllers and thresholds | unchanged, derived with the archived times |
| Held-out contest recordings and external datasets | not repeated, results unchanged |
| tDCS-FoG and Daphnet development results | unchanged |

## Results

`results_fi/corrected_times/` holds the new values. All DeFOG development results elsewhere in `results_fi/` refer to the archived event times (list in `results_fi/README.md`).

| File | Content |
|---|---|
| `development.csv` | D0–D5: coverage, timely activation, chance, false alarms, false-cue time |
| `false_alarms_by_task.csv` | false alarms and false-cue time by task |
| `coverage_by_fog_type.csv` | coverage and chance by motor and trigger type, D3 without the gate |
| `paired_differences.csv` | patient-bootstrap intervals of D3 − D0 and D5 − D3 |
| `threshold_offset*_dev.csv`, `threshold_offset*_choice.csv` | patient-specific threshold offset |
| `variants.csv` | window, freeze band and smoothing |
| `gbt.csv`, `cnn.csv` | GBT and D6 |

## How to obtain the corrected files

The contest files are not redistributed here, and neither are labels or time shifts derived from them.
1. Accept the rules of the contest on Kaggle (`tlvmc-parkinsons-freezing-gait-prediction`).
2. Download `events.csv` and the 91 files of `train/defog/`.
3. Place them as `<folder>/events.csv` and `<folder>/train/defog/<Id>.csv`, and set `FI_OFFICIAL_ROOT` to `<folder>`.
4. Follow the steps in the header of `s33_corrected_times.py`.

The signals in both versions are identical. Only the event times and part of the `Valid` marks differ.
