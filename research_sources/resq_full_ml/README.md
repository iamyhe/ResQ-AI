# ResQ AI — Full-data temporal research, 35 features

Research only; original application untouched. This is not a deployed EMS dispatch system.

## Reproduce
Place the original `ResQ_AI_Extended_Dataset.zip` and corrected `EMS_2026.zip` in a data directory. In a clean Python environment install `requirements.txt` and run `python train_full.py /path/to/data`. The training script intentionally reads the actual 2023 file named EMS_2026.csv inside the original extended archive and the corrected 2026 file from the separate ZIP. The incorrectly named partial 2022 file is excluded. The script checks counts, years and IDs; it creates intermediate NPY arrays locally (not distributed here). Model artifacts are joblib files; load only trusted files.

## Protocol
- Target: incident response seconds > 600, using valid response flag and 0 < seconds <= 14400, known borough. No actual response time as a direct predictor.
- Two LightGBM candidates: all eligible calls Jan 2022–Sep 2025 (5,696,653) and all eligible calls Jan 2024–Sep 2025 (2,652,848). Both use 35 inputs. No sampling. Categorical maps fit only before Oct 2025.
- Validation: Oct–Dec 2025 (366,276). Select by validation accuracy, threshold optimized on validation, early stopping monitors log loss. Selected recent model, threshold approximately 0.50. No refit.
- Evaluate selected model on Jan–Sep 2026 (1,071,862 eligible). This is a retrospective evaluation: this period was already used in a previous research round. It is NOT an untouched independent final test. Prior-day labels are used for rolling features only after a conservative two-calendar-day lag, assuming historical labels are available at that time. Previous complete hours are used for call counts. Actual operational data availability and geographic field availability at initial call are not established. No live deployment is claimed.
- Only LightGBM was retrained in this round, with limited settings. No claim of global optimum; future prospective evaluation required.

## Files
`train_full.py`, `results.json`, `selection.json`, `training.log`, `full.joblib`, `recent.joblib`, `requirements.txt`. The saved model expects the exact ordered 35-feature vector and historical context; it is not a drop-in replacement for the original dashboard model. No raw data included.
