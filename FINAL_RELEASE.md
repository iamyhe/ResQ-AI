# ResQ AI | YRM — Competition

**Project supervisor: Eng. Maha Samir El Sayed** · Horus University – Egypt

## Run the final release

1. Extract this ZIP to a NEW directory (do not overwrite the approved academic submission). Open its `ResQ_AI` folder in VS Code. Python 3.12 64-bit recommended.
2. Stop any old Uvicorn process in its terminal with Ctrl+C. Execute `.\START_COMPETITION.bat` from the project root. The competition launcher uses port **8011**, not 8000. First run may install dependencies.
3. Open `http://127.0.0.1:8011/`, press Ctrl+F5 if necessary; verify the sidebar displays **COMPETITION**. `http://127.0.0.1:8011/api/health` must report status `ready` (internal API version remains unchanged).
4. Mission Control → Decision Center → choose a historical case → Generate decision brief. Select Traffic-aware for the 53-feature model, with automatic fallback to Workload if the required lagged borough speed is missing. Reveal outcome only after the score is shown. Export JSON or print.
5. **Business & Impact** is directly under Decision Center in the COMPETITION navigation and accessible from Mission Control. Network Control retains original Cisco evidence and adds a logical packet simulator. Meet the Team identifies only Eng. Maha as competition supervisor; original academic documents retain their original credits.

## What the final product does

Historical real-incident replay (24 Q4 2025 cases) -> contextual delay score and exact tree raw-margin contributions -> extended LSTM stored next-shift forecasts (or original R-trained LSTM selectable) -> existing six allocation policies including Balanced MILP -> reviewable proposed allocation, coverage, minimum borough coverage, shortage and policy comparison. The score and OR policy are parallel decision inputs: individual risk does **not** change historical allocation weights. No live dispatch, patient triage, actual ambulance availability, GPS or real routes. No measured response-time improvement claim. Integrated Scenario now defaults to the extended forecast; original R/portable inference remains selectable.

## Model evidence

| Model | Retrospective 2026 accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Workload / 45 features | 72.01% | 72.58% | 74.35% | 79.13% |
| Traffic-aware / 53 features | 72.01% | 74.76% | 74.91% | 79.12% |

Same 1,071,862 eligible 2026 incidents (Jan–Sep). Thresholds 0.515 / 0.495 were selected on Q4 2025. Previously inspected holdout; not independent prospective validation. Raw extended EMS records 7,648,642 (2022–2026); traffic aggregate source contains 25,834,603 filtered sensor readings, not EMS labels. The two advanced models trained on the same systematic 663,212-record training sample (2024–Sep 2025). Exact metrics and limitations: `research_workload/traffic_results.json`. Geographic error/score band analysis (Q4 2025): `research_workload/reliability.json`. Scores are uncalibrated; traffic timestamp alignment and actual feed publication latency require further verification. Input availability in an operational system is not established.

## Global Training Studio demo

Select Global Training Studio (local server only). Upload `demo_data/NYC_2025_Studio_Demo.csv`, a systematic every-80th-row extract from the official NYC EMS 2025 CSV; incident IDs replaced with unique demo IDs. No patient names/addresses are included. Select USA / NYC demo, America/New_York, seconds, US timestamp format, delay threshold 600, response cap 14400, validity flag Y. Verify all column mappings. Confirm the source statement, click Train models & evaluate. The demo was tested with 20,154 raw / 18,678 eligible records, 66.77% holdout accuracy. This is a general training-flow demo, not the 45/53-feature model. For a different country, use compatible de-identified CSV data, locally defined target and source timezone. Limit: 100,000 records / 25 MiB. It trains in memory and exports evaluation, not a reusable deployed model. It does not retarget the NYC forecast, OR or network automatically. Remote training is blocked by default; optional authenticated cloud mode requires explicit configuration.

## Verification and publication

Regression tests rerun for this build: `tests/test_v8.py`, `tests/test_final_release.py`, `tests/test_extended_analytics.py`. All passed in the build environment. Original ML test report retained. 96 decision case/model/engine combinations tested (48 original, 48 extended), including 2 traffic-missing cases, invalid inputs, exact raw-margin score parity, and allocation constraints. Browser checks used Chromium with inline original scripts/styles and FastAPI TestClient because direct browser navigation is blocked in the build environment. Original saved model inference and neural parity verified. Native Windows, Azure App Service, actual Rscript and Packet Tracer execution not tested. Linux package versions used: Python 3.13, sklearn 1.8.0, scipy 1.17.0, LightGBM 4.6.0, XGBoost 3.1.3, pandas 2.2.3, NumPy 2.3.5. Original research-source scripts are preserved; reproducing training needs the original data archives and intermediate arrays, with the directory layout described in the respective scripts. They are not prerequisites for running the UI.

**Keep the complete archive private.** The native PKT and original evidence may contain lab credentials, student identifiers or course material. This deployment omits the native PKT; the de-identified demo CSV is included. Inspect existing Git history and all evidence before a public push; rotate exposed lab credentials and obtain consent. Do not upload raw ZIPs or environment files. Existing repo: copy verified changes into its clone and commit; do not force-push or recreate history. Azure App Service needs FastAPI hosting, not GitHub Pages. Training Studio defaults to local only; protected cloud training is opt-in (see DEPLOYMENT.md).

## Extended analytics (2022–September 2026)

- Re-audited all 7,648,642 raw records from the corrected archives; 7,648,615 eligible demand records and 7,134,791 eligible response records. Verified year, expected count and unique incident IDs across all files.
- Retrained Python KNN, MLP, LSTM and GRU on borough-shift aggregates from 2022–2024; 2025 validation selected LSTM (MAE 18.75). 2026 retrospective MAE 19.99 calls, RMSE 28.51, WAPE 6.80%. Existing R/Keras artifacts and original Python benchmark preserved; not retrained in R.
- Recomputed training-only historical delay risk/weights and reference capacities. Forecast-risk dispersion fit on 2025 validation. Replay of 2025 cases is retrospective, since model selection and risk dispersion use 2025.
- Tested six allocation policies on 819 shifts of 2026 with fixed assumed budget 120 ambulance-shifts and 10 calls per ambulance-shift. Balanced MILP coverage 75.41%, Equal 67.50%, Proportional 75.90%. Balanced weighted shortage 24.51% lower than Equal. Balanced optimizes minimum *forecast* coverage first, not realized coverage.
- Both Decision Center and Integrated Scenario default to extended stored forecasts; original forecast engine remains selectable. Each run solves OR again. Source score remains independent of historical allocation weights. For live deployment, data availability, latency and external validation are required.
- Original 2024–2025 EDA/interactive probability/daily OR panels and business cost calculator remain as clearly identified reference benchmarks. New extended evidence tables are shown separately on the respective pages. All results are modeled, not actual dispatch or response-time improvements.
- Reproduction: `python scripts/08_extended_analytics.py PATH_TO_EMS_ZIPS` (requires PyTorch and original corrected archives). The application uses the saved forecasts, so rerunning training or uploading raw archives is not required for the demo.
