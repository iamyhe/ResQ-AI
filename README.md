# ResQ AI | YRM Team — Competition

**Competition supervisor: Eng. Maha Samir El Sayed.**

## Live Deployment

- **Live Azure Web App (HTTPS):** https://resq-ai-yrm.azurewebsites.net
- **Health Check:** https://resq-ai-yrm.azurewebsites.net/api/health
- Hosted on Microsoft Azure App Service (Linux, Python 3.13) serving both the FastAPI backend and interactive frontend on a single HTTPS origin. Remote Training Studio execution remains blocked (`403`) and native `.pkt` files are excluded (`404`).

[Start here — Microsoft Azure deployment guide](DEPLOYMENT.md) · [Research results and release notes](FINAL_RELEASE.md)

Run `.\START_COMPETITION.bat` on Windows and open http://127.0.0.1:8011. Decision Center, Business & Impact and Global Training Studio are visible in the COMPETITION navigation. Original academic evidence and the original benchmark are retained.

**Historical emergency response intelligence and resource optimization.**

Horus University, Faculty of Artificial Intelligence, Intelligent Data Science (2026/2027).

ResQ AI combines an initial-call delay classifier, demand forecasts, constrained ambulance-shift allocation and independently simulated communications. It is an academic research prototype, not a live emergency dispatch or clinical decision system.

![Network architecture](frontend/network/Topology_Presentation.png)

## Evidence at a glance

| Track | Result |
|---|---|
| Data | 7,648,642 raw extended EMS records (2022–Sep 2026); original core cohort (2024–2025): 3,242,706 eligible demand and 3,019,124 eligible response records |
| Machine learning | 45/53-feature LightGBM: 72.01% retrospective 2026 accuracy; traffic-aware recall 74.76%; original benchmark retained |
| Forecasting | Extended Python LSTM selected by 2025 validation MAE; original GRU and R/Keras experiments retained as reference |
| Operations research | SciPy HiGHS MILP; six policies, 819 retrospective shifts in 2026; original 110-day benchmark retained |
| Networks | 7 VLANs, 6 DHCP pools, documented team simulation tests |

## Run locally (Windows)

1. Install Python 3.12 (64-bit), extract the archive and open the `ResQ_AI` directory.
2. In PowerShell run `./START_WINDOWS.bat` (or ` .\START_WINDOWS.bat `).
3. Open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs.

Manual setup:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Run verification: `python tests/test_v8.py` in the configured environment.

## Research and submission

- [Competition presentation](deliverables/Presentations/04_Competition_Final.pdf)
- [Machine learning](deliverables/Presentations/01_Machine_Learning.pdf) / [report](deliverables/Machine_Learning_Report.pdf)
- [Data science](deliverables/Presentations/02_Data_Science_Practice.pdf) / [report](deliverables/Data_Science_Practice_Report.pdf)
- [Operations research](deliverables/Presentations/03_Operations_Research.pdf) / [all OR deliverables](deliverables/OR/)
- [Networks](deliverables/Presentations/05_Network.pdf) / [validation report](deliverables/Network_Validation_Report.pdf)
- [Integrated technical report](deliverables/ResQ_Integrated_Technical_Report.pdf)
- [Integrated proposal](deliverables/ResQ_Integrated_Project_Proposal.pdf)
- [Demo and defense guide](deliverables/DEMO_AND_DISCUSSION.md)
- [Release checks](deliverables/SUBMISSION_STATUS.md)

## Data and reproducibility

Sources: NYC Open Data, EMS Incident Dispatch Data (76xm-jjuj), 2022–Sep 2026, and DOT Traffic Speeds (i4gi-tjb9). Original benchmark: 2024–2025. The two team-supplied CSV copies differ; the OR archive copy is the canonical unified audit input. See `outputs/audit_comparison.json`. Raw source CSV is not redistributed; aggregate inputs, saved models and results support the local application. The original data is needed for full training reproduction. `originals/` preserves original research implementations; `r_artifacts/` preserves original R evidence. The app does not require native R for portable saved-weight inference.

## Publication and safety

The separate private submission archive includes the native Packet Tracer file, which retains lab credentials. This deployment archive omits that file. Git ignores `*.pkt` by default; do not force-add it before rotating credentials and checking redistribution permissions. The simulation remains separate from FastAPI. The project contains student names, identifiers and course materials derived from team work; keep the repository private unless the team and instructors consent to public release. See `GITHUB_UPLOAD.md` for safe publication steps. GitHub Pages cannot run this Python backend.

## Team

Yasmin Hossam Eldin Abdelsalam • Rawan Mohsen Elsawy • Mennatalla Mohamed Saeed

AXIS competition project supervisor: Eng. Maha Samir El Sayed. Original academic deliverables are preserved unchanged.

## Extended analytics (2022–September 2026)

- Re-audited all 7,648,642 raw records from the corrected archives; 7,648,615 eligible demand records and 7,134,791 eligible response records. Verified year, expected count and unique incident IDs across all files.
- Retrained Python KNN, MLP, LSTM and GRU on borough-shift aggregates from 2022–2024; 2025 validation selected LSTM (MAE 18.75). 2026 retrospective MAE 19.99 calls, RMSE 28.51, WAPE 6.80%. Existing R/Keras artifacts and original Python benchmark preserved; not retrained in R.
- Recomputed training-only historical delay risk/weights and reference capacities. Forecast-risk dispersion fit on 2025 validation. Replay of 2025 cases is retrospective, since model selection and risk dispersion use 2025.
- Tested six allocation policies on 819 shifts of 2026 with fixed assumed budget 120 ambulance-shifts and 10 calls per ambulance-shift. Balanced MILP coverage 75.41%, Equal 67.50%, Proportional 75.90%. Balanced weighted shortage 24.51% lower than Equal. Balanced optimizes minimum *forecast* coverage first, not realized coverage.
- Both Decision Center and Integrated Scenario default to extended stored forecasts; original forecast engine remains selectable. Each run solves OR again. Source score remains independent of historical allocation weights. For live deployment, data availability, latency and external validation are required.
- Original 2024–2025 EDA/interactive probability/daily OR panels and business cost calculator remain as clearly identified reference benchmarks. New extended evidence tables are shown separately on the respective pages. All results are modeled, not actual dispatch or response-time improvements.
- Reproduction: `python scripts/08_extended_analytics.py PATH_TO_EMS_ZIPS` (requires PyTorch and original corrected archives). The application uses the saved forecasts, so rerunning training or uploading raw archives is not required for the demo.

### Azure deployment

Use Linux Azure App Service, Python 3.13, startup command `sh startup.sh` and `requirements.txt` (pinned runtime). For full local research, use `requirements-research.txt`. See [DEPLOYMENT.md](DEPLOYMENT.md) for settings and privacy requirements.
