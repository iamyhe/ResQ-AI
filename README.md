## Live Demo.

[Launch ResQ AI](https://resq-ai-production-e9042f14.up.railway.app)

[Interactive API Documentation](https://resq-ai-production-e9042f14.up.railway.app/docs)
# ResQ AI | YRM Team

**Historical emergency response intelligence and resource optimization.**

Horus University, Faculty of Artificial Intelligence, Intelligent Data Science (2026/2027).

ResQ AI combines an initial-call delay classifier, demand forecasts, constrained ambulance-shift allocation and independently simulated communications. It is an academic research prototype, not a live emergency dispatch or clinical decision system.

![Network architecture](frontend/network/Topology_Presentation.png)

## Evidence at a glance

| Track | Result |
|---|---|
| Data | 3,242,706 eligible demand records; 3,019,124 eligible response records |
| Machine learning | LightGBM selected by validation ROC-AUC |
| Forecasting | Python GRU selected by validation MAE; original R/Keras LSTM selected in its separate experiment |
| Operations research | SciPy HiGHS MILP, matched baselines, 110-day strict day-ahead backtest |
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

Source: NYC Open Data, EMS Incident Dispatch Data (76xm-jjuj), 2024–2025. The two team-supplied CSV copies differ; the OR archive copy is the canonical unified audit input. See `outputs/audit_comparison.json`. Raw source CSV is not redistributed; aggregate inputs, saved models and results support the local application. The original data is needed for full training reproduction. `originals/` preserves original research implementations; `r_artifacts/` preserves original R evidence. The app does not require native R for portable saved-weight inference.

## Publication and safety

The full submission archive includes the native Packet Tracer file, which retains lab credentials. Git ignores `*.pkt` by default; do not force-add it before rotating credentials and checking redistribution permissions. The simulation remains separate from FastAPI. The project contains student names, identifiers and course materials derived from team work; keep the repository private unless the team and instructors consent to public release. See `GITHUB_UPLOAD.md` for safe publication steps. GitHub Pages cannot run this Python backend.

## Team

Yasmin Hossam Eldin Abdelsalam • Rawan Mohsen Elsawy • Mennatalla Mohamed Saeed

Academic supervision: Dr. Mostafa Mohamed Mostafa, Eng. Shadwa Adel Mohamed, Eng. Eman Gabr Barakat, Eng. Nouran Faisal Said, Eng. Maha Samir El Sayed.
