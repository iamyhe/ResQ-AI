# ResQ AI | AXIS competition — additive update

Base: exact ResQ_AI_YRM.zip supplied for this revision, not the prior AXIS edition.

## Run locally
Extract the full package into a new directory, open ResQ_AI in VS Code and run `./START_WINDOWS.bat` in PowerShell. The existing launcher and requirements are unchanged. If the machine already has a working original project's virtual environment, you can instead apply the patch to a backup copy of that project to retain the environment.
Open http://127.0.0.1:8000 after Uvicorn starts.

## Additions
- All five saved classifiers: validation/test accuracy percentages, confusion matrix accuracy, home KPI and benchmark table; model selection is still validation ROC-AUC.
- New /api/ml/accuracy endpoint from the existing metric artifact. No retraining or change of model weights.
- Mission Control opens in dark mode by default. Existing light toggle, brand intro and handoff animation remain; the ambulance SVG includes the original cropped YRM logo mark.
- Project supervisor for AXIS: Eng. Maha Samir El Sayed, on Mission Control, Meet the Team and the current README. Original course reports, presentations and research records retain their original credits.
- The original integrated scenario still runs the same backend. A computed Decision Brief is added before the original result, including coverage, equity, allocation, unmet demand, comparison and limitations. The original result, input form and JSON export remain.
- New Business & Impact page: stakeholders, institutional adoption hypothesis, proposed business model, cost drivers, governance, evidence-based KPIs and an illustrative cost calculator. No actual financial savings or clients are claimed.
- Network Control retains original topology, evidence, report, presentation, .pkt download and portal. The added engineering topology is a logical educational simulator with protocol tests, ACL, FTP roles, NAT, Wi-Fi and node/link failure controls. It does not execute Cisco Packet Tracer or connect to real devices.

## Validation
- python tests/test_axis_ml.py: recalculates accuracy, ROC-AUC and confusion matrices for every saved classifier on validation and held-out test data. Compares with archived metrics and frontend embedded data.
- python tests/test_v8.py: original backend test suite passed (saved neural weights, five scenarios, six allocation methods, constraint checks and invalid inputs). Original stored outputs preserved; new run recorded in outputs/axis_additive_backend_verification.json.
- Chromium frontend smoke test executed with the actual scripts and FastAPI TestClient bridge because direct local browser navigation was blocked in the sandbox. All 16 pages, accuracy selector, existing comparison tabs, original evidence links, ACL/FTP/NAT tests, scenario output, supervisor, business calculator and language toggle passed. No JavaScript page errors observed. Results: outputs/axis_additive_browser_verification.json.
- No Windows, native R, real Packet Tracer replay or Railway deployment test was performed for this revision.

## Update existing project (optional)
The small patch contains only the modified source files and new files, retaining their relative paths. Back up your original project, extract the patch into the project root (the folder containing frontend, backend and README.md) and approve replacement of matching files. It does not touch the original models, reports, requirements or launcher.
The original .pkt file and screenshots may contain lab credentials: keep the full ZIP private and review sensitive evidence before publishing. The patch does not include the original .pkt or evidence screenshots.
