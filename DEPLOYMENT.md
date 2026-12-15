# ResQ AI | YRM — Microsoft Azure deployment

Complete private competition runtime. This package preserves the approved frontend, saved models, derived datasets, forecasts, MILP inputs, Training Studio and academic evidence. The raw EMS archives (millions of rows) are separate research inputs, not runtime dependencies. See `data_sources/manifest.json`. The original native Packet Tracer `.pkt` is excluded because it contains lab credentials; the web simulation remains available. Some historic academic evidence contains student information and may contain credentials: keep the repo private, review/rotate credentials and obtain permission before sharing. Password-protect the app and use HTTPS. Never use this historical research prototype for live dispatch.

## Recommended: Azure App Service (Linux, Python code)

1. Clone the existing private GitHub repository; confirm remote and deployment branch. Copy the **contents** of the inner `ResQ_AI` directory to the repository root, preserving `.git`; review `git status` and staged changes. Do not push the outer ZIP, raw archives, tokens, environment files or native PKT. Review old history for credentials; a new commit does not erase history. Push normally, not with force.
2. In Azure Portal create/select **App Service > Web App**. Publish: **Code**; Runtime stack: **Python 3.13**; OS: **Linux**. Select a plan with adequate memory (recommend starting with at least 2 GiB RAM for the demo and testing the training load; not a measured Azure requirement). Check subscription quota and costs. Free/shared tiers may not be suitable for the full training workload.
3. Settings > Configuration / General settings: Startup Command **`sh startup.sh`**. Enable HTTPS Only. Health check path: **`/api/health`** (if supported by the plan). Keep one application worker; startup script binds port 8000. Oryx installs pinned `requirements.txt`, which is identical to `requirements-runtime.txt`. No Node build, database or native R runtime required for the main demo. Native R execution remains optional and is not installed on Azure by this setup.
4. Settings > Environment variables / App settings (save these before deployment):

| Name | Value |
|---|---|
| SCM_DO_BUILD_DURING_DEPLOYMENT | true (source/ZIP deployments using Oryx) |
| RESQ_PROTECTED_DEPLOYMENT | 1 |
| RESQ_DEMO_USER | resq (or choose a user) |
| RESQ_DEMO_PASSWORD | unique strong random secret, at least 12 characters; never commit |
| RESQ_ENABLE_CLOUD_TRAINING | 1 only if authorized users need online training; otherwise omit |
| RESQ_PUBLIC_ORIGIN | exact HTTPS origin shown by Azure, no trailing slash (required for online training) |

The app automatically enforces protected mode when Azure's WEBSITE_SITE_NAME or WEBSITE_INSTANCE_ID is set. Health endpoint is public, other routes return 503 until a password is configured, or 401 when not authenticated. Azure's app authentication may be added separately; this app's Basic authentication is still required. Share credentials privately with judges; do not put credentials in screenshots or URLs. Training is limited to de-identified CSV, 25 MiB/100,000 rows, and one job per worker; it does not persist uploaded raw data or replace the deployed model.

5. Deployment Center > GitHub > select organization, repository and correct branch. Let Azure generate the deployment workflow and authorize GitHub as required. Confirm the workflow packages the repository root (not an extra enclosing directory) and installs the pinned dependencies or uses Oryx. For a workflow that deploys a prebuilt artifact, follow its build settings instead of forcing a duplicate Oryx build. Check logs after the first push. Do not deploy local Windows virtual environments.
6. Verify the actual app HTTPS URL: `/api/health`, login, Mission Control, Integrated Scenario (run both 45 and 53 feature models), Business & Impact, Network Control, Global Training Studio. Test `demo_data/NYC_2025_Studio_Demo.csv` if online training is enabled. Keep the previous deployment available for rollback. The cloud platform may time out long synchronous training requests; test on the selected plan and use local Training Studio as a demo fallback.

## Alternative: Azure App Service custom Linux container

The included Dockerfile installs the pinned runtime with libgomp1, runs as a non-root user and exposes port 8000. Build/push a private image to Azure Container Registry (ACR); configure the Web App to pull it with authorized registry access. In a sidecar-enabled Web App set main container target port 8000; for a classic custom container set WEBSITES_PORT=8000. Use the same RESQ settings and HTTPS. This option requires a registry and a container-capable plan. No Railway configuration is required. Do not configure Oryx for an image-based deployment.

## Local and reproducibility

- Windows: `START_COMPETITION.bat`, then `http://127.0.0.1:8011/`.
- Linux: `python -m pip install -r requirements.txt` then `sh startup.sh` (local port 8000).
- Full research dependencies: `python -m pip install -r requirements-research.txt` in a separate environment; original scripts and source manifest remain included.
- Tests: `python tests/test_final_release.py`, `python tests/test_extended_analytics.py`, `python tests/test_deployment.py` in separate processes. These use saved artifacts and real test fixtures; they do not re-train all original models. Azure deployment and Docker image build must be tested on the actual service.

Microsoft documentation:
- https://learn.microsoft.com/en-us/azure/app-service/quickstart-python
- https://learn.microsoft.com/en-us/azure/app-service/configure-language-python
- https://learn.microsoft.com/en-us/azure/app-service/configure-custom-container
- https://learn.microsoft.com/en-us/azure/app-service/configure-sidecar
