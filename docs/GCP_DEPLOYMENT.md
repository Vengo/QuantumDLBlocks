# GCP Deployment Guide: Unified QuantumDLBlocks + quantum_dl_modular Dashboard

This repository includes a lightweight, PyTorch-free (`python:3.11-slim`, pure Python stdlib + SQLite) deployment bundle for hosting the unified port-`8765` React dashboard and authenticated `POST /api/ingest` receiver in Google Cloud.

## 1. Architecture & Storage Requirements (SQLite WAL Warning)

* **Runtime**: Push-only mode (`QDL_SLIM_SERVER=1`, `QDL_DISABLE_BG_POLLER=1`, `QDL_REQUIRE_INGEST_TOKEN=1`). The server never imports `torch`/`numpy` and never polls Colab VMs from GCP; instead, remote Colab/local runners push telemetry asynchronously via `LogShipper` to `POST /api/ingest`.
* **SQLite WAL Persistence**: SQLite in WAL mode (`benchmarks.db`, `benchmarks.db-wal`, `benchmarks.db-shm`) relies on shared-memory mmap + POSIX file locking.
  * **Recommended (GCE Persistent Disk)**: Deploy on a small **Google Compute Engine (`e2-small` / `e2-micro`)** VM running Docker Compose with a mounted GCE Persistent Disk (`/data`). POSIX locks and WAL mode work natively and safely at low cost.
  * **Avoid GCS Fuse for Live WAL**: Do **not** mount a Cloud Storage bucket via `gcsfuse` directly as `QDL_DATA_DIR` for a live WAL-mode SQLite file (`-shm` mmap / advisory locks are unsupported on object-store FUSE and will corrupt or fail locking). If targeting stateless Cloud Run (`1` instance max), either store SQLite on ephemeral scratch + periodic GCS backups on shutdown, or move persistence to Cloud SQL (PostgreSQL).

## 2. Seed Local Data Before First Cloud Boot

Copy a WAL-safe snapshot of your unified SQLite database, `live_logs/`, and `model_cards/` into the Docker volume before booting:

```bash
# 1. Produce a consistent WAL-checkpointed backup locally
python3 -c "import sqlite3; src=sqlite3.connect('.cache/benchmarks.db'); dst=sqlite3.connect('/tmp/benchmarks_clean.db'); src.backup(dst); dst.close(); src.close()"

# 2. Seed the persistent volume or GCE /data/.cache directory
mkdir -p /data/.cache/live_logs /data/.cache/model_cards
cp /tmp/benchmarks_clean.db /data/.cache/benchmarks.db
cp -r .cache/model_cards/* /data/.cache/model_cards/
```

## 3. Manual Deployment Commands (Docker Compose / GCE)

```bash
# Configure secrets
cp .env.example .env
# Edit .env and set a strong QDL_INGEST_TOKEN (do not commit .env)

# Build and start locally or on a GCE VM
docker compose up -d --build
curl -s http://127.0.0.1:8765/api/health
```

### Example Artifact Registry + GCE VM Push (Manual)

```bash
PROJECT_ID="your-gcp-project"
REGION="us-central1"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/qdl/dashboard:latest"

docker build -t "${IMAGE}" .
gcloud auth configure-docker "${REGION}-docker.pkg.dev"
docker push "${IMAGE}"
```

On the GCE VM, allow HTTPS/TCP `8765` only through your load balancer / IAP / Cloudflare Tunnel, set `QDL_INGEST_TOKEN` in `.env`, and run `docker compose up -d`.

## 4. Streaming Training Telemetry From Workers (`LogShipper`)

Set the endpoint and bearer token on Colab or local GPU machines; `StandardizedExperimentLogger` in both `QuantumDLBlocks` and `quantum_dl_modular` automatically streams `intent`, `step`, `eval`, `log_chunk`, `block_diagnostics`, and `finish` events non-blockingly:

```bash
export QDL_INGEST_URL="https://dashboard.example.com/api/ingest"
export QDL_INGEST_TOKEN="same-strong-bearer-token"
```
