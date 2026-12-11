#!/usr/bin/env bash
# Idempotent Zero-Downtime Helper for the QuantumDLBlocks Benchmarking Server (Plan 017 / M3 R2)
# - Without flags: if the server is already healthy on port 8765, hot-reloads via POST /api/reload.
# - With --restart: stops any existing server cleanly and relaunches under systemd --user
#   (escaping ephemeral subagent cgroup scopes so :8765 stays alive across sessions).
# - With --install-systemd: installs & enables ~/.config/systemd/user/qdl-benchmark-server.service.

set -euo pipefail

REPO_ROOT="/home/festivity/agy/QuantumDLBlocks"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
SERVER_SCRIPT="${REPO_ROOT}/scripts/monitor_colab_runs.py"
UNIT_NAME="qdl-benchmark-server.service"
USER_UNIT_DIR="${HOME}/.config/systemd/user"
USER_UNIT_PATH="${USER_UNIT_DIR}/${UNIT_NAME}"
LOG_FILE="${REPO_ROOT}/.cache/monitor_server.log"
HOST="${QDL_BENCHMARK_HOST:-0.0.0.0}"
PORT="${QDL_BENCHMARK_PORT:-8765}"
INTERVAL="${QDL_BENCHMARK_INTERVAL:-20}"

mkdir -p "${REPO_ROOT}/.cache"

DO_RESTART=0
INSTALL_SYSTEMD=0
for arg in "$@"; do
    case "${arg}" in
        --restart) DO_RESTART=1 ;;
        --install-systemd) INSTALL_SYSTEMD=1 ;;
        *)
            echo "[ensure_benchmark_server] Unknown option: ${arg}" >&2
            exit 2
            ;;
    esac
done

wait_for_health() {
    local i
    for i in $(seq 1 125); do
        if HEALTH_JSON="$(curl -fsS --max-time 1 "http://127.0.0.1:${PORT}/api/health" 2>/dev/null)"; then
            if echo "${HEALTH_JSON}" | grep -q '"ok": true'; then
                echo "[ensure_benchmark_server] Server healthy on ${HOST}:${PORT}: ${HEALTH_JSON}"
                return 0
            fi
        fi
        sleep 0.2
    done
    echo "[ensure_benchmark_server] ERROR: /api/health did not become healthy within 25s." >&2
    if [[ -f "${LOG_FILE}" ]]; then
        tail -n 30 "${LOG_FILE}" >&2 || true
    fi
    return 1
}

stop_existing_server() {
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --user stop "${UNIT_NAME}" >/dev/null 2>&1 || true
        systemctl --user reset-failed "${UNIT_NAME}" >/dev/null 2>&1 || true
    fi
    pkill -f "monitor_colab_runs\.py --serve" >/dev/null 2>&1 || true
    local j
    for j in $(seq 1 20); do
        if ! pgrep -f "monitor_colab_runs\.py --serve" >/dev/null 2>&1; then
            break
        fi
        sleep 0.15
    done
}

if [[ "${INSTALL_SYSTEMD}" -eq 1 ]]; then
    mkdir -p "${USER_UNIT_DIR}"
    cp "${REPO_ROOT}/scripts/${UNIT_NAME}" "${USER_UNIT_PATH}"
    systemctl --user daemon-reload
    systemctl --user enable "${UNIT_NAME}"
    stop_existing_server
    systemctl --user restart "${UNIT_NAME}"
    echo "[ensure_benchmark_server] Installed and started systemd user unit ${UNIT_NAME}"
    wait_for_health
    exit $?
fi

if [[ "${DO_RESTART}" -eq 0 ]]; then
    if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/api/health" 2>/dev/null | grep -q '"ok": true'; then
        if RELOAD_JSON="$(curl -fsS --max-time 5 -X POST "http://127.0.0.1:${PORT}/api/reload" 2>/dev/null)"; then
            echo "[ensure_benchmark_server] Server healthy on port ${PORT}; hot-reloaded registry:"
            echo "  ${RELOAD_JSON}"
            exit 0
        fi
    fi
fi

# Stop legacy/stale instances or clean restart
if [[ "${DO_RESTART}" -eq 1 ]] || pgrep -f "monitor_colab_runs\.py --serve" >/dev/null 2>&1; then
    echo "[ensure_benchmark_server] Stopping existing benchmark server..."
    stop_existing_server
fi

echo "[ensure_benchmark_server] Starting persistent benchmark server on ${HOST}:${PORT}..."
if [[ -f "${USER_UNIT_PATH}" ]] && [[ "${PORT}" == "8765" ]] && command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
    systemctl --user daemon-reload
    systemctl --user restart "${UNIT_NAME}"
elif command -v systemd-run >/dev/null 2>&1 && command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
    systemctl --user reset-failed "${UNIT_NAME}" >/dev/null 2>&1 || true
    systemd-run --user \
        --unit=qdl-benchmark-server \
        --description="QuantumDLBlocks Persistent Benchmarking Server" \
        --working-directory="${REPO_ROOT}" \
        --setenv=PYTHONUNBUFFERED=1 \
        --setenv=PYTHONPATH="${REPO_ROOT}/src" \
        --setenv=QDL_SLIM_SERVER=1 \
        --property=Restart=always \
        --property=RestartSec=3 \
        --property="StandardOutput=append:${LOG_FILE}" \
        --property="StandardError=append:${LOG_FILE}" \
        "${PYTHON_BIN}" "${SERVER_SCRIPT}" --serve --host "${HOST}" --port "${PORT}" --interval "${INTERVAL}"
else
    PYTHONUNBUFFERED=1 PYTHONPATH="${REPO_ROOT}/src" QDL_SLIM_SERVER=1 \
        setsid -f "${PYTHON_BIN}" "${SERVER_SCRIPT}" --serve --host "${HOST}" --port "${PORT}" --interval "${INTERVAL}" \
        >> "${LOG_FILE}" 2>&1 </dev/null
fi

wait_for_health
