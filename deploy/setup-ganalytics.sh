#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ganalytics — one-shot setup for a dedicated Ubuntu box (GPU or CPU).
#
# Run this ON THE SERVER as root (or with sudo), AFTER the code is in place at
# /opt/ganalytics (see deploy/README.md → "1. Push the code"; the GitHub remote
# isn't cloneable, so you rsync it from your machine).
#
#   sudo bash /opt/ganalytics/deploy/setup-ganalytics.sh
#
# It installs system deps, a Python 3.12 venv with the right torch/onnx build
# (CUDA if a GPU is present, else CPU), writes an .env template, and registers a
# systemd service that auto-starts on boot and restarts on failure.
# Idempotent: safe to re-run (e.g. after a code update — it just re-installs +
# restarts). Secrets live only in /opt/gvision/.env (never in git).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

APP_DIR="${GANALYTICS_DIR:-/opt/ganalytics}"
VENV="$APP_DIR/.venv"
PY=python3.12
SERVICE=ganalytics
PORT="${GANALYTICS_PORT:-8078}"

[ -d "$APP_DIR/app" ] || { echo "ERROR: $APP_DIR/app not found — push the code first (see deploy/README.md)."; exit 1; }

echo "==> 1/6  System packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq software-properties-common >/dev/null
add-apt-repository -y ppa:deadsnakes/ppa >/dev/null 2>&1 || true   # python3.12 on 20.04/22.04
apt-get update -qq
# ffmpeg + libGL/glib = OpenCV RTSP decode; build tools for any wheels that compile.
apt-get install -y -qq "$PY" "${PY}-venv" "${PY}-dev" \
  ffmpeg libgl1 libglib2.0-0 git unzip curl build-essential >/dev/null

echo "==> 2/6  GPU check"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  GPU=1; echo "    GPU: $(nvidia-smi -L | head -1)"
else
  GPU=0; echo "    No NVIDIA GPU/driver → CPU build (slower; consider AVAP_AI_MODEL=yolo11n.pt)."
  echo "    (Managed GPU hosts ship the driver pre-installed. To add one on bare Ubuntu:"
  echo "       ubuntu-drivers autoinstall && reboot   — then re-run this script.)"
fi

echo "==> 3/6  Python venv + dependencies"
cd "$APP_DIR"
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
PIP="$VENV/bin/pip"
"$PIP" install -q -U pip wheel

# App deps from the repo's requirements, but force fastapi>=0.116 (0.115.x crashes on boot with a
# 204-response-body assertion) and add the MySQL driver (the server uses the mysql `gvision` schema).
"$PIP" install -q -r requirements.txt "fastapi>=0.116" pymysql cryptography

# torch/onnx: pick the build that matches the hardware.
if [ "$GPU" = 1 ]; then
  echo "    installing CUDA torch + onnxruntime-gpu"
  "$PIP" install -q --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121
  "$PIP" install -q onnxruntime-gpu || true
else
  echo "    installing CPU torch"
  "$PIP" install -q --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

mkdir -p "$APP_DIR/data" "$APP_DIR/media" "$APP_DIR/weights"
# Bundle the YuNet face model if it's shipped with the code; else it downloads lazily.
[ -f "$APP_DIR/weights/face_detection_yunet_2023mar.onnx" ] || echo "    (YuNet face model will download on first face detection)"

echo "==> 4/6  Environment file"
if [ ! -f "$APP_DIR/.env" ]; then
  cat > "$APP_DIR/.env" <<'ENV'
# ganalytics runtime config (analytics-exploration fork). Local SQLite by default
# so it NEVER writes into the production parking/NaturePaaS `gvision` MySQL schema.
# Only point at MySQL if you want a DEDICATED analytics schema (not `gvision`).
AVAP_DATABASE_URL=sqlite:///./data/ganalytics.db

# GPU auto-detect (CUDA > CPU). Force with cpu/cuda if needed.
AVAP_AI_DEVICE=auto
# On CPU, uncomment for ~3-4x faster inference (small accuracy cost):
# AVAP_AI_MODEL=yolo11n.pt

# Bootstrap admin (first boot). Change the password after first login.
AVAP_BOOTSTRAP_ADMIN_EMAIL=admin@avap.local
AVAP_BOOTSTRAP_ADMIN_PASSWORD=changeme
ENV
  chmod 600 "$APP_DIR/.env"
  echo "    WROTE $APP_DIR/.env — *** edit AVAP_DATABASE_URL (password) before it's useful ***"
else
  echo "    $APP_DIR/.env already exists — left untouched."
fi

echo "==> 5/6  systemd service"
cat > /etc/systemd/system/${SERVICE}.service <<UNIT
[Unit]
Description=ganalytics multi-vertical analytics engine (exploration fork)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$APP_DIR
EnvironmentFile=$APP_DIR/.env
ExecStart=$VENV/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT
Restart=always
RestartSec=5
# ML inference spikes memory; make the OOM killer prefer other processes.
OOMScoreAdjust=-300
# Give the model download on first boot time to finish.
TimeoutStartSec=300

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable ${SERVICE} >/dev/null 2>&1 || true
systemctl restart ${SERVICE}

echo "==> 6/6  Health"
sleep 6
systemctl --no-pager --lines=0 status ${SERVICE} | head -4 || true
code=$(curl -s -o /dev/null -w '%{http_code}' -m 10 "http://127.0.0.1:${PORT}/" || echo "000")
echo "    http://127.0.0.1:${PORT}/  ->  HTTP ${code}   (first start pulls yolo11m + ANPR + YuNet — allow a minute)"
echo
echo "DONE. Next:"
echo "  - Edit $APP_DIR/.env DB password, then: systemctl restart ${SERVICE}"
echo "  - Open firewall :${PORT} to the NaturePaaS server only (see deploy/README.md)"
echo "  - Onboard the camera + point NaturePaaS at this box (GVISION_BASE_URL) — deploy/README.md"
echo "  - Logs: journalctl -u ${SERVICE} -f"
