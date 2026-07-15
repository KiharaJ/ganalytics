# Deploying gvision to a dedicated box

gvision is the camera-analytics engine. It does **not** run on the NaturePaaS droplet
(206.189.118.132) — that box is too small (≈200 MB free RAM, already running a dozen services). It
runs on its **own machine** (a GPU/CPU cloud box, or a Jetson at the park) and writes to the shared
MySQL **`gvision`** schema on 206.189.118.132. NaturePaaS reads that schema for Live Events, and
talks to gvision's HTTP API only for the live stream + presence board.

```
 ┌────────────┐  RTSP   ┌─────────────────┐  writes   ┌───────────────────────────┐
 │  Cameras   │ ──────▶ │  gvision engine │ ────────▶ │ MySQL `gvision` schema     │
 └────────────┘         │  (this box)     │           │ on 206.189.118.132         │
                        └─────────────────┘           └───────────────────────────┘
                              ▲   │ HTTP :8077                     ▲ reads
                              │   └──── live stream / presence ────┤
                              └──────────────────────────  NaturePaaS app (206.189.118.132)
```

## Requirements for the box
- Ubuntu 22.04/24.04, **≥ 4 vCPU, ≥ 8 GB RAM, ≥ 40 GB disk**.
- **GPU (recommended)**: any NVIDIA with ≥ 8 GB VRAM (T4/L4/RTX 4000…) for real-time on several
  cameras. Without a GPU it runs on CPU (~1 fps/camera; fine for a parking/gate scene — set
  `AVAP_AI_MODEL=yolo11n.pt`). See the "cheapest cloud" notes: Kamatera / Hetzner / RunPod, or a
  Jetson Orin Nano on-site.
- Outbound reachability to `206.189.118.132:3306` (MySQL) and inbound `:8077` **from the NaturePaaS
  server only**.

## 1. Push the code (from your Mac — the GitHub remote isn't cloneable)
```bash
GVHOST=root@YOUR_GVISION_BOX          # <-- set this
rsync -az --delete \
  --exclude '.venv*' --exclude '.venv312' --exclude 'data/' --exclude 'media/' \
  --exclude '__pycache__' --exclude '.git' --exclude '*.pyc' \
  ~/development/gvision/  "$GVHOST":/opt/gvision/
```

## 2. Run the setup script (on the box)
```bash
ssh $GVHOST
sudo bash /opt/gvision/deploy/setup-gvision.sh
```
It installs everything, picks the CUDA-or-CPU torch build automatically, and registers a
**systemd service** (`gvision`) that starts on boot and restarts on crash.

## 3. Set the DB password, restart
```bash
sudo nano /opt/gvision/.env          # set AVAP_DATABASE_URL password (gnovation_paas)
sudo systemctl restart gvision
journalctl -u gvision -f             # watch first-run model downloads (yolo11m, ANPR, YuNet)
```

## 4. Firewall — expose :8077 to NaturePaaS only
```bash
ufw allow from 206.189.118.132 to any port 8077 proto tcp   # NaturePaaS server
ufw enable                                                   # (if not already)
# MySQL egress is outbound, no inbound rule needed.
```

## 5. Point NaturePaaS at this box
On the **NaturePaaS server** (`/opt/paas/paasweb/.env.local`), add:
```
CAMERA_ANALYTICS_BACKEND=gvision
GVISION_BASE_URL=http://YOUR_GVISION_BOX_IP:8077
GVISION_USER=admin@avap.local
GVISION_PASS=changeme          # match the gvision bootstrap admin
```
then restart the app: `pm2 restart 10` (full path: `/root/.nvm/versions/node/v24.13.0/bin/pm2`).
(`CAMERA_ANALYTICS_BACKEND` also flips live from Admin → Config; the app re-reads `.env.local`.)

## 6. Onboard the camera + start analysis
Login is OAuth2 **form** data (not JSON):
```bash
BASE=http://127.0.0.1:8077
TOK=$(curl -s -X POST $BASE/api/auth/login \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=admin@avap.local&password=changeme" | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

# Create the camera (async create + background probe; poll /api/cameras/{id} until resolved_rtsp_url is set)
curl -s -X POST $BASE/api/cameras -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  -d '{"name":"Kaps Parking","rtsp_url":"rtsp://admin:Kapsadmin-123@102.216.154.132:554/cam/realmonitor?channel=1&subtype=0","location":"Kaps Yard"}'

# Start analysis (needs the probe to have set resolved_rtsp_url)
curl -s -X POST $BASE/api/cameras/1/analysis/start -H "Authorization: Bearer $TOK"
```
Then map the camera to a gate in the NaturePaaS DB: `gate_cameras(gate_id, camera_id)` where
`camera_id` = this camera's id in `gvision.cameras` (so gate-scoped Live Events resolve).

## Ops
| Task | Command |
|---|---|
| Status | `systemctl status gvision` |
| Logs (follow) | `journalctl -u gvision -f` |
| Restart | `systemctl restart gvision` |
| Update code | re-run **step 1** (rsync), then `sudo bash /opt/gvision/deploy/setup-gvision.sh` |
| Health | `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8077/` |

## Notes
- First `/analysis/start` auto-downloads yolo11m (~40 MB) + ANPR ONNX + YuNet — allow a minute.
- Default detection model is `yolo11m`; `AVAP_AI_MODEL=yolo11x.pt` for best accuracy on a GPU,
  `yolo11n.pt` for fastest on CPU. `AVAP_AI_ENABLE_MAKE_CLIP=1` turns on (rough) CLIP make.
- Secrets live only in `/opt/gvision/.env` (chmod 600). Never commit it.
