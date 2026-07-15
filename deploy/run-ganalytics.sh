#!/bin/bash
# ganalytics — analytics-exploration fork of gvision. Runs on its OWN port (8078)
# so it never collides with the production parking/NaturePaaS gvision on :8077.
# If you register this under launchd, use a DISTINCT label (e.g. tech.gnovation.ganalytics),
# NOT tech.gnovation.gvision — that one belongs to the production instance.
# Keeps camera analysis alive via the same watchdog (restarts frozen/stopped cameras).
cd /Users/kihara/development/ganalytics || exit 1
BASE=http://127.0.0.1:8078
PY=.venv312/bin/python
CREDS='username=admin@avap.local&password=changeme'

tok(){ curl -s -X POST "$BASE/api/auth/login" -H "Content-Type: application/x-www-form-urlencoded" -d "$CREDS" \
  | $PY -c 'import sys,json;print(json.load(sys.stdin).get("access_token",""))' 2>/dev/null; }
ids(){ curl -s "$BASE/api/cameras" -H "Authorization: Bearer $1" \
  | $PY -c 'import sys,json;d=json.load(sys.stdin);it=d if isinstance(d,list) else d.get("cameras",[]);print(" ".join(str(c["id"]) for c in it))' 2>/dev/null; }
# echoes "<running:0|1> <frames_read>" from the read-only status endpoint (no side effects)
statline(){ curl -s "$BASE/api/cameras/$2/analysis/status" -H "Authorization: Bearer $1" \
  | $PY -c 'import sys,json;d=json.load(sys.stdin);s=d.get("stats") or {};print(("1" if d.get("running") else "0"), s.get("frames_read",0))' 2>/dev/null; }
start1(){ curl -s -X POST "$BASE/api/cameras/$2/analysis/start" -H "Authorization: Bearer $1" >/dev/null 2>&1; }
restart1(){ curl -s -X POST "$BASE/api/cameras/$2/analysis/stop" -H "Authorization: Bearer $1" >/dev/null 2>&1; sleep 3; start1 "$1" "$2"; }

# Background: initial start, then poll every 3 min and restart frozen cameras.
(
  for i in $(seq 1 60); do curl -sf "$BASE/" >/dev/null 2>&1 && break; sleep 2; done
  T=$(tok); for id in $(ids "$T"); do start1 "$T" "$id"; done
  while true; do
    sleep 180
    T=$(tok); [ -z "$T" ] && continue
    for id in $(ids "$T"); do
      set -- $(statline "$T" "$id"); run=$1; fr=${2:-0}
      lf="/tmp/gvision_frames_$id"; prev=$(cat "$lf" 2>/dev/null || echo "")
      if [ "$run" != "1" ]; then
        echo "[watchdog $(date '+%F %T')] cam $id not running — starting" >&2; start1 "$T" "$id"; fr=0
      elif [ -n "$prev" ] && [ "$fr" = "$prev" ]; then
        echo "[watchdog $(date '+%F %T')] cam $id frozen at $fr frames — restarting" >&2; restart1 "$T" "$id"; fr=0
      fi
      echo "$fr" > "$lf"
    done
  done
) &

# Foreground: the server process launchd monitors (KeepAlive restarts it if it dies).
exec $PY -m uvicorn app.main:app --host 0.0.0.0 --port 8078
