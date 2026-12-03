#!/usr/bin/env bash
# NeuroLinguist Edge - one-command server setup on the GCP VM (Ubuntu 22.04).
#   git clone https://github.com/wassimkassem/neurolinguist-edge && cd neurolinguist-edge && bash setup.sh
# Safe to run again: keeps the existing device key and rebuilds what changed.
set -euo pipefail
cd "$(dirname "$0")"
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

say "1/5 Docker"
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
fi

say "2/5 Device key"
if [ ! -f .env ]; then
  cp .env.example .env
  KEY=$(head -c 32 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 24)
  sed -i "s/^DEVICE_KEY=.*/DEVICE_KEY=${KEY}/" .env
fi
KEY=$(grep '^DEVICE_KEY=' .env | cut -d= -f2)

say "3/5 Build and start (first time about 10 min: Whisper + classifier models)"
sudo docker compose up -d --build

say "4/5 Waiting for both services"
for i in $(seq 1 120); do
  if curl -fs localhost:5000/health >/dev/null && curl -fs localhost:5001/health >/dev/null; then break; fi
  sleep 5
done
curl -fs localhost:5001/health >/dev/null || { echo "classifier did not start: sudo docker compose logs classifier"; exit 1; }

say "5/5 Smoke test: synthetic speech through the whole pipeline"
if ! command -v espeak-ng >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq -o DPkg::Lock::Timeout=300 espeak-ng >/dev/null
fi
espeak-ng -s 140 -w /tmp/nl_smoke.wav \
  "The boy is, uh, taking cookies from the jar. The stool is falling over. The mother is drying a plate and the water is running over the sink."
SID=$(curl -fs -H "X-Device-Key: ${KEY}" -F audio=@/tmp/nl_smoke.wav localhost:5000/v1/upload_wav \
      | python3 -c 'import sys, json; print(json.load(sys.stdin)["session_id"])') \
  || { echo "upload failed: sudo docker compose logs bridge"; exit 1; }
for i in $(seq 1 100); do
  R=$(curl -fs -H "X-Device-Key: ${KEY}" "localhost:5000/v1/sessions/${SID}/result")
  echo "$R" | grep -q '"processing"' || break
  sleep 3
done
echo "$R" | python3 -c 'import sys, json; r = json.load(sys.stdin); print(json.dumps({k: r.get(k) for k in ("status", "prediction", "confidence", "transcript", "timings_s", "stage", "detail")}, indent=1))'
echo "$R" | grep -q '"done"' || { echo "smoke test failed: sudo docker compose logs bridge"; exit 1; }

MD="http://metadata.google.internal/computeMetadata/v1/instance"
IP=$(curl -fs -H "Metadata-Flavor: Google" "$MD/network-interfaces/0/access-configs/0/external-ip" || curl -fs https://ifconfig.me)
ZONE=$(curl -fs -H "Metadata-Flavor: Google" "$MD/zone" | awk -F/ '{print $NF}' || true)

cat <<EOF

=============================================================================
 Server is up.   Dashboard: http://${IP}:5000/

 On your laptop, in firmware/ (PowerShell), flash the board with:

   powershell -ExecutionPolicy Bypass -File .\\deploy.ps1 -Port COM3 -Ssid "<hotspot name>" -Password "<hotspot password>" -BridgeUrl "http://${IP}:5000" -DeviceKey "${KEY}"

 (If the password contains \$ or a backtick, put it in single quotes instead.)

 Keep this IP across VM restarts (run once, in Cloud Shell):
   gcloud compute addresses create neurolinguist-ip --addresses=${IP} --region=${ZONE%-*}
=============================================================================
EOF
