#!/usr/bin/env bash
# Cài môi trường Parkinson Voice Screener trên Raspberry Pi 3 + INMP441.
# Chạy trên Pi: bash raspberry_pi/setup_pi3.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> Apt packages (PortAudio + sndfile)"
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv libportaudio2 libsndfile1 ffmpeg

echo "==> Python venv (.venv-pi3)"
python3 -m venv .venv-pi3
# shellcheck disable=SC1091
source .venv-pi3/bin/activate
pip install -U pip wheel
pip install -r raspberry_pi/requirements-pi3.txt

CFG=""
if [[ -f /boot/firmware/config.txt ]]; then
  CFG=/boot/firmware/config.txt
elif [[ -f /boot/config.txt ]]; then
  CFG=/boot/config.txt
fi

if [[ -n "$CFG" ]]; then
  echo "==> I2S config → $CFG"
  grep -q 'dtparam=i2s=on' "$CFG" || echo 'dtparam=i2s=on' | sudo tee -a "$CFG" >/dev/null
  grep -q 'dtoverlay=googlevoicehat-soundcard' "$CFG" || \
    echo 'dtoverlay=googlevoicehat-soundcard' | sudo tee -a "$CFG" >/dev/null
  echo "    Đã ghi I2S. Cần reboot rồi kiểm tra: arecord -l"
else
  echo "!! Không thấy config.txt — thêm thủ công:"
  echo "   dtparam=i2s=on"
  echo "   dtoverlay=googlevoicehat-soundcard"
fi

echo "==> Kiểm tra board"
python3 - <<'PY'
from raspberry_pi.hw import hardware_info
import json
print(json.dumps(hardware_info(), indent=2, ensure_ascii=False))
PY

echo ""
echo "Xong. Demo khuyến nghị trên Pi 3 (1GB RAM):"
echo "  source .venv-pi3/bin/activate"
echo "  python raspi_client.py --server http://<IP-PC>:5000"
echo "Offline (nặng hơn): copy 2 file joblib rồi"
echo "  python raspberry_pi/parkinson_inference.py --file sample.wav"
