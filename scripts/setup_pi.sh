#!/usr/bin/env bash
# Smart Glasses v2 — Raspberry Pi Zero 2 W Setup & Autostart Script
set -euo pipefail

echo "=== Installing Raspberry Pi Zero 2 W dependencies ==="
sudo apt-get update
sudo apt-get install -y \
  python3-picamera2 \
  python3-opencv \
  python3-numpy \
  python3-gpiozero \
  python3-lgpio \
  espeak-ng \
  alsa-utils \
  python3-pip

pip3 install --break-system-packages websockets simplejpeg

echo ""
echo "=== Testing Pi Node Imports ==="
python3 -c "import websockets, numpy; print('Core imports OK')"

cat << 'EOF'

To run the glasses node manually (replace IP with your laptop's hotspot IP):
  python3 -m pi_node.glasses_node --server ws://192.168.43.100:8000/ws/pi --camera-profile pi_cam3_standard

Tip: If you have the Camera Module 3 Wide (says 'Wide' on the PCB), pass:
  --camera-profile pi_cam3_wide

Optional systemd autostart:
  Create /etc/systemd/system/smart-glasses.service pointing to:
    ExecStart=/usr/bin/python3 -m pi_node.glasses_node --server ws://<LAPTOP_IP>:8000/ws/pi
  Then run: sudo systemctl enable --now smart-glasses.service
EOF
