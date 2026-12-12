#!/bin/bash
# Double-click to start VanishCam on a Mac. The first run installs what it needs.
cd "$(dirname "$0")" || exit 1
VENV=".venv-local"
PY="$VENV/bin/python"

fail() {
  echo
  echo "VanishCam did not start. $1"
  read -n 1 -s -r -p "Press any key to close."
  exit 1
}

if ! "$PY" -c "import cv2, mediapipe, numpy, pygame, pyvirtualcam" >/dev/null 2>&1; then
  BASE=""
  for v in python3.11 python3.12 python3.10; do
    if command -v "$v" >/dev/null 2>&1; then BASE="$v"; break; fi
  done
  [ -n "$BASE" ] || fail "Install Python 3.11 first: https://www.python.org/downloads/"
  echo "[VanishCam] First run: installing packages (needs internet)..."
  "$BASE" -m venv "$VENV" || fail "Could not create the Python environment."
  "$PY" -m pip install -q --upgrade pip || fail "Could not update pip."
  "$PY" -m pip install -q -r local_app/requirements.txt || fail "Could not install the packages."
fi

# The first run needs camera permission. Wait for the user to allow it instead of failing.
echo "[VanishCam] Starting. If your Mac asks to use the camera, click Allow."
for _ in $(seq 1 45); do
  "$PY" -c "import cv2, sys; sys.exit(0 if cv2.VideoCapture(0).isOpened() else 1)" >/dev/null 2>&1 && break
  sleep 2
done
"$PY" local_app/vanish_cam.py "$@" || fail "If the camera was blocked, turn on Terminal in System Settings > Privacy & Security > Camera, then try again."
