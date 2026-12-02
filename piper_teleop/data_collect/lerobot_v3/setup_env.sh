#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
python3 -m venv .venv-lerobot
.venv-lerobot/bin/python -m pip install --upgrade pip
.venv-lerobot/bin/python -m pip install --timeout 180 --retries 10 --resume-retries 20 \
  torch==2.7.1+cpu torchvision==0.22.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv-lerobot/bin/python -m pip install --timeout 180 \
  -r piper_teleop/data_collect/lerobot_v3/requirements-resolved.txt
.venv-lerobot/bin/python -m pip check
