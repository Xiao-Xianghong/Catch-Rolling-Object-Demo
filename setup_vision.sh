#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

"${1:-python3.10}" -m venv envs/text_perception
python=envs/text_perception/bin/python
"$python" -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
"$python" -m pip install -r requirements-vision.txt
