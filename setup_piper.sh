#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || ! -x "$1/python.sh" ]]; then
    echo "Usage: $0 /path/to/isaac-sim" >&2
    exit 2
fi
isaac_dir="$(cd -- "$1" && pwd)"
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sdk_rev=d90e234ba8e408cfa964b38aa9120b3131fc9f85

cd -- "$isaac_dir"
./python.sh -m pip install --upgrade --target "$repo_dir/third_party/python" \
    python-can==4.6.1 "https://codeload.github.com/agilexrobotics/pyAgxArm/tar.gz/$sdk_rev"
