#!/usr/bin/env bash
# One-time setup per machine (Colab runtime or RunPod pod). Safe to re-run.
#   LEWM_ROOT=/content/drive/MyDrive/lewm bash scripts/setup.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
COMMIT=$(grep -m1 'commit:' "$REPO/configs/grid.yaml" | awk '{print $2}')
UP="$REPO/third_party/le-wm"
if [ ! -d "$UP/.git" ]; then
  git init -q "$UP" && git -C "$UP" remote add origin https://github.com/lucas-maes/le-wm
fi
if [ "$(git -C "$UP" rev-parse HEAD 2>/dev/null || true)" != "$COMMIT" ]; then
  git -C "$UP" fetch -q --depth 1 origin "$COMMIT" && git -C "$UP" checkout -q --detach "$COMMIT"
fi
echo "le-wm pinned at $COMMIT"

command -v uv >/dev/null || python3 -m pip install -q uv
VENV="${LEWM_VENV:-/content/lewm_venv}"
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.10 "$VENV"
uv pip install -q --python "$VENV/bin/python" -r "$REPO/requirements.txt"
echo "venv ready: $VENV/bin/python"
