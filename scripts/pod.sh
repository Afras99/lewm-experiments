#!/usr/bin/env bash
# RunPod: one command from an empty pod to a running job. Safe to re-run; it continues where it stopped.
#
#   bash scripts/pod.sh time runpod-l4                   300-step timing of S1-S3 (label), no real training
#   bash scripts/pod.sh train s1_d100_t0 s1_d025_t0      train these runs, one after the other
#   bash scripts/pod.sh setup                            only prepare the machine
#   bash scripts/pod.sh log                              follow the job
#
# The job keeps running when the browser tab closes. For parallel training, start one pod per run (or
# list of runs) with this same command; a run already taken by another pod is refused.
# Environment (RunPod secrets / pod variables): HF_TOKEN and LEWM_STORE=<hf user>/<private bucket>.
# Other providers: same commands, with WORKDIR=<their persistent folder> (RunPod: /workspace).
# WHEN_DONE=delete (RunPod only) deletes the pod after the job succeeded and everything is in the store (stops the bill).
set -euo pipefail
cd "$(dirname "$0")/.."
W=${WORKDIR:-/workspace}
export LEWM_ROOT=${LEWM_ROOT:-$W/lewm} LOCAL_DATASET_DIR=${LOCAL_DATASET_DIR:-$W/lewm_data} LEWM_VENV=${LEWM_VENV:-$W/lewm_venv}
export STABLEWM_HOME=$LEWM_ROOT/swm LEWM_LOG=$LEWM_ROOT/log.md UV_CACHE_DIR=${UV_CACHE_DIR:-$W/.uv_cache}
export SDL_VIDEODRIVER=dummy MUJOCO_GL=egl PATH="$HOME/.local/bin:$PATH"
export HF_HUB_ENABLE_HF_TRANSFER=0   # RunPod images set it to 1, which needs a package we do not install
mkdir -p "$STABLEWM_HOME" "$LOCAL_DATASET_DIR"
JOB=$LEWM_ROOT/job.log
PY=$LEWM_VENV/bin/python
CMD=${1:-}; shift || true

setup() {
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  df -h "$W" /dev/shm
  [ -n "${LEWM_STORE:-}" ] || echo "WARNING: LEWM_STORE is not set. Results stay on this pod and are lost when it is deleted."
  bash scripts/setup.sh
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'torch cannot use this GPU (pick a pod with CUDA 13.0 or newer)'; print(torch.__version__, torch.cuda.get_device_name(0))"
  "$PY" scripts/lewm.py check-store
  "$PY" scripts/lewm.py fetch
  "$PY" scripts/lewm.py rechunk
  "$PY" scripts/lewm.py count
}

job() {   # runs in the background
  setup
  if [ "$CMD" = time ]; then
    export LEWM_LABEL=${1:-runpod}
    "$PY" scripts/lewm.py time --label "$LEWM_LABEL"
  else
    for r in "$@"; do
      case $r in *_x2) "$PY" scripts/lewm.py train "${r%_x2}" --steps-mult 2 ;; *) "$PY" scripts/lewm.py train "$r" ;; esac
      "$PY" scripts/lewm.py push-logs
    done
  fi
  "$PY" scripts/lewm.py push-logs
  echo "JOB DONE: $CMD $*"
  if [ "${WHEN_DONE:-}" = delete ] && [ -n "${LEWM_STORE:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl pod delete "$RUNPOD_POD_ID"
  fi
}

case $CMD in
  setup) setup ;;
  log) tail -n 40 -f "$JOB" ;;
  _job) CMD=$JOB_CMD; job "$@" ;;
  time|train)
    [ "$CMD" = time ] || [ $# -gt 0 ] || { echo "Name at least one run, e.g. s1_d100_t0"; exit 1; }
    if [ -f "$LEWM_ROOT/job.pid" ] && kill -0 "$(cat "$LEWM_ROOT/job.pid")" 2>/dev/null; then
      echo "A job is already running here; follow it with: bash scripts/pod.sh log"; exit 1
    fi
    JOB_CMD=$CMD nohup setsid bash scripts/pod.sh _job "$@" >"$JOB" 2>&1 </dev/null &
    echo $! >"$LEWM_ROOT/job.pid"
    echo "Started in the background. Follow it with: bash scripts/pod.sh log" ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
