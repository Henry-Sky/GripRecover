#!/usr/bin/env bash
# Run a separate experiment from scratch on one explicitly selected physical GPU.
set -euo pipefail
cd /workspace/GripRecover
GPU="${1:?Usage: train_five_finger.sh GPU_INDEX}"
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=128 MKL_NUM_THREADS=128
export MUJOCO_GL=egl WARP_CACHE_PATH="$PWD/.cache/warp" TORCH_HOME="$PWD/.cache/torch"
exec .venv/bin/python -u scripts/train.py Mjlab-B2v4-Cube-Yaw-FiveFinger \
  --gpu-ids 0 --env.scene.num-envs 4096 \
  --agent.max-iterations 5000 --agent.save-interval 25 --agent.resume False
