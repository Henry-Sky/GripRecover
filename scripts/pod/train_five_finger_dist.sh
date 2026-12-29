#!/usr/bin/env bash
# 五指实验多卡启动：torchrun 单节点数据并行，总环境数 4096 按卡数均分。
# 用法: bash scripts/pod/train_five_finger_dist.sh N_GPU [额外 train.py 参数...]
#   默认自动断点续训：在 logs/rsl_rl/b2v4_yaw_five_finger_v1 下找最新 run 的最新
#   model_*.pt 恢复；首次从零训练传 --agent.resume False。
# 冒烟示例:
#   LOG=outputs/five_finger_v1/train_smoke.log \
#     bash scripts/pod/train_five_finger_dist.sh 8 \
#     --agent.max-iterations 3 --agent.resume False \
#     --agent.experiment-name b2v4_yaw_five_finger_smoke --agent.run-name smoke_8gpu
set -euo pipefail
cd /workspace/GripRecover
NGPU="${1:?Usage: train_five_finger_dist.sh N_GPU [extra train.py args]}"
shift || true
if [ "$#" -gt 0 ]; then EXTRA_ARGS=("$@"); else EXTRA_ARGS=(); fi

export OMP_NUM_THREADS=$((128 / NGPU)) MKL_NUM_THREADS=$((128 / NGPU))
export MUJOCO_GL=egl WARP_CACHE_PATH="$PWD/.cache/warp" TORCH_HOME="$PWD/.cache/torch"

EXP_DIR=logs/rsl_rl/b2v4_yaw_five_finger_v1
GPU_IDS=$(seq -s ' ' 0 $((NGPU - 1)))

# 断点续训：解析实验目录下最新 run 的最新检查点；找不到则从零训练。
RESUME_ARGS=()
LATEST_RUN=$(ls -1d "$EXP_DIR"/*/ 2>/dev/null | sort | tail -1 || true)
LATEST_CKPT=$(ls -1v "$LATEST_RUN"model_*.pt 2>/dev/null | tail -1 || true)
if [ -n "${LATEST_CKPT:-}" ]; then
  RESUME_ARGS=(--agent.resume True
    --agent.load-run "$(basename "$LATEST_RUN")"
    --agent.load-checkpoint "$(basename "$LATEST_CKPT")")
  echo "[launcher] 断点续训: $(basename "$LATEST_RUN")/$(basename "$LATEST_CKPT")"
else
  RESUME_ARGS=(--agent.resume False)
  echo "[launcher] 未找到检查点，从零训练"
fi

LOG="${LOG:-outputs/five_finger_v1/train_dist_${NGPU}gpu.log}"
mkdir -p "$(dirname "$LOG")"
echo "[launcher] $(date -u '+%F %T')UTC pid=$$ ngpu=$NGPU commit=$(git rev-parse --short HEAD) log=$LOG" \
  | tee -a "$LOG"

if [ "$NGPU" -eq 1 ]; then
  exec .venv/bin/python -u scripts/train.py Mjlab-B2v4-Cube-Yaw-FiveFinger \
    --gpu-ids 0 --env.scene.num-envs 4096 \
    --agent.max-iterations 5000 --agent.save-interval 25 \
    "${RESUME_ARGS[@]}" "${EXTRA_ARGS[@]}" >> "$LOG" 2>&1
fi

exec .venv/bin/torchrun --standalone --nproc_per_node="$NGPU" \
  scripts/train.py Mjlab-B2v4-Cube-Yaw-FiveFinger \
  --gpu-ids $GPU_IDS --env.scene.num-envs 4096 \
  --agent.max-iterations 5000 --agent.save-interval 25 \
  "${RESUME_ARGS[@]}" "${EXTRA_ARGS[@]}" >> "$LOG" 2>&1
