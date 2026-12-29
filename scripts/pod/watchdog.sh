#!/usr/bin/env bash
# Pod 通宵训练看护：训练进程退出且未达迭代上限时，自动断点续训。
# 用法: bash scripts/pod/watchdog.sh [experiment] [max_iter]
# 依赖: uv 在 PATH 或 /workspace/GripRecover_B2/.tools/bin
set -u
cd /workspace/GripRecover
EXP="${1:-b2v4_yaw_p2_fix}"
MAX_ITER="${2:-5000}"
MAX_RESTARTS=30
LOG=/workspace/GripRecover/.train.log
WLOG=/workspace/GripRecover/.watchdog.log
PY=/workspace/GripRecover/.venv/bin/python
restarts=0
echo "$(date '+%F %T') 看护启动 (experiment=$EXP max_iter=$MAX_ITER)" >> "$WLOG"
while [ "$restarts" -lt "$MAX_RESTARTS" ]; do
  if ! pgrep -f "[t]rain.py Mjlab-B2v4-Cube-Yaw" > /dev/null; then
    iter=$(grep -oE "Learning iteration [0-9]+/[0-9]+" "$LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+" | head -1)
    iter=${iter:-0}
    if [ "$iter" -ge "$((MAX_ITER-1))" ]; then  # rsl_rl 日志编号差一，4999 即完成
      echo "$(date '+%F %T') 训练完成（迭代 $iter/$MAX_ITER），看护退出" >> "$WLOG"
      exit 0
    fi
    restarts=$((restarts+1))
    echo "$(date '+%F %T') 训练进程退出（迭代 $iter），第 $restarts 次断点续训" >> "$WLOG"
    CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=128 MKL_NUM_THREADS=128 MUJOCO_GL=egl \
      nohup "$PY" scripts/train.py Mjlab-B2v4-Cube-Yaw \
      --env.scene.num-envs 4096 --agent.max-iterations "$MAX_ITER" \
      --agent.save-interval 25 --agent.run-name "$EXP" \
      --agent.experiment-name "$EXP" --agent.resume \
      >> "$LOG" 2>&1 &
    sleep 120
  fi
  sleep 60
done
echo "$(date '+%F %T') 达到最大重启次数，看护退出" >> "$WLOG"
