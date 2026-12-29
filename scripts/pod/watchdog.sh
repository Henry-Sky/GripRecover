#!/usr/bin/env bash
# 五指实验多卡训练看护：torchrun 进程退出且未到迭代上限时，重新拉起（断点续训）。
# 用法: bash scripts/pod/watchdog.sh N_GPU [MAX_ITER] [LOG] [额外 train.py 参数...]
# 日志编号差一：rsl_rl 最后一次迭代显示 4999/5000 即完成，判据用 >= MAX_ITER-1。
set -u
cd /workspace/GripRecover
NGPU="${1:-8}"
MAX_ITER="${2:-5000}"
LOG="${3:-outputs/five_finger_v1/train_dist_${NGPU}gpu.log}"
if [ "$#" -gt 3 ]; then EXTRA_ARGS=("${@:4}"); else EXTRA_ARGS=(); fi
MAX_RESTARTS=30
WLOG=.watchdog_dist.log
restarts=0
echo "$(date '+%F %T') 看护启动 (ngpu=$NGPU max_iter=$MAX_ITER log=$LOG)" >> "$WLOG"
while [ "$restarts" -lt "$MAX_RESTARTS" ]; do
  # exec 之后进程名变为 torchrun/python，按 train.py 路径匹配（launcher 与 worker 均含）。
  if ! pgrep -f "scripts/[t]rain.py|train_five_finger_[d]ist.sh" > /dev/null; then
    iter=$(grep -oE "Learning iteration [0-9]+/[0-9]+" "$LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+" | head -1)
    iter=${iter:-0}
    if [ "$iter" -ge "$((MAX_ITER - 1))" ]; then
      echo "$(date '+%F %T') 训练完成（迭代 $iter/$MAX_ITER），看护退出" >> "$WLOG"
      exit 0
    fi
    restarts=$((restarts + 1))
    echo "$(date '+%F %T') 训练进程退出（迭代 $iter），第 $restarts 次断点续训" >> "$WLOG"
    nohup bash scripts/pod/train_five_finger_dist.sh "$NGPU" "${EXTRA_ARGS[@]}" >> /dev/null 2>&1 &
    sleep 180
  fi
  sleep 60
done
echo "$(date '+%F %T') 达到最大重启次数，看护退出" >> "$WLOG"
