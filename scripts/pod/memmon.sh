#!/usr/bin/env bash
# Pod 内存泄漏监控：每 5 分钟记录训练进程 RSS 与 GPU 显存；超阈值 kill 交由看护续训。
# 用法: bash scripts/pod/memmon.sh
set -u
LOG=/workspace/GripRecover/.memmon.log
GPU_LIMIT=70000   # MB，GPU0 总用量阈值（其他作业基线 ~21.5GB）
RSS_LIMIT=60000   # MB，训练进程 RSS 阈值
echo "$(date '+%F %T') 内存监控启动 (GPU_LIMIT=${GPU_LIMIT}MB)" >> "$LOG"
while true; do
  TPID=$(pgrep -f "^[^ ]*python scripts/train.py" | head -1)
  if [ -n "$TPID" ]; then
    RSS=$(ps -o rss= -p "$TPID" 2>/dev/null | awk "{printf \"%.0f\", \$1/1024}")
    GPU=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
    ITER=$(grep -oE "Learning iteration [0-9]+/[0-9]+" /workspace/GripRecover/.train.log 2>/dev/null | tail -1)
    echo "$(date '+%F %T') RSS=${RSS}MB GPU=${GPU}MB ${ITER:-}" >> "$LOG"
    if [ "${GPU:-0}" -gt "$GPU_LIMIT" ] || [ "${RSS:-0}" -gt "$RSS_LIMIT" ]; then
      echo "$(date '+%F %T') [处置] 内存超限 (GPU=$GPU RSS=$RSS)，kill $TPID 交由看护断点续训" >> "$LOG"
      kill -9 "$TPID" 2>/dev/null
    fi
  fi
  sleep 300
done
