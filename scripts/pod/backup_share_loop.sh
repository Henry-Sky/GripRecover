#!/usr/bin/env bash
# Pod→共享盘备份循环（Mac 脱钩版）：训练产物每 5 分钟同步到 huangrui-bingxing 共享盘。
# 自愈：循环永不主动退出；单次同步失败只记日志，下一轮重试。
# 用法: setsid nohup bash scripts/pod/backup_share_loop.sh >/dev/null 2>&1 &
set -u
RUNS_SRC="/workspace/GripRecover/logs/rsl_rl/b2v4_yaw_five_finger_v1"
OUT_SRC="/workspace/GripRecover/outputs/five_finger_v1"
SHARE="/mnt/huangrui-bingxing/GripRecover"
LOG="$SHARE/backup_share.log"
mkdir -p "$SHARE/runs" "$SHARE/outputs" "$(dirname "$OUT_SRC")"
echo "$(date '+%F %T') 备份循环启动" >> "$LOG"
while true; do
  ok=1
  cp -a "$RUNS_SRC" "$SHARE/runs/" 2>>"$LOG" || ok=0
  cp -a "$OUT_SRC" "$SHARE/outputs/" 2>>"$LOG" || ok=0
  latest=$(ls -t "$RUNS_SRC"/*/model_*.pt 2>/dev/null | head -1 | xargs -r basename)
  if [ "$ok" = 1 ]; then
    echo "$(date '+%F %T') 同步完成 最新=$latest" >> "$LOG"
  else
    echo "$(date '+%F %T') 同步失败，下轮重试" >> "$LOG"
  fi
  sleep 300
done
