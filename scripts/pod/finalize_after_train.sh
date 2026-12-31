#!/usr/bin/env bash
# 训练收尾钩子（Mac 脱钩版）：等训练完成后自动跑 512×60s 终评并归档共享盘。
# 与 watchdog.sh 衔接：watchdog 会在训练进程崩溃时重启训练，所以必须等
# "训练进程与看护都退出"再行动；二者都退出 = 训练会话结束（完成或重启耗尽）。
# 用法: setsid nohup bash scripts/pod/finalize_after_train.sh >/dev/null 2>&1 &
set -u
cd /workspace/GripRecover
RUNS_SRC="logs/rsl_rl/b2v4_yaw_five_finger_v1"
TRAIN_LOG="outputs/five_finger_v1/train_dist_8gpu.log"
OUT="outputs/five_finger_v1"
SHARE="/mnt/huangrui-bingxing/GripRecover"
ARCH="$SHARE/final_v1"
LOG="$SHARE/finalize.log"
TASK="Mjlab-B2v4-Cube-Yaw-FiveFinger"
PY=".venv/bin/python"
echo "$(date '+%F %T') 收尾钩子启动，等待训练结束" >> "$LOG"
# 训练或看护任一存活就继续等（看护活着意味着崩溃会被重启）
while pgrep -f 'scripts/[t]rain.py|train_five_finger_[d]ist.sh' >/dev/null 2>&1 || \
      pgrep -f 'scripts/[w]atchdog.sh' >/dev/null 2>&1; do
  sleep 60
done
iter=$(grep -oE "Learning iteration [0-9]+/[0-9]+" "$TRAIN_LOG" 2>/dev/null | tail -1)
echo "$(date '+%F %T') 训练会话结束（$iter），开始终评" >> "$LOG"
CKPT=$(ls -t "$RUNS_SRC"/*/model_*.pt 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then
  echo "$(date '+%F %T') 未找到任何检查点，收尾中止" >> "$LOG"
  exit 1
fi
mkdir -p "$OUT"
"$PY" scripts/eval/eval_yaw.py --policy "$CKPT" --task "$TASK" \
  --envs 512 --seconds 60 --out "$OUT/eval_final.json" >> "$LOG" 2>&1
eval_rc=$?
echo "$(date '+%F %T') 终评退出码 $eval_rc，归档 $CKPT" >> "$LOG"
mkdir -p "$ARCH"
cp -a "$OUT/eval_final.json" "$ARCH/" 2>>"$LOG" || true
cp -a "$(dirname "$CKPT")" "$ARCH/" 2>>"$LOG" || true
echo "iter=${iter:-unknown} ckpt=$(basename "$CKPT") eval_rc=$eval_rc finished=$(date '+%F %T')" \
  > "$ARCH/DONE.txt"
echo "$(date '+%F %T') 收尾完成" >> "$LOG"
