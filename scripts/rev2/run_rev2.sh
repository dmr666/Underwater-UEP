#!/bin/bash
# run_rev2.sh — 顺序跑三组返修实验（每组 3 seeds）。用法：
#   bash run_rev2.sh 0              # 用第 0 张卡，依次跑 gwfix -> rawlca -> mixed（约 18h）
#   bash run_rev2.sh 0 gwfix        # 只跑一组
#   bash run_rev2.sh 0 gwfix rawlca # 跑指定几组
# 多卡时每张卡起一个进程，例如：
#   bash run_rev2.sh 0 gwfix  &
#   bash run_rev2.sh 1 rawlca &
#   bash run_rev2.sh 2 mixed  &
set -e
GPU=${1:-0}
shift || true
EXPS=("$@")
if [ ${#EXPS[@]} -eq 0 ]; then
  EXPS=(gwfix rawlca mixed)
fi
export CUDA_VISIBLE_DEVICES=$GPU
DATA=${DATA:-/root/autodl-tmp/DUO}
mkdir -p logs
for E in "${EXPS[@]}"; do
  echo "=========== [$(date +%H:%M:%S)] exp=$E GPU=$GPU ==========="
  python rev2_train.py --exp "$E" --device 0 --data "$DATA" 2>&1 | tee "logs/rev2_${E}_gpu${GPU}.log"
done
echo "=========== all done $(date +%H:%M:%S) ==========="
