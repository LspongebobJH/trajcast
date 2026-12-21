#!/usr/bin/env bash
# One experiment = train -> evaluate. Logs/checkpoints/wandb stay in logs/trajcast_md17/<exp>/.
# Usage: run_exp.sh <exp> <seed> <batch_size> <lr> <epochs> <gpu> [extra train args...]
set -u
EXP=$1; SEED=$2; BS=$3; LR=$4; EP=$5; GPU=$6
shift 6
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
EXP_DIR="$ROOT/logs/trajcast_md17/$EXP"
mkdir -p "$EXP_DIR/wandb"
export CUDA_VISIBLE_DEVICES=$GPU
export WANDB_DIR="$EXP_DIR/wandb"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="$ROOT/.venv/bin/python"
SCRIPT_DIR="$ROOT/scripts/md17_uracil"

echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') START train seed=$SEED bs=$BS lr=$LR epochs=$EP gpu=$GPU" >> "$EXP_DIR/status.txt"
"$PY" "$SCRIPT_DIR/train_uracil.py" --exp "$EXP" --seed "$SEED" \
  --batch-size "$BS" --lr "$LR" --epochs "$EP" --device cuda:0 "$@" \
  > "$EXP_DIR/train.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') FAIL train rc=$RC" >> "$EXP_DIR/status.txt"
  exit $RC
fi
echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') START eval" >> "$EXP_DIR/status.txt"
"$PY" "$SCRIPT_DIR/evaluate_uracil.py" --exp-dir "$EXP_DIR" --device cuda:0 \
  > "$EXP_DIR/eval.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') FAIL eval rc=$RC" >> "$EXP_DIR/status.txt"
  exit $RC
fi
echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') DONE" >> "$EXP_DIR/status.txt"
