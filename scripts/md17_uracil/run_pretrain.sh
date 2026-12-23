#!/usr/bin/env bash
# One pretraining experiment. Logs/config/wandb stay in logs/trajcast_pretrain/<exp>/.
# Usage: [MOLECULE=uracil] run_pretrain.sh <exp> <gpu> <x_percent> <tau> <v_scale> [extra train args...]
set -u
EXP=$1; GPU=$2; X=$3; TAU=$4; VS=$5
shift 5
MOLECULE=${MOLECULE:-uracil}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
EXP_DIR="$ROOT/logs/trajcast_pretrain/$EXP"
mkdir -p "$EXP_DIR/wandb"
export CUDA_VISIBLE_DEVICES=$GPU
export WANDB_DIR="$EXP_DIR/wandb"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="$ROOT/.venv/bin/python"
echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') START pretrain molecule=$MOLECULE X=$X tau=$TAU v_scale=$VS gpu=$GPU" >> "$EXP_DIR/status.txt"
"$PY" "$ROOT/scripts/md17_uracil/train_pretrain.py" --exp "$EXP" \
  --molecule "$MOLECULE" --x-percent "$X" --tau "$TAU" --v-scale "$VS" \
  --device cuda:0 "$@" \
  > "$EXP_DIR/train.log" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') FAIL pretrain rc=$RC" >> "$EXP_DIR/status.txt"
  exit $RC
fi
echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') DONE" >> "$EXP_DIR/status.txt"
