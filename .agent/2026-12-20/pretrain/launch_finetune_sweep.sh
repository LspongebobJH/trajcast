#!/usr/bin/env bash
# Run finetuning sweep one Y at a time: cosine-pretrained arms + baseline.
# Default: 18 cosine arms + baseline = 19 arms x 3 seeds per Y on 4 GPUs.
# Set INCLUDE_CONSTANT=1 to also finetune the 18 constant-lr arms.
# Y=100 baseline seeds reuse existing R2_bs128_lr3e-3_s{100,101,102} runs.
# Usage: [YS="100 80 60 40 20"] launch_finetune_sweep.sh
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
YS=${YS:-"100 80 60 40 20"}
QUEUE_DIR="$ROOT/logs/trajcast_md17"
mkdir -p "$QUEUE_DIR"
QUEUE="$QUEUE_DIR/.finetune_queue.txt"
LOCK="$QUEUE_DIR/.finetune_queue.lock"
DRIVER="$QUEUE_DIR/sweep_driver.log"
: > "$LOCK"

ARMS=("base")
PREFIXES=("cos_")
if [ "${INCLUDE_CONSTANT:-0}" = "1" ]; then
  PREFIXES=("" "cos_")
fi
for PREFIX in "${PREFIXES[@]}"; do
  for X in 100 60 20; do
    for TAU in 0 1 2; do
      for VS in 0.1 0.5; do
        TAG=$(echo "$VS" | sed 's/\./p/g')
        ARMS+=("${PREFIX}X${X}_tau${TAU}_vs${TAG}")
      done
    done
  done
done

RUN="$ROOT/scripts/md17_uracil/run_exp.sh"

for Y in $YS; do
  : > "$QUEUE"
  JOBS=()
  for ARM in "${ARMS[@]}"; do
    for SEED in 100 101 102; do
      if [ "$ARM" = "base" ] && [ "$Y" = "100" ]; then
        continue
      fi
      EXP="ft_${ARM}_Y${Y}_s${SEED}"
      STATUS="$QUEUE_DIR/$EXP/status.txt"
      if [ -f "$STATUS" ] && tail -n 1 "$STATUS" | grep -q "DONE"; then
        continue
      fi
      if [ -f "$STATUS" ] && tail -n 1 "$STATUS" | grep -q "FAIL"; then
        continue
      fi
      CKPT=""
      if [ "$ARM" != "base" ]; then
        CKPT="$ROOT/logs/trajcast_pretrain/PT_${ARM}/best_backbone.pt"
        if [ ! -f "$CKPT" ]; then
          echo "missing pretrained checkpoint $CKPT" >&2
          exit 1
        fi
      fi
      JOBS+=("$EXP $ARM $Y $SEED $CKPT")
    done
  done
  printf '%s\n' "${JOBS[@]}" > "$QUEUE"
  echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') start Y=$Y jobs=${#JOBS[@]}" >> "$DRIVER"

  worker() {
    local gpu=$1
    while true; do
      local job
      job=$(flock "$LOCK" bash -c 'f="'"$QUEUE"'"; job=$(head -n1 "$f"); if [ -n "$job" ]; then sed -i 1d "$f"; echo "$job"; fi')
      [ -z "$job" ] && break
      read -r exp arm y seed ckpt <<< "$job"
      local extra=(--y "$y" --scheduler none --val-batch-size 1024)
      if [ -n "$ckpt" ]; then
        extra+=(--pretrained-ckpt "$ckpt")
      fi
      echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') Y=$y worker gpu=$gpu start $exp" >> "$DRIVER"
      "$RUN" "$exp" "$seed" 128 3e-3 100 "$gpu" "${extra[@]}" \
        || echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') Y=$y worker gpu=$gpu FAIL $exp rc=$?" >> "$DRIVER"
      echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') Y=$y worker gpu=$gpu done $exp" >> "$DRIVER"
    done
  }

  for gpu in 0 1 2 3; do
    worker "$gpu" &
  done
  wait
  echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') finish Y=$Y" >> "$DRIVER"
done
echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') finetune sweep done" >> "$DRIVER"
