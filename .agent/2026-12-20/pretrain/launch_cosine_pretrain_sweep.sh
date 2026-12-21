#!/usr/bin/env bash
# Queue and run the 18 cosine-scheduled geometry-pretraining configs across 4 GPUs.
# Fixed (not swept) cosine hyperparameters: T_max=5000 steps, eta_min=1e-5,
# stepped per optimizer step; base lr chosen from 1e-3/1e-4 pilot; same grid.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
BS=${1:-512}
LR=${2:?lr required}
STEPS=${3:-5000}
VAL_BS=${4:-512}
EVAL_EVERY=${5:-400}
LOG_EVERY=${6:-100}
COS_TMAX=${7:-5000}
COS_ETA=${8:-1e-5}
QUEUE_DIR="$ROOT/logs/trajcast_pretrain"
mkdir -p "$QUEUE_DIR"
QUEUE="$QUEUE_DIR/.cos_pretrain_queue.txt"
LOCK="$QUEUE_DIR/.cos_pretrain_queue.lock"
DRIVER="$QUEUE_DIR/sweep_driver.log"
: > "$LOCK"

JOBS=()
for X in 100 60 20; do
  for TAU in 0 1 2; do
    for VS in 0.1 0.5; do
      TAG=$(echo "$VS" | sed 's/\./p/g')
      EXP="PT_cos_X${X}_tau${TAU}_vs${TAG}"
      JOBS+=("$EXP $X $TAU $VS")
    done
  done
done
printf '%s\n' "${JOBS[@]}" > "$QUEUE"
echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') start cosine pretrain sweep bs=$BS lr=$LR steps=$STEPS val_bs=$VAL_BS eval_every=$EVAL_EVERY log_every=$LOG_EVERY T_max=$COS_TMAX eta_min=$COS_ETA jobs=${#JOBS[@]}" >> "$DRIVER"

RUN="$ROOT/scripts/md17_uracil/run_pretrain.sh"
worker() {
  local gpu=$1
  while true; do
    local job
    job=$(flock "$LOCK" bash -c 'f="'"$QUEUE"'"; job=$(head -n1 "$f"); if [ -n "$job" ]; then sed -i 1d "$f"; echo "$job"; fi')
    [ -z "$job" ] && break
    read -r exp x tau vs <<< "$job"
    echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') worker gpu=$gpu start $exp" >> "$DRIVER"
    "$RUN" "$exp" "$gpu" "$x" "$tau" "$vs" \
      --steps "$STEPS" --batch-size "$BS" --lr "$LR" \
      --scheduler cosine --cosine-tmax "$COS_TMAX" --cosine-eta-min "$COS_ETA" \
      --eval-every-steps "$EVAL_EVERY" --log-every-steps "$LOG_EVERY" \
      --val-batch-size "$VAL_BS" \
      || echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') worker gpu=$gpu FAIL $exp rc=$?" >> "$DRIVER"
    echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') worker gpu=$gpu done $exp" >> "$DRIVER"
  done
}

for gpu in 0 1 2 3; do
  worker "$gpu" &
done
wait
echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') cosine pretrain sweep done" >> "$DRIVER"
