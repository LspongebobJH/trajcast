#!/usr/bin/env bash
# Launch the final sweep across 4 GPUs with a shared queue.
# Each experiment: run_exp.sh <exp> <seed> <bs> <lr> <epochs> <gpu> --scheduler none --val-batch-size 1024
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
RUN="$ROOT/scripts/md17_uracil/run_exp.sh"
QUEUE_DIR="$ROOT/logs/trajcast_md17"
mkdir -p "$QUEUE_DIR"
QUEUE="$QUEUE_DIR/.sweep_queue.txt"

JOBS=(
  "R1_bs128_lr1e-3_s100 100 128 1e-3 100"
  "R2_bs128_lr3e-3_s100 100 128 3e-3 100"
  "R3_bs512_lr8e-3_s100 100 512 8e-3 100"
  "R4_bs1024_lr1.6e-2_s100 100 1024 1.6e-2 100"
  "R1_bs128_lr1e-3_s101 101 128 1e-3 100"
  "R2_bs128_lr3e-3_s101 101 128 3e-3 100"
  "R3_bs512_lr8e-3_s101 101 512 8e-3 100"
  "R4_bs1024_lr1.6e-2_s101 101 1024 1.6e-2 100"
  "R1_bs128_lr1e-3_s102 102 128 1e-3 100"
  "R2_bs128_lr3e-3_s102 102 128 3e-3 100"
  "R3_bs512_lr8e-3_s102 102 512 8e-3 100"
  "R4_bs1024_lr1.6e-2_s102 102 1024 1.6e-2 100"
)
printf '%s\n' "${JOBS[@]}" > "$QUEUE"
LOCK="$QUEUE_DIR/.sweep_queue.lock"
: > "$LOCK"

worker() {
  local gpu=$1
  while true; do
    local job
    job=$(flock "$LOCK" bash -c 'f="'"$QUEUE"'"; job=$(head -n1 "$f"); if [ -n "$job" ]; then sed -i 1d "$f"; echo "$job"; fi')
    [ -z "$job" ] && break
    read -r exp seed bs lr epochs <<< "$job"
    echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') worker gpu=$gpu start $exp"
    "$RUN" "$exp" "$seed" "$bs" "$lr" "$epochs" "$gpu" --scheduler none --val-batch-size 1024
  done
}

for gpu in 0 1 2 3; do
  worker "$gpu" &
done
wait
echo "$(TZ=Asia/Hong_Kong date '+%F %H:%M') sweep done"
