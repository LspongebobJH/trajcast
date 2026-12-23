#!/usr/bin/env bash
# Launch remote_worker.py on the 10 working GPUs via SSH (detached).
# chem4b (train-88118853-6w7vc..., 4 GPUs) is intentionally left free for user.
# Usage: launch_workers.sh <queue-dir> <run-tag> [workers-per-gpu=1]
set -u
QUEUE_DIR=${1:?queue dir required}
RUN_TAG=${2:?run tag required}
WPG=${3:-1}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
case "$QUEUE_DIR" in
  /*) QDIR="$QUEUE_DIR" ;;
  *) QDIR="$ROOT/$QUEUE_DIR" ;;
esac
WDIR="$ROOT/logs/trajcast_exp1/workers/$RUN_TAG"
mkdir -p "$WDIR"
KEY="$HOME/.ssh/id_pjlab_1"
WORKER="$ROOT/.agent/2026-12-20/exp1/remote_worker.py"
PY="$ROOT/.venv/bin/python"

HOSTS=(
  "train-89433358-gmgj2.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn:4:chem4a"
  # chem4b train-88118853-6w7vc.lijiahang.ailab-chemagent.pod@h.pjlab.org.cn
  # (4 GPUs) is reserved free for user work.
  "train-26850687-7d9k6.lijiahang.ailab-ai4chem.pod@h.pjlab.org.cn:2:ai2a"
  "train-20432845-nfg85.lijiahang.ailab-ai4chem.pod@h.pjlab.org.cn:2:ai2b"
  "train-95682593-l8zm2.lijiahang.ailab-ai4chem.pod@h.pjlab.org.cn:2:ai2c"
)

for entry in "${HOSTS[@]}"; do
  IFS=: read -r host ngpu short <<< "$entry"
  for ((gpu=0; gpu<ngpu; gpu++)); do
    for ((w=0; w<WPG; w++)); do
      LOG="$WDIR/${short}_gpu${gpu}_w${w}.log"
      # Wrap in a subshell with setsid -f so SSH returns immediately.
      CMD="cd '$ROOT' && mkdir -p '$WDIR' && (setsid -f '$PY' '$WORKER' --queue-dir '$QDIR' --machine '$short' --gpu $gpu --worker-id $w --poll-seconds 10 --exit-when-empty > '$LOG' 2>&1 < /dev/null &); echo launched"
      out=$(ssh -CAXY -i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=no -o LogLevel=ERROR "$host" "$CMD" 2>/dev/null | tail -n1)
      echo "$short gpu=$gpu w=$w $out log=$LOG"
    done
  done
done
