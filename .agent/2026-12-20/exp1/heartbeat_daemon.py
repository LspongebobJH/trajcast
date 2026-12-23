#!/usr/bin/env python3
"""Persistent 5-minute heartbeat daemon for exp1 queues.

Loops forever (or until stop file exists), every ``--interval`` seconds runs
``heartbeat_status.py`` for each active queue directory and appends a block to
``logs/trajcast_exp1/heartbeat.log`` (and heartbeat_latest.txt). Blocks end
with a line ``---`` so Monitor/tail consumers can emit one event per block.

Stop with: touch logs/trajcast_exp1/heartbeat.stop   (or kill $(cat pidfile))
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)


def abs_path(path):
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=300.0)
    parser.add_argument(
        "--queue-dirs",
        nargs="+",
        default=[
            "logs/trajcast_exp1/queues/pretrain",
            "logs/trajcast_exp1/queues/finetune",
        ],
    )
    parser.add_argument(
        "--log", default="logs/trajcast_exp1/heartbeat.log"
    )
    parser.add_argument(
        "--latest", default="logs/trajcast_exp1/heartbeat_latest.txt"
    )
    parser.add_argument(
        "--stop-file", default="logs/trajcast_exp1/heartbeat.stop"
    )
    parser.add_argument(
        "--pid-file", default="logs/trajcast_exp1/heartbeat_daemon.pid"
    )
    args = parser.parse_args()

    log_path = abs_path(args.log)
    latest_path = abs_path(args.latest)
    stop_path = abs_path(args.stop_file)
    pid_path = abs_path(args.pid_file)
    script = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "heartbeat_status.py"
    )
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(pid_path, "w") as f:
        f.write(str(os.getpid()))
    with open(log_path, "a") as f:
        f.write(
            f"[daemon] started pid={os.getpid()} interval={args.interval}s "
            f"at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
    while not os.path.exists(stop_path):
        blocks = []
        for qdir in args.queue_dirs:
            qabs = abs_path(qdir)
            if not os.path.isdir(qabs):
                continue
            try:
                out = subprocess.run(
                    [sys.executable, script, "--queue-dir", qabs],
                    capture_output=True,
                    text=True,
                    timeout=120,
                ).stdout.strip()
                if out:
                    blocks.append(out)
            except Exception as exc:
                blocks.append(f"{qdir}: heartbeat error {exc}")
        block = "\n".join(blocks)
        if not block:
            block = (
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S HKT')} "
                "no active queue dirs"
            )
        with open(log_path, "a") as f:
            f.write(block + "\n---\n")
            f.flush()
            os.fsync(f.fileno())
        tmp = latest_path + ".tmp"
        with open(tmp, "w") as f:
            f.write(block + "\n")
        os.replace(tmp, latest_path)
        end = time.time() + args.interval
        while time.time() < end and not os.path.exists(stop_path):
            time.sleep(min(5.0, max(0.0, end - time.time())))
    with open(log_path, "a") as f:
        f.write("[daemon] stop file found; exiting\n")


if __name__ == "__main__":
    main()
