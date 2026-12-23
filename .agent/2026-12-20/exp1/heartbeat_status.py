#!/usr/bin/env python3
"""Compact status report for an exp1 queue (used for heartbeats)."""

import argparse
import glob
import json
import os
import re
import subprocess
from datetime import datetime

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)


def read_last_metric_line(exp, kind):
    if kind == "pretrain":
        log_dir = os.path.join(ROOT, "logs/trajcast_pretrain", exp)
    else:
        log_dir = os.path.join(ROOT, "logs/trajcast_md17", exp)
    files = sorted(glob.glob(os.path.join(log_dir, "logs", "log_*.txt")))
    if not files:
        return None
    last = None
    with open(files[-1]) as f:
        for line in f:
            if re.search(r"(Step|Epoch) \d+:", line):
                last = line.strip()
    if last is None:
        return None
    m = re.search(r"((?:Step|Epoch) \d+: .*?time=[0-9.]+s\.)", last)
    return m.group(1) if m else last[-80:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue-dir", required=True)
    parser.add_argument("--max-running", type=int, default=6)
    args = parser.parse_args()
    qdir = args.queue_dir
    if not os.path.isabs(qdir):
        qdir = os.path.join(ROOT, qdir)
    counts = {}
    for name in ("pending", "running", "done", "failed"):
        d = os.path.join(qdir, name)
        if not os.path.isdir(d):
            counts[name] = 0
        elif name == "running":
            counts[name] = len(os.listdir(d))
        else:
            counts[name] = len(
                [x for x in os.listdir(d) if x.endswith(".json")]
            )
    print(
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S HKT')} "
        f"queue={os.path.basename(qdir)} {counts}"
    )
    running_dir = os.path.join(qdir, "running")
    running = sorted(os.listdir(running_dir)) if os.path.isdir(running_dir) else []
    shown = 0
    for fname in running:
        path = os.path.join(running_dir, fname)
        try:
            with open(path) as f:
                job = json.load(f)
        except Exception:
            continue
        exp = job.get("exp")
        kind = job.get("kind")
        line = read_last_metric_line(exp, kind) if exp else None
        print(f"  RUN {exp} [{kind}]: {line}")
        shown += 1
        if shown >= args.max_running:
            break
    failed_dir = os.path.join(qdir, "failed")
    if os.path.isdir(failed_dir):
        for fname in sorted(os.listdir(failed_dir))[:5]:
            print(f"  FAILED {fname}")
    try:
        out = subprocess.check_output(
            ["df", "-h", "/mnt/shared-storage-gpfs2/lijiahang1"],
            text=True,
        ).splitlines()[-1]
        print(f"  disk: {out}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
