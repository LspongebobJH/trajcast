#!/usr/bin/env python3
"""Calibrate 2 concurrent finetuning workers per GPU on one H200.

Runs one 2-epoch finetuning job alone, then two identical jobs concurrently on
the same physical GPU (CUDA_VISIBLE_DEVICES=0), samples GPU memory, and writes
epoch-time / memory / throughput scaling to a JSON file.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)


def epoch_times(exp):
    files = sorted(
        glob.glob(
            os.path.join(ROOT, "logs/trajcast_md17", exp, "logs", "log_*.txt")
        )
    )
    if not files:
        return []
    times = []
    with open(files[-1]) as f:
        for line in f:
            m = re.search(r"Epoch (\d+):.*time=([0-9.]+)s", line)
            if m:
                times.append(float(m.group(2)))
    return times


def run_exp(exp, mol, gpu, y, epochs):
    env = os.environ.copy()
    env["MOLECULE"] = mol
    env["PYTHONPATH"] = ROOT
    cmd = [
        os.path.join(ROOT, "scripts/md17_uracil/run_exp.sh"),
        exp,
        "100",
        "128",
        "3e-3",
        str(epochs),
        str(gpu),
        "--y",
        str(y),
        "--scheduler",
        "none",
        "--val-batch-size",
        "1024",
        "--no-save-checkpoints",
        "--no-save-final-model",
        "--eval-after-train",
        "--wandb-mode",
        "disabled",
    ]
    return subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def query_mem(gpu):
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecule", default="aspirin")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--y", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--out", default="logs/trajcast_exp1/probe/wpg_calibration.json"
    )
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    single_exp = f"calib_wpg_single_{args.molecule}_Y{args.y}_{stamp}"
    t0 = time.time()
    proc = run_exp(single_exp, args.molecule, args.gpu, args.y, args.epochs)
    rc = proc.wait()
    single_wall = time.time() - t0
    single_epochs = epoch_times(single_exp)

    pair_exps = [
        f"calib_wpg_pair{tag}_{args.molecule}_Y{args.y}_{stamp}"
        for tag in ("a", "b")
    ]
    mem_samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                mem_samples.append(query_mem(args.gpu))
            except Exception:
                pass
            time.sleep(0.5)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    t0 = time.time()
    procs = [
        run_exp(e, args.molecule, args.gpu, args.y, args.epochs)
        for e in pair_exps
    ]
    rcs = [p.wait() for p in procs]
    pair_wall = time.time() - t0
    stop.set()
    thread.join()
    pair_epochs = [epoch_times(e) for e in pair_exps]

    result = {
        "molecule": args.molecule,
        "gpu": args.gpu,
        "y": args.y,
        "epochs": args.epochs,
        "single": {
            "exp": single_exp,
            "rc": rc,
            "wall_s": single_wall,
            "epoch_times_s": single_epochs,
        },
        "pair": {
            "exps": pair_exps,
            "rcs": rcs,
            "wall_s": pair_wall,
            "epoch_times_s": pair_epochs,
            "max_gpu_memory_used_mib": max(mem_samples) if mem_samples else None,
            "num_mem_samples": len(mem_samples),
        },
    }
    if single_epochs and all(pair_epochs):
        single_last = single_epochs[-1]
        pair_means = [sum(e) / len(e) for e in pair_epochs]
        pair_mean = sum(pair_means) / len(pair_means)
        result["scaling"] = {
            "single_last_epoch_s": single_last,
            "pair_mean_last_epoch_s": pair_mean,
            "two_job_throughput_vs_single": (
                2.0 * single_last / pair_mean if pair_mean > 0 else None
            ),
        }
    if args.out:
        out = args.out
        if not os.path.isabs(out):
            out = os.path.join(ROOT, out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
