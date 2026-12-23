#!/usr/bin/env python3
"""Queue worker for running exp1 jobs on remote GPU machines.

Jobs are JSON files in ``<queue-dir>/pending``.  A worker claims a job by
atomically renaming it into ``running/``, executes it on its assigned GPU,
then renames it to ``done/`` (or ``failed/`` plus an error file on failure).
Directory-rename claiming avoids needing cross-machine file locks.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def ensure_dirs(queue_dir):
    for name in ("pending", "running", "done", "failed"):
        os.makedirs(os.path.join(queue_dir, name), exist_ok=True)


def claim_job(queue_dir, machine, gpu, worker_id):
    pending = os.path.join(queue_dir, "pending")
    running = os.path.join(queue_dir, "running")
    names = sorted(
        name for name in os.listdir(pending) if name.endswith(".json")
    )
    for name in names:
        src = os.path.join(pending, name)
        dst = os.path.join(
            running, f"{name}.{machine}.gpu{gpu}.w{worker_id}.{os.getpid()}"
        )
        try:
            os.rename(src, dst)
        except OSError:
            continue
        try:
            with open(dst) as f:
                return dst, name, json.load(f)
        except Exception:
            return dst, name, {"_parse_error": traceback.format_exc()}
    return None, None, None


def base_env(machine, gpu, worker_id):
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    env["EXP1_MACHINE"] = machine
    env["EXP1_GPU"] = str(gpu)
    env["EXP1_WORKER_ID"] = str(worker_id)
    return env


def build_command(job, machine, gpu, worker_id):
    kind = job.get("kind")
    env = base_env(machine, gpu, worker_id)
    log_path = None
    if kind == "pretrain":
        exp = job["exp"]
        mol = job["molecule"]
        env["MOLECULE"] = mol
        cmd = [
            os.path.join(ROOT, "scripts", "md17_uracil", "run_pretrain.sh"),
            exp,
            str(gpu),
            str(job["x_percent"]),
            str(job["tau"]),
            str(job["v_scale"]),
            "--steps",
            str(job.get("steps", 5000)),
            "--batch-size",
            str(job.get("batch_size", 512)),
            "--lr",
            str(job.get("lr", 1e-3)),
            "--scheduler",
            job.get("scheduler", "cosine"),
            "--cosine-tmax",
            str(job.get("cosine_tmax", 5000)),
            "--cosine-eta-min",
            str(job.get("cosine_eta_min", 1e-5)),
            "--eval-every-steps",
            str(job.get("eval_every_steps", 400)),
            "--log-every-steps",
            str(job.get("log_every_steps", 100)),
            "--val-batch-size",
            str(job.get("val_batch_size", 512)),
            "--num-workers",
            str(job.get("num_workers", 8)),
            "--pin-memory"
            if job.get("pin_memory", True)
            else "--no-pin-memory",
            "--no-save-best-backbone",
            "--wandb-mode",
            job.get("wandb_mode", "offline"),
        ]
    elif kind == "finetune":
        exp = job["exp"]
        mol = job["molecule"]
        env["MOLECULE"] = mol
        cmd = [
            os.path.join(ROOT, "scripts", "md17_uracil", "run_exp.sh"),
            exp,
            str(job["seed"]),
            str(job.get("batch_size", 128)),
            str(job.get("lr", 3e-3)),
            str(job.get("epochs", 100)),
            str(gpu),
            "--y",
            str(job["y"]),
            "--scheduler",
            "none",
            "--val-batch-size",
            str(job.get("val_batch_size", 1024)),
            "--no-save-checkpoints",
            "--no-save-final-model",
            "--eval-after-train",
            "--wandb-mode",
            job.get("wandb_mode", "offline"),
        ]
        if job.get("pretrained_ckpt"):
            cmd += ["--pretrained-ckpt", job["pretrained_ckpt"]]
    elif kind == "python":
        script = job["script"]
        if not os.path.isabs(script):
            script = os.path.join(ROOT, script)
        cmd = [sys.executable, script] + [
            str(a) for a in job.get("args", [])
        ]
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for key, value in (job.get("env") or {}).items():
            env[key] = str(value)
        if job.get("log"):
            log_path = job["log"]
            if not os.path.isabs(log_path):
                log_path = os.path.join(ROOT, log_path)
    else:
        raise ValueError(f"Unknown job kind: {kind}")
    return cmd, env, log_path


def run_job(dst, name, job, machine, gpu, worker_id):
    kind = job.get("kind")
    if "_parse_error" in job:
        raise RuntimeError(job["_parse_error"])
    cmd, env, log_path = build_command(job, machine, gpu, worker_id)
    log(f"START {name} kind={kind} exp={job.get('exp')} gpu={gpu}")
    started = time.time()
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        out_handle = open(log_path, "a")
    else:
        out_handle = None
    try:
        result = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=out_handle or None,
            stderr=subprocess.STDOUT if out_handle else None,
        )
    finally:
        if out_handle:
            out_handle.close()
    elapsed = time.time() - started
    if result.returncode != 0:
        raise RuntimeError(
            f"command exited rc={result.returncode} after {elapsed:.1f}s: {cmd}"
        )
    log(
        f"DONE {name} kind={kind} exp={job.get('exp')} "
        f"elapsed={elapsed:.1f}s rc=0"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue-dir", required=True)
    parser.add_argument("--machine", default=socket.gethostname())
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--exit-when-empty", action="store_true")
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    ensure_dirs(args.queue_dir)
    jobs_done = 0
    log(
        f"worker started machine={args.machine} gpu={args.gpu} "
        f"w={args.worker_id} queue={args.queue_dir} root={ROOT}"
    )
    while True:
        dst, name, job = claim_job(
            args.queue_dir, args.machine, args.gpu, args.worker_id
        )
        if job is None:
            if args.exit_when_empty or args.once:
                log("queue empty; exiting")
                break
            time.sleep(args.poll_seconds)
            continue
        try:
            run_job(dst, name, job, args.machine, args.gpu, args.worker_id)
            os.rename(dst, os.path.join(args.queue_dir, "done", name))
        except Exception:
            err = traceback.format_exc()
            log(f"FAILED {name}: {err}")
            failed_path = os.path.join(args.queue_dir, "failed", name)
            os.rename(dst, failed_path)
            with open(failed_path + ".error.txt", "w") as f:
                f.write(err)
        jobs_done += 1
        if args.max_jobs and jobs_done >= args.max_jobs:
            log(f"reached max_jobs={args.max_jobs}; exiting")
            break
    log(f"worker exiting; jobs_done={jobs_done}")


if __name__ == "__main__":
    main()
