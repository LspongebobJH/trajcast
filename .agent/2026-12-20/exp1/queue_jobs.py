#!/usr/bin/env python3
"""Build and inspect exp1 job queues (pretrain / finetune / python jobs)."""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
MOLECULES = [
    "aspirin",
    "benzene",
    "ethanol",
    "malonaldehyde",
    "naphthalene",
    "salicylic",
    "toluene",
]
DEFAULT_MOLECULES = ["aspirin", "salicylic"]
X_VALUES = [100, 60, 20]
TAU_VALUES = [0, 1, 2]
VS_VALUES = [0.1, 0.5]
Y_VALUES = [100, 80, 60, 40, 20]
SEEDS = [100, 101, 102]

DEFAULT_PRETRAIN = {
    "steps": 5000,
    "batch_size": 512,
    "lr": 1e-3,
    "scheduler": "cosine",
    "cosine_tmax": 5000,
    "cosine_eta_min": 1e-5,
    "eval_every_steps": 400,
    "log_every_steps": 100,
    "val_batch_size": 512,
    "num_workers": 8,
    "pin_memory": True,
    "wandb_mode": "offline",
}


def vs_tag(vs):
    return str(vs).replace(".", "p")


def arm_name(x, tau, vs):
    return f"cos_X{x}_tau{tau}_vs{vs_tag(vs)}"


def pretrain_exp(mol, x, tau, vs):
    return f"PT_cos_{mol}_X{x}_tau{tau}_vs{vs_tag(vs)}"


def status_is_done(path):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    return bool(lines) and "DONE" in lines[-1]


def queue_dirs(queue_dir):
    return {
        name: os.path.join(queue_dir, name)
        for name in ("pending", "running", "done", "failed")
    }


def existing_queue_exps(queue_dir):
    exps = set()
    for name in ("pending", "running"):
        d = os.path.join(queue_dir, name)
        if not os.path.isdir(d):
            continue
        for filename in os.listdir(d):
            try:
                with open(os.path.join(d, filename)) as f:
                    job = json.load(f)
                if job.get("exp"):
                    exps.add(job["exp"])
            except Exception:
                pass
    return exps


def write_jobs(queue_dir, jobs, dry_run=False, start_idx=0):
    pending = os.path.join(queue_dir, "pending")
    if not dry_run:
        os.makedirs(pending, exist_ok=True)
    written = 0
    for idx, job in enumerate(jobs, start=start_idx):
        exp = job.get("exp") or job.get("name") or f"job{idx}"
        filename = f"{idx:05d}_{exp}.json"
        path = os.path.join(pending, filename)
        if dry_run:
            print(f"DRY {filename}: {json.dumps(job, sort_keys=True)}")
        else:
            with open(path, "w") as f:
                json.dump(job, f, indent=2, sort_keys=True)
        written += 1
    return written


def cmd_pretrain(args):
    queue_dir = os.path.join(
        ROOT,
        args.queue_dir or "logs/trajcast_exp1/queues/pretrain",
    )
    params = {}
    if args.params:
        with open(args.params) as f:
            params = json.load(f)
    molecules = args.molecules or DEFAULT_MOLECULES
    vscales = args.vscales or [0.1]
    existing = existing_queue_exps(queue_dir)
    jobs = []
    skipped = 0
    for mol in molecules:
        cfg = dict(DEFAULT_PRETRAIN)
        cfg.update(params.get(mol, {}))
        for x in X_VALUES:
            for tau in TAU_VALUES:
                for vs in vscales:
                    exp = pretrain_exp(mol, x, tau, vs)
                    status = os.path.join(
                        ROOT, "logs/trajcast_pretrain", exp, "status.txt"
                    )
                    final_ok = os.path.exists(
                        os.path.join(
                            ROOT,
                            "logs/trajcast_pretrain",
                            exp,
                            "final_model.pt",
                        )
                    )
                    metrics_ok = os.path.exists(
                        os.path.join(
                            ROOT,
                            "logs/trajcast_pretrain",
                            exp,
                            "metrics.json",
                        )
                    )
                    if (
                        status_is_done(status)
                        and final_ok
                        and metrics_ok
                    ) or exp in existing:
                        skipped += 1
                        continue
                    job = dict(cfg)
                    job.update(
                        {
                            "kind": "pretrain",
                            "exp": exp,
                            "molecule": mol,
                            "x_percent": x,
                            "tau": tau,
                            "v_scale": vs,
                        }
                    )
                    jobs.append(job)
    if not args.dry_run:
        os.makedirs(os.path.join(queue_dir, "pending"), exist_ok=True)
    n = write_jobs(queue_dir, jobs, dry_run=args.dry_run)
    print(
        f"pretrain queue {queue_dir}: enqueued={n} skipped_done_or_queued={skipped}"
    )


def cmd_finetune(args):
    queue_dir = os.path.join(
        ROOT,
        args.queue_dir or "logs/trajcast_exp1/queues/finetune",
    )
    molecules = args.molecules or DEFAULT_MOLECULES
    vscales = args.vscales or [0.1]
    existing = existing_queue_exps(queue_dir)
    jobs = []
    skipped = 0
    missing_ckpts = []
    ys = args.ys or Y_VALUES
    for mol in molecules:
        arms = [("base", None)]
        for x in X_VALUES:
            for tau in TAU_VALUES:
                for vs in vscales:
                    ckpt = (
                        f"logs/trajcast_pretrain/"
                        f"{pretrain_exp(mol, x, tau, vs)}/final_model.pt"
                    )
                    arms.append((arm_name(x, tau, vs), ckpt))
        for y in ys:
            for arm, ckpt in arms:
                for seed in SEEDS:
                    exp = f"ft_{mol}_{arm}_Y{y}_s{seed}"
                    status = os.path.join(
                        ROOT, "logs/trajcast_md17", exp, "status.txt"
                    )
                    eval_ok = os.path.exists(
                        os.path.join(
                            ROOT, "logs/trajcast_md17", exp, "eval.json"
                        )
                    )
                    if (status_is_done(status) and eval_ok) or exp in existing:
                        skipped += 1
                        continue
                    if ckpt is not None and not os.path.exists(
                        os.path.join(ROOT, ckpt)
                    ):
                        missing_ckpts.append(ckpt)
                        continue
                    jobs.append(
                        {
                            "kind": "finetune",
                            "exp": exp,
                            "molecule": mol,
                            "arm": arm,
                            "y": y,
                            "seed": seed,
                            "batch_size": 128,
                            "lr": 3e-3,
                            "epochs": 100,
                            "val_batch_size": 1024,
                            "pretrained_ckpt": ckpt,
                            "wandb_mode": args.wandb_mode,
                        }
                    )
    if missing_ckpts:
        unique_missing = sorted(set(missing_ckpts))
        print(
            f"WARNING: {len(unique_missing)} pretrained checkpoints missing "
            f"(e.g. {unique_missing[:3]}); jobs requiring them skipped",
            file=sys.stderr,
        )
    if not args.dry_run:
        os.makedirs(os.path.join(queue_dir, "pending"), exist_ok=True)
    n = write_jobs(queue_dir, jobs, dry_run=args.dry_run)
    print(
        f"finetune queue {queue_dir}: enqueued={n} "
        f"skipped_done_or_queued={skipped} missing_ckpt={len(missing_ckpts)}"
    )


def cmd_python(args):
    queue_dir = os.path.join(
        ROOT,
        args.queue_dir or "logs/trajcast_exp1/queues/python",
    )
    with open(args.spec) as f:
        spec = json.load(f)
    if isinstance(spec, dict):
        spec = spec.get("jobs", [spec])
    if not args.dry_run:
        os.makedirs(os.path.join(queue_dir, "pending"), exist_ok=True)
    n = write_jobs(queue_dir, spec, dry_run=args.dry_run)
    print(f"python queue {queue_dir}: enqueued={n}")


def cmd_status(args):
    for qdir in args.queue_dirs:
        qdir_abs = qdir if os.path.isabs(qdir) else os.path.join(ROOT, qdir)
        counts = {}
        for name in ("pending", "running", "done", "failed"):
            d = os.path.join(qdir_abs, name)
            if not os.path.isdir(d):
                counts[name] = 0
            elif name == "running":
                counts[name] = len(os.listdir(d))
            else:
                counts[name] = len(
                    [x for x in os.listdir(d) if x.endswith(".json")]
                )
        print(f"{qdir_abs}: {counts}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pt = sub.add_parser("pretrain")
    p_pt.add_argument("--molecules", nargs="*")
    p_pt.add_argument("--vscales", type=float, nargs="*")
    p_pt.add_argument("--params", default=None)
    p_pt.add_argument("--queue-dir", default=None)
    p_pt.add_argument("--dry-run", action="store_true")
    p_pt.set_defaults(func=cmd_pretrain)

    p_ft = sub.add_parser("finetune")
    p_ft.add_argument("--molecules", nargs="*")
    p_ft.add_argument("--vscales", type=float, nargs="*")
    p_ft.add_argument("--ys", type=int, nargs="*")
    p_ft.add_argument("--queue-dir", default=None)
    p_ft.add_argument("--wandb-mode", default="offline")
    p_ft.add_argument("--dry-run", action="store_true")
    p_ft.set_defaults(func=cmd_finetune)

    p_py = sub.add_parser("python")
    p_py.add_argument("--spec", required=True)
    p_py.add_argument("--queue-dir", default=None)
    p_py.add_argument("--dry-run", action="store_true")
    p_py.set_defaults(func=cmd_python)

    p_st = sub.add_parser("status")
    p_st.add_argument("queue_dirs", nargs="+")
    p_st.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
