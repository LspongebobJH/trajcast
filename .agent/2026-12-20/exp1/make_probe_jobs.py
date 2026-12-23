#!/usr/bin/env python3
"""Generate probe job specs (bench / pilot) for all seven molecules."""

import argparse
import json
import os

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


def train_split_frames(mol):
    with open(
        os.path.join(ROOT, f"data/md17/trajcast_{mol}/meta.json")
    ) as f:
        meta = json.load(f)
    return int(meta["splits"]["train"]["split_frames"])


def bench_jobs():
    jobs = []
    for mol in MOLECULES:
        frames = train_split_frames(mol)
        for variant, extra in [
            ("w0", ["--batch-sizes", "128", "256", "512", "1024", "--num-workers", "0"]),
            (
                "w8",
                [
                    "--batch-sizes",
                    "512",
                    "--num-workers",
                    "8",
                    "--pin-memory",
                ],
            ),
        ]:
            out = f"logs/trajcast_exp1/probe/bench_{mol}_{variant}.json"
            log = f"logs/trajcast_exp1/probe/bench_{mol}_{variant}.log"
            jobs.append(
                {
                    "kind": "python",
                    "exp": f"bench_{mol}_{variant}",
                    "script": ".agent/2026-12-20/exp1/bench_pretrain_util_mol.py",
                    "args": [
                        "--molecule",
                        mol,
                        "--subset-size",
                        str(frames),
                        "--out",
                        out,
                        *extra,
                    ],
                    "log": log,
                }
            )
    return jobs


def pilot_jobs():
    jobs = []
    for mol in MOLECULES:
        for lr, tag in [(1e-3, "1e-3"), (1e-4, "1e-4")]:
            exp = f"probe_{mol}_cos_lr{tag}"
            jobs.append(
                {
                    "kind": "pretrain",
                    "exp": exp,
                    "molecule": mol,
                    "x_percent": 100,
                    "tau": 1,
                    "v_scale": 0.1,
                    "steps": 1500,
                    "batch_size": 512,
                    "lr": lr,
                    "scheduler": "cosine",
                    "cosine_tmax": 5000,
                    "cosine_eta_min": 1e-5,
                    "eval_every_steps": 300,
                    "log_every_steps": 100,
                    "val_batch_size": 512,
                    "num_workers": 8,
                    "pin_memory": True,
                    "wandb_mode": "offline",
                }
            )
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["bench", "pilot"], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    jobs = bench_jobs() if args.kind == "bench" else pilot_jobs()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"jobs": jobs}, f, indent=2)
    print(f"wrote {args.out}: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
