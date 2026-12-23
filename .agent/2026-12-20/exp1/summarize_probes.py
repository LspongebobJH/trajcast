#!/usr/bin/env python3
"""Summarize per-molecule utilization benchmarks and cosine lr pilots."""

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


def load_pilot(mol, tag):
    path = os.path.join(
        ROOT,
        "logs/trajcast_pretrain",
        f"probe_{mol}_cos_lr{tag}",
        "metrics.json",
    )
    if not os.path.exists(path):
        return None
    with open(path) as f:
        metrics = json.load(f)
    history = metrics.get("eval_history", [])
    if not history:
        return None
    vals = [r.get("val_loss") for r in history]
    trains = [r.get("train_loss") for r in history]
    return {
        "exp": f"probe_{mol}_cos_lr{tag}",
        "steps": [r.get("step") for r in history],
        "val_loss": vals,
        "train_loss": trains,
        "final_step": history[-1].get("step"),
        "final_train_loss": trains[-1],
        "best_val_loss": min(v for v in vals if v is not None),
        "final_val_loss": vals[-1],
    }


def main():
    summary = {"molecules": {}}
    for mol in MOLECULES:
        bench = {}
        for variant in ("w0", "w8"):
            path = os.path.join(
                ROOT,
                f"logs/trajcast_exp1/probe/bench_{mol}_{variant}.json",
            )
            if os.path.exists(path):
                with open(path) as f:
                    bench[variant] = json.load(f)
        pilots = {
            tag: load_pilot(mol, tag)
            for tag in ("1e-3", "1e-4")
        }
        summary["molecules"][mol] = {
            "bench": bench,
            "pilots": pilots,
        }
    out = os.path.join(
        ROOT, "logs/trajcast_exp1/probe/probe_summary.json"
    )
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"wrote {out}")

    print("\nUtilization benchmark (selected-config view):")
    print(
        "molecule | bs512 w0 step/util/mem | bs512 w8+pin step/util/mem | "
        "bs1024 w0 step/util/mem | pilots final val (1e-3 / 1e-4)"
    )
    for mol in MOLECULES:
        entry = summary["molecules"][mol]
        w0 = {r["batch_size"]: r for r in entry["bench"]["w0"]["results"]}
        w8 = entry["bench"]["w8"]["results"][0]
        p3 = entry["pilots"]["1e-3"]
        p4 = entry["pilots"]["1e-4"]

        def fmt(rec):
            return (
                f"{rec['step_time_s']:.3f}s/"
                f"{rec['gpu_util_mean']:.1f}%/"
                f"{rec['peak_memory_gb']:.1f}GB"
            )

        print(
            f"{mol} | {fmt(w0[512])} | {fmt(w8)} | {fmt(w0[1024])} | "
            f"{p3['final_val_loss']:.3f} / {p4['final_val_loss']:.3f}"
        )


if __name__ == "__main__":
    main()
