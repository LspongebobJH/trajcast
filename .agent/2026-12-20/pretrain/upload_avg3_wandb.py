"""Upload seed-averaged finetuning logs (seeds 100/101/102) as new wandb runs.

Reads local tensorboard/log/json files only; original wandb runs and local files
are not modified. One new run is created per arm x Y group, named
``ft_<arm>_Y<y>_avg3``, with mean train/val loss and MAE curves over the three
seeds and averaged evaluation metrics in the run summary.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

FT_ROOT = "logs/trajcast_md17"
WANDB_UPLOAD_ROOT = "logs/wandb_avg3_uploads"
MANIFEST_PATH = ".agent/2026-12-20/pretrain/avg3_wandb_runs.json"
PROJECT = "trajcast_md17"
ENTITY = "mr_spongebob"

X_VALUES = [100, 60, 20]
TAU_VALUES = [0, 1, 2]
VS_VALUES = [0.1, 0.5]
Y_VALUES = [100, 80, 60, 40, 20]
SEEDS = [100, 101, 102]

LOG_RE = re.compile(
    r"Epoch (\d+): train_loss=([-+0-9.eE]+);\s*"
    r"val_loss=([-+0-9.eE]+);\s*time=([-+0-9.eE]+)s\."
)

TB_SCALARS = {
    "train/loss": ("loss_training", "loss"),
    "val/loss": ("loss_validation", "loss"),
    "train/mae_displacements": (
        "MAE displacements_training",
        "MAE displacements",
    ),
    "train/mae_update_velocities": (
        "MAE update_velocities_training",
        "MAE update_velocities",
    ),
    "val/mae_displacements": (
        "MAE displacements_validation",
        "MAE displacements",
    ),
    "val/mae_update_velocities": (
        "MAE update_velocities_validation",
        "MAE update_velocities",
    ),
}


def vs_tag(vs):
    return str(vs).replace(".", "p")


def all_arms():
    arms = ["base"]
    for x in X_VALUES:
        for tau in TAU_VALUES:
            for vs in VS_VALUES:
                arms.append(f"cos_X{x}_tau{tau}_vs{vs_tag(vs)}")
    return arms


def exp_name(arm, y, seed):
    if arm == "base" and y == 100:
        return f"R2_bs128_lr3e-3_s{seed}"
    return f"ft_{arm}_Y{y}_s{seed}"


def load_scalar(tb_dir, subdir, tag):
    path = os.path.join(tb_dir, subdir)
    if not os.path.isdir(path):
        files = glob.glob(os.path.join(tb_dir, subdir))
        if not files:
            raise FileNotFoundError(path)
        path = files[0]
    acc = EventAccumulator(path, size_guidance={"scalars": 0})
    acc.Reload()
    events = sorted(acc.Scalars(tag), key=lambda e: e.step)
    if len(events) != 100:
        raise ValueError(f"Expected 100 epochs in {path}, got {len(events)}")
    steps = [e.step for e in events]
    if steps != list(range(100)):
        raise ValueError(f"Non-contiguous epochs in {path}: {steps[:5]}")
    return np.array([e.value for e in events], dtype=float)


def load_seed(exp_dir):
    log_files = sorted(glob.glob(os.path.join(exp_dir, "logs", "log_*.txt")))
    if not log_files:
        raise FileNotFoundError(os.path.join(exp_dir, "logs", "log_*.txt"))
    rows = {}
    with open(log_files[-1]) as f:
        for line in f:
            match = LOG_RE.search(line)
            if match:
                rows[int(match.group(1))] = (
                    float(match.group(2)),
                    float(match.group(3)),
                    float(match.group(4)),
                )
    if sorted(rows) != list(range(100)):
        raise ValueError(f"Expected 100 epochs in {log_files[-1]}, got {len(rows)}")
    train_log = np.array([rows[e][0] for e in range(100)])
    val_log = np.array([rows[e][1] for e in range(100)])
    time_s = np.array([rows[e][2] for e in range(100)])

    tb_dir = os.path.join(exp_dir, "tb_log")
    curves = {}
    for key, (subdir, tag) in TB_SCALARS.items():
        curves[key] = load_scalar(tb_dir, subdir, tag)
    np.testing.assert_allclose(curves["train/loss"], train_log, atol=1e-7)
    np.testing.assert_allclose(curves["val/loss"], val_log, atol=1e-7)

    root_events = sorted(glob.glob(os.path.join(tb_dir, "events.out.tfevents.*")))
    if len(root_events) != 1:
        raise ValueError(f"Expected one root tfevents in {tb_dir}, got {root_events}")
    acc = EventAccumulator(root_events[0], size_guidance={"scalars": 0})
    acc.Reload()
    lr_events = sorted(acc.Scalars("Learning rate"), key=lambda e: e.step)
    if [e.step for e in lr_events] != list(range(100)):
        raise ValueError(f"Bad lr event steps in {root_events[0]}")
    curves["lr"] = np.array([e.value for e in lr_events], dtype=float)
    curves["epoch_time_s"] = time_s

    for key, values in curves.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite {key} in {exp_dir}")

    with open(os.path.join(exp_dir, "eval.json")) as f:
        evaluation = json.load(f)
    with open(os.path.join(exp_dir, "config_input.yaml")) as f:
        config = yaml.safe_load(f)

    summary_files = sorted(
        glob.glob(
            os.path.join(
                exp_dir,
                "wandb",
                "wandb",
                "run-*",
                "files",
                "wandb-summary.json",
            )
        )
    )
    summary = {}
    if summary_files:
        with open(summary_files[-1]) as f:
            summary = json.load(f)

    return {
        "curves": curves,
        "eval": evaluation,
        "config": config,
        "summary": summary,
    }


def aggregate_group(arm, y):
    names = [exp_name(arm, y, seed) for seed in SEEDS]
    seeds = []
    for name in names:
        exp_dir = os.path.join(FT_ROOT, name)
        if not os.path.isdir(exp_dir):
            raise FileNotFoundError(exp_dir)
        seeds.append(load_seed(exp_dir))

    mean_curves = {}
    for key in seeds[0]["curves"]:
        arr = np.stack([seed["curves"][key] for seed in seeds], axis=0)
        mean_curves[key] = arr.mean(axis=0)

    eval_ade = np.array(
        [seed["eval"]["ade_mean"] for seed in seeds], dtype=float
    )
    eval_fde = np.array(
        [seed["eval"]["fde_mean"] for seed in seeds], dtype=float
    )
    valid = [
        i
        for i, seed in enumerate(seeds)
        if (seed["eval"].get("exploded_windows", 0) or 0) == 0
        and (seed["eval"].get("nan_windows", 0) or 0) == 0
    ]
    if not valid:
        valid = list(range(len(seeds)))

    num_parameters = seeds[0]["summary"].get("num_parameters")
    training_time = [
        seed["summary"].get("training_time_s") for seed in seeds
    ]
    training_time = [t for t in training_time if t is not None]

    summary = {
        "best_loss": float(
            np.mean([seed["curves"]["val/loss"].min() for seed in seeds])
        ),
        "final_val_loss": float(mean_curves["val/loss"][-1]),
        "final_train_loss": float(mean_curves["train/loss"][-1]),
        "final_val_mae_displacements": float(
            mean_curves["val/mae_displacements"][-1]
        ),
        "final_val_mae_update_velocities": float(
            mean_curves["val/mae_update_velocities"][-1]
        ),
        "eval/ade_mean": float(eval_ade.mean()),
        "eval/fde_mean": float(eval_fde.mean()),
        "eval/ade_std_across_seeds": float(
            eval_ade.std(ddof=1) if len(eval_ade) > 1 else 0.0
        ),
        "eval/fde_std_across_seeds": float(
            eval_fde.std(ddof=1) if len(eval_fde) > 1 else 0.0
        ),
        "eval/ade_valid_mean": float(eval_ade[valid].mean()),
        "eval/fde_valid_mean": float(eval_fde[valid].mean()),
        "eval/valid_seeds": len(valid),
        "eval/nan_windows_total": int(
            sum(seed["eval"].get("nan_windows", 0) or 0 for seed in seeds)
        ),
        "eval/exploded_windows_total": int(
            sum(
                seed["eval"].get("exploded_windows", 0) or 0
                for seed in seeds
            )
        ),
        "avg_seeds": SEEDS,
        "avg_seed_count": len(seeds),
        "source_experiments": names,
        "aggregation": "mean over seeds 100,101,102 from local logs",
        "uploaded_from_local": True,
        "epoch": 99,
        "lr": float(mean_curves["lr"][-1]),
    }
    if num_parameters is not None:
        summary["num_parameters"] = int(num_parameters)
    if training_time:
        summary["training_time_s_mean"] = float(np.mean(training_time))

    config = dict(seeds[0]["config"])
    config["avg3"] = {
        "arm": arm,
        "y_percent": y,
        "seeds": SEEDS,
        "source_experiments": names,
        "aggregation": "mean",
    }
    return {
        "name": f"ft_{arm}_Y{y}_avg3",
        "arm": arm,
        "y": y,
        "mean_curves": mean_curves,
        "summary": summary,
        "config": config,
    }


def upload_group(group, project, entity, upload_root):
    import wandb

    wandb_dir = os.path.join(upload_root, group["name"])
    os.makedirs(wandb_dir, exist_ok=True)
    run = wandb.init(
        project=project,
        entity=entity,
        name=group["name"],
        group="avg3",
        job_type="finetune_seed_avg",
        tags=["avg3", "seed_avg", "finetune", "uploaded_from_local"],
        config=group["config"],
        dir=wandb_dir,
        mode="online",
        notes=(
            "Mean over seeds 100,101,102 of local logs; original per-seed "
            "wandb runs are unmodified."
        ),
    )
    curves = group["mean_curves"]
    for epoch in range(100):
        payload = {
            "epoch": epoch,
            "lr": float(curves["lr"][epoch]),
            "epoch_time_s": float(curves["epoch_time_s"][epoch]),
            "train/loss": float(curves["train/loss"][epoch]),
            "val/loss": float(curves["val/loss"][epoch]),
            "train/mae_displacements": float(
                curves["train/mae_displacements"][epoch]
            ),
            "train/mae_update_velocities": float(
                curves["train/mae_update_velocities"][epoch]
            ),
            "val/mae_displacements": float(
                curves["val/mae_displacements"][epoch]
            ),
            "val/mae_update_velocities": float(
                curves["val/mae_update_velocities"][epoch]
            ),
        }
        wandb.log(payload, step=epoch)
    wandb.summary.update(group["summary"])
    url = run.url
    run_id = run.id
    wandb.finish()
    return run_id, url


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--entity", default=ENTITY)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--upload-root", default=WANDB_UPLOAD_ROOT
    )
    parser.add_argument("--manifest", default=MANIFEST_PATH)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if args.num_shards <= 0:
        parser.error("--num-shards must be positive")
    if not (0 <= args.shard_index < args.num_shards):
        parser.error("--shard-index must be in [0, num-shards)")

    groups = []
    for arm in all_arms():
        for y in Y_VALUES:
            groups.append(aggregate_group(arm, y))
    groups = groups[args.shard_index : : args.num_shards]
    print(f"validated {len(groups)} arm x Y groups (3 seeds each)", flush=True)

    manifest = {}
    if os.path.exists(args.manifest):
        with open(args.manifest) as f:
            manifest = json.load(f)

    todo = [g for g in groups if g["name"] not in manifest]
    if args.limit:
        todo = todo[: args.limit]
    print(
        f"uploading {len(todo)} new averaged runs to "
        f"{args.entity}/{args.project} (dry_run={args.dry_run})",
        flush=True,
    )
    for idx, group in enumerate(todo, 1):
        if args.dry_run:
            print(
                f"[{idx}/{len(todo)}] DRY {group['name']} "
                f"ade={group['summary']['eval/ade_mean']:.5f} "
                f"fde={group['summary']['eval/fde_mean']:.5f}",
                flush=True,
            )
            continue
        run_id, url = upload_group(
            group, args.project, args.entity, args.upload_root
        )
        record = {
            "name": group["name"],
            "arm": group["arm"],
            "y": group["y"],
            "run_id": run_id,
            "url": url,
            "summary": group["summary"],
        }
        manifest[group["name"]] = record
        with open(args.manifest, "w") as f:
            json.dump(manifest, f, indent=1)
        print(
            f"[{idx}/{len(todo)}] {group['name']} -> {url}",
            flush=True,
        )
    print(f"wrote manifest {args.manifest} ({len(manifest)} runs)", flush=True)


if __name__ == "__main__":
    main()
