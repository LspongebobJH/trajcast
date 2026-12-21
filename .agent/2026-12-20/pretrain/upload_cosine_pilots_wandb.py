"""Upload existing local cosine-LR pilot curves to wandb (no retraining)."""

import glob
import json
import os
import re
import time

import yaml

PT_ROOT = "logs/trajcast_pretrain"
PILOTS = ["pilot_cos_lr1e-3", "pilot_cos_lr1e-4"]


def wait_for_metrics(exp_dir, timeout=180):
    path = os.path.join(exp_dir, "metrics.json")
    start = time.time()
    while not os.path.exists(path) and time.time() - start < timeout:
        time.sleep(3)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def parse_log(exp_dir):
    logs = sorted(glob.glob(os.path.join(exp_dir, "logs", "log_*.txt")))
    if not logs:
        return {}
    pattern = re.compile(
        r"Step (\d+): train_loss=([-+0-9.eE]+);"
        r"(?: val_loss=([-+0-9.eE]+);)? lr=([-+0-9.eE]+);"
        r" time=([-+0-9.eE]+)s\."
    )
    out = {}
    with open(logs[-1]) as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            step = int(m.group(1))
            record = out.setdefault(step, {})
            record["train/loss"] = float(m.group(2))
            record["lr"] = float(m.group(4))
            record["step_time_s"] = float(m.group(5))
            if m.group(3) is not None:
                record["val/loss"] = float(m.group(3))
    return out


def upload(exp, project, entity):
    import wandb

    exp_dir = os.path.join(PT_ROOT, exp)
    metrics_path = wait_for_metrics(exp_dir)
    with open(metrics_path) as f:
        metrics = json.load(f)
    with open(os.path.join(exp_dir, "config_input.yaml")) as f:
        config = yaml.safe_load(f)

    eval_by_step = {}
    for record in metrics.get("eval_history", []):
        if record.get("val_loss") is None:
            continue
        eval_by_step[int(record["step"])] = record
    log_points = parse_log(exp_dir)
    steps = sorted(set(log_points) | set(eval_by_step))

    wandb_dir = os.path.join(exp_dir, "wandb_upload")
    os.makedirs(wandb_dir, exist_ok=True)
    run = wandb.init(
        project=project,
        entity=entity,
        name=exp,
        config=config,
        dir=wandb_dir,
        mode="online",
        tags=["pilot", "cosine_lr", "uploaded_from_local"],
        notes=(
            "Uploaded from local metrics/logs of pilot run "
            f"{exp} (originally trained with --wandb-mode disabled)."
        ),
    )
    best_val = None
    best_step = None
    for step in steps:
        payload = dict(log_points.get(step, {}))
        record = eval_by_step.get(step)
        if record is not None:
            payload["train/loss_eval_interval"] = float(record["train_loss"])
            payload["val/loss"] = float(record["val_loss"])
            payload["val/edge_vector"] = float(record["val_edge_vector"])
            payload["val/edge_length"] = float(record["val_edge_length"])
            payload["val/three_body_angle"] = float(
                record["val_three_body_angle"]
            )
            payload["lr_eval"] = float(record["lr"])
            if best_val is None or record["val_loss"] < best_val:
                best_val = float(record["val_loss"])
                best_step = int(step)
        wandb.log(payload, step=step)
    wandb.summary["best_val_loss"] = best_val
    wandb.summary["best_step"] = best_step
    wandb.summary["final_val_loss"] = float(
        metrics["eval_history"][-1]["val_loss"]
    )
    wandb.summary["uploaded_from_local"] = True
    url = run.url
    wandb.finish()
    print(f"{exp}: {url} best_val={best_val} @{best_step}")


def main():
    project = "trajcast_pretrain"
    entity = "mr_spongebob"
    for exp in PILOTS:
        upload(exp, project, entity)


if __name__ == "__main__":
    main()
