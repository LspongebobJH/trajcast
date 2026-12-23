"""Train TrajCast geometry-dynamics-coupling pretraining on an MD17 molecule.

Defaults to uracil; pass ``--molecule <name>`` for other MD17 molecules.
Writes config, logs, wandb files, metrics JSON and best/final checkpoints under
logs/trajcast_pretrain/<exp>/. ``--tau`` and ``--v-scale`` are required: every
experiment config writes them explicitly instead of relying on defaults.
"""

import argparse
import json
import os

import yaml

from trajcast.model.pretraining import GeometryPretrainingTrainer

from md17_splits import (
    ATOM_TYPE_MAPPER,
    molecule_data_dir,
    pretrain_prefix_frames,
)


def total_train_frames(data_root: str) -> int:
    meta_path = os.path.join(data_root, "meta.json")
    with open(meta_path) as file:
        meta = json.load(file)
    return int(meta["splits"]["train"]["split_frames"])


def prefix_frames(x_percent: float, total_frames: int = None) -> int:
    return pretrain_prefix_frames(x_percent, total_frames)


def build_config(args):
    exp_dir = os.path.join(args.log_root, args.exp)
    molecule = getattr(args, "molecule", "uracil")
    n_frames = pretrain_prefix_frames(
        args.x_percent, total_train_frames(args.data_root)
    )
    model_dict = {
        "precision": 32,
        "num_chem_elements": 4,
        "edge_cutoff": 5.0,
        "num_edge_rbf": 8,
        "num_edge_poly_cutoff": 6,
        "vel_max": 0.2,
        "num_vel_rbf": 8,
        "max_rotation_order": 2,
        "num_hidden_channels": 64,
        "num_mp_layers": 5,
        "edge_mlp_kwargs": {
            "n_neurons": [64, 64, 64],
            "activation": "silu",
        },
        "vel_mlp_kwargs": {
            "n_neurons": [64, 64, 64],
            "activation": "silu",
        },
        "nl_gate_kwargs": {
            "activation_scalars": {"o": "tanh", "e": "silu"},
            "activation_gates": {"e": "silu"},
        },
        "conserve_ang_mom": True,
        "o3_backend": "e3nn",
        "units": "real",
        "net_lin_mom": [0.0, 0.0, 0.0],
        "net_ang_mom": [0.0, 0.0, 0.0],
        "pretraining": {
            "max_pseudo_timestep": args.tau,
            "v_scale": args.v_scale,
            "pseudo_timestep": 1.0,
            "signals": ["edge_vector", "edge_length", "three_body_angle"],
            "signal_weights": {
                "edge_vector": 1.0,
                "edge_length": 1.0,
                "three_body_angle": 1.0,
            },
            "head_channels": 64,
            "head_hidden_channels": 64,
            "activation": "silu",
        },
    }
    data_dict = {
        "root": args.data_root,
        "name": f"{molecule}_pretrain_train",
        "cutoff_radius": 5.0,
        "files": ["pretrain_train.extxyz"],
        "atom_type_mapper": ATOM_TYPE_MAPPER,
        "rename": True,
        "subset_size": n_frames,
    }
    val_data_dict = {
        "root": args.data_root,
        "name": f"{molecule}_val",
        "cutoff_radius": 5.0,
        "files": ["val.extxyz"],
        "atom_type_mapper": ATOM_TYPE_MAPPER,
        "rename": True,
    }
    train_dict = {
        "seed": args.seed,
        "device": args.device,
        "batch_size": args.batch_size,
        "max_steps": args.steps,
        "eval_every_steps": args.eval_every_steps,
        "log_every_steps": args.log_every_steps,
        "val_batch_size": args.val_batch_size,
        "optimizer": "adam",
        "optimizer_settings": {"lr": args.lr, "amsgrad": True},
        "max_grad_norm": args.max_grad_norm,
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "log_dir": os.path.join(exp_dir, "logs"),
        "wandb_settings": {
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "name": args.exp,
            "dir": os.path.join(exp_dir, "wandb"),
            "mode": args.wandb_mode,
        },
        "model_save_path": os.path.join(exp_dir, "final_model.pt"),
        "metrics_save_path": os.path.join(exp_dir, "metrics.json"),
    }
    if getattr(args, "save_best_backbone", True):
        train_dict["best_backbone_save_path"] = os.path.join(
            exp_dir, "best_backbone.pt"
        )
    if args.scheduler == "cosine":
        train_dict["scheduler"] = ["CosineAnnealingLR"]
        train_dict["scheduler_settings"] = {
            "CosineAnnealingLR": {
                "T_max": args.cosine_tmax,
                "eta_min": args.cosine_eta_min,
            }
        }
        train_dict["chained_scheduler_hp"] = {
            "milestones": [10**9],
            "per_epoch": False,
            "monitor_lr_scheduler": False,
        }
    return {
        "model": model_dict,
        "data": data_dict,
        "val_data": val_data_dict,
        "training": train_dict,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--molecule", default="uracil")
    parser.add_argument("--x-percent", type=float, required=True)
    parser.add_argument("--tau", type=int, required=True)
    parser.add_argument("--v-scale", type=float, required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument(
        "--scheduler", default="none", choices=["none", "cosine"]
    )
    parser.add_argument("--cosine-tmax", type=int, default=5000)
    parser.add_argument("--cosine-eta-min", type=float, default=1e-5)
    parser.add_argument("--eval-every-steps", type=int, default=400)
    parser.add_argument("--log-every-steps", type=int, default=100)
    parser.add_argument("--val-batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--log-root", default="logs/trajcast_pretrain")
    parser.add_argument(
        "--save-best-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--wandb-project", default="trajcast_pretrain")
    parser.add_argument("--wandb-entity", default="mr_spongebob")
    parser.add_argument(
        "--wandb-mode",
        default="online",
        choices=["online", "offline", "disabled"],
    )
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()

    if args.x_percent <= 0 or args.x_percent > 100:
        raise ValueError("x_percent must be in (0, 100].")
    if args.tau < 0:
        raise ValueError("tau must be non-negative.")
    if args.v_scale < 0:
        raise ValueError("v_scale must be non-negative.")
    if args.cosine_tmax <= 0:
        raise ValueError("cosine_tmax must be positive.")
    if args.cosine_eta_min < 0:
        raise ValueError("cosine_eta_min must be non-negative.")
    if args.data_root is None:
        args.data_root = molecule_data_dir(args.molecule)

    exp_dir = os.path.join(args.log_root, args.exp)
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "wandb"), exist_ok=True)
    config = build_config(args)
    input_config_path = os.path.join(exp_dir, "config_input.yaml")
    with open(input_config_path, "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)
    print(f"Saved input config to {input_config_path}", flush=True)
    print(
        f"Experiment {args.exp}: molecule={args.molecule} "
        f"X={args.x_percent}% "
        f"({pretrain_prefix_frames(args.x_percent, total_train_frames(args.data_root))} frames) "
        f"tau={args.tau} v_scale={args.v_scale} steps={args.steps} "
        f"batch={args.batch_size} lr={args.lr} scheduler={args.scheduler} "
        f"save_best_backbone={args.save_best_backbone} "
        f"seed={args.seed} workers={args.num_workers} "
        f"pin_memory={args.pin_memory} device={args.device}",
        flush=True,
    )
    if args.config_only:
        return

    trainer = GeometryPretrainingTrainer(config)
    effective_config_path = os.path.join(exp_dir, "config.yaml")
    with open(effective_config_path, "w") as file:
        yaml.safe_dump(trainer.config, file, sort_keys=False)
    print(f"Saved effective config to {effective_config_path}", flush=True)
    trainer.train()
    print(f"Pretraining finished for {args.exp}", flush=True)


if __name__ == "__main__":
    main()
