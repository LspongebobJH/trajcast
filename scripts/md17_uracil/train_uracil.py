"""Train TrajCast on MD17 uracil (conditional rollout setup) with wandb logging.

Writes config, tensorboard logs, checkpoints, trainer logs and wandb files under
logs/trajcast_md17/<exp>/.
"""

import argparse
import os
import sys

import torch
import yaml

from trajcast.model.training import Trainer

ATOM_TYPE_MAPPER = {1: 0, 6: 1, 7: 2, 8: 3}


def build_config(args):
    exp_dir = os.path.join(args.log_root, args.exp)
    data_root = args.data_root
    model_dict = {
        "precision": 32,
        "num_chem_elements": 4,
        "edge_cutoff": 5.0,
        "num_edge_rbf": 8,
        "num_edge_poly_cutoff": 6,
        "vel_max": 0.2,
        "num_vel_rbf": 8,
        "max_rotation_order": 2,
        "num_hidden_channels": args.hidden_channels,
        "num_mp_layers": args.num_mp_layers,
        "edge_mlp_kwargs": {
            "n_neurons": [args.hidden_channels] * 3,
            "activation": "silu",
        },
        "vel_mlp_kwargs": {
            "n_neurons": [args.hidden_channels] * 3,
            "activation": "silu",
        },
        "nl_gate_kwargs": {
            "activation_scalars": {"o": "tanh", "e": "silu"},
            "activation_gates": {"e": "silu"},
        },
        "conserve_ang_mom": True,
        "o3_backend": args.o3_backend,
        "units": "real",
        "net_lin_mom": [0.0, 0.0, 0.0],
        "net_ang_mom": [0.0, 0.0, 0.0],
    }
    data_dict = {
        "root": data_root,
        "name": "uracil_train",
        "cutoff_radius": 5.0,
        "files": ["train.extxyz"],
        "atom_type_mapper": ATOM_TYPE_MAPPER,
        "rename": True,
    }
    subset_transitions = int(round(5000 * args.y / 100)) + 28
    if subset_transitions < 5028:
        data_dict["subset_size"] = subset_transitions
    val_data_dict = {
        "root": data_root,
        "name": "uracil_val",
        "cutoff_radius": 5.0,
        "files": ["val.extxyz"],
        "atom_type_mapper": ATOM_TYPE_MAPPER,
        "rename": True,
    }
    scheduler = None
    scheduler_settings = None
    chained_scheduler_hp = None
    if args.scheduler == "plateau":
        scheduler = ["ReduceLROnPlateau"]
        scheduler_settings = {
            "ReduceLROnPlateau": {
                "factor": 0.5,
                "patience": args.plateau_patience,
                "min_lr": args.min_lr,
            }
        }
        chained_scheduler_hp = {
            "milestones": [10**9],
            "per_epoch": True,
            "monitor_lr_scheduler": False,
        }
    elif args.scheduler == "cosine":
        scheduler = ["LinearLR", "CosineAnnealingLR"]
        scheduler_settings = {
            "LinearLR": {
                "start_factor": args.warmup_start_factor,
                "end_factor": 1.0,
                "total_iters": args.warmup_epochs,
            },
            "CosineAnnealingLR": {
                "T_max": max(1, args.epochs - args.warmup_epochs),
                "eta_min": args.min_lr,
            },
        }
        chained_scheduler_hp = {
            "milestones": [args.warmup_epochs, 10**9],
            "per_epoch": True,
            "monitor_lr_scheduler": False,
        }
    train_dict = {
        "seed": args.seed,
        "device": args.device,
        "model_type": "EfficientTrajCastModel",
        "target_field": "target",
        "reference_fields": ["displacements", "update_velocities"],
        "batch_size": args.batch_size,
        "max_grad_norm": args.max_grad_norm,
        "num_epochs": args.epochs,
        "criterion": {
            "loss_type": {"main_loss": "mse"},
            "learnable_weights": False,
            "weights": [1, 1],
        },
        "optimizer": "adam",
        "optimizer_settings": {"lr": args.lr, "amsgrad": True},
        "tensorboard_settings": {
            "log_dir": os.path.join(exp_dir, "tb_log"),
            "loss": True,
            "lr": True,
            "loss_validation": {
                "data": val_data_dict,
                "batch_size": args.val_batch_size,
            },
        },
        "checkpoint_settings": {
            "root": os.path.join(exp_dir, "checkpoints"),
            "interval": args.checkpoint_interval,
            "keep_latest": args.keep_latest_checkpoints,
        },
        "wandb_settings": {
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "name": args.exp,
            "dir": os.path.join(exp_dir, "wandb"),
            "mode": args.wandb_mode,
        },
    }
    if scheduler is not None:
        train_dict["scheduler"] = scheduler
        train_dict["scheduler_settings"] = scheduler_settings
        train_dict["chained_scheduler_hp"] = chained_scheduler_hp
    if args.pretrained_ckpt:
        train_dict["pretrained_ckpt"] = args.pretrained_ckpt
    return {"model": model_dict, "data": data_dict, "training": train_dict}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--y", type=int, default=100)
    parser.add_argument("--pretrained-ckpt", default=None)
    parser.add_argument("--val-batch-size", type=int, default=256)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-mp-layers", type=int, default=5)
    parser.add_argument("--o3-backend", default="e3nn")
    parser.add_argument(
        "--scheduler", default="plateau", choices=["plateau", "cosine", "none"]
    )
    parser.add_argument("--plateau-patience", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--warmup-start-factor", type=float, default=0.1)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--keep-latest-checkpoints", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", default="data/md17/trajcast_uracil")
    parser.add_argument("--log-root", default="logs/trajcast_md17")
    parser.add_argument("--wandb-project", default="trajcast_md17")
    parser.add_argument("--wandb-entity", default="mr_spongebob")
    parser.add_argument(
        "--wandb-mode", default="online", choices=["online", "offline", "disabled"]
    )
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    if args.y <= 0 or args.y > 100:
        raise ValueError("y must be in (0, 100].")

    exp_dir = os.path.join(args.log_root, args.exp)
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "wandb"), exist_ok=True)

    config = build_config(args)
    input_config_path = os.path.join(exp_dir, "config_input.yaml")
    with open(input_config_path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    print(f"Saved input config to {input_config_path}", flush=True)
    if args.config_only:
        return

    trainer = Trainer(config)
    # save effective config (includes avg_num_neighbors) for evaluation/reference
    effective_config_path = os.path.join(exp_dir, "config.yaml")
    trainer.dump_config_to_yaml(effective_config_path)
    # restore the full training section in case dump_config_to_yaml mutated strings
    print(f"Saved effective config to {effective_config_path}", flush=True)
    print(
        f"Experiment {args.exp}: seed={args.seed} batch={args.batch_size} lr={args.lr} "
        f"epochs={args.epochs} y={args.y} "
        f"pretrained_ckpt={args.pretrained_ckpt} device={args.device}",
        flush=True,
    )
    trainer.train()
    print(f"Training finished for {args.exp}", flush=True)


if __name__ == "__main__":
    main()
