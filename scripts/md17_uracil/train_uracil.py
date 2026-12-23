"""Train TrajCast on an MD17 molecule (conditional rollout setup) with wandb logging.

Defaults to uracil; pass ``--molecule <name>`` for other MD17 molecules.
Writes config, tensorboard logs, checkpoints, trainer logs and wandb files under
logs/trajcast_md17/<exp>/.

With ``--no-save-checkpoints --no-save-final-model --eval-after-train`` (used
for the multi-molecule sweep to save disk), no bulk model files are written:
the best validation-loss weights are kept in memory and evaluated in-process,
writing ``eval.json``.
"""

import argparse
import json
import os
import sys

import torch
import yaml

from trajcast.model.training import Trainer

from md17_splits import (
    ATOM_TYPE_MAPPER,
    finetune_transitions,
    molecule_data_dir,
)


def build_config(args):
    exp_dir = os.path.join(args.log_root, args.exp)
    data_root = args.data_root
    molecule = getattr(args, "molecule", "uracil")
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
        "name": f"{molecule}_train",
        "cutoff_radius": 5.0,
        "files": ["train.extxyz"],
        "atom_type_mapper": ATOM_TYPE_MAPPER,
        "rename": True,
    }
    meta_path = os.path.join(data_root, "meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    train_meta = meta["splits"]["train"]
    sample_interval = int(train_meta["sample_interval"])
    full_transitions = int(train_meta["transitions"])
    subset_transitions = finetune_transitions(args.y, sample_interval)
    if subset_transitions > full_transitions:
        raise ValueError(
            f"Y={args.y} needs {subset_transitions} transitions but only "
            f"{full_transitions} are available."
        )
    if subset_transitions < full_transitions:
        data_dict["subset_size"] = subset_transitions
    val_data_dict = {
        "root": data_root,
        "name": f"{molecule}_val",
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
            "save": bool(getattr(args, "save_checkpoints", True)),
            "save_final_model": bool(
                getattr(args, "save_final_model", True)
            ),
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
    parser.add_argument("--molecule", default="uracil")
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
    parser.add_argument("--save-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-final-model", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-after-train", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--test-pt", default=None)
    parser.add_argument("--eval-out", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", default=None)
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
    if args.data_root is None:
        args.data_root = molecule_data_dir(args.molecule)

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
        f"Experiment {args.exp}: molecule={args.molecule} seed={args.seed} "
        f"batch={args.batch_size} lr={args.lr} epochs={args.epochs} y={args.y} "
        f"pretrained_ckpt={args.pretrained_ckpt} device={args.device}",
        flush=True,
    )
    trainer.train()
    if args.eval_after_train:
        from evaluate_uracil import evaluate_model

        if trainer.best_model_state is not None:
            trainer.model.load_state_dict(trainer.best_model_state)
            print(
                f"Loaded best in-memory model from epoch {trainer.best_epoch}",
                flush=True,
            )
        test_pt = args.test_pt or os.path.join(
            args.data_root, f"test_{args.molecule}.pt"
        )
        print(f"Evaluating best model on {test_pt}", flush=True)
        evaluate_model(
            trainer.model,
            test_pt,
            exp_dir,
            device=args.device,
            out=args.eval_out,
            batch_size=args.eval_batch_size,
            checkpoint_label=(
                f"in-memory best epoch {trainer.best_epoch}"
            ),
            save=True,
        )
    print(f"Training finished for {args.exp}", flush=True)


if __name__ == "__main__":
    main()
