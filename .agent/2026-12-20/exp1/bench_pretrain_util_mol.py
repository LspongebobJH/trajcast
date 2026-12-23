"""Per-molecule Phase-A benchmark: pretraining batch-size step time/memory/GPU util.

Adapted from the reference uracil benchmark; uses the molecule's X=100
pretraining dataset and explicit tau=1, v_scale=0.1 (throughput only).
"""

import argparse
import json
import os
import statistics
import subprocess
import threading
import time

import torch
from torch_geometric.loader import DataLoader

from trajcast.data.dataset import AtomicGraphDataset
from trajcast.model.pretraining import (
    GeometryPretrainingLoss,
    GeometryPretrainingModel,
)

ATOM_TYPE_MAPPER = {1: 0, 6: 1, 7: 2, 8: 3}


def query_util(gpu):
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def compute_process_count(gpu):
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    )
    return len([line for line in out.splitlines() if line.strip()])


def wait_for_sole_process(gpu, timeout=25.0):
    start = time.time()
    while time.time() - start < timeout:
        if compute_process_count(gpu) <= 1:
            return True
        time.sleep(1.0)
    return False


def model_config(tau=1, v_scale=0.1):
    return {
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
        "edge_mlp_kwargs": {"n_neurons": [64, 64, 64], "activation": "silu"},
        "vel_mlp_kwargs": {"n_neurons": [64, 64, 64], "activation": "silu"},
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
            "max_pseudo_timestep": tau,
            "v_scale": v_scale,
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecule", default="uracil")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--subset-size", type=int, required=True)
    parser.add_argument(
        "--gpu", type=int, default=int(os.environ.get("EXP1_GPU", 0))
    )
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[128, 256, 512, 1024]
    )
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--timed-steps", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.data_root is None:
        args.data_root = f"data/md17/trajcast_{args.molecule}"
    torch.set_default_dtype(torch.float32)
    device = torch.device("cuda:0")
    dataset = AtomicGraphDataset(
        root=args.data_root,
        name=f"{args.molecule}_pretrain_train",
        cutoff_radius=5.0,
        files=["pretrain_train.extxyz"],
        atom_type_mapper=ATOM_TYPE_MAPPER,
        rename=True,
        subset_size=args.subset_size,
    )
    print(
        f"{args.molecule} dataset: {len(dataset)} graphs, "
        f"num_nodes={dataset.num_nodes}",
        flush=True,
    )
    model = GeometryPretrainingModel(config=model_config()).to(device)
    loss_fn = GeometryPretrainingLoss(signals=model.signals)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, amsgrad=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params}", flush=True)

    torch.cuda.synchronize()
    released = wait_for_sole_process(args.gpu)
    print(
        f"watchdog placeholder released: {released} "
        f"(compute processes: {compute_process_count(args.gpu)})",
        flush=True,
    )

    results = []
    for batch_size in args.batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )

        def make_batch_iterator():
            def generator():
                while True:
                    for batch in loader:
                        yield batch

            return generator()

        batch_iterator = make_batch_iterator()

        def run_step():
            batch = next(batch_iterator).to(device, non_blocking=args.pin_memory)
            optimizer.zero_grad()
            out = model(batch)
            loss = loss_fn(out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            return float(loss.detach())

        for _ in range(args.warmup_steps):
            run_step()
        torch.cuda.synchronize()

        util_samples = []
        stop_flag = threading.Event()

        def sampler():
            while not stop_flag.is_set():
                try:
                    util_samples.append(query_util(args.gpu))
                except Exception:
                    pass
                time.sleep(0.2)

        thread = threading.Thread(target=sampler, daemon=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        losses = []
        thread.start()
        for _ in range(args.timed_steps):
            losses.append(run_step())
        torch.cuda.synchronize()
        dt = time.time() - t0
        stop_flag.set()
        thread.join()
        step_time = dt / args.timed_steps
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        record = {
            "molecule": args.molecule,
            "batch_size": batch_size,
            "num_workers": args.num_workers,
            "pin_memory": args.pin_memory,
            "step_time_s": step_time,
            "samples_per_s": batch_size / step_time,
            "batches_per_epoch": (
                len(dataset) + batch_size - 1
            ) // batch_size,
            "peak_memory_gb": peak_gb,
            "gpu_util_mean": (
                statistics.mean(util_samples) if util_samples else None
            ),
            "gpu_util_median": (
                statistics.median(util_samples) if util_samples else None
            ),
            "gpu_util_min": min(util_samples) if util_samples else None,
            "gpu_util_max": max(util_samples) if util_samples else None,
            "num_util_samples": len(util_samples),
            "last_loss": losses[-1],
        }
        results.append(record)
        print(json.dumps(record), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {
                "molecule": args.molecule,
                "gpu": args.gpu,
                "lr": args.lr,
                "tau": 1,
                "v_scale": 0.1,
                "dataset_size": len(dataset),
                "num_parameters": n_params,
                "warmup_steps": args.warmup_steps,
                "timed_steps": args.timed_steps,
                "num_workers": args.num_workers,
                "pin_memory": args.pin_memory,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
