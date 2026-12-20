"""Evaluate TrajCast conditional generation on MD17 uracil test windows.

Protocol (from GeoTDM conditional MD17):
- 1000 test windows of 30 frames each, frames 0..9 given, predict frames 10..29.
- Starting from frame 9 (position + stored central-difference velocity), roll out 20 one-step
  predictions (K=1; TrajCast is deterministic).
- ADE = mean over predicted frames (20) and atoms of ||x_pred - x_gt||_2,
  FDE = mean over atoms of ||x_pred - x_gt||_2 at the final predicted frame,
  averaged over the 1000 test windows.
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

ATOM_TYPE_MAPPER = {1: 0, 6: 1, 7: 2, 8: 3}


def compute_ade_fde(pred, target):
    """pred, target: [B, T, N, 3] -> per-window ADE [B], FDE [B]."""
    dist = torch.linalg.norm(pred.float() - target.float(), dim=-1)  # [B, T, N]
    ade = dist.mean(dim=(1, 2))
    fde = dist[:, -1, :].mean(dim=1)
    return ade, fde


def find_checkpoint(exp_dir, requested=None):
    if requested:
        if not os.path.isabs(requested):
            cand = os.path.join(exp_dir, requested)
            requested = cand if os.path.exists(cand) else requested
        if not os.path.exists(requested):
            raise FileNotFoundError(requested)
        return requested
    best = glob.glob(os.path.join(exp_dir, "checkpoints", "best_model_epoch-*.pt"))
    if best:
        def epoch_of(path):
            name = os.path.basename(path)
            return int(name.split("best_model_epoch-")[-1].split(".")[0])
        return sorted(best, key=epoch_of)[-1]
    final = os.path.join(exp_dir, "model_params.pt")
    if os.path.exists(final):
        return final
    raise FileNotFoundError(f"No checkpoint found in {exp_dir}")


def main():
    import ase.data
    import yaml
    from torch_geometric.data import Batch

    from trajcast.data.atomic_graph import AtomicGraph
    from trajcast.data._keys import (
        ATOMIC_MASSES_KEY,
        ATOMIC_NUMBERS_KEY,
        CELL_KEY,
        PBC_KEY,
        POSITIONS_KEY,
        VELOCITIES_KEY,
    )
    from trajcast.model.models import EfficientTrajCastModel

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--test-pt", default="data/md17/trajcast_uracil/test_uracil.pt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-frame", type=int, default=9)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--exploded-threshold", type=float, default=10.0)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        # sanity checks for ADE/FDE definitions
        base = torch.randn(2, 20, 12, 3)
        ade, fde = compute_ade_fde(base, base)
        assert torch.allclose(ade, torch.zeros(2)) and torch.allclose(fde, torch.zeros(2))
        # all atoms shifted by 2 in x -> distance 2 everywhere
        ade2, fde2 = compute_ade_fde(base, base + torch.tensor([2.0, 0.0, 0.0]))
        assert torch.allclose(ade2, torch.full((2,), 2.0)) and torch.allclose(
            fde2, torch.full((2,), 2.0)
        )
        # last-frame only error: pred equals target except last frame offset 3 on atom 0
        pred = base.clone()
        pred[:, -1, 0, 2] += 3.0
        ade3, fde3 = compute_ade_fde(pred, base)
        assert torch.allclose(fde3, torch.full((2,), 3.0 / 12.0))
        assert torch.allclose(ade3, torch.full((2,), 3.0 / (12.0 * 20.0)))
        print("ADE/FDE self-test passed")
        return

    exp_dir = args.exp_dir
    cfg_path = args.config or os.path.join(exp_dir, "config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg["model"] if "model" in cfg else cfg
    ckpt_path = find_checkpoint(exp_dir, args.checkpoint)

    torch.set_default_dtype(torch.float32)
    model = EfficientTrajCastModel(
        config=model_cfg,
        predicted_fields=["displacements", "update_velocities"],
    )
    state = torch.load(ckpt_path, map_location=args.device)
    model.load_state_dict(state)
    model.to(args.device)
    model.eval()
    disp_scale = float(model.rms_targets[0])
    vel_scale = float(model.rms_targets[1])
    print(
        f"Loaded {ckpt_path}; disp_scale={disp_scale:.6g} vel_scale={vel_scale:.6g}",
        flush=True,
    )

    test = torch.load(args.test_pt, map_location="cpu")
    x_all = test["x"].float()  # [W, 30, N, 3]
    v_all = test["v"].float()
    z = test["atomic_numbers"].long()
    num_windows = x_all.shape[0] if args.max_windows is None else min(args.max_windows, x_all.shape[0])
    x_all = x_all[:num_windows]
    v_all = v_all[:num_windows]
    n_atoms = x_all.shape[2]
    start_frame = args.start_frame
    num_steps = args.num_steps
    assert start_frame + num_steps <= x_all.shape[1]

    z_col = z.reshape(-1, 1)
    atom_types = torch.tensor(
        [[ATOM_TYPE_MAPPER[int(a)]] for a in z], dtype=torch.long
    )
    masses = torch.tensor(
        [ase.data.atomic_masses[int(a) - 1] for a in z], dtype=torch.float32
    ).reshape(-1, 1)
    pbc = torch.zeros(3, dtype=torch.bool)
    cell = torch.zeros(3, 3, dtype=torch.float32)

    def make_graph(pos, vel):
        atoms_dict = {
            POSITIONS_KEY: pos.float(),
            VELOCITIES_KEY: vel.float(),
            ATOMIC_NUMBERS_KEY: z_col,
            ATOMIC_MASSES_KEY: masses,
            PBC_KEY: pbc,
            CELL_KEY: cell,
        }
        return AtomicGraph.from_atoms_dict(
            atoms_dict, r_cut=model.edge_cutoff.item(), atom_type_mapper=ATOM_TYPE_MAPPER
        )

    all_ade = []
    all_fde = []
    all_max_coord = []
    all_has_nan = []
    step_dist_sum = torch.zeros(num_steps, dtype=torch.float64)
    step_count = 0
    t0 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None

    for start in range(0, num_windows, args.batch_size):
        end = min(start + args.batch_size, num_windows)
        B = end - start
        pos = x_all[start:end, start_frame].clone()  # [B,N,3]
        vel = v_all[start:end, start_frame].clone()
        preds = []
        for step in range(num_steps):
            graphs = [make_graph(pos[i], vel[i]) for i in range(B)]
            batch = Batch.from_data_list(graphs).to(args.device)
            with torch.no_grad():
                out = model(batch)
                target = out.target
                disp = target[:, :3] * disp_scale
                new_vel = target[:, 3:6] * vel_scale
                new_pos = batch.pos + disp
            pos = new_pos.view(B, n_atoms, 3).detach().cpu()
            vel = new_vel.view(B, n_atoms, 3).detach().cpu()
            preds.append(pos.clone())
        preds = torch.stack(preds, dim=1)  # [B,T,N,3]
        gt = x_all[start:end, start_frame + 1 : start_frame + 1 + num_steps]
        ade, fde = compute_ade_fde(preds, gt)
        has_nan = (~torch.isfinite(preds)).reshape(B, -1).any(dim=1)
        max_coord = torch.linalg.norm(preds, dim=-1).amax(dim=(1, 2))
        all_ade.append(ade)
        all_fde.append(fde)
        all_max_coord.append(max_coord)
        all_has_nan.append(has_nan)
        dist = torch.linalg.norm(preds.float() - gt.float(), dim=-1)  # [B,T,N]
        step_dist_sum += dist.mean(dim=2).double().sum(dim=0)
        step_count += B
        print(
            f"windows {start}-{end}: ade={ade.float().nanmean().item():.4e} "
            f"fde={fde.float().nanmean().item():.4e}",
            flush=True,
        )

    all_ade = torch.cat(all_ade)
    all_fde = torch.cat(all_fde)
    all_max_coord = torch.cat(all_max_coord)
    all_has_nan = torch.cat(all_has_nan)
    finite = torch.isfinite(all_ade) & torch.isfinite(all_fde)
    nan_windows = int(all_has_nan.sum().item())
    exploded = int((all_max_coord > args.exploded_threshold).sum().item())
    result = {
        "exp": os.path.basename(os.path.normpath(exp_dir)),
        "checkpoint": ckpt_path,
        "num_windows": int(num_windows),
        "start_frame": int(start_frame),
        "num_steps": int(num_steps),
        "ade_mean": float(all_ade[finite].mean().item()) if finite.any() else float("nan"),
        "ade_std": float(all_ade[finite].std().item()) if finite.any() else float("nan"),
        "fde_mean": float(all_fde[finite].mean().item()) if finite.any() else float("nan"),
        "fde_std": float(all_fde[finite].std().item()) if finite.any() else float("nan"),
        "finite_windows": int(finite.sum().item()),
        "nan_windows": nan_windows,
        "exploded_windows": exploded,
        "max_abs_coord_mean": float(all_max_coord.mean().item()),
        "max_abs_coord_max": float(all_max_coord.max().item()),
        "per_step_mean_distance": (step_dist_sum / max(1, step_count)).tolist(),
        "per_window_ade": all_ade.tolist(),
        "per_window_fde": all_fde.tolist(),
        "per_window_max_coord": all_max_coord.tolist(),
        "per_window_has_nan": all_has_nan.tolist(),
    }
    out_path = args.out or os.path.join(exp_dir, "eval.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"Summary: ADE={result['ade_mean']:.5f} +/- {result['ade_std']:.5f} "
        f"FDE={result['fde_mean']:.5f} +/- {result['fde_std']:.5f} "
        f"nan={nan_windows}/{num_windows} exploded={exploded} "
        f"max_coord={result['max_abs_coord_max']:.3f}",
        flush=True,
    )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
