"""Prepare the downsampled MD17 uracil training trajectory for pretraining.

Builds ``pretrain_train.extxyz`` with all 8026 downsampled (5 fs) frames of the 60%
training split, positions and central-difference velocities, then verifies them
against the existing ``train.extxyz`` prefix and builds the processed graph cache.

Velocity definition matches ``prepare_data.py``:
- downsample every 10 raw 0.5 fs frames;
- ``v[0] = (R[1] - R[0]) / 0.5 fs`` (forward difference at frame 0);
- ``v[k] = (R[10k+1] - R[10k-1]) / (2 * 0.5 fs)`` for k >= 1.
"""

import argparse
import os

import ase
import ase.io
import numpy as np

from trajcast.data._keys import (
    ATOMIC_NUMBERS_KEY,
    POSITIONS_KEY,
    TIMESTEP_KEY,
    VELOCITIES_KEY,
)

NPZ_PATH = "data/md17/md17_uracil.npz"
OUT_DIR = "data/md17/trajcast_uracil"
TRAIN_FRAMES = 8026
DOWN_SAMPLE_EVERY = 10
RAW_DT_FS = 0.5
DT_FS = RAW_DT_FS * DOWN_SAMPLE_EVERY
ATOM_TYPE_MAPPER = {1: 0, 6: 1, 7: 2, 8: 3}


def train_split_positions_and_velocities(R, num_frames, raw_dt):
    """First ``num_frames`` downsampled frames and train-split velocities."""
    x_ds = R[:-1][::DOWN_SAMPLE_EVERY]
    x_train = x_ds[:num_frames].astype(np.float64)
    raw_idx = DOWN_SAMPLE_EVERY * np.arange(num_frames)
    velocities = np.empty((num_frames, R.shape[1], 3), dtype=np.float64)
    velocities[0] = (R[raw_idx[0] + 1] - R[raw_idx[0]]) / raw_dt
    velocities[1:] = (
        R[raw_idx[1:] + 1] - R[raw_idx[1:] - 1]
    ) / (2.0 * raw_dt)
    return x_train, velocities


def write_pretrain_extxyz(out_path, positions, velocities, z):
    atoms_list = []
    for frame in range(positions.shape[0]):
        atoms = ase.Atoms(
            numbers=z.astype(np.int64),
            positions=positions[frame],
            pbc=False,
        )
        atoms.arrays[VELOCITIES_KEY] = velocities[frame]
        atoms.info[TIMESTEP_KEY] = DT_FS
        atoms_list.append(atoms)
    ase.io.write(out_path, atoms_list, format="extxyz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default=NPZ_PATH)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--train-frames", type=int, default=TRAIN_FRAMES)
    parser.add_argument("--skip-cache", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = np.load(args.npz)
    R = data["R"].astype(np.float64)
    z = data["z"].astype(np.int64)
    assert set(z.tolist()) == set(ATOM_TYPE_MAPPER.keys())

    positions, velocities = train_split_positions_and_velocities(
        R, args.train_frames, RAW_DT_FS
    )
    assert positions.shape == (args.train_frames, len(z), 3)
    assert velocities.shape == positions.shape
    assert np.isfinite(positions).all() and np.isfinite(velocities).all()

    out_path = os.path.join(args.out_dir, "pretrain_train.extxyz")
    write_pretrain_extxyz(out_path, positions, velocities, z)
    print(
        f"wrote {out_path}: {args.train_frames} frames, "
        f"positions {positions.shape}, dt {DT_FS} fs"
    )

    # Verify against the existing clip-covered train.extxyz prefix.
    existing_path = os.path.join(args.out_dir, "train.extxyz")
    existing = ase.io.read(existing_path, index=":", format="extxyz")
    compare = min(len(existing), args.train_frames)
    max_pos_diff = 0.0
    max_vel_diff = 0.0
    for idx in range(compare):
        atoms = existing[idx]
        max_pos_diff = max(
            max_pos_diff,
            float(
                np.abs(
                    atoms.get_positions().astype(np.float64) - positions[idx]
                ).max()
            ),
        )
        max_vel_diff = max(
            max_vel_diff,
            float(
                np.abs(
                    atoms.arrays[VELOCITIES_KEY].astype(np.float64)
                    - velocities[idx]
                ).max()
            ),
        )
    assert max_pos_diff < 1e-6, max_pos_diff
    assert max_vel_diff < 1e-8, max_vel_diff
    print(
        f"verified first {compare} frames against {existing_path}: "
        f"max_pos_diff={max_pos_diff:.2e} max_vel_diff={max_vel_diff:.2e}"
    )

    # Temperature estimate from raw-step velocities (same check as prepare_data).
    raw_v = (R[2:] - R[:-2]) / (2.0 * RAW_DT_FS)
    masses = np.array(
        [
            1.008 if a == 1 else 12.011 if a == 6 else 14.007 if a == 7 else 15.999
            for a in z
        ]
    )
    ke_eV = (
        0.5 * (masses[None, :, None] * raw_v**2).sum(axis=(1, 2)) * 103.6427
    )
    kB_eV = 8.617333262e-5
    temp_est = float(2.0 * ke_eV.mean() / (3 * len(z) * kB_eV))
    print(f"estimated temperature from raw-step velocities: {temp_est:.1f} K")

    if not args.skip_cache:
        import torch

        from trajcast.data.dataset import AtomicGraphDataset

        torch.set_default_dtype(torch.float32)
        dataset = AtomicGraphDataset(
            root=args.out_dir,
            name="uracil_pretrain_train",
            cutoff_radius=5.0,
            files=["pretrain_train.extxyz"],
            atom_type_mapper=ATOM_TYPE_MAPPER,
            rename=True,
        )
        assert len(dataset) == args.train_frames, len(dataset)
        first = dataset[0]
        assert VELOCITIES_KEY in first.to_dict()
        assert "pos" in first.to_dict()
        assert ATOMIC_NUMBERS_KEY in first.to_dict()
        assert len(dataset[0].pos) == len(z)
        print(
            f"built graph cache: {len(dataset)} graphs, "
            f"num_nodes={dataset.num_nodes}, "
            f"first graph pos {tuple(dataset[0].pos.shape)}, "
            f"edges {dataset[0].edge_index.shape[1]}"
        )


if __name__ == "__main__":
    main()
