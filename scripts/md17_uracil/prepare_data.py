"""Prepare TrajCast datasets for MD17 uracil, following the GeoTDM reference split.

- Downsample every 10 raw frames (raw frame spacing 1 fs -> dt = 10 fs).
- 60/20/20 time split on the downsampled series (same as GeoTDM MD17Traj).
- Train 5000 windows, val 256 windows (force_length), test 1000 windows, span 30.
- Windows reproduced from GeoTDM and verified against its saved split tensors
  (GeoTDM uncond splits were mean-centered per window; compared after the same shift).
- Causal BDF2 velocities within each split chunk, so the test conditioning frame's
  velocity never depends on the next (target) frame.
- Writes train.extxyz, val.extxyz (TrajCast frames with velocities, displacements,
  update_velocities, timestep) and test_uracil.pt (1000 x 30 x 12 x 3 windows).
"""

import argparse
import json
import os

import numpy as np
import torch

NPZ_PATH = "data/md17/md17_uracil.npz"
OUT_DIR = "data/md17/trajcast_uracil"
GEOTDM_SPLITS = "/mnt/shared-storage-gpfs2/lijiahang1/jobs/GeoTDM/logs/splits"

SPAN = 30
DOWN_SAMPLE_EVERY = 10
RAW_DT_FS = 0.5  # MD17 raw frame spacing (500 K MD, 0.5 fs step)
SPLIT_RATIO = [0.6, 0.2, 0.2]
TRAIN_NUM = 5000
VAL_NUM = 256
TEST_NUM = 1000
ATOM_TYPE_MAPPER = {1: 0, 6: 1, 7: 2, 8: 3}
DT_FS = RAW_DT_FS * DOWN_SAMPLE_EVERY


def build_windows(x_ds):
    """Reproduce GeoTDM MD17Traj window sampling. Returns dict mode -> (windows, starts, interval, bounds)."""
    n = x_ds.shape[0]
    b0 = 0
    b1 = int(n * SPLIT_RATIO[0])
    b2 = int(n * (SPLIT_RATIO[0] + SPLIT_RATIO[1]))
    b3 = int(n * (SPLIT_RATIO[0] + SPLIT_RATIO[1] + SPLIT_RATIO[2]))
    slices = {"train": slice(b0, b1), "val": slice(b1, b2), "test": slice(b2, b3)}
    num_windows = {"train": TRAIN_NUM, "val": VAL_NUM, "test": TEST_NUM}
    out = {}
    for mode, sl in slices.items():
        seg = x_ds[sl]
        seg_len = seg.shape[0]
        length = seg_len - SPAN + 1
        num = min(num_windows[mode], length)
        interval = length // num
        assert interval >= 1
        starts = np.arange(num) * interval
        assert (num - 1) * interval < length
        idx = starts[:, None] + np.arange(SPAN)[None, :]
        windows = seg[idx]  # [num, span, N, 3]
        out[mode] = {
            "windows": windows,
            "starts": starts,
            "interval": interval,
            "split_frames": seg_len,
            "num": num,
        }
    return out


def raw_central_velocities_for_chunk(R, chunk_start_ds, chunk_len, raw_dt):
    """Velocities (A/fs) at downsampled frame times from the raw 0.5 fs trajectory.

    Frame k of the chunk is raw frame i = DOWN_SAMPLE_EVERY * (chunk_start_ds + k).
    Interior frames use central difference (R[i+1] - R[i-1]) / (2 * raw_dt); the
    first frame of a chunk uses forward difference (R[i+1] - R[i]) / raw_dt.
    The velocity at downsampled frame 9 of a test window uses raw frames around
    raw index 10*(start+9), strictly before downsampled frame 10 (raw 10*(start+10)).
    """
    v = np.empty((chunk_len, R.shape[1], 3), dtype=np.float64)
    idx = DOWN_SAMPLE_EVERY * (chunk_start_ds + np.arange(chunk_len))
    v[0] = (R[idx[0] + 1] - R[idx[0]]) / raw_dt
    if chunk_len > 1:
        v[1:] = (R[idx[1:] + 1] - R[idx[1:] - 1]) / (2.0 * raw_dt)
    return v


def check_centered_match(windows, splits_dir):
    out = {}
    for mode in ["train", "val", "test"]:
        path = os.path.join(splits_dir, f"uracil_{mode}_x.pt")
        ref = torch.load(path, map_location="cpu").numpy().astype(np.float32)
        if ref.ndim == 4 and ref.shape[1:] == (12, 3, 30):
            ref = ref.transpose(0, 3, 1, 2)
        ours = windows[mode]["windows"].astype(np.float32)
        # GeoTDM project=True: subtract mean over atoms and time per window
        ours_centered = ours - ours.mean(axis=(1, 2), keepdims=True)
        maxdiff = float(np.abs(ours_centered - ref).max())
        out[mode] = {
            "shape_ours": list(ours.shape),
            "shape_ref": list(ref.shape),
            "max_abs_diff_centered": maxdiff,
            "equal_centered_fp32": bool(np.array_equal(ours_centered, ref)),
        }
        assert ours.shape == ref.shape, (mode, ours.shape, ref.shape)
        assert maxdiff < 1e-4, (mode, maxdiff)
    return out


def build_frames_segment(x_seg, v_seg, z):
    """Build ASE frames with positions, velocities, displacements, update_velocities."""
    from ase import Atoms

    from trajcast.data._keys import (
        DISPLACEMENTS_KEY,
        UPDATE_VELOCITIES_KEY,
        VELOCITIES_KEY,
    )
    from trajcast.data.trajectory import ASETrajectory

    n_frames = x_seg.shape[0]
    atoms_list = []
    for t in range(n_frames):
        atoms = Atoms(
            numbers=z.astype(np.int64),
            positions=x_seg[t].astype(np.float64),
            pbc=False,
        )
        atoms.arrays[VELOCITIES_KEY] = v_seg[t].astype(np.float64)
        atoms_list.append(atoms)

    traj = ASETrajectory(
        ase_atoms_list=atoms_list,
        time_between_frames=DT_FS,
        apply_wrapping=False,
        apply_unwrapping=False,
    )
    traj.compute_additional_fields(
        add_fields={DISPLACEMENTS_KEY, UPDATE_VELOCITIES_KEY},
        time_step=1,
        truncate=True,
    )
    return traj


def write_traj_extxyz(traj, out_path):
    from trajcast.data._keys import (
        ATOMIC_NUMBERS_KEY,
        CELL_KEY,
        DISPLACEMENTS_KEY,
        PBC_KEY,
        POSITIONS_KEY,
        TIMESTEP_KEY,
        UPDATE_VELOCITIES_KEY,
        VELOCITIES_KEY,
    )

    chosen_fields = {
        POSITIONS_KEY,
        ATOMIC_NUMBERS_KEY,
        PBC_KEY,
        CELL_KEY,
        VELOCITIES_KEY,
        DISPLACEMENTS_KEY,
        UPDATE_VELOCITIES_KEY,
        TIMESTEP_KEY,
    }
    root = os.path.dirname(out_path)
    prefix = os.path.basename(out_path).replace(".extxyz", "")
    traj.write_to_file(
        root=root,
        filename_prefix=prefix,
        chosen_fields=chosen_fields,
        format="extxyz",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default=NPZ_PATH)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--geotdm-splits", default=GEOTDM_SPLITS)
    parser.add_argument("--skip-geotdm-check", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    data = np.load(args.npz)
    R = data["R"].astype(np.float64)
    z = data["z"].astype(np.int64)
    assert R.shape[1] == len(z) == 12
    assert set(z.tolist()) == set(ATOM_TYPE_MAPPER.keys())

    # GeoTDM: x = R[:-1]; down_sample_idx = arange(0, len(x), 10)
    x_full = R[:-1]
    x_ds = x_full[::DOWN_SAMPLE_EVERY]
    print(f"raw frames {R.shape[0]}, downsampled frames {x_ds.shape[0]}, dt {DT_FS} fs")

    windows = build_windows(x_ds)
    for mode in windows:
        w = windows[mode]
        print(
            f"{mode}: num={w['num']} interval={w['interval']} "
            f"split_frames={w['split_frames']}"
        )

    if not args.skip_geotdm_check:
        match = check_centered_match(windows, args.geotdm_splits)
        print("GeoTDM split check:", json.dumps(match, indent=2))
    else:
        match = {}

    # velocities per split chunk
    n = x_ds.shape[0]
    b1 = int(n * SPLIT_RATIO[0])
    b2 = int(n * (SPLIT_RATIO[0] + SPLIT_RATIO[1]))
    chunk_bounds = {"train": (0, b1), "val": (b1, b2), "test": (b2, n)}
    v_chunks = {}
    for mode, (a, b) in chunk_bounds.items():
        v_chunks[mode] = raw_central_velocities_for_chunk(R, a, b - a, RAW_DT_FS)

    # Sanity: temperature estimate from raw velocities (MD17 500 K MD, dt=0.5 fs)
    raw_v = (R[2:] - R[:-2]) / (2.0 * RAW_DT_FS)
    masses = np.array(
        [1.008 if a == 1 else 12.011 if a == 6 else 14.007 if a == 7 else 15.999 for a in z]
    )
    # 1 amu * (A/fs)^2 = 103.6427 eV
    ke_eV = (
        0.5 * (masses[None, :, None] * raw_v**2).sum(axis=(1, 2)) * 103.6427
    )  # per-frame total kinetic energy
    kB_eV = 8.617333262e-5
    temp_est = float(2.0 * ke_eV.mean() / (3 * len(z) * kB_eV))
    print(f"estimated temperature from raw-step velocities: {temp_est:.1f} K")

    # Build train/val frames from unique frames covered by GeoTDM windows
    meta = {
        "molecule": "uracil",
        "atom_numbers": z.tolist(),
        "atom_type_mapper": ATOM_TYPE_MAPPER,
        "dt_fs": DT_FS,
        "span": SPAN,
        "down_sample_every": DOWN_SAMPLE_EVERY,
        "velocity_definition": "central difference of raw 0.5 fs frames at downsampled frame times (forward at chunk start)",
        "temperature_estimate_K": float(temp_est),
        "splits": {},
        "geotdm_centered_match": match,
    }

    for mode in ["train", "val"]:
        w = windows[mode]
        last_frame = int(w["starts"][-1] + SPAN - 1)
        a, b = chunk_bounds[mode]
        x_seg = x_ds[a : a + last_frame + 1]
        v_seg = v_chunks[mode][: last_frame + 1]
        assert x_seg.shape[0] == last_frame + 1
        print(f"{mode}: unique frames 0..{last_frame} ({x_seg.shape[0]} frames)")
        traj = build_frames_segment(x_seg, v_seg, z)
        out_path = os.path.join(args.out_dir, f"{mode}.extxyz")
        write_traj_extxyz(traj, out_path)
        n_written = len(traj.data)
        print(f"wrote {out_path} with {n_written} frames")
        # Transition checks from the written frames
        disp_ok = np.allclose(
            traj.data[0].arrays["displacements"],
            traj.data[1].positions - traj.data[0].positions,
        )
        upd_ok = np.allclose(
            traj.data[0].arrays["update_velocities"],
            traj.data[1].arrays["velocities"],
        )
        assert disp_ok and upd_ok
        meta["splits"][mode] = {
            "num_windows": w["num"],
            "sample_interval": w["interval"],
            "split_frames": w["split_frames"],
            "unique_frames": int(x_seg.shape[0]),
            "transitions": int(n_written),
            "file": f"{mode}.extxyz",
        }

    # Test windows: exact 1000 windows for conditional evaluation
    w = windows["test"]
    a, b = chunk_bounds["test"]
    v_test_chunk = v_chunks["test"]
    starts = w["starts"]
    idx = starts[:, None] + np.arange(SPAN)[None, :]  # [1000, 30]
    test_x = w["windows"].astype(np.float32)  # [1000, 30, 12, 3]
    test_v = v_test_chunk[idx].astype(np.float32)
    assert np.isfinite(test_x).all() and np.isfinite(test_v).all()
    test_path = os.path.join(args.out_dir, "test_uracil.pt")
    torch.save(
        {
            "x": torch.from_numpy(test_x),  # [1000, 30, 12, 3]
            "v": torch.from_numpy(test_v),  # [1000, 30, 12, 3]
            "atomic_numbers": torch.from_numpy(z),
            "starts": torch.from_numpy(starts.astype(np.int64)),
            "sample_interval": int(w["interval"]),
            "split_frames": int(w["split_frames"]),
            "chunk_offset": int(a),
            "dt_fs": DT_FS,
            "span": SPAN,
            "num_windows": int(w["num"]),
        },
        test_path,
    )
    print(f"wrote {test_path}: x {tuple(test_x.shape)} v {tuple(test_v.shape)}")
    meta["splits"]["test"] = {
        "num_windows": w["num"],
        "sample_interval": w["interval"],
        "split_frames": w["split_frames"],
        "file": "test_uracil.pt",
        "x_shape": list(test_x.shape),
    }

    # Causality check for conditioning frame 9: its velocity is computed from raw
    # frames around raw index 10*(chunk_start + start + 9), before downsampled frame 10.
    start0 = int(starts[0])
    raw_idx_9 = DOWN_SAMPLE_EVERY * (a + start0 + 9)
    raw_idx_10 = DOWN_SAMPLE_EVERY * (a + start0 + 10)
    assert raw_idx_9 + 1 < raw_idx_10, (raw_idx_9, raw_idx_10)
    v9_recomp = (R[raw_idx_9 + 1] - R[raw_idx_9 - 1]) / (2.0 * RAW_DT_FS)
    assert np.allclose(v9_recomp.astype(np.float32), test_v[0, 9], atol=1e-6)
    R_mod = R.copy()
    R_mod[raw_idx_10:] += 0.5  # modify future target frames and beyond
    v9_mod = (R_mod[raw_idx_9 + 1] - R_mod[raw_idx_9 - 1]) / (2.0 * RAW_DT_FS)
    assert np.allclose(v9_mod, v9_recomp)
    print(
        f"conditioning non-leakage check: v[9] uses raw frames {raw_idx_9-1},{raw_idx_9+1}, "
        f"before target frame 10 at raw {raw_idx_10}"
    )

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {os.path.join(args.out_dir, 'meta.json')}")


if __name__ == "__main__":
    main()
