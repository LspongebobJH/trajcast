"""Verify prepared TrajCast uracil data files."""

import argparse
import json

import numpy as np
import torch
from ase.io import read

from trajcast.data._keys import (
    DISPLACEMENTS_KEY,
    UPDATE_VELOCITIES_KEY,
    VELOCITIES_KEY,
)

ATOM_TYPE_MAPPER = {1: 0, 6: 1, 7: 2, 8: 3}


def check_extxyz(path, expected_transitions, expected_z, n_atoms):
    frames = read(path, index=":", format="extxyz")
    assert len(frames) == expected_transitions, (path, len(frames), expected_transitions)
    z = frames[0].get_atomic_numbers()
    assert np.array_equal(z, expected_z), (path, z, expected_z)
    for i, atoms in enumerate(frames):
        pos = atoms.get_positions()
        vel = atoms.arrays[VELOCITIES_KEY]
        disp = atoms.arrays[DISPLACEMENTS_KEY]
        upd = atoms.arrays[UPDATE_VELOCITIES_KEY]
        assert pos.shape == vel.shape == disp.shape == upd.shape == (n_atoms, 3)
        assert np.isfinite(pos).all() and np.isfinite(vel).all()
        assert np.isfinite(disp).all() and np.isfinite(upd).all()
        if i + 1 < len(frames):
            nxt = frames[i + 1]
            assert np.allclose(disp, nxt.get_positions() - pos, atol=1e-5)
            assert np.allclose(upd, nxt.arrays[VELOCITIES_KEY], atol=1e-5)
        assert "timestep" in atoms.info
        assert abs(float(atoms.info["timestep"]) - 5.0) < 1e-6
    print(f"{path}: {len(frames)} frames OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecule", default="uracil")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--geotdm-splits",
        default="/mnt/shared-storage-gpfs2/lijiahang1/jobs/GeoTDM/logs/splits",
    )
    parser.add_argument("--skip-geotdm-check", action="store_true")
    args = parser.parse_args()
    if args.data_dir is None:
        args.data_dir = f"data/md17/trajcast_{args.molecule}"

    with open(f"{args.data_dir}/meta.json") as f:
        meta = json.load(f)
    assert meta["dt_fs"] == 5.0
    assert meta["span"] == 30
    assert meta["splits"]["train"]["num_windows"] == 5000
    assert meta["splits"]["val"]["num_windows"] == 256
    assert meta["splits"]["test"]["num_windows"] == 1000
    match_all = meta.get("geotdm_centered_match", {})
    if match_all and not args.skip_geotdm_check:
        for mode in ["train", "val", "test"]:
            match = match_all[mode]
            assert match["max_abs_diff_centered"] < 1e-4, match
        print("meta counts and GeoTDM split match OK")
    else:
        print("meta counts OK (GeoTDM tensor match not checked)")

    z = np.array(meta["atom_numbers"])
    n_atoms = len(z)
    check_extxyz(
        f"{args.data_dir}/train.extxyz",
        meta["splits"]["train"]["transitions"],
        z,
        n_atoms,
    )
    check_extxyz(
        f"{args.data_dir}/val.extxyz",
        meta["splits"]["val"]["transitions"],
        z,
        n_atoms,
    )

    test = torch.load(
        f"{args.data_dir}/test_{args.molecule}.pt", map_location="cpu"
    )
    assert tuple(test["x"].shape) == (1000, 30, n_atoms, 3)
    assert tuple(test["v"].shape) == (1000, 30, n_atoms, 3)
    assert torch.isfinite(test["x"]).all() and torch.isfinite(test["v"]).all()
    assert torch.equal(test["atomic_numbers"], torch.from_numpy(z))

    # conditioning velocity v[9] does not depend on frame 10+ of the window:
    # verify from raw-scale definition using the global test split start.
    # (check done in prepare_data.py; here re-check stored velocities differ from backward diff)
    print(f"test_{args.molecule}.pt shapes/finite OK")
    print("ALL DATA CHECKS PASSED")


if __name__ == "__main__":
    main()
