"""MD17 molecule registry and GeoTDM-compatible split helpers.

These helpers mirror ``GeoTDM.datasets.md17.MD17Traj`` so the data
preparation and training scripts can be reused for every MD17 molecule:

- downsample raw 0.5 fs frames every 10 frames (5 fs steps);
- 60/20/20 time split of the downsampled series;
- span 30 windows: 5000 train, 256 val (force_length), 1000 test;
- ``sample_interval = (split_frames - span + 1) // num_windows``.
"""

SPAN = 30
DOWN_SAMPLE_EVERY = 10
RAW_DT_FS = 0.5
DT_FS = RAW_DT_FS * DOWN_SAMPLE_EVERY
SPLIT_RATIO = [0.6, 0.2, 0.2]
NUM_WINDOWS = {"train": 5000, "val": 256, "test": 1000}
ATOM_TYPE_MAPPER = {1: 0, 6: 1, 7: 2, 8: 3}

MOLECULES = {
    "uracil": "md17_uracil.npz",
    "aspirin": "md17_aspirin.npz",
    "benzene": "md17_benzene2017.npz",
    "ethanol": "md17_ethanol.npz",
    "malonaldehyde": "md17_malonaldehyde.npz",
    "naphthalene": "md17_naphthalene.npz",
    "salicylic": "md17_salicylic.npz",
    "toluene": "md17_toluene.npz",
}
NON_URACIL_MOLECULES = [
    molecule for molecule in MOLECULES if molecule != "uracil"
]


def molecule_npz(molecule: str, base_dir: str = "data/md17") -> str:
    if molecule not in MOLECULES:
        raise KeyError(f"Unknown MD17 molecule '{molecule}'.")
    return f"{base_dir}/{MOLECULES[molecule]}"


def molecule_data_dir(molecule: str, base_dir: str = "data/md17") -> str:
    if molecule not in MOLECULES:
        raise KeyError(f"Unknown MD17 molecule '{molecule}'.")
    return f"{base_dir}/trajcast_{molecule}"


def n_downsampled_frames(num_raw_frames: int) -> int:
    """Number of frames after ``R[:-1][::10]`` downsampling."""
    if num_raw_frames <= 1:
        return 0
    return len(range(0, num_raw_frames - 1, DOWN_SAMPLE_EVERY))


def split_specs(num_downsampled: int):
    """Deterministic GeoTDM MD17 split parameters for each mode."""
    n = int(num_downsampled)
    b1 = int(n * SPLIT_RATIO[0])
    b2 = int(n * (SPLIT_RATIO[0] + SPLIT_RATIO[1]))
    b3 = int(n * (SPLIT_RATIO[0] + SPLIT_RATIO[1] + SPLIT_RATIO[2]))
    chunks = {"train": (0, b1), "val": (b1, b2), "test": (b2, b3)}
    out = {}
    for mode, (start, end) in chunks.items():
        split_frames = end - start
        length = split_frames - SPAN + 1
        if length <= 0:
            raise ValueError(
                f"{mode} split has {split_frames} frames, need > {SPAN - 1}."
            )
        num_windows = min(NUM_WINDOWS[mode], length)
        interval = length // num_windows
        if interval < 1:
            raise ValueError("sample_interval must be positive.")
        last_start = (num_windows - 1) * interval
        if last_start >= length:
            raise ValueError("last window start exceeds split length.")
        last_frame = last_start + SPAN - 1
        out[mode] = {
            "start": start,
            "end": end,
            "split_frames": split_frames,
            "length": length,
            "num_windows": num_windows,
            "sample_interval": interval,
            "last_start": last_start,
            "last_frame": last_frame,
            # transitions written by prepare_data.py (truncate=True)
            "transitions": last_frame,
        }
    return out


def n_finetune_clips(y_percent: float) -> int:
    """Number of training clips kept for finetuning fraction ``Y``."""
    return int(round(NUM_WINDOWS["train"] * y_percent / 100.0))


def finetune_transitions(y_percent: float, sample_interval: int) -> int:
    """Transitions covered by the first ``Y%`` train clips in time order."""
    n_clips = n_finetune_clips(y_percent)
    if n_clips <= 0:
        raise ValueError("y_percent must give at least one clip.")
    return (n_clips - 1) * int(sample_interval) + SPAN - 1


def pretrain_prefix_frames(x_percent: float, train_split_frames: int) -> int:
    """Number of train-split prefix frames used for pretraining fraction ``X``."""
    if x_percent <= 0 or x_percent > 100:
        raise ValueError("x_percent must be in (0, 100].")
    return int(round(train_split_frames * x_percent / 100.0))
