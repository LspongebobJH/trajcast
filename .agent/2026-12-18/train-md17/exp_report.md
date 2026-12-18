# Experiment report: TrajCast conditional generation on MD17 uracil

This report lists every experiment, its settings and all of its results. It is updated
when an experiment starts or finishes.

## Target

| molecule | task | ADE ↓ | FDE ↓ |
|---|---|---|---|
| uracil | conditional generation (10 given frames, 20 predicted frames; GeoTDM paper) | 0.074 | 0.099 |

## Experiments

| ID | batch | lr | epochs | GPUs | started (HKT) | finished | status |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

## Results

| ID | seed | ADE ↓ | FDE ↓ | NaN windows | note |
|---|---|---|---|---|---|
| | | | | | |

<details>
<summary>Details</summary>

### Common setting

- Code: TrajCast repo (branch `jiahang`) plus wandb logging revision.
- Data: MD17 uracil with hydrogens, downsampled every 10 raw frames (Δt = 10 fs),
  GeoTDM 60/20/20 time split; train 5000 windows / val 256 windows / test 1000 windows
  of 30 frames; windows identical to GeoTDM's saved splits.
- Conditional generation protocol: first 10 frames given, frames 10..29 predicted by
  autoregressive rollout starting from frame 9; ADE/FDE are atom-wise L2 distance
  averaged over the 20 predicted frames / at the final frame and over the 1000 test
  windows (K=1 because TrajCast is deterministic).
- Training logs, wandb files, checkpoints and evaluation outputs are under
  `logs/trajcast_md17/<exp>/`.

</details>
