# Experiment progress

Latest status first. Updated periodically while experiments run.

## 2026-12-18 22-50 HKT

Environment synced, data prepared and verified, smoke pipeline and two pilot waves finished. Launching the final sweep (4 settings × 3 seeds, 100 epochs each) on 4 GPUs.

<details>
<summary>Details</summary>

- `.venv`: `uv sync` succeeded (torch 2.8.0+cu128, CUDA available, 4× H200). `pyproject.toml` uses internal PyPI mirror and local PyG cp313 wheels.
- Data: `data/md17/trajcast_uracil/{train.extxyz,val.extxyz,test_uracil.pt,meta.json}`; GeoTDM window match max diff 2.4e-7; verify_data passed.
- wandb: online logging verified (test run + smoke1 run `0qq20ipc`, project `trajcast_md17`, entity `mr_spongebob`).
- Smoke: `smoke1` 2 epochs train+eval OK; ADE 0.408 / FDE 0.723, 0 NaN.
- Pilot wave 1 (20 ep): P1–P4 ADE 0.352–0.479; pilot wave 2 (40 ep, linearly scaled LR): Q1–Q4 ADE 0.0629–0.0850, best Q1 = 0.0629 / FDE 0.0962 (paper 0.074 / 0.099).
- Benchmark: bs128 5.7 s/ep, 14.6 GB; bs256 4.5 s/ep; bs512 4.0 s/ep; bs1024 3.8 s/ep, 43.3 GB, median util 98%.
- Next: sweep R1 (bs128 lr1e-3), R2 (bs128 lr3e-3), R3 (bs512 lr8e-3), R4 (bs1024 lr1.6e-2), seeds 100/101/102, 100 epochs each.

</details>
