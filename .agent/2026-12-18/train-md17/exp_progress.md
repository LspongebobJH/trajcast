# Experiment progress

Latest status first. Updated periodically while experiments run.

## 2026-12-18 23-17 HKT

All 12 sweep runs finished and evaluated (0 failures, 0 NaN, 0 exploded). Best setting R2 (batch 128, lr 3e-3): ADE 0.0599 ± 0.0017, FDE 0.0904 ± 0.0021 (paper 0.074 / 0.099). End-to-end smoke2 (`run_exp.sh`) reached DONE.

<details>
<summary>Details</summary>

- Final sweep mean ± std over seeds 100/101/102 (100 epochs): R1 0.0699±0.0015 / 0.1049±0.0021; R2 0.0599±0.0017 / 0.0904±0.0021; R3 0.0704±0.0040 / 0.1046±0.0059; R4 0.0803±0.0053 / 0.1190±0.0080.
- All 12 runs status DONE with eval.json; wandb run IDs in `exp_report.md`.
- `smoke2` (1 epoch, full `run_exp.sh`): train 23:16 → eval 23:17 DONE, ADE 0.674 / FDE 1.271, 0 NaN, wandb `logs/trajcast_md17/smoke2/wandb/`.
- Full unit test suite rerun after `dataset.py` fix running in background (log `logs/trajcast_md17/unit_tests.log`).

</details>

## 2026-12-18 23-13 HKT

Seed-102 R3/R4 finished and evaluated; R1/R2 at epoch 77/100 (~2 min left). No failures.

<details>
<summary>Details</summary>

- R3_s102 bs512 lr8e-3: ADE 0.0729 / FDE 0.1084, val loss 0.039, 0 NaN.
- R4_s102 bs1024 lr1.6e-2: ADE 0.0859 / FDE 0.1277, val loss 0.051, 0 NaN.
- R1_s102 ep77 val 0.0315 (5.8 s/ep); R2_s102 ep77 val 0.0254 (5.8 s/ep), both on GPUs 2/3 at 80–82% util.
- GPUs 0/1 idle after R3/R4 until R1/R2 finish.

</details>

## 2026-12-18 23-08 HKT

Seed-101 wave finished and evaluated (0 NaN, 0 exploded); seed-102 wave running on all 4 GPUs.

<details>
<summary>Details</summary>

| exp | ADE ↓ | FDE ↓ | train end |
|---|---|---|---|
| R1_s101 bs128 lr1e-3 | 0.0711 | 0.1062 | 23:05 |
| R2_s101 bs128 lr3e-3 | 0.0614 | 0.0920 | 23:06 |
| R3_s101 bs512 lr8e-3 | 0.0659 | 0.0978 | 23:06 |
| R4_s101 bs1024 lr1.6e-2 | 0.0755 | 0.1121 | 23:05 |

Seed-102 progress at 23:08: R1 ep27 val 0.049, R2 ep26 val 0.026, R3 ep34 val 0.040, R4 ep35 val 0.054; all 4 GPUs busy (88–100% util). Expected finish ~23:18.

</details>

## 2026-12-18 23-03 HKT

Seed-101 wave healthy on all 4 GPUs, no failures, losses tracking seed 100 closely.

<details>
<summary>Details</summary>

| exp | epoch | val loss | epoch time | GPU util / mem |
|---|---|---|---|---|
| R1_s101 bs128 lr1e-3 | 82 / 100 | 0.0310 | 5.8 s | 55% / 17.8 GB (GPU3) |
| R2_s101 bs128 lr3e-3 | 79 / 100 | 0.0239 | 5.9 s | 86% / 17.8 GB (GPU1) |
| R3_s101 bs512 lr8e-3 | 70 / 100 | 0.0340 | 4.0 s | 100% / 27.5 GB (GPU0) |
| R4_s101 bs1024 lr1.6e-2 | 74 / 100 | 0.0413 | 3.8 s | 100% / 44.3 GB (GPU2) |

- Note: GPU columns in this snapshot correspond to dynamic worker assignment; all 4 jobs running.
- Queue still holds seed-102 jobs (4); seed-101 should finish ~23:08.

</details>

## 2026-12-18 22-58 HKT

Seed-100 wave finished and evaluated (all 0 NaN, 0 exploded); seed-101 wave running on all 4 GPUs.

<details>
<summary>Details</summary>

| exp | ADE ↓ | FDE ↓ | val loss | train end |
|---|---|---|---|---|
| R1_s100 bs128 lr1e-3 | 0.0682 | 0.1025 | 0.029 | 22:58 |
| R2_s100 bs128 lr3e-3 | 0.0580 | 0.0880 | 0.024 | 22:58 |
| R3_s100 bs512 lr8e-3 | 0.0725 | 0.1076 | 0.035 | 22:55 |
| R4_s100 bs1024 lr1.6e-2 | 0.0794 | 0.1173 | 0.043 | 22:55 |

- Four workers immediately started R1–R4 s101 (22:55/22:58). Seed-102 stays queued; estimated finish ~23:15.

</details>

## 2026-12-18 22-53 HKT

Sweep seed-100 wave running normally on 4 GPUs; all losses decreasing, no failures.

<details>
<summary>Details</summary>

| exp | GPU | epoch | last val loss | epoch time | GPU util / mem |
|---|---|---|---|---|---|
| R1_bs128_lr1e-3_s100 | 0 | 52 / 100 | 0.0329 | 5.7 s | 64–90% / 17.9 GB |
| R2_bs128_lr3e-3_s100 | 2 | 52 / 100 | 0.0244 | 5.7 s | 90% / 17.9 GB |
| R3_bs512_lr8e-3_s100 | 1 | 75 / 100 | 0.0356 | 4.0 s | 100% / 27.5 GB |
| R4_bs1024_lr1.6e-2_s100 | 3 | 79 / 100 | 0.0415 | 3.9 s | 100% / 43.3 GB |

- Queue has 8 more jobs (seeds 101, 102); workers pick next job immediately after train+eval.
- Remaining wall time estimate: seed-100 wave ~5 min; full sweep ~25 min total from 22:48.

</details>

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
