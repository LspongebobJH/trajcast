# Experiment report: TrajCast geometry-dynamics-coupling pretraining

This report lists the complete plan, settings, experiment names, pretraining
metrics and finetuning results for self-supervised geometry pretraining of
TrajCast on MD17 uracil, followed by conditional-generation finetuning.

## Current status

- **2026-12-22 08-33 HKT**: Y=40 finetuning COMPLETE: 57 new runs DONE
  (0 failed, 0 NaN/exploded). Best arm `cos_X60_tau0_vs0p5` ADE 0.07189±0.00044 /
  FDE 0.10918±0.00063; baseline ADE 0.36470 /
  FDE 0.91235. Y=20 sweep started 08:30 HKT (57 new runs, last Y).
- **2026-12-22 07-13 HKT**: Y=60 finetuning COMPLETE: 57 new runs DONE
  (0 failed, 0 NaN/exploded). Best arm `cos_X60_tau0_vs0p5` ADE 0.06135±0.00162 /
  FDE 0.09510±0.00346; baseline ADE 0.08473 /
  FDE 0.12527. Y=40 sweep started 07:09 HKT (57 new runs).
- **2026-12-22 05-22 HKT**: Y=80 finetuning COMPLETE: 57 new runs DONE
  (0 failed, 0 NaN/exploded). Best arm `cos_X60_tau0_vs0p5` ADE 0.05732±0.00279 /
  FDE 0.08985±0.00552; baseline ADE 0.07037 /
  FDE 0.10582. Y=60 sweep started 05:20 HKT (57 new runs).
- **2026-12-22 03-12 HKT**: Y=100 finetuning COMPLETE: 54 new runs +
  3 reused baseline = 57 runs DONE, 0 failed, 0 NaN/exploded. Best arm
  `cos_X100_tau2_vs0p5` ADE 0.05381±0.00062 / FDE 0.08267±0.00123 (baseline
  ADE 0.05985±0.00173 / FDE 0.09038±0.00213); 7 arms beat baseline ADE. Y=80
  sweep started 03:09 HKT (57 new runs).
- **2026-12-22 00-41 HKT**: cosine-LR pretraining COMPLETE: 18/18 `PT_cos_*`
  runs DONE (0 failed), all 18 best backbones finite; best val MSE range
  0.9974-1.7422 at 5000 steps. Launched finetuning sweep at 00:41 HKT
  (Y=100 first: 54 new runs + 3 reused baseline; 19 arms = 18 cosine +
  baseline; 282 new runs total, one Y at a time). Constant-lr finetuning still
  deferred.
- **2026-12-21 22-29 HKT**: user selected **lr=1e-3** for the cosine-LR
  pretraining set after checking pilot curves (1e-3 best 5.9421 vs 1e-4 7.0984
  at 1500 steps). Launched the 18 `PT_cos_*` runs at 22:28 HKT (5000 steps,
  CosineAnnealingLR per step T_max=5000 eta_min=1e-5, batch 512, workers 8,
  eval every 400); first four X=100 jobs running. Constant-lr sweep 18/18 DONE;
  finetuning sweep (19 arms: 18 cosine + baseline) planned after cosine
  pretraining completes; constant-lr finetuning deferred.
- **2026-12-21 22-24 HKT**: constant-lr pretraining sweep COMPLETE: all 18/18
  runs DONE (0 failed), all 18 best backbones finite; best val MSE range
  0.4448-0.6348 (X20 tau2 final best 0.5601/0.4608). Cosine pilots DONE:
  lr=1e-3 best 5.9421 @1500, lr=1e-4 best 7.0984 @1500; uploaded to wandb
  `trajcast_pretrain` runs `pikaf6ya` (pilot_cos_lr1e-3) and `7jd32kv8`
  (pilot_cos_lr1e-4). PAUSED awaiting user starting-lr selection before
  launching the 18 PT_cos_* runs; 19-arm cosine+baseline finetuning planned.
- **2026-12-21 22-20 HKT**: per user instruction, finetuning of the 18
  non-cosine (constant-lr) pretrained arms is deferred for now. Immediate
  finetuning sweep = 19 arms (18 cosine-lr + baseline) x 5 Y x 3 seeds = 285
  runs (3 baseline Y=100 reused; 282 new). Constant-lr pretraining remains
  complete/recorded; cosine pretraining sweep is launched next.
- **2026-12-21 22-15 HKT**: constant-lr pretraining 16/18 DONE (all X=100/X=60
  and X20 tau0/tau1; best val MSE 0.445-0.635), `PT_X20_tau2_vs0.1` and
  `PT_X20_tau2_vs0.5` running at step 2000/4000 (best val 0.840 / 0.685).
  Cosine-lr pilots running for starting lr 1e-3 and 1e-4 (1500 steps, T_max=5000,
  eta_min=1e-5); 3e-4 pilot stopped per user clarification (only 1e-3 and 1e-4
  candidates; 5000 optimizer steps). 18 `PT_cos_*` runs queued; 552 new
  finetuning runs (plus 3 reused baseline Y=100 seeds) planned, 37 arms x 5 Y x
  3 seeds, one Y at a time. No failed pretraining runs; occasional huge
  training-batch losses observed while validation stayed finite and best
  checkpoints improved.

## Experiment registry (finished / running / to do)

Updated 2026-12-22 08-33 HKT.

### Benchmarks, pilots and smoke runs

| exp / record | kind | settings | status | key result |
|---|---|---|---|---|
| `bench_pretrain_util_w0.json` | GPU-util benchmark | bs 128/256/512/1024, workers 0 | FINISHED | bs512 0.371 s, util 84.5/97%; bs1024 0.686 s, 86.2/100% |
| `bench_pretrain_util_w4.json` | GPU-util benchmark | bs 128..1024, workers 4 + pin | FINISHED | bs512 0.344 s, util 92.1/96.5% |
| `bench_pretrain_util_bs512_w8.json` | GPU-util benchmark | bs512, workers 8 + pin | FINISHED | 0.332 s/step, 96.2/100% util, 20.0 GB |
| `pilot_lr1e-3` | lr pilot (300 steps) | lr=1e-3, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 6.5306 @300 |
| `pilot_lr3e-3` | lr pilot (300 steps) | lr=3e-3, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 6.0323 @300 |
| `pilot_lr6e-3` | lr pilot (300 steps) | lr=6e-3, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 6.0072 @300 |
| `pilot_lr1p2e-2` | lr pilot (300 steps) | lr=1.2e-2, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 6.0657 @200 |
| `pilot2_lr3e-3` | lr pilot (600 steps) | lr=3e-3, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 5.9924 @600 |
| `pilot2_lr6e-3` | lr pilot (600 steps) | lr=6e-3, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 6.1124 @400 |
| `pilot2_lr1e-2` | lr pilot (600 steps) | lr=1e-2, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 5.8156 @600 |
| `pilot3_lr3e-3` | lr pilot (1200 steps) | lr=3e-3, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 5.8579 @1200 |
| `pilot3_lr1e-2` | lr pilot (1200 steps) | lr=1e-2, bs512, X=100 tau=1 vs=0.1, wandb off | DONE | best val 1.4365 @1200 |
| `pilot_cos_lr1e-3` | cosine lr pilot | lr=1e-3, bs512, X=100 tau=1 vs=0.1, cosine T_max=5000 eta_min=1e-5 1500 steps; uploaded wandb run `pikaf6ya` | DONE | best val 5.9421 @1500 |
| `pilot_cos_lr1e-4` | cosine lr pilot | lr=1e-4, bs512, X=100 tau=1 vs=0.1, cosine T_max=5000 eta_min=1e-5 1500 steps; uploaded wandb run `7jd32kv8` | DONE | best val 7.0984 @1500 |
| `pilot_cos_lr3e-4` | cosine lr pilot | lr=3e-4, bs512, X=100 tau=1 vs=0.1, cosine T_max=5000 1500 steps | STOPPED 22:13 | stopped at step 400 (superseded; not in requested lr set) |
| `smoke_pretrain_20261221` | E2E smoke pretraining | X=20 tau=1 vs=0.1 20 steps bs64 | DONE | best_backbone + metrics.json written |
| `smoke_ft_Y20_s100` | E2E smoke finetune | Y=20 1 epoch pretrained ckpt | FAIL | import path pointed at ../trajcast; fixed via PYTHONPATH (email import-path-mismatch) |
| `smoke_ft_Y20_s100_v2` | E2E smoke finetune+eval | Y=20 1 epoch pretrained ckpt | DONE | ADE 0.21008 FDE 0.25242 nan=0/1000 |

### Pretraining — constant LR (18 runs, 4000 steps, lr 1e-2)

| arm | exp name | status | best val MSE @ step |
|---|---|---|---|
| X100_tau0_vs0p1 | `PT_X100_tau0_vs0p1` | DONE | 0.4922 @4000 |
| X100_tau0_vs0p5 | `PT_X100_tau0_vs0p5` | DONE | 0.4510 @4000 |
| X100_tau1_vs0p1 | `PT_X100_tau1_vs0p1` | DONE | 0.4997 @4000 |
| X100_tau1_vs0p5 | `PT_X100_tau1_vs0p5` | DONE | 0.4448 @4000 |
| X100_tau2_vs0p1 | `PT_X100_tau2_vs0p1` | DONE | 0.4900 @3600 |
| X100_tau2_vs0p5 | `PT_X100_tau2_vs0p5` | DONE | 0.4642 @4000 |
| X20_tau0_vs0p1 | `PT_X20_tau0_vs0p1` | DONE | 0.5051 @4000 |
| X20_tau0_vs0p5 | `PT_X20_tau0_vs0p5` | DONE | 0.4872 @4000 |
| X20_tau1_vs0p1 | `PT_X20_tau1_vs0p1` | DONE | 0.5987 @3600 |
| X20_tau1_vs0p5 | `PT_X20_tau1_vs0p5` | DONE | 0.4894 @3600 |
| X20_tau2_vs0p1 | `PT_X20_tau2_vs0p1` | DONE | 0.5601 @4000 |
| X20_tau2_vs0p5 | `PT_X20_tau2_vs0p5` | DONE | 0.4608 @4000 |
| X60_tau0_vs0p1 | `PT_X60_tau0_vs0p1` | DONE | 0.5182 @4000 |
| X60_tau0_vs0p5 | `PT_X60_tau0_vs0p5` | DONE | 0.5366 @3600 |
| X60_tau1_vs0p1 | `PT_X60_tau1_vs0p1` | DONE | 0.4706 @4000 |
| X60_tau1_vs0p5 | `PT_X60_tau1_vs0p5` | DONE | 0.4950 @4000 |
| X60_tau2_vs0p1 | `PT_X60_tau2_vs0p1` | DONE | 0.6348 @3200 |
| X60_tau2_vs0p5 | `PT_X60_tau2_vs0p5` | DONE | 0.5010 @3200 |

### Pretraining — cosine LR (18 runs, 5000 steps, lr 1e-3, all DONE)

Fixed: CosineAnnealingLR per optimizer step, T_max=5000, eta_min=1e-5, base lr=1e-3 (selected from 1e-3/1e-4 pilots), batch 512, workers 8, pin_memory, eval every 400, seed 100.

| arm | exp name | status | note |
|---|---|---|---|
| cos_X100_tau0_vs0p1 | `PT_cos_X100_tau0_vs0p1` | DONE | 1.4400 @5000 |
| cos_X100_tau0_vs0p5 | `PT_cos_X100_tau0_vs0p5` | DONE | 1.1146 @5000 |
| cos_X100_tau1_vs0p1 | `PT_cos_X100_tau1_vs0p1` | DONE | 1.4311 @5000 |
| cos_X100_tau1_vs0p5 | `PT_cos_X100_tau1_vs0p5` | DONE | 1.1844 @5000 |
| cos_X100_tau2_vs0p1 | `PT_cos_X100_tau2_vs0p1` | DONE | 1.2627 @5000 |
| cos_X100_tau2_vs0p5 | `PT_cos_X100_tau2_vs0p5` | DONE | 0.9974 @5000 |
| cos_X60_tau0_vs0p1 | `PT_cos_X60_tau0_vs0p1` | DONE | 1.1296 @5000 |
| cos_X60_tau0_vs0p5 | `PT_cos_X60_tau0_vs0p5` | DONE | 1.1892 @5000 |
| cos_X60_tau1_vs0p1 | `PT_cos_X60_tau1_vs0p1` | DONE | 1.7318 @5000 |
| cos_X60_tau1_vs0p5 | `PT_cos_X60_tau1_vs0p5` | DONE | 1.2383 @5000 |
| cos_X60_tau2_vs0p1 | `PT_cos_X60_tau2_vs0p1` | DONE | 1.1542 @5000 |
| cos_X60_tau2_vs0p5 | `PT_cos_X60_tau2_vs0p5` | DONE | 1.7072 @5000 |
| cos_X20_tau0_vs0p1 | `PT_cos_X20_tau0_vs0p1` | DONE | 1.5915 @5000 |
| cos_X20_tau0_vs0p5 | `PT_cos_X20_tau0_vs0p5` | DONE | 1.1007 @5000 |
| cos_X20_tau1_vs0p1 | `PT_cos_X20_tau1_vs0p1` | DONE | 1.2490 @5000 |
| cos_X20_tau1_vs0p5 | `PT_cos_X20_tau1_vs0p5` | DONE | 1.1979 @5000 |
| cos_X20_tau2_vs0p1 | `PT_cos_X20_tau2_vs0p1` | DONE | 1.3537 @5000 |
| cos_X20_tau2_vs0p5 | `PT_cos_X20_tau2_vs0p5` | DONE | 1.7422 @5000 |

### Finetuning — finished / reused runs

| exp name | arm | Y | seed | status | ADE | FDE | note |
|---|---|---|---|---|---|---|---|
| `R2_bs128_lr3e-3_s100` | base | 100 | 100 | DONE (reused) | 0.0580 | 0.0880 | existing reproduction run |
| `R2_bs128_lr3e-3_s101` | base | 100 | 101 | DONE (reused) | 0.0614 | 0.0920 | existing reproduction run |
| `R2_bs128_lr3e-3_s102` | base | 100 | 102 | DONE (reused) | 0.0602 | 0.0912 | existing reproduction run |

### Finetuning — planned/running runs (282 new; one Y at a time; Y=100/80/60/40 done, Y=20 running)

Immediate sweep uses 19 arms (18 cosine-lr pretrained + baseline) x 3 seeds per Y; baseline Y=100 seeds reuse the finished runs above. `--pretrained-ckpt` column gives the best-backbone path for pretrained arms (none for baseline).

#### Y=100% (19 arms)

| arm | pretrained checkpoint | exp names (seeds 100,101,102) | status |
|---|---|---|---|
| base | - | `R2_bs128_lr3e-3_s100/101/102` | DONE (reused) |
| cos_X100_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p1/best_backbone.pt` | `ft_cos_X100_tau0_vs0p1_Y100_s100/101/102` | DONE |
| cos_X100_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p5/best_backbone.pt` | `ft_cos_X100_tau0_vs0p5_Y100_s100/101/102` | DONE |
| cos_X100_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p1/best_backbone.pt` | `ft_cos_X100_tau1_vs0p1_Y100_s100/101/102` | DONE |
| cos_X100_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p5/best_backbone.pt` | `ft_cos_X100_tau1_vs0p5_Y100_s100/101/102` | DONE |
| cos_X100_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p1/best_backbone.pt` | `ft_cos_X100_tau2_vs0p1_Y100_s100/101/102` | DONE |
| cos_X100_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p5/best_backbone.pt` | `ft_cos_X100_tau2_vs0p5_Y100_s100/101/102` | DONE |
| cos_X60_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p1/best_backbone.pt` | `ft_cos_X60_tau0_vs0p1_Y100_s100/101/102` | DONE |
| cos_X60_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p5/best_backbone.pt` | `ft_cos_X60_tau0_vs0p5_Y100_s100/101/102` | DONE |
| cos_X60_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p1/best_backbone.pt` | `ft_cos_X60_tau1_vs0p1_Y100_s100/101/102` | DONE |
| cos_X60_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p5/best_backbone.pt` | `ft_cos_X60_tau1_vs0p5_Y100_s100/101/102` | DONE |
| cos_X60_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p1/best_backbone.pt` | `ft_cos_X60_tau2_vs0p1_Y100_s100/101/102` | DONE |
| cos_X60_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p5/best_backbone.pt` | `ft_cos_X60_tau2_vs0p5_Y100_s100/101/102` | DONE |
| cos_X20_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p1/best_backbone.pt` | `ft_cos_X20_tau0_vs0p1_Y100_s100/101/102` | DONE |
| cos_X20_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p5/best_backbone.pt` | `ft_cos_X20_tau0_vs0p5_Y100_s100/101/102` | DONE |
| cos_X20_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p1/best_backbone.pt` | `ft_cos_X20_tau1_vs0p1_Y100_s100/101/102` | DONE |
| cos_X20_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p5/best_backbone.pt` | `ft_cos_X20_tau1_vs0p5_Y100_s100/101/102` | DONE |
| cos_X20_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p1/best_backbone.pt` | `ft_cos_X20_tau2_vs0p1_Y100_s100/101/102` | DONE |
| cos_X20_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p5/best_backbone.pt` | `ft_cos_X20_tau2_vs0p5_Y100_s100/101/102` | DONE |

#### Y=80% (19 arms)

| arm | pretrained checkpoint | exp names (seeds 100,101,102) | status |
|---|---|---|---|
| base | - | `ft_base_Y80_s100/101/102` | DONE |
| cos_X100_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p1/best_backbone.pt` | `ft_cos_X100_tau0_vs0p1_Y80_s100/101/102` | DONE |
| cos_X100_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p5/best_backbone.pt` | `ft_cos_X100_tau0_vs0p5_Y80_s100/101/102` | DONE |
| cos_X100_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p1/best_backbone.pt` | `ft_cos_X100_tau1_vs0p1_Y80_s100/101/102` | DONE |
| cos_X100_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p5/best_backbone.pt` | `ft_cos_X100_tau1_vs0p5_Y80_s100/101/102` | DONE |
| cos_X100_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p1/best_backbone.pt` | `ft_cos_X100_tau2_vs0p1_Y80_s100/101/102` | DONE |
| cos_X100_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p5/best_backbone.pt` | `ft_cos_X100_tau2_vs0p5_Y80_s100/101/102` | DONE |
| cos_X60_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p1/best_backbone.pt` | `ft_cos_X60_tau0_vs0p1_Y80_s100/101/102` | DONE |
| cos_X60_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p5/best_backbone.pt` | `ft_cos_X60_tau0_vs0p5_Y80_s100/101/102` | DONE |
| cos_X60_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p1/best_backbone.pt` | `ft_cos_X60_tau1_vs0p1_Y80_s100/101/102` | DONE |
| cos_X60_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p5/best_backbone.pt` | `ft_cos_X60_tau1_vs0p5_Y80_s100/101/102` | DONE |
| cos_X60_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p1/best_backbone.pt` | `ft_cos_X60_tau2_vs0p1_Y80_s100/101/102` | DONE |
| cos_X60_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p5/best_backbone.pt` | `ft_cos_X60_tau2_vs0p5_Y80_s100/101/102` | DONE |
| cos_X20_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p1/best_backbone.pt` | `ft_cos_X20_tau0_vs0p1_Y80_s100/101/102` | DONE |
| cos_X20_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p5/best_backbone.pt` | `ft_cos_X20_tau0_vs0p5_Y80_s100/101/102` | DONE |
| cos_X20_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p1/best_backbone.pt` | `ft_cos_X20_tau1_vs0p1_Y80_s100/101/102` | DONE |
| cos_X20_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p5/best_backbone.pt` | `ft_cos_X20_tau1_vs0p5_Y80_s100/101/102` | DONE |
| cos_X20_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p1/best_backbone.pt` | `ft_cos_X20_tau2_vs0p1_Y80_s100/101/102` | DONE |
| cos_X20_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p5/best_backbone.pt` | `ft_cos_X20_tau2_vs0p5_Y80_s100/101/102` | DONE |

#### Y=60% (19 arms)

| arm | pretrained checkpoint | exp names (seeds 100,101,102) | status |
|---|---|---|---|
| base | - | `ft_base_Y60_s100/101/102` | DONE |
| cos_X100_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p1/best_backbone.pt` | `ft_cos_X100_tau0_vs0p1_Y60_s100/101/102` | DONE |
| cos_X100_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p5/best_backbone.pt` | `ft_cos_X100_tau0_vs0p5_Y60_s100/101/102` | DONE |
| cos_X100_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p1/best_backbone.pt` | `ft_cos_X100_tau1_vs0p1_Y60_s100/101/102` | DONE |
| cos_X100_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p5/best_backbone.pt` | `ft_cos_X100_tau1_vs0p5_Y60_s100/101/102` | DONE |
| cos_X100_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p1/best_backbone.pt` | `ft_cos_X100_tau2_vs0p1_Y60_s100/101/102` | DONE |
| cos_X100_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p5/best_backbone.pt` | `ft_cos_X100_tau2_vs0p5_Y60_s100/101/102` | DONE |
| cos_X60_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p1/best_backbone.pt` | `ft_cos_X60_tau0_vs0p1_Y60_s100/101/102` | DONE |
| cos_X60_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p5/best_backbone.pt` | `ft_cos_X60_tau0_vs0p5_Y60_s100/101/102` | DONE |
| cos_X60_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p1/best_backbone.pt` | `ft_cos_X60_tau1_vs0p1_Y60_s100/101/102` | DONE |
| cos_X60_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p5/best_backbone.pt` | `ft_cos_X60_tau1_vs0p5_Y60_s100/101/102` | DONE |
| cos_X60_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p1/best_backbone.pt` | `ft_cos_X60_tau2_vs0p1_Y60_s100/101/102` | DONE |
| cos_X60_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p5/best_backbone.pt` | `ft_cos_X60_tau2_vs0p5_Y60_s100/101/102` | DONE |
| cos_X20_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p1/best_backbone.pt` | `ft_cos_X20_tau0_vs0p1_Y60_s100/101/102` | DONE |
| cos_X20_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p5/best_backbone.pt` | `ft_cos_X20_tau0_vs0p5_Y60_s100/101/102` | DONE |
| cos_X20_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p1/best_backbone.pt` | `ft_cos_X20_tau1_vs0p1_Y60_s100/101/102` | DONE |
| cos_X20_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p5/best_backbone.pt` | `ft_cos_X20_tau1_vs0p5_Y60_s100/101/102` | DONE |
| cos_X20_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p1/best_backbone.pt` | `ft_cos_X20_tau2_vs0p1_Y60_s100/101/102` | DONE |
| cos_X20_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p5/best_backbone.pt` | `ft_cos_X20_tau2_vs0p5_Y60_s100/101/102` | DONE |

#### Y=40% (19 arms)

| arm | pretrained checkpoint | exp names (seeds 100,101,102) | status |
|---|---|---|---|
| base | - | `ft_base_Y40_s100/101/102` | DONE |
| cos_X100_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p1/best_backbone.pt` | `ft_cos_X100_tau0_vs0p1_Y40_s100/101/102` | DONE |
| cos_X100_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p5/best_backbone.pt` | `ft_cos_X100_tau0_vs0p5_Y40_s100/101/102` | DONE |
| cos_X100_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p1/best_backbone.pt` | `ft_cos_X100_tau1_vs0p1_Y40_s100/101/102` | DONE |
| cos_X100_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p5/best_backbone.pt` | `ft_cos_X100_tau1_vs0p5_Y40_s100/101/102` | DONE |
| cos_X100_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p1/best_backbone.pt` | `ft_cos_X100_tau2_vs0p1_Y40_s100/101/102` | DONE |
| cos_X100_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p5/best_backbone.pt` | `ft_cos_X100_tau2_vs0p5_Y40_s100/101/102` | DONE |
| cos_X60_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p1/best_backbone.pt` | `ft_cos_X60_tau0_vs0p1_Y40_s100/101/102` | DONE |
| cos_X60_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p5/best_backbone.pt` | `ft_cos_X60_tau0_vs0p5_Y40_s100/101/102` | DONE |
| cos_X60_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p1/best_backbone.pt` | `ft_cos_X60_tau1_vs0p1_Y40_s100/101/102` | DONE |
| cos_X60_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p5/best_backbone.pt` | `ft_cos_X60_tau1_vs0p5_Y40_s100/101/102` | DONE |
| cos_X60_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p1/best_backbone.pt` | `ft_cos_X60_tau2_vs0p1_Y40_s100/101/102` | DONE |
| cos_X60_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p5/best_backbone.pt` | `ft_cos_X60_tau2_vs0p5_Y40_s100/101/102` | DONE |
| cos_X20_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p1/best_backbone.pt` | `ft_cos_X20_tau0_vs0p1_Y40_s100/101/102` | DONE |
| cos_X20_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p5/best_backbone.pt` | `ft_cos_X20_tau0_vs0p5_Y40_s100/101/102` | DONE |
| cos_X20_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p1/best_backbone.pt` | `ft_cos_X20_tau1_vs0p1_Y40_s100/101/102` | DONE |
| cos_X20_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p5/best_backbone.pt` | `ft_cos_X20_tau1_vs0p5_Y40_s100/101/102` | DONE |
| cos_X20_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p1/best_backbone.pt` | `ft_cos_X20_tau2_vs0p1_Y40_s100/101/102` | DONE |
| cos_X20_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p5/best_backbone.pt` | `ft_cos_X20_tau2_vs0p5_Y40_s100/101/102` | DONE |

#### Y=20% (19 arms)

| arm | pretrained checkpoint | exp names (seeds 100,101,102) | status |
|---|---|---|---|
| base | - | `ft_base_Y20_s100/101/102` | PLANNED |
| cos_X100_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p1/best_backbone.pt` | `ft_cos_X100_tau0_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X100_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau0_vs0p5/best_backbone.pt` | `ft_cos_X100_tau0_vs0p5_Y20_s100/101/102` | PLANNED |
| cos_X100_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p1/best_backbone.pt` | `ft_cos_X100_tau1_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X100_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau1_vs0p5/best_backbone.pt` | `ft_cos_X100_tau1_vs0p5_Y20_s100/101/102` | PLANNED |
| cos_X100_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p1/best_backbone.pt` | `ft_cos_X100_tau2_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X100_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X100_tau2_vs0p5/best_backbone.pt` | `ft_cos_X100_tau2_vs0p5_Y20_s100/101/102` | PLANNED |
| cos_X60_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p1/best_backbone.pt` | `ft_cos_X60_tau0_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X60_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau0_vs0p5/best_backbone.pt` | `ft_cos_X60_tau0_vs0p5_Y20_s100/101/102` | PLANNED |
| cos_X60_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p1/best_backbone.pt` | `ft_cos_X60_tau1_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X60_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau1_vs0p5/best_backbone.pt` | `ft_cos_X60_tau1_vs0p5_Y20_s100/101/102` | PLANNED |
| cos_X60_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p1/best_backbone.pt` | `ft_cos_X60_tau2_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X60_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X60_tau2_vs0p5/best_backbone.pt` | `ft_cos_X60_tau2_vs0p5_Y20_s100/101/102` | PLANNED |
| cos_X20_tau0_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p1/best_backbone.pt` | `ft_cos_X20_tau0_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X20_tau0_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau0_vs0p5/best_backbone.pt` | `ft_cos_X20_tau0_vs0p5_Y20_s100/101/102` | PLANNED |
| cos_X20_tau1_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p1/best_backbone.pt` | `ft_cos_X20_tau1_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X20_tau1_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau1_vs0p5/best_backbone.pt` | `ft_cos_X20_tau1_vs0p5_Y20_s100/101/102` | PLANNED |
| cos_X20_tau2_vs0p1 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p1/best_backbone.pt` | `ft_cos_X20_tau2_vs0p1_Y20_s100/101/102` | PLANNED |
| cos_X20_tau2_vs0p5 | `logs/trajcast_pretrain/PT_cos_X20_tau2_vs0p5/best_backbone.pt` | `ft_cos_X20_tau2_vs0p5_Y20_s100/101/102` | PLANNED |

### Finetuning — deferred (constant-lr pretrained arms, 270 runs)

Per user instruction (22-20 HKT), finetuning of these 18 constant-lr pretrained arms is left aside for now (pretraining checkpoints/metrics exist under `logs/trajcast_pretrain/PT_<arm>/`). Each would have `ft_<arm>_Y{Y}_s{seed}` for Y in {100,80,60,40,20}, seeds 100/101/102.

| arm | pretrained checkpoint | status |
|---|---|---|
| X100_tau0_vs0p1 | `logs/trajcast_pretrain/PT_X100_tau0_vs0p1/best_backbone.pt` | DEFERRED |
| X100_tau0_vs0p5 | `logs/trajcast_pretrain/PT_X100_tau0_vs0p5/best_backbone.pt` | DEFERRED |
| X100_tau1_vs0p1 | `logs/trajcast_pretrain/PT_X100_tau1_vs0p1/best_backbone.pt` | DEFERRED |
| X100_tau1_vs0p5 | `logs/trajcast_pretrain/PT_X100_tau1_vs0p5/best_backbone.pt` | DEFERRED |
| X100_tau2_vs0p1 | `logs/trajcast_pretrain/PT_X100_tau2_vs0p1/best_backbone.pt` | DEFERRED |
| X100_tau2_vs0p5 | `logs/trajcast_pretrain/PT_X100_tau2_vs0p5/best_backbone.pt` | DEFERRED |
| X60_tau0_vs0p1 | `logs/trajcast_pretrain/PT_X60_tau0_vs0p1/best_backbone.pt` | DEFERRED |
| X60_tau0_vs0p5 | `logs/trajcast_pretrain/PT_X60_tau0_vs0p5/best_backbone.pt` | DEFERRED |
| X60_tau1_vs0p1 | `logs/trajcast_pretrain/PT_X60_tau1_vs0p1/best_backbone.pt` | DEFERRED |
| X60_tau1_vs0p5 | `logs/trajcast_pretrain/PT_X60_tau1_vs0p5/best_backbone.pt` | DEFERRED |
| X60_tau2_vs0p1 | `logs/trajcast_pretrain/PT_X60_tau2_vs0p1/best_backbone.pt` | DEFERRED |
| X60_tau2_vs0p5 | `logs/trajcast_pretrain/PT_X60_tau2_vs0p5/best_backbone.pt` | DEFERRED |
| X20_tau0_vs0p1 | `logs/trajcast_pretrain/PT_X20_tau0_vs0p1/best_backbone.pt` | DEFERRED |
| X20_tau0_vs0p5 | `logs/trajcast_pretrain/PT_X20_tau0_vs0p5/best_backbone.pt` | DEFERRED |
| X20_tau1_vs0p1 | `logs/trajcast_pretrain/PT_X20_tau1_vs0p1/best_backbone.pt` | DEFERRED |
| X20_tau1_vs0p5 | `logs/trajcast_pretrain/PT_X20_tau1_vs0p5/best_backbone.pt` | DEFERRED |
| X20_tau2_vs0p1 | `logs/trajcast_pretrain/PT_X20_tau2_vs0p1/best_backbone.pt` | DEFERRED |
| X20_tau2_vs0p5 | `logs/trajcast_pretrain/PT_X20_tau2_vs0p5/best_backbone.pt` | DEFERRED |

## Plan

- **Goal**: test whether self-supervised geometry-dynamics-coupling pretraining
  helps TrajCast converge faster with fewer finetuning steps and less finetuning
  data on uracil conditional generation.
- **Pretraining strategy 1**: first X% of the downsampled (5 fs) uracil training
  trajectory, `N_X = round(8026 * X / 100)` frames:
  - X=100 -> 8026 frames, X=60 -> 4816 frames, X=20 -> 1605 frames.
- **Pretraining strategy 2**: no pretraining baseline.
- **Pretraining hyperparameter grid**: full cross product
  `X x tau x v_scale` = `{100, 60, 20} x {0, 1, 2} x {0.1, 0.5}` = 18
  configurations; every config writes `tau` and `v_scale` explicitly (no
  defaults).
- **Cosine-LR repeat (21-54 to 22-24 HKT)**: same 18 configurations with fixed
  cosine schedule `CosineAnnealingLR` stepped per optimizer step, `T_max=5000`,
  `eta_min=1e-5`, no warmup, 5000 optimizer steps; starting lr selected
  **1e-3** from 1e-3/1e-4 pilots; exp names `PT_cos_X...` (18 more pretraining
  runs, 36 total).
- **Finetuning**: first Y% of training clips in time order, Y in
  {100, 80, 60, 40, 20}; R2 recipe fixed (batch 128, lr 3e-3, 100 epochs);
  seeds 100/101/102; one Y finished before moving to the next Y.
- **Required outputs**:
  1. For the same Y, compare finetuning loss curves across pretraining settings
     (hyperparameter sweep and strategy sweep): `figs/val_loss_Y{Y}.png`.
  2. X-axis Y, Y-axis finetuning metric across pretraining settings:
     `figs/finetune_metrics_vs_Y.png` (ADE, FDE, best val loss).
  - Additional: pretraining validation MSE curves/table
    (`figs/pretrain_val_mse.png`) and `figs/results.json`.

## Shared settings (all experiments)

### Data

| item | value |
|---|---|
| molecule | uracil (MD17), `data/md17/md17_uracil.npz`, 12 atoms with H |
| downsampling | every 10 raw 0.5 fs frames -> dt = 5 fs; 13377 downsampled frames |
| train split | first 60% = 8026 downsampled frames (indices 0..8025) |
| val split | 2675 downsampled frames; prepared validation windows cover frames 0..2578 |
| test | 1000 windows of 30 frames (`test_uracil.pt`) |
| pretraining data file | `data/md17/trajcast_uracil/pretrain_train.extxyz` (8026 frames, positions + train-split velocities; verified against `train.extxyz` prefix: max pos diff 0.0, max vel diff 4.42e-16, T=499.9 K) |
| finetuning data file | `data/md17/trajcast_uracil/train.extxyz` (5028 transitions over unique frames 0..5028) |
| finetuning Y subsets | first `N_Y=5000*Y/100` clips -> `N_Y+28` transitions: 5028/4028/3028/2028/1028 (frames 0..N_Y+27), via `AtomicGraphDataset(subset_size=N_Y+28)` |
| pretraining validation | `val.extxyz` (2579 graphs) |
| finetuning validation | `val.extxyz` (2579 transitions) |
| evaluation | 1000 test windows, conditioning frames 0..9, 20-step deterministic rollout from frame 9, ADE/FDE (same as TrajCast reproduction) |

### Model and pretraining

| item | value |
|---|---|
| backbone | `EfficientTrajCastModel` R2 config: hidden 64, 5 MP layers, cutoff 5.0 A, lmax 2, edge/vel MLP 3x64 SiLU, `conserve_ang_mom: true`, `o3_backend: e3nn`, `units: real`, `net_lin_mom/net_ang_mom = 0` |
| geometry head | `GeometryPretrainingModel`: `head_channels 64`, `head_hidden_channels 64`, `activation silu`, `pseudo_timestep 1.0`, signals `edge_vector`, `edge_length`, `three_body_angle` weight 1 |
| pretraining optimizer | constant-lr set: Adam amsgrad lr=1e-2, 4000 steps, no scheduler; cosine-lr repeat: Adam amsgrad initial lr=1e-3, CosineAnnealingLR per step `T_max=5000`, `eta_min=1e-5`, 5000 steps; batch 512, workers 8, pin_memory, max_grad_norm 1.0, eval every 400, seed 100, best val-MSE backbone saved, per-signal train/val MSE logged |
| transfer | `logs/trajcast_pretrain/PT_<arm>/best_backbone.pt` loaded by finetuning `Trainer` via `training.pretrained_ckpt`, skipping `rms_targets`, `mean_targets`, `avg_num_neighbors` and `_conservation.*` buffers |

### Finetuning

| item | value |
|---|---|
| recipe | R2: `EfficientTrajCastModel`, batch 128, lr 3e-3, Adam amsgrad, max_grad_norm 0.5, scheduler none, 100 epochs, MSE on displacements + update velocities, val batch 1024 every epoch, best checkpoint by val loss |
| arms | immediate sweep: 18 cosine-lr pretrained arms `cos_X{X}_tau{T}_vs{V}` + baseline `base` (no pretraining) = 19 arms; 18 constant-lr arms deferred |
| seeds | 100, 101, 102 |
| exp names | `logs/trajcast_md17/ft_{arm}_Y{Y}_s{seed}/`; baseline Y=100 seeds reuse `R2_bs128_lr3e-3_s{100,101,102}` |
| wandb | entity `mr_spongebob`; pretraining project `trajcast_pretrain`, finetuning project `trajcast_md17` (run name = exp name) |

### Grids

Full lists and statuses of all 18 constant-lr pretraining runs, 18 cosine-lr
pretraining runs, 282 planned cosine+baseline finetuning runs (plus 3 reused
baseline runs), and 270 deferred constant-lr finetuning runs are in the
**Experiment registry** at the top of this report.

### Phase A (GPU-utilization tuning)

`bench_pretrain_util.py` (GPU0 H200, R2 backbone + all geometry heads, explicit
tau=1, v_scale=0.1, X=100 dataset; 4 warmup + 10 timed steps; nvidia-smi sampled
every 0.2 s):

| batch | loader | step s | samples/s | peak GB | util mean/median % |
|---|---|---|---|---|---|
| 128 | workers 0 | 0.217 | 589 | 5.19 | 47.9 / 51 |
| 256 | workers 0 | 0.243 | 1053 | 10.08 | 66.6 / 73 |
| 512 | workers 0 | 0.371 | 1380 | 20.01 | 84.5 / 97 |
| 1024 | workers 0 | 0.686 | 1493 | 39.86 | 86.2 / 100 |
| 128 | workers 4 + pin | 0.214 | 599 | 5.19 | 52.0 / 50.5 |
| 256 | workers 4 + pin | 0.233 | 1097 | 10.08 | 80.3 / 75 |
| 512 | workers 4 + pin | 0.344 | 1486 | 20.02 | 92.1 / 96.5 |
| 1024 | workers 4 + pin | 0.674 | 1520 | 39.85 | 88.6 / 100 |
| **512** | **workers 8 + pin** | **0.332** | **1541** | **20.02** | **96.2 / 100** |

Selected pretraining setting: batch 512, `num_workers 8`, `pin_memory true`
(96.2% mean / 100% median GPU utilization, 20 GB memory; bs1024 has the same
sample throughput at ~2x time per fixed optimizer step). Learning-rate pilots at
batch 512 (X=100, tau=1, v_scale=0.1, wandb disabled):

| lr | 300-step val | 600-step val | 900-step val | 1200-step val |
|---|---|---|---|---|
| 1e-3 | 6.531 | - | - | - |
| 3e-3 | 6.032 | 5.981 | 5.958 | 5.858 |
| 6e-3 | 6.007 | 6.261 | - | - |
| **1e-2** | **6.087** | **5.989** | **3.478** | **1.436** |
| 1.2e-2 | 6.181 | - | - | - |

Selected pretraining optimizer setting: **lr 1e-2** (fastest val-MSE drop at
bs512; 1200-step val 1.4365 vs 5.8579 for lr 3e-3), Adam amsgrad, max_grad_norm
1.0, fixed 4000 steps, eval every 400 steps (val batch 512), log every 100,
seed 100, per-signal train/val MSE logged.

## Results

### Finetuning results — Y=100% (57 runs: 54 new + 3 reused baseline)

| arm | ADE mean±std | FDE mean±std | best val loss mean |
|---|---|---|---|
| cos_X100_tau2_vs0p5 | 0.05381 ± 0.00062 | 0.08267 ± 0.00123 | 0.02070 |
| cos_X60_tau0_vs0p1 | 0.05637 ± 0.00046 | 0.08619 ± 0.00136 | 0.02217 |
| cos_X60_tau0_vs0p5 | 0.05683 ± 0.00108 | 0.08998 ± 0.00316 | 0.01871 |
| cos_X100_tau1_vs0p5 | 0.05775 ± 0.00145 | 0.08835 ± 0.00220 | 0.02175 |
| cos_X20_tau2_vs0p1 | 0.05792 ± 0.00062 | 0.08833 ± 0.00158 | 0.02271 |
| cos_X60_tau2_vs0p5 | 0.05912 ± 0.00202 | 0.09190 ± 0.00362 | 0.02104 |
| cos_X100_tau2_vs0p1 | 0.05928 ± 0.00273 | 0.09040 ± 0.00492 | 0.02183 |
| base | 0.05985 ± 0.00173 | 0.09038 ± 0.00213 | 0.02381 |
| cos_X100_tau0_vs0p5 | 0.06147 ± 0.00137 | 0.09458 ± 0.00196 | 0.02119 |
| cos_X20_tau1_vs0p5 | 0.06228 ± 0.00134 | 0.09556 ± 0.00327 | 0.02281 |
| cos_X20_tau0_vs0p1 | 0.06245 ± 0.00074 | 0.09443 ± 0.00230 | 0.02231 |
| cos_X60_tau1_vs0p5 | 0.06414 ± 0.00159 | 0.09946 ± 0.00284 | 0.02248 |
| cos_X60_tau2_vs0p1 | 0.06426 ± 0.00128 | 0.09849 ± 0.00373 | 0.02186 |
| cos_X100_tau0_vs0p1 | 0.06454 ± 0.00241 | 0.09979 ± 0.00506 | 0.02266 |
| cos_X100_tau1_vs0p1 | 0.06464 ± 0.00154 | 0.10072 ± 0.00271 | 0.02156 |
| cos_X20_tau2_vs0p5 | 0.06470 ± 0.00179 | 0.09905 ± 0.00304 | 0.02327 |
| cos_X60_tau1_vs0p1 | 0.06514 ± 0.00069 | 0.09973 ± 0.00055 | 0.02275 |
| cos_X20_tau0_vs0p5 | 0.06533 ± 0.00041 | 0.10049 ± 0.00099 | 0.02388 |
| cos_X20_tau1_vs0p1 | 0.06568 ± 0.00381 | 0.10286 ± 0.00659 | 0.02280 |

(Y=100) Observation: several cosine-pretrained arms beat the no-pretraining baseline at the same full-data budget; best is `cos_X100_tau2_vs0.5` (ADE 0.05381, FDE 0.08267 vs baseline 0.05985 / 0.09038). Remaining Y values are running.

### Finetuning results — Y=80% (57 runs)

| arm | ADE mean±std | FDE mean±std | best val loss mean |
|---|---|---|---|
| cos_X60_tau0_vs0p5 | 0.05732 ± 0.00279 | 0.08985 ± 0.00552 | 0.02072 |
| cos_X100_tau2_vs0p5 | 0.05842 ± 0.00158 | 0.08999 ± 0.00301 | 0.02299 |
| cos_X60_tau2_vs0p5 | 0.06075 ± 0.00295 | 0.09403 ± 0.00505 | 0.02357 |
| cos_X100_tau1_vs0p5 | 0.06213 ± 0.00132 | 0.09462 ± 0.00216 | 0.02446 |
| cos_X60_tau0_vs0p1 | 0.06376 ± 0.00233 | 0.09810 ± 0.00417 | 0.02539 |
| cos_X20_tau2_vs0p1 | 0.06382 ± 0.00085 | 0.09708 ± 0.00138 | 0.02627 |
| cos_X100_tau2_vs0p1 | 0.06389 ± 0.00129 | 0.09836 ± 0.00297 | 0.02458 |
| cos_X60_tau1_vs0p5 | 0.06394 ± 0.00155 | 0.09791 ± 0.00264 | 0.02554 |
| cos_X60_tau2_vs0p1 | 0.06501 ± 0.00221 | 0.09815 ± 0.00299 | 0.02473 |
| cos_X100_tau0_vs0p5 | 0.06513 ± 0.00205 | 0.09859 ± 0.00345 | 0.02393 |
| cos_X20_tau1_vs0p5 | 0.06679 ± 0.00168 | 0.10146 ± 0.00419 | 0.02611 |
| cos_X60_tau1_vs0p1 | 0.06688 ± 0.00270 | 0.10170 ± 0.00450 | 0.02599 |
| cos_X20_tau1_vs0p1 | 0.06690 ± 0.00256 | 0.10487 ± 0.00567 | 0.02570 |
| cos_X20_tau0_vs0p1 | 0.06700 ± 0.00232 | 0.10369 ± 0.00520 | 0.02567 |
| cos_X100_tau0_vs0p1 | 0.06729 ± 0.00424 | 0.10336 ± 0.00911 | 0.02617 |
| cos_X100_tau1_vs0p1 | 0.06747 ± 0.00247 | 0.10347 ± 0.00371 | 0.02409 |
| cos_X20_tau0_vs0p5 | 0.06918 ± 0.00076 | 0.10576 ± 0.00096 | 0.02792 |
| base | 0.07037 ± 0.00326 | 0.10582 ± 0.00566 | 0.03228 |
| cos_X20_tau2_vs0p5 | 0.07047 ± 0.00041 | 0.10832 ± 0.00096 | 0.02663 |


### Finetuning results — Y=60% (57 runs)

| arm | ADE mean±std | FDE mean±std | best val loss mean |
|---|---|---|---|
| cos_X60_tau0_vs0p5 | 0.06135 ± 0.00162 | 0.09510 ± 0.00346 | 0.02437 |
| cos_X100_tau2_vs0p5 | 0.06630 ± 0.00102 | 0.10267 ± 0.00218 | 0.02752 |
| cos_X60_tau2_vs0p5 | 0.06860 ± 0.00210 | 0.10735 ± 0.00503 | 0.02787 |
| cos_X100_tau0_vs0p5 | 0.06970 ± 0.00239 | 0.10533 ± 0.00335 | 0.02823 |
| cos_X60_tau2_vs0p1 | 0.07102 ± 0.00347 | 0.10767 ± 0.00675 | 0.02907 |
| cos_X100_tau2_vs0p1 | 0.07118 ± 0.00080 | 0.10795 ± 0.00142 | 0.02924 |
| cos_X20_tau2_vs0p1 | 0.07126 ± 0.00258 | 0.10838 ± 0.00518 | 0.03257 |
| cos_X60_tau0_vs0p1 | 0.07148 ± 0.00203 | 0.10846 ± 0.00424 | 0.03090 |
| cos_X20_tau1_vs0p1 | 0.07180 ± 0.00073 | 0.11109 ± 0.00211 | 0.03057 |
| cos_X20_tau0_vs0p1 | 0.07239 ± 0.00284 | 0.10987 ± 0.00518 | 0.03093 |
| cos_X100_tau1_vs0p5 | 0.07377 ± 0.00212 | 0.11199 ± 0.00390 | 0.03008 |
| cos_X20_tau1_vs0p5 | 0.07429 ± 0.00206 | 0.11256 ± 0.00362 | 0.03229 |
| cos_X100_tau1_vs0p1 | 0.07457 ± 0.00077 | 0.11332 ± 0.00303 | 0.02815 |
| cos_X100_tau0_vs0p1 | 0.07468 ± 0.00253 | 0.11437 ± 0.00558 | 0.03098 |
| cos_X60_tau1_vs0p5 | 0.07564 ± 0.00223 | 0.11700 ± 0.00502 | 0.03060 |
| cos_X20_tau0_vs0p5 | 0.07617 ± 0.00125 | 0.11628 ± 0.00313 | 0.03374 |
| cos_X20_tau2_vs0p5 | 0.07668 ± 0.00170 | 0.11742 ± 0.00372 | 0.03161 |
| cos_X60_tau1_vs0p1 | 0.07807 ± 0.00278 | 0.11887 ± 0.00592 | 0.03050 |
| base | 0.08473 ± 0.00372 | 0.12527 ± 0.00748 | 0.04759 |

### Finetuning results — Y=40% (57 runs)

| arm | ADE mean±std | FDE mean±std | best val loss mean |
|---|---|---|---|
| cos_X60_tau0_vs0p5 | 0.07189 ± 0.00044 | 0.10918 ± 0.00063 | 0.03104 |
| cos_X100_tau2_vs0p5 | 0.07884 ± 0.00156 | 0.11982 ± 0.00188 | 0.03678 |
| cos_X60_tau2_vs0p5 | 0.08012 ± 0.00323 | 0.12375 ± 0.00675 | 0.03643 |
| cos_X100_tau1_vs0p5 | 0.08278 ± 0.00203 | 0.12420 ± 0.00346 | 0.03962 |
| cos_X100_tau1_vs0p1 | 0.08367 ± 0.00477 | 0.12762 ± 0.01052 | 0.03546 |
| cos_X20_tau1_vs0p1 | 0.08367 ± 0.00166 | 0.12728 ± 0.00405 | 0.04093 |
| cos_X60_tau2_vs0p1 | 0.08381 ± 0.00172 | 0.12656 ± 0.00292 | 0.03814 |
| cos_X20_tau0_vs0p1 | 0.08397 ± 0.00204 | 0.12668 ± 0.00386 | 0.04367 |
| cos_X20_tau1_vs0p5 | 0.08406 ± 0.00097 | 0.12514 ± 0.00191 | 0.04463 |
| cos_X100_tau2_vs0p1 | 0.08456 ± 0.00113 | 0.12553 ± 0.00259 | 0.04072 |
| cos_X100_tau0_vs0p5 | 0.08493 ± 0.00266 | 0.12802 ± 0.00460 | 0.03704 |
| cos_X60_tau0_vs0p1 | 0.08508 ± 0.00221 | 0.12715 ± 0.00360 | 0.04331 |
| cos_X60_tau1_vs0p5 | 0.08510 ± 0.00223 | 0.12816 ± 0.00457 | 0.04146 |
| cos_X60_tau1_vs0p1 | 0.08590 ± 0.00233 | 0.12901 ± 0.00483 | 0.03993 |
| cos_X20_tau2_vs0p1 | 0.08603 ± 0.00054 | 0.12822 ± 0.00128 | 0.04719 |
| cos_X100_tau0_vs0p1 | 0.08631 ± 0.00307 | 0.12843 ± 0.00535 | 0.04128 |
| cos_X20_tau2_vs0p5 | 0.08754 ± 0.00222 | 0.13122 ± 0.00482 | 0.04197 |
| cos_X20_tau0_vs0p5 | 0.09097 ± 0.00096 | 0.13751 ± 0.00180 | 0.04837 |
| base | 0.36470 ± 0.44155 | 0.91235 ± 1.29992 | 0.08908 |


**Y=40 baseline caveat**: `ft_base_Y40_s100` had 8/1000 exploded rollout
windows (max coordinate 5173 Å, ADE 0.8745 / FDE 2.4133) despite normal finite
validation loss, inflating the raw baseline mean±std; the other two baseline
seeds are normal (ADE 0.1022/0.1174, FDE 0.1498/0.1739) and no cosine arm had
exploded windows. See `emails/2026-12-22/baseline-y40-explosion.md`.

To be filled as the Y=20 sweep finishes.

## Figures and explanations

To be filled at the end; expected files:
- `figs/val_loss_Y{100,80,60,40,20}.png` (output 1)
- `figs/finetune_metrics_vs_Y.png` (output 2)
- `figs/pretrain_val_mse.png` (additional pretraining metrics)
- `figs/results.json` (all curves/metrics)

<details>
<summary>Details</summary>

### Run bookkeeping

- Pretraining: `logs/trajcast_pretrain/<exp>/` contains `config_input.yaml`,
  `config.yaml`, `train.log`, `logs/log_*.txt`, `wandb/`, `metrics.json`,
  `best_backbone.pt`, `final_model.pt`, `status.txt`.
- Finetuning: `logs/trajcast_md17/<exp>/` contains `config_input.yaml`,
  `config.yaml`, `train.log`, `logs/log_*.txt`, `tb_log/`, `checkpoints/`,
  `model_params.pt`, `wandb/`, `eval.log`, `eval.json`, `status.txt`.
- Analysis: `.agent/2026-12-20/pretrain/plot_results.py` reads these files and
  writes figures + `figs/results.json`.
- Unit test logs: `logs/trajcast_pretrain/prep/tests_focused.log`,
  `logs/trajcast_pretrain/prep/tests_full.log`.

</details>
