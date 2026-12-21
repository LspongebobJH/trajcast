# User Message 21-54
For the current set of experiment, repeat this set with cosine LR scheduler, where its hyperparameter is set rather than swept. You set its hyperparam to suitable values.

# Agent Message 21-55 HKT

I will add a second pretraining set identical to the current 18 configurations but with a fixed cosine LR schedule (not swept), then include those arms in the same Y-ordered finetuning sweep.

| item | value |
|---|---|
| scheduler | `CosineAnnealingLR`, stepped once per optimizer step, no warmup |
| base lr | 1e-2 (same as current constant-lr set) |
| `T_max` | 4000 optimizer steps (matches the fixed training budget) |
| `eta_min` | 1e-5 |
| grid | same 18 `X x tau x v_scale` configurations |
| new exp names | `PT_cos_X{X}_tau{T}_vs{V}` (18 runs) |
| finetuning | all 37 arms (18 constant-lr + 18 cosine + baseline) x 5 Y x 3 seeds, one Y at a time |

Current 18 runs are untouched (12 done, 4 running, 2 queued). The cosine sweep launches as soon as the current sweep finishes (~22:25 HKT). Estimated added cost: ~2 h pretraining and ~14-16 h finetuning wall time on 4 GPUs. If you only want the pretraining stage repeated without finetuning the cosine arms, tell me before the finetuning sweep starts.

## Details

<details>
<summary>Technical details</summary>

- Add `--scheduler {none,cosine}`, `--cosine-tmax` (default 4000), and
  `--cosine-eta-min` (default 1e-5) to `scripts/md17_uracil/train_pretrain.py`.
  For `cosine`, the training config gets:
  - `scheduler: ["CosineAnnealingLR"]`
  - `scheduler_settings: {"CosineAnnealingLR": {"T_max": 4000, "eta_min": 1e-5}}`
  - `chained_scheduler_hp: {"milestones": [1000000000], "per_epoch": false,
    "monitor_lr_scheduler": false}`
  so `CustomChainedScheduler` calls `CosineAnnealingLR.step()` each optimizer
  step in `_train_max_steps`; lr decays from 0.01 to 1e-5 over 4000 steps.
- Add a unit test verifying per-step cosine decay in `max_steps` mode (lr
  decreases after steps and ends near `eta_min`).
- Add `launch_cosine_pretrain_sweep.sh` (same queue/4-GPU workers as the
  constant-lr sweep, with `PT_cos_` exp names and scheduler flags) and extend
  `launch_finetune_sweep.sh`, `plot_results.py`, and `report_tables.py` to
  include the 18 `cos_X...` arms (checkpoint
  `logs/trajcast_pretrain/PT_cos_X.../best_backbone.pt`).

</details>

# User Message 22-05 HKT
lr=1e-2 is too large. for new set of experiments with cosine lr scheduler, tune starting lr between 1e-3 and 1e-4, and raise epochs to 5000. not testing lr=1e-2.

# Agent Message 22-12 HKT

Understood: the cosine-LR set will not use lr=1e-2. I am tuning the starting lr in [1e-4, 1e-3] with short cosine pilots (1e-3 and 3e-4 running on the two free GPUs; 1e-4 next), then I will run the 18 `PT_cos_*` configs with the selected starting lr, fixed `CosineAnnealingLR` `T_max=5000`, `eta_min=1e-5`, and 5000 optimizer steps.

I interpret "ears/epochs to 5000" as 5000 optimizer steps (`max_steps=5000`, matching how the current 18 runs were budgeted at 4000 steps); if you literally meant 5000 full DataLoader epochs, tell me before final launch (that would be ~80k steps for X=100).

## Details

<details>
<summary>Technical details</summary>

- Pilot config: X=100, tau=1, v_scale=0.1, batch 512, workers 8, cosine
  `T_max=5000`, `eta_min=1e-5`, 1500 steps, eval every 300; lr candidates
  `1e-3`, `3e-4` running now, `1e-4` queued on a freed GPU after the X20 tau2
  constant-lr jobs finish (~22:23 HKT). Selected lr = lowest validation MSE at
  the last pilot eval (with finite/stable curves).
- Launch config for the 18 cosine arms: same grid `(X, tau, v_scale)` as the
  constant-lr set, exp names `PT_cos_X{X}_tau{T}_vs{V}`, `steps=5000`,
  `--scheduler cosine --cosine-tmax 5000 --cosine-eta-min 1e-5`, base lr = tuned
  value in [1e-4, 1e-3], eval every 400, log every 100, seed 100.
- Current constant-lr sweep (4000 steps, lr 1e-2) is unaffected: 16/18 done, two
  X20 tau2 jobs running; cosine sweep launches after they finish.
- Finetuning sweep remains 37 arms (18 constant + 18 cosine + baseline) x 5 Y x
  3 seeds, one Y at a time.

</details>

# User Message 22-12

Yes 5000 steps. I mean tune lr at 1e-3 and 1e-4, not between.

# Agent Message 22-14 HKT - unread

Confirmed: 5000 optimizer steps, and the starting-lr candidates are exactly **1e-3** and **1e-4** (no intermediate value). I stopped the 3e-4 pilot (logs left in `logs/trajcast_pretrain/pilot_cos_lr3e-4/`) and started the 1e-4 pilot on the freed GPU; both 1e-3 and 1e-4 pilots are running against `T_max=5000`, `eta_min=1e-5`, X=100, tau=1, v_scale=0.1, 1500 steps. I will pick the lower validation MSE of these two, launch all 18 `PT_cos_*` runs at 5000 steps with that lr, then run the 37-arm finetuning sweep.

## Details

<details>
<summary>Technical details</summary>

- Stopped `pilot_cos_lr3e-4` processes at 22:13 HKT; GPU 3 freed and reused for
  `pilot_cos_lr1e-4` (started 22:13).
- Pilot command: `run_pretrain.sh pilot_cos_lr{1e-3|1e-4} <gpu> 100 1 0.1
  --steps 1500 --batch-size 512 --lr <lr> --scheduler cosine --cosine-tmax 5000
  --cosine-eta-min 1e-5 --eval-every-steps 300 --log-every-steps 100
  --val-batch-size 512 --wandb-mode disabled`.
- Cosine sweep launch (after both pilots and the constant-lr X20 tau2 jobs
  finish): all 18 `PT_cos_X{X}_tau{T}_vs{V}` configs with selected lr,
  `--steps 5000 --scheduler cosine --cosine-tmax 5000 --cosine-eta-min 1e-5`.

</details>