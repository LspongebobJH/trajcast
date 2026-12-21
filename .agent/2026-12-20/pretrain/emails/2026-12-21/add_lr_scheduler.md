# User Message 21-54
For the current set of experiment, repeat this set with cosine LR scheduler, where its hyperparameter is set rather than swept. You set its hyperparam to suitable values.

# Agent Message 21-55 HKT - unread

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