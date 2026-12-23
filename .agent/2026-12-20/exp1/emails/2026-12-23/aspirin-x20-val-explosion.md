Linked progress entry: [progress/2026-12-23.md](../../progress/2026-12-23.md#15-12---aspirin-x20-val-loss-explosion)

# Agent Message 15-12 HKT - unread

All three aspirin X=20 pretraining arms (v_scale=0.1) finished 5000 steps with
finite weights and decreasing training loss, but their validation loss
exploded late in training (final val 139.9 / 37186.2 / 14.63 for tau=0/1/2 vs
train loss 3.98 / 4.60 / 3.39). Their final models are still finite and will
be kept for the scheduled finetuning sweep; I will watch whether their
finetuning eval produces NaN/exploded rollouts and report.

## Details

<details>
<summary>Technical details</summary>

- Runs: `logs/trajcast_pretrain/PT_cos_aspirin_X20_tau{0,1,2}_vs0p1/`
  (all status DONE, `metrics.json` 13 eval records, `final_model.pt` exists,
  0 non-finite tensors).
- Validation trajectories: all start ~8.0 at step 400 and decrease to ~7.8 by
  step 2800, then diverge: tau1 val 162.2 (step 3200) → 7446 (3600) → 13735
  (4000) → 28234 (4400) → 36420 (4800) → 37186 (5000); tau0 final 139.9;
  tau2 val rose to 14.63. Training loss continued decreasing (e.g. tau1
  7.29 → 4.60), and weights remain finite (no NaN/Inf in final_model.pt).
- Comparison: salicylic X20 arms stayed stable (val 2.2–2.6, train 2.2–2.6);
  aspirin X100/X60 arms have moderate gaps (X60 tau0 val 8.56 vs train 3.92)
  but no explosion.
- Impact: selection for the target figure uses final pretraining training
  loss, so these arms remain eligible; finetuning will show whether the final
  weights are usable or lead to exploded/NaN eval. No action taken besides
  recording this anomaly; all outputs kept on disk.

</details>
