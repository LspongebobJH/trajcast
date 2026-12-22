Linked progress entry: [progress/2026-12-22.md](../../progress/2026-12-22.md#08-35---baseline-y40-seed100-rollout-explosion)

# Agent Message 08-35 HKT - unread

Baseline Y=40 seed 100 (`ft_base_Y40_s100`) shows rollout instability at evaluation: 8/1000 test windows are flagged exploded (max coordinate magnitude 5173 Å) and its ADE/FDE are inflated to 0.8745 / 2.4133, although validation loss was normal (0.1109, finite) and no NaNs occurred. The other two baseline seeds are normal (ADE/FDE 0.1022/0.1498 and 0.1174/0.1739). No cosine-pretrained arm had exploded windows at any Y so far.

I am reporting this transparently rather than silently dropping the seed; the Y=40 table includes both the raw baseline mean±std and a note. No rerun/change was made; tell me if you want a baseline Y=40 replacement seed.

## Details

<details>
<summary>Technical details</summary>

- Run: `logs/trajcast_md17/ft_base_Y40_s100/` (100 epochs finished; last
  `val_loss=0.110861`; best checkpoint selected by val loss).
- `eval.json`: `ade_mean=0.87448`, `fde_mean=2.41331`, `nan_windows=0`,
  `exploded_windows=8`, `max_abs_coord_max=5173.1`,
  `finite_windows=1000` (rollout finite but numerically huge in 8 windows).
- Normal baseline Y=40 seeds: `ft_base_Y40_s101` ADE 0.10220 / FDE 0.14981;
  `ft_base_Y40_s102` ADE 0.11741 / FDE 0.17394 (0 exploded).
- Consequence: Y=40 raw baseline mean±std is ADE 0.36470±0.44155, FDE
  0.91235±1.29992, dominated by the 8-window outlier. Best cosine arm
  `cos_X60_tau0_vs0.5` is 0.07189±0.00044 / 0.10918±0.00063.
- All other Y values: Y=100 (54 new evals), Y=80 (57), Y=60 (57) have
  0 NaN and 0 exploded windows.

</details>
