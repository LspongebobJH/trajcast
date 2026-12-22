Linked progress entry: [progress/2026-12-22.md](../../progress/2026-12-22.md#09-29---baseline-y20-seeds-rollout-explosion)

# Agent Message 09-29 HKT - unread

Y=20 baseline (no-pretraining) seeds show strong rollout instability: seed 100 has 1/1000 exploded window (max coord 33 A, ADE 0.2316) and seed 102 has 9/1000 exploded windows with extreme coordinates (max ~2.0e13 A, finite ADE 1.18e9); seed 101 is normal (ADE 0.2405 / FDE 0.3756, 0 exploded). All 18 cosine-pretrained arms at Y=20 have 0 NaN and 0 exploded windows (ADE 0.083-0.13). Raw baseline mean±std is dominated by seed 102; reported transparently in exp_report.md with per-seed details.

## Details

<details>
<summary>Technical details</summary>

- `ft_base_Y20_s100`: ADE 0.23162, FDE 0.38973, exploded 1, max_coord 33.19.
- `ft_base_Y20_s101`: ADE 0.24045, FDE 0.37562, exploded 0, max_coord 3.61.
- `ft_base_Y20_s102`: ADE 1.1755e9, FDE 3.918e9, exploded 9, max_coord 2.003e13.
- All 54 cosine-arm Y=20 runs: 0 NaN, 0 exploded; best
  `cos_X60_tau0_vs0.5` ADE 0.08331±0.00292 / FDE 0.12737±0.00529.
- Earlier baseline anomaly: `ft_base_Y40_s100` (8 exploded, max 5173 A), email
  `baseline-y40-explosion.md`.
- Total new finetuning evals: 282; total NaN 0; total exploded windows 18 (all
  in baseline runs: 9+1 at Y=20, 8 at Y=40).

</details>
