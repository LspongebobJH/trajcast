# User Message 14-40
Add tables to exp_report.md
For all X, Y, table first column are $\tau$, final valid loss, ADE, FDE, first row are $\tau$, 0, 1, 2. For each setting we take the average of three seeds, and the best of v_scale=[0.1, 0,5]. Each cell in this table represent the final valid loss / ADE / FDE when using $\tau$ = 0 / 1 / 2. Each table represent one combination of X and Y. Don't put table in this email.


# Agent Message 14-48 HKT - unread

Added 15 tables to `exp_report.md` under "Best-v_scale tables by X and Y" (one table per X,Y combination). Each table has rows `final valid loss`, `ADE`, and `FDE`, and columns `τ = 0, 1, 2`; each value is the average over seeds 100/101/102 using the better of `v_scale = 0.1` and `0.5` for that metric. As requested, no tables are included in this email.

## Details

<details>
<summary>Technical details</summary>

- Location: `.agent/2026-12-20/pretrain/exp_report.md` → Results → `### Best-v_scale tables by X and Y` → 15 `#### X=..., Y=...%` subsections.
- Values come from `.agent/2026-12-20/pretrain/figs/results.json` cosine-LR arms: mean over seeds 100/101/102; per-metric minimum over `v_scale` in `{0.1, 0.5}`; `final valid loss` = `val_loss_mean[-1]` (epoch-99 validation MSE); ADE/FDE = `ade_mean_mean` / `fde_mean_mean`.
- Note: because "best of v_scale" was applied independently per metric, the minimizing `v_scale` can differ between the three rows of a given τ column. Tell me if you prefer a single `v_scale` selected per (X, Y, τ).

</details>

# User Message 15-21
Try to find any insights when tau=2 is better than tau=0.

# Agent Message 15-23 HKT - unread

When τ=2 beats τ=0, it is mainly at full pretraining data (X=100) and never at X=60. Across the 15 (X, Y) tables, τ=2 has lower ADE and FDE than τ=0 in 7/15 tables (46.7%) and lower final valid loss in 6/15 (40%). At X=100, τ=2 wins ADE/FDE at 4/5 Y values (all except Y=20); at X=60, τ=0 wins all 5; at X=20 the result is mixed (τ=2 wins at Y=100/80/20, loses at Y=60/40). This broadly tracks pretraining quality: at X=100, τ=2 has the lower cosine pretraining val MSE (0.997 vs 1.115 for τ=0), while τ=2 is worse at pretraining for X=60 and X=20, though X=20 still shows some finetuning wins.

## Details

<details>
<summary>Technical details</summary>

- Basis: current `exp_report.md` tables (lower is better; per (X,Y,τ), one v_scale is selected by lower final valid loss between 0.1 and 0.5; all values are means over seeds 100/101/102).
- Overall τ=2 vs τ=0: ADE 7/15 wins, FDE 7/15 wins, final valid loss 6/15 wins. Best-ADE τ distribution: τ=0 in 5/15 tables (all X=60), τ=1 in 3/15, τ=2 in 7/15.
- X=100: τ=2 vs τ=0 ADE deltas (Y=100,80,60,40,20) = -12.5%, -10.3%, -4.9%, -7.2%, +5.6%; FDE deltas = -12.6%, -8.7%, -2.5%, -6.4%, +8.2%; final valid loss deltas = -5.6%, -4.5%, -5.9%, -3.6%, +4.4%. Largest gains at high Y (100/80).
- X=60: τ=0 wins all 3 metrics at all 5 Y values; τ=2 ADE degradations = +4.0%, +6.0%, +11.8%, +11.4%, +4.4% (largest at Y=60/40).
- X=20: τ=2 ADE deltas = -7.3% (Y100), -4.7% (Y80), +5.9% (Y60), +4.3% (Y40), -3.7% (Y20); FDE has the same winner set. Differences are smaller than at X=100/60.
- Pretraining best cosine val MSE: X=100 τ=0 1.1146 vs τ=2 0.9974 (-10.5%); X=60 1.1296 vs 1.1542 (+2.2%); X=20 1.1007 vs 1.3537 (+23.0%). So X=100 finetuning gains align with τ=2 pretraining MSE, while X=20 shows pretraining MSE alone does not determine finetuning ranking.
- Metric agreement: final valid loss and ADE/FDE agree in 12/15 tables. Exceptions: X=20,Y=100/80 have τ=2 better ADE/FDE but slightly worse final valid loss (+0.5%/+0.2%); X=20,Y=40 has τ=2 better final valid loss (-2.0%) but worse ADE/FDE (+4.3%/+3.6%).

</details>
