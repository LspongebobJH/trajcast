# User Message 14-40
Add tables to exp_report.md
For all X, Y, table first column are $\tau$, final valid loss, ADE, FDE, first row are $\tau$, 0, 1, 2. For each setting we take the average of three seeds, and the best of v_scale=[0.1, 0,5]. Each cell in this table represent the final valid loss / ADE / FDE when using $\tau$ = 0 / 1 / 2. Each table represent one combination of X and Y. Don't put table in this email.


# Agent Message 14-48 HKT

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

# Agent Message 15-23 HKT

When τ=2 beats τ=0, it is mainly at full pretraining data (X=100) and never at X=60. 
Across the 15 (X, Y) tables, τ=2 has lower ADE and FDE than τ=0 in 7/15 tables (46.7%) and lower final valid loss in 6/15 (40%). 
At X=100, τ=2 wins ADE/FDE at 4/5 Y values (all except Y=20); at X=60, τ=0 wins all 5; at X=20 the result is mixed (τ=2 wins at Y=100/80/20, loses at Y=60/40). This broadly tracks pretraining quality: at X=100, τ=2 has the lower cosine pretraining val MSE (0.997 vs 1.115 for τ=0), while τ=2 is worse at pretraining for X=60 and X=20, though X=20 still shows some finetuning wins.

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

# User Message 15-30
Finetuning performance and pretraining performance has correspondence?

# Agent Message 15-32 HKT

Only a weak correspondence overall, mostly at high finetuning data. Lower pretraining validation MSE tends to give better finetuning ADE/FDE at Y=100/80/60 (Spearman ~0.37-0.44, p ~0.07-0.16 across 18 cosine-pretrained arms), but the relation is weak at Y=40 and essentially absent at Y=20. Pooled across all arm x Y pairs, correlation is negligible. Finetuning validation loss correlates even less with pretraining MSE than rollout ADE/FDE does. The best pretraining arm is still top-2 at Y=100-40 and beats baseline at every Y, but it is only 10th/18 at Y=20; the best finetuning arm ranks 7th/18 in pretraining MSE. So pretraining MSE is a useful but insufficient selector for finetuning performance.

## Details

<details>
<summary>Technical details</summary>

- Scope: 18 cosine-pretrained arms (18 configurations x 3 seeds; constant-lr pretraining arms were not finetuned). Pretraining performance = each arm's best pretraining validation MSE; finetuning performance = 3-seed mean ADE/FDE and best/final validation loss from `figs/results.json`.
- Within each Y, Pearson r / Spearman rho between pretraining MSE and finetuning ADE: Y=100 +0.379/+0.387 (p=0.12/0.11); Y=80 +0.370/+0.373 (p=0.13); Y=60 +0.384/+0.408 (p=0.12/0.09); Y=40 +0.159/+0.207 (p=0.53/0.41); Y=20 -0.011/+0.007 (p=0.97/0.98). FDE correlations are similar (Y=100 +0.347, Y=80 +0.408, Y=60 +0.432, Y=40 +0.197, Y=20 +0.036).
- Across all 90 (arm, Y) pairs: ADE r=+0.069, rho=+0.098; FDE r=+0.081, rho=+0.106. Within each X group pooled across Y: r is between -0.04 and +0.16 for ADE/FDE.
- Finetuning validation-loss correlations with pretraining MSE are weaker: within Y Pearson r for best val loss = 0.23, 0.22, 0.12, 0.01, -0.07 for Y=100/80/60/40/20; final val loss r = 0.13, 0.22, 0.11, 0.02, -0.05.
- Per-signal pretraining MSE does not give a stronger predictor: edge_vector MSE roughly tracks total MSE (r ~0.37-0.41 at Y=60-100); edge_length (r 0.08-0.26) and three-body angle (r 0.06-0.25) correlations are weak. Across arms, pretraining signal losses do not identify the best finetuning arm better than total MSE.
- Selection check: best-pretrain arm `cos_X100_tau2_vs0p5` (pretrain val MSE 0.9974) has ADE rank 1 at Y=100, rank 2 at Y=80/60/40, and rank 10/18 at Y=20. Best-ADE arm at Y=80-20 is `cos_X60_tau0_vs0p5`, which ranks 7th/18 in pretraining MSE. Top-3 overlap between pretraining-MSE ranking and ADE ranking is 1/3 at Y=100-40 and 0/3 at Y=20. The best-pretrain arm still beats baseline ADE at every Y (-10.1% at Y100 to -59.6% at Y20 vs valid baseline), but trails the best finetuning arm by 1.9%, 8.1%, 9.7%, 16.5% at Y=80/60/40/20.
- Group means show the same lack of monotonicity: mean pretraining MSE is lowest at X=100 (1.238) vs X=60 (1.358) and X=20 (1.373), while mean finetuning ADE is slightly best at X=60 for Y=80-20. By tau, tau=0 has the lowest mean pretraining MSE (1.261 vs 1.339/1.370 for tau=1/2), but tau=2 has slightly lower mean ADE at most Y.

</details>

# User Message 15-50
draw figures: for each table, draw the validation loss curve, with X as the step and Y the valid loss, and each curve correspond to tau=0 / 1 /2 under a combination of X and Y. Y using log-scale. The figure legends add ADE metric.

# Agent Message 15-54 HKT

Added 15 validation-loss figures, one per (X, Y) table, in `figs/val_loss_table_X{X}_Y{Y}.png`. Each plots the 3-seed mean finetuning validation loss versus optimizer steps with log-scale y-axis for τ=0, 1, 2, using the v_scale selected per τ for that table; each legend also lists that curve's ADE and selected v_scale.

## Details

<details>
<summary>Technical details</summary>

- Files: `.agent/2026-12-20/pretrain/figs/val_loss_table_X{100,60,20}_Y{100,80,60,40,20}.png` (15 figures).
- Curves: 3-seed mean validation loss (`val_loss_mean`) vs finetuning optimizer steps (`steps` from `figs/results.json`); y-axis is log-scale.
- For each (X, Y, τ), the curve uses the same arm selected for the report table: lower final validation loss between v_scale = 0.1 and 0.5. Legend format: `τ=<τ> (v_scale=<vs>, ADE=<mean ADE>)`, where ADE is the table's 3-seed mean ADE for that arm.
- Script: `.agent/2026-12-20/pretrain/plot_table_val_loss.py`; also documented in `exp_report.md` Figures section. Baseline is not included in these per-table τ comparison figures.

</details>

# User Message 22-29 HKT
Based on figure .agent/2026-12-20/pretrain/figs/finetune_metrics_vs_Y_cosine_no_baseline_best_ade_vscale.png, add one more figure: for each figure, there are two curves spanning different tau. Each point correspond to one X-Y-tau-metric, where metric can be best validation loss, ADE and FDE. we previously view v_scale as hyperparameter and picking the one with best validation loss. Now, we also view tau as a hyperparameter, and pick the one with best pretraining final-epoch loss. Then each point is X-Y-metric. We only draw first three rows, each figure has only two curves, one is our method and another one is baseline black curve. Y-axis is log. curve legend must show selected v_scale and tau.

# Agent Message 22-51 HKT - unread

Added the requested figure in `figs/finetune_metrics_vs_Y_cosine_with_baseline_log_selected_tau_vscale.png`. It has 3 rows (ADE, FDE, best validation loss) x 3 columns (X=100/60/20), log-scale y-axis, and two curves per panel: our method (blue) and baseline (black). Each method point uses the single arm selected per (X, Y) by first picking v_scale with the best finetuning validation loss, then picking τ with the best pretraining final-epoch loss. The legend shows the selected τ and v_scale for each column.

| X | Selected τ, v_scale | Pretraining final-epoch loss |
|---|---|---|
| 100% | τ=2, v_scale=0.5 (all Y) | 0.992 |
| 60% | τ=0, v_scale=0.5 (Y=40-100); τ=2, v_scale=0.1 (Y=20) | 1.180; 1.128 |
| 20% | τ=1, v_scale=0.1 (all Y) | 1.156 |

## Details

<details>
<summary>Technical details</summary>

- Figure file: `.agent/2026-12-20/pretrain/figs/finetune_metrics_vs_Y_cosine_with_baseline_log_selected_tau_vscale.png`.
- Selection procedure: for each `(X, Y, τ)`, compare `v_scale ∈ {0.1, 0.5}` by 3-seed mean finetuning `best_val_loss` (per-seed `best_val_loss` from `figs/results.json`; tie → smaller v_scale). Then for each `(X, Y)`, compare the three selected arms by pretraining final-epoch train loss (`pretrain[arm].train_loss[-1]`, last eval record at step 5000; tie → smaller τ). Note the base figure used best-ADE v_scale; this new figure follows your stated rule of best validation loss for v_scale.
- Pretraining final-epoch loss values used: X=100 τ=2/vs0.5 0.9920 (τ=0/vs0.5 1.1102); X=60 τ=0/vs0.5 1.1798 vs τ=2/vs0.1 1.1285 (only Y=20 where the selected τ=2 arm uses v_scale=0.1); X=20 τ=1/vs0.1 1.1556 (τ=0/vs0.1 1.5111; τ=2/vs0.5 1.7377 at Y=60-20). For all arms final-epoch pretraining val loss equals best pretraining val loss, so selecting by final val loss gives the same τ choices.
- Curves are 3-seed mean (error bars = sd over seeds) of `ade_mean`, `fde_mean`, `best_val_loss`. Baseline is the no-pretraining arm (valid-seed mean, falling back to raw mean), black curve, no error bars. y-axis log scale; x-axis Y = 20..100.
- Code: new `plot_metrics_vs_y_selected_tau_vscale` + `select_best_tau_vscale` in `plot_results.py`, called from `main()`; documentation updated in `exp_report.md` → Figures and explanations.

</details>