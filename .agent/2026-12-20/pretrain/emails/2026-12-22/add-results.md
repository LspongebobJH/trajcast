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
