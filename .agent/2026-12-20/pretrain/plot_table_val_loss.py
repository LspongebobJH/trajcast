"""Plot one validation-loss curve figure per (X, Y) table.

For each X, Y combination, plot the 3-seed mean finetuning validation loss vs
optimizer steps for tau = 0, 1, 2. For each tau, the v_scale arm is the same one
selected for the report tables: the v_scale in {0.1, 0.5} with lower final
validation loss. Y-axis is log-scale.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {0: "#2a78d6", 1: "#eb6834", 2: "#1b9e77"}
XS = [100, 60, 20]
YS = [100, 80, 60, 40, 20]
TAUS = [0, 1, 2]
VSS = [0.1, 0.5]
RESULTS = ".agent/2026-12-20/pretrain/figs/results.json"
OUTDIR = ".agent/2026-12-20/pretrain/figs"


def arm_id(x, tau, vs):
    return f"cos_X{x}_tau{tau}_vs{str(vs).replace('.', 'p')}"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, which="major", color=GRID, linewidth=0.7, alpha=0.8)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.35)
    ax.set_axisbelow(True)


def main():
    with open(RESULTS) as f:
        data = json.load(f)
    os.makedirs(OUTDIR, exist_ok=True)
    paths = []
    for y in YS:
        for x in XS:
            fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor=SURFACE)
            style_axes(ax)
            for tau in TAUS:
                candidates = []
                for vs in VSS:
                    s = data["finetune"][str(y)][arm_id(x, tau, vs)]["summary"]
                    candidates.append((float(s["val_loss_mean"][-1]), vs, s))
                final_val, chosen_vs, summary = min(
                    candidates, key=lambda z: (z[0], z[1])
                )
                ade = float(summary["ade_mean_mean"])
                steps = np.asarray(summary["steps"], dtype=float)
                val = np.asarray(summary["val_loss_mean"], dtype=float)
                ax.plot(
                    steps,
                    val,
                    color=COLORS[tau],
                    linewidth=1.8,
                    label=(
                        f"τ={tau} (v_scale={chosen_vs:g}, ADE={ade:.5f})"
                    ),
                )
                ax.scatter(
                    [steps[-1]],
                    [val[-1]],
                    color=COLORS[tau],
                    s=18,
                    zorder=5,
                )
            ax.set_yscale("log")
            ax.set_xlabel("Finetuning optimizer steps", color=INK2, fontsize=9)
            ax.set_ylabel("Validation loss (MSE, log scale)", color=INK2, fontsize=9)
            ax.set_title(
                f"Finetuning validation loss vs steps (X={x}%, Y={y}%)",
                color=INK,
                fontsize=10,
            )
            ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
            fig.tight_layout()
            path = os.path.join(OUTDIR, f"val_loss_table_X{x}_Y{y}.png")
            fig.savefig(path, dpi=160, facecolor=SURFACE)
            plt.close(fig)
            paths.append(path)
            print(f"wrote {path}")
    print(f"wrote {len(paths)} figures")


if __name__ == "__main__":
    main()
