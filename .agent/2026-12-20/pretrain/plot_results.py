"""Collect pretraining/finetuning experiment results and draw figures.

Outputs in .agent/2026-12-20/pretrain/figs/:
- val_loss_Y{Y}.png: val loss vs finetuning steps for all arms at fixed Y
  (3 panels for X=100/60/20, 6 tau x v_scale curves + baseline in each panel).
- finetune_metrics_vs_Y.png: ADE / FDE / best val loss vs Y across all arms
  (3x3 panels: rows metrics, columns X; baseline included).
- pretrain_val_mse.png: pretraining validation MSE (total) vs steps
  (3x3 panels: rows X, columns tau; v_scale lines).
- results.json: all curves, metrics and summary tables.
"""

import argparse
import glob
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

X_VALUES = [100, 60, 20]
TAU_VALUES = [0, 1, 2]
VS_VALUES = [0.1, 0.5]
Y_VALUES = [100, 80, 60, 40, 20]
SEEDS = [100, 101, 102]
BASE_ARM = "base"
PT_LOG_ROOT = "logs/trajcast_pretrain"
FT_LOG_ROOT = "logs/trajcast_md17"
LEGACY_BASE_Y100 = "R2_bs128_lr3e-3_s{seed}"

COLORS = {0: "#2a78d6", 1: "#eb6834", 2: "#1b9e77"}
BASE_COLOR = "#111111"
VS_STYLE = {0.1: "-", 0.5: "--"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BATCH_SIZE = 128


def vs_tag(vs):
    return str(vs).replace(".", "p")


def arm_id(x, tau, vs):
    return f"X{x}_tau{tau}_vs{vs_tag(vs)}"


def arm_label(x, tau, vs):
    return f"X={x}, tau={tau}, v_scale={vs}"


def pt_exp(x, tau, vs):
    return f"PT_{arm_id(x, tau, vs)}"


def ft_exp(arm, y, seed):
    if arm == BASE_ARM and y == 100:
        return LEGACY_BASE_Y100.format(seed=seed)
    return f"ft_{arm}_Y{y}_s{seed}"


def batches_per_epoch(y):
    transitions = int(round(5000 * y / 100)) + 28
    return int(math.ceil(transitions / BATCH_SIZE))


def parse_finetune_log(exp_dir):
    log_files = sorted(glob.glob(os.path.join(exp_dir, "logs", "log_*.txt")))
    if not log_files:
        train_log = os.path.join(exp_dir, "train.log")
        if not os.path.exists(train_log):
            return None
        log_files = [train_log]
    pattern = re.compile(
        r"Epoch (\d+): train_loss=([-+0-9.eE]+);\s*val_loss=([-+0-9.eE]+);"
    )
    epochs, train_losses, val_losses = [], [], []
    with open(log_files[-1], "r") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                epochs.append(int(match.group(1)))
                train_losses.append(float(match.group(2)))
                val_losses.append(float(match.group(3)))
    if not epochs:
        return None
    order = np.argsort(epochs)
    return {
        "epochs": [epochs[i] for i in order],
        "train_loss": [train_losses[i] for i in order],
        "val_loss": [val_losses[i] for i in order],
    }


def read_eval(exp_dir):
    path = os.path.join(exp_dir, "eval.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        data = json.load(f)
    return {
        "ade_mean": data.get("ade_mean"),
        "ade_std": data.get("ade_std"),
        "fde_mean": data.get("fde_mean"),
        "fde_std": data.get("fde_std"),
        "nan_windows": data.get("nan_windows"),
        "exploded_windows": data.get("exploded_windows"),
        "num_windows": data.get("num_windows"),
    }


def read_pretrain_metrics(exp_dir):
    path = os.path.join(exp_dir, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def mean_std_curves(seed_curves):
    """seed_curves: list of same-length lists -> mean/std over seeds."""
    if not seed_curves:
        return None, None
    arr = np.asarray(seed_curves, dtype=float)
    return arr.mean(axis=0), arr.std(axis=0)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def collect_all():
    data = {
        "pretrain": {},
        "finetune": {},
        "summary": {"pretrain": {}, "finetune": {}},
    }
    arms = [BASE_ARM] + [
        arm_id(x, tau, vs)
        for x in X_VALUES
        for tau in TAU_VALUES
        for vs in VS_VALUES
    ]
    data["arms"] = arms

    # Pretraining metrics
    for x in X_VALUES:
        for tau in TAU_VALUES:
            for vs in VS_VALUES:
                exp = pt_exp(x, tau, vs)
                metrics = read_pretrain_metrics(os.path.join(PT_LOG_ROOT, exp))
                if metrics is None:
                    continue
                history = metrics.get("eval_history", [])
                data["pretrain"][arm_id(x, tau, vs)] = {
                    "exp": exp,
                    "steps": [r["step"] for r in history],
                    "train_loss": [r.get("train_loss") for r in history],
                    "val_loss": [r.get("val_loss") for r in history],
                    "val_edge_vector": [
                        r.get("val_edge_vector") for r in history
                    ],
                    "val_edge_length": [
                        r.get("val_edge_length") for r in history
                    ],
                    "val_three_body_angle": [
                        r.get("val_three_body_angle") for r in history
                    ],
                    "best_val_loss": metrics.get("best_val_loss"),
                    "best_record": (
                        min(
                            (
                                r
                                for r in history
                                if r.get("val_loss") is not None
                            ),
                            key=lambda r: r["val_loss"],
                        )
                        if history
                        else None
                    ),
                }

    # Finetuning curves/metrics
    for y in Y_VALUES:
        batches = batches_per_epoch(y)
        data["finetune"][str(y)] = {}
        for arm in arms:
            seed_curves = []
            seed_metrics = []
            for seed in SEEDS:
                exp_dir = os.path.join(FT_LOG_ROOT, ft_exp(arm, y, seed))
                curve = parse_finetune_log(exp_dir)
                evaluation = read_eval(exp_dir)
                if curve is None:
                    continue
                steps = [(e + 1) * batches for e in curve["epochs"]]
                seed_curves.append(curve["val_loss"])
                entry = {
                    "seed": seed,
                    "exp": ft_exp(arm, y, seed),
                    "steps": steps,
                    "val_loss": curve["val_loss"],
                    "train_loss": curve["train_loss"],
                    "best_val_loss": min(curve["val_loss"]),
                    "best_epoch": int(
                        curve["epochs"][
                            int(np.argmin(curve["val_loss"]))
                        ]
                    ),
                }
                if evaluation is not None:
                    entry.update(evaluation)
                seed_metrics.append(entry)
            if not seed_metrics:
                continue
            curve_mean, curve_std = mean_std_curves(seed_curves)
            stable = [
                m for m in seed_metrics if m.get("ade_mean") is not None
            ]
            summary = {
                "num_seeds": len(seed_metrics),
                "batches_per_epoch": batches,
                "steps": seed_metrics[0]["steps"],
                "val_loss_mean": curve_mean.tolist(),
                "val_loss_std": curve_std.tolist(),
            }
            for key in (
                "ade_mean",
                "fde_mean",
                "best_val_loss",
                "best_epoch",
            ):
                vals = [m[key] for m in seed_metrics if m.get(key) is not None]
                if vals:
                    summary[f"{key}_mean"] = float(np.mean(vals))
                    summary[f"{key}_std"] = float(np.std(vals))
            summary["nan_windows_total"] = int(
                sum(m.get("nan_windows", 0) or 0 for m in seed_metrics)
            )
            summary["exploded_windows_total"] = int(
                sum(
                    m.get("exploded_windows", 0) or 0 for m in seed_metrics
                )
            )
            data["finetune"][str(y)][arm] = {
                "seeds": seed_metrics,
                "summary": summary,
            }

    for arm in arms:
        if any(
            arm in data["finetune"].get(str(y), {}) for y in Y_VALUES
        ):
            data["summary"]["finetune"][arm] = {
                str(y): data["finetune"][str(y)][arm]["summary"]
                for y in Y_VALUES
                if arm in data["finetune"].get(str(y), {})
            }
    for arm, metrics in data["pretrain"].items():
        best = metrics.get("best_record")
        data["summary"]["pretrain"][arm] = {
            "exp": metrics["exp"],
            "best_val_loss": metrics.get("best_val_loss"),
            "best_val_edge_vector": (
                best.get("val_edge_vector") if best else None
            ),
            "best_val_edge_length": (
                best.get("val_edge_length") if best else None
            ),
            "best_val_three_body_angle": (
                best.get("val_three_body_angle") if best else None
            ),
            "best_step": best.get("step") if best else None,
        }
    return data


def plot_val_loss_per_y(data, outdir):
    paths = []
    for y in Y_VALUES:
        y_data = data["finetune"].get(str(y), {})
        if not y_data:
            continue
        fig, axes = plt.subplots(
            1, 3, figsize=(14.0, 4.2), sharey=True, facecolor=SURFACE
        )
        max_steps = 0
        for ax, x in zip(axes, X_VALUES):
            style_axes(ax)
            base = y_data.get(BASE_ARM)
            if base:
                s = base["summary"]
                ax.plot(
                    s["steps"],
                    s["val_loss_mean"],
                    color=BASE_COLOR,
                    linewidth=2.4,
                    label="Baseline (no pretraining)",
                    zorder=5,
                )
                max_steps = max(max_steps, s["steps"][-1])
            for tau in TAU_VALUES:
                for vs in VS_VALUES:
                    arm = arm_id(x, tau, vs)
                    entry = y_data.get(arm)
                    if not entry:
                        continue
                    s = entry["summary"]
                    ax.plot(
                        s["steps"],
                        s["val_loss_mean"],
                        color=COLORS[tau],
                        linestyle=VS_STYLE[vs],
                        linewidth=1.6,
                        label=arm_label(x, tau, vs),
                    )
                    max_steps = max(max_steps, s["steps"][-1])
            ax.set_title(f"X = {x}%", color=INK, fontsize=10)
            ax.set_xlabel("Finetuning optimizer steps", color=INK2, fontsize=8)
        axes[0].set_ylabel("Validation loss (MSE)", color=INK2, fontsize=8)
        axes[0].legend(frameon=False, fontsize=7, labelcolor=INK2)
        fig.suptitle(
            f"Finetuning validation loss vs steps (Y = {y}% training clips)",
            color=INK,
            fontsize=11,
        )
        fig.tight_layout()
        path = os.path.join(outdir, f"val_loss_Y{y}.png")
        fig.savefig(path, dpi=160, facecolor=SURFACE)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_metrics_vs_y(data, outdir):
    metrics = [
        ("ade_mean", "Test ADE (lower is better)"),
        ("fde_mean", "Test FDE (lower is better)"),
        ("best_val_loss_mean", "Best validation loss (lower is better)"),
    ]
    fig, axes = plt.subplots(
        len(metrics),
        len(X_VALUES),
        figsize=(14.0, 10.0),
        facecolor=SURFACE,
    )
    for row, (metric, title) in enumerate(metrics):
        for col, x in enumerate(X_VALUES):
            ax = axes[row][col]
            style_axes(ax)
            base_xs, base_ys = [], []
            for y in sorted(Y_VALUES):
                entry = data["finetune"].get(str(y), {}).get(BASE_ARM)
                if entry and metric in entry["summary"]:
                    base_xs.append(y)
                    base_ys.append(entry["summary"][metric])
            if base_xs:
                ax.plot(
                    base_xs,
                    base_ys,
                    color=BASE_COLOR,
                    linewidth=2.2,
                    marker="o",
                    markersize=4,
                    label="Baseline (no pretraining)",
                    zorder=5,
                )
            for tau in TAU_VALUES:
                for vs in VS_VALUES:
                    arm = arm_id(x, tau, vs)
                    xs, ys, errs = [], [], []
                    for y in sorted(Y_VALUES):
                        entry = data["finetune"].get(str(y), {}).get(arm)
                        if entry and metric in entry["summary"]:
                            xs.append(y)
                            ys.append(entry["summary"][metric])
                            errs.append(
                                entry["summary"].get(
                                    metric.replace("_mean", "_std"), 0.0
                                )
                            )
                    if xs:
                        ax.errorbar(
                            xs,
                            ys,
                            yerr=errs,
                            color=COLORS[tau],
                            linestyle=VS_STYLE[vs],
                            linewidth=1.4,
                            marker="o",
                            markersize=3,
                            capsize=2,
                            label=arm_label(x, tau, vs),
                        )
            if row == 0:
                ax.set_title(f"X = {x}%", color=INK, fontsize=10)
            if col == 0:
                ax.set_ylabel(title, color=INK2, fontsize=8)
            if row == len(metrics) - 1:
                ax.set_xlabel("Finetuning data fraction Y (%)", color=INK2, fontsize=8)
                ax.set_xticks(sorted(Y_VALUES))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=7,
        labelcolor=INK2,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Finetuning test metrics vs training-data fraction Y by pretraining setting",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    path = os.path.join(outdir, "finetune_metrics_vs_Y.png")
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_pretrain_curves(data, outdir):
    # Panels: rows X, columns tau; lines v_scale.
    fig, axes = plt.subplots(
        len(X_VALUES),
        len(TAU_VALUES),
        figsize=(13.0, 9.0),
        facecolor=SURFACE,
    )
    for row, x in enumerate(X_VALUES):
        for col, tau in enumerate(TAU_VALUES):
            ax = axes[row][col]
            style_axes(ax)
            for vs in VS_VALUES:
                entry = data["pretrain"].get(arm_id(x, tau, vs))
                if not entry:
                    continue
                ax.plot(
                    entry["steps"],
                    entry["val_loss"],
                    color=COLORS[tau],
                    linestyle=VS_STYLE[vs],
                    linewidth=1.8,
                    label=f"v_scale={vs}",
                )
            if row == 0:
                ax.set_title(f"tau = {tau}", color=INK, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"X = {x}%\nval MSE", color=INK2, fontsize=8)
            if row == len(X_VALUES) - 1:
                ax.set_xlabel("Pretraining optimizer steps", color=INK2, fontsize=8)
            ax.legend(frameon=False, fontsize=7, labelcolor=INK2)
    fig.suptitle(
        "Pretraining validation MSE vs steps (18 configurations)",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    path = os.path.join(outdir, "pretrain_val_mse.png")
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outdir", default=".agent/2026-12-20/pretrain/figs"
    )
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    data = collect_all()
    if not args.no_plots:
        plot_val_loss_per_y(data, args.outdir)
        plot_metrics_vs_y(data, args.outdir)
        plot_pretrain_curves(data, args.outdir)
    results_path = os.path.join(args.outdir, "results.json")
    with open(results_path, "w") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {results_path}")


if __name__ == "__main__":
    main()
