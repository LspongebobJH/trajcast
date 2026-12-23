"""Collect pretraining/finetuning experiment results and draw figures.

Outputs in .agent/2026-12-20/pretrain/figs/:
- val_loss_Y{Y}.png: finetuning val loss vs steps for all arms at fixed Y
  (one row per available scheduler, 3 columns X=100/60/20; tau x v_scale
  curves + baseline in each panel).
- finetune_metrics_vs_Y_constant.png / finetune_metrics_vs_Y_cosine.png:
  ADE / FDE / best val loss vs Y across all arms of one scheduler (3x3 panels:
  rows metrics, columns X; baseline included).
- finetune_metrics_vs_Y.png: summary of best cosine-lr arm per X vs baseline
  (other scheduler kinds are drawn if their finetuning runs exist).
- pretrain_val_mse.png: pretraining validation MSE (total) vs steps
  (3x3 panels: rows X, columns tau; v_scale colors, scheduler line styles).
- val_loss_Y{Y}_no_baseline.png and
  finetune_metrics_vs_Y_{constant,cosine}_no_baseline.png: copies without the
  baseline curve (pretrained curves only).
- finetune_metrics_vs_Y_cosine_with_baseline_log_selected_tau_vscale.png:
  3x3 grid (rows ADE/FDE/best val loss, columns X) vs Y, log y, baseline
  plus one method curve selected per (X, Y) by best finetuning val loss
  (v_scale) and pretraining final-epoch train loss (tau).
- finetune_metrics_vs_Y_cosine_no_baseline_selected_tau_vscale.png:
  3x3 grid (rows ADE/FDE/best val loss, columns X) vs Y, linear y, no
  baseline, one method curve selected per (X, Y) with the same rule as
  finetune_metrics_vs_Y_cosine_with_baseline_log_selected_tau_vscale.png.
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
ARM_KINDS = [("", "constant"), ("cos_", "cosine")]
BASE_ARM = "base"
PT_LOG_ROOT = "logs/trajcast_pretrain"
FT_LOG_ROOT = "logs/trajcast_md17"
LEGACY_BASE_Y100 = "R2_bs128_lr3e-3_s{seed}"

COLORS = {0: "#2a78d6", 1: "#eb6834", 2: "#1b9e77"}
VS_COLORS = {0.1: "#2a78d6", 0.5: "#eb6834"}
BASE_COLOR = "#111111"
VS_STYLE = {0.1: "-", 0.5: "--"}
KIND_STYLE = {"": "-", "cos_": ":"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BATCH_SIZE = 128


def vs_tag(vs):
    return str(vs).replace(".", "p")


def arm_id(x, tau, vs, prefix=""):
    return f"{prefix}X{x}_tau{tau}_vs{vs_tag(vs)}"


def arm_label(x, tau, vs):
    return f"X={x}, tau={tau}, v_scale={vs}"


def pt_exp_for_arm(arm):
    return f"PT_{arm}"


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


def all_arms():
    arms = [BASE_ARM]
    for prefix, _ in ARM_KINDS:
        for x in X_VALUES:
            for tau in TAU_VALUES:
                for vs in VS_VALUES:
                    arms.append(arm_id(x, tau, vs, prefix))
    return arms


def collect_all():
    data = {
        "pretrain": {},
        "finetune": {},
        "summary": {"pretrain": {}, "finetune": {}},
    }
    arms = all_arms()
    data["arms"] = arms

    # Pretraining metrics
    for prefix, _ in ARM_KINDS:
        for x in X_VALUES:
            for tau in TAU_VALUES:
                for vs in VS_VALUES:
                    arm = arm_id(x, tau, vs, prefix)
                    exp = pt_exp_for_arm(arm)
                    metrics = read_pretrain_metrics(
                        os.path.join(PT_LOG_ROOT, exp)
                    )
                    if metrics is None:
                        continue
                    history = metrics.get("eval_history", [])
                    val_records = [
                        r for r in history if r.get("val_loss") is not None
                    ]
                    data["pretrain"][arm] = {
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
                            min(val_records, key=lambda r: r["val_loss"])
                            if val_records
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
                        curve["epochs"][int(np.argmin(curve["val_loss"]))]
                    ),
                }
                if evaluation is not None:
                    entry.update(evaluation)
                seed_metrics.append(entry)
            if not seed_metrics:
                continue
            curve_mean, curve_std = mean_std_curves(seed_curves)
            summary = {
                "num_seeds": len(seed_metrics),
                "batches_per_epoch": batches,
                "steps": seed_metrics[0]["steps"],
                "val_loss_mean": curve_mean.tolist(),
                "val_loss_std": curve_std.tolist(),
            }
            for key in ("ade_mean", "fde_mean", "best_val_loss", "best_epoch"):
                vals = [m[key] for m in seed_metrics if m.get(key) is not None]
                if vals:
                    summary[f"{key}_mean"] = float(np.mean(vals))
                    summary[f"{key}_std"] = (
                        float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    )
            valid = [
                m
                for m in seed_metrics
                if m.get("ade_mean") is not None
                and (m.get("exploded_windows", 0) or 0) == 0
                and (m.get("nan_windows", 0) or 0) == 0
            ]
            if valid:
                for key in ("ade_mean", "fde_mean", "best_val_loss"):
                    vals = [m[key] for m in valid if m.get(key) is not None]
                    if vals:
                        summary[f"{key}_valid_mean"] = float(np.mean(vals))
                        summary[f"{key}_valid_std"] = (
                            float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                        )
                summary["valid_seeds"] = len(valid)
            summary["nan_windows_total"] = int(
                sum(m.get("nan_windows", 0) or 0 for m in seed_metrics)
            )
            summary["exploded_windows_total"] = int(
                sum(m.get("exploded_windows", 0) or 0 for m in seed_metrics)
            )
            data["finetune"][str(y)][arm] = {
                "seeds": seed_metrics,
                "summary": summary,
            }

    for arm in arms:
        if any(arm in data["finetune"].get(str(y), {}) for y in Y_VALUES):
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


def kind_available_in_finetune(data, prefix):
    for y in Y_VALUES:
        y_data = data["finetune"].get(str(y), {})
        for x in X_VALUES:
            for tau in TAU_VALUES:
                for vs in VS_VALUES:
                    if arm_id(x, tau, vs, prefix) in y_data:
                        return True
    return False


def plot_val_loss_per_y(data, outdir, include_baseline=True):
    paths = []
    for y in Y_VALUES:
        y_data = data["finetune"].get(str(y), {})
        if not y_data:
            continue
        kinds = [
            (prefix, kind)
            for prefix, kind in ARM_KINDS
            if kind_available_in_finetune(data, prefix)
        ]
        if not kinds:
            kinds = [ARM_KINDS[0]]
        fig, axes = plt.subplots(
            len(kinds),
            3,
            figsize=(14.0, 3.8 * len(kinds)),
            sharey=False,
            facecolor=SURFACE,
            squeeze=False,
        )
        for row, (prefix, kind) in enumerate(kinds):
            for col, x in enumerate(X_VALUES):
                ax = axes[row][col]
                style_axes(ax)
                base = y_data.get(BASE_ARM)
                if include_baseline and base:
                    s = base["summary"]
                    ax.plot(
                        s["steps"],
                        s["val_loss_mean"],
                        color=BASE_COLOR,
                        linewidth=2.2,
                        label="Baseline (no pretraining)",
                        zorder=5,
                    )
                for tau in TAU_VALUES:
                    for vs in VS_VALUES:
                        arm = arm_id(x, tau, vs, prefix)
                        entry = y_data.get(arm)
                        if not entry:
                            continue
                        s = entry["summary"]
                        ax.plot(
                            s["steps"],
                            s["val_loss_mean"],
                            color=COLORS[tau],
                            linestyle=VS_STYLE[vs],
                            linewidth=1.5,
                            label=arm_label(x, tau, vs),
                        )
                if row == 0:
                    ax.set_title(f"X = {x}%", color=INK, fontsize=10)
                if col == 0:
                    ax.set_ylabel(
                        f"{kind} LR\nvalidation loss (MSE)",
                        color=INK2,
                        fontsize=8,
                    )
                if row == len(kinds) - 1:
                    ax.set_xlabel(
                        "Finetuning optimizer steps", color=INK2, fontsize=8
                    )
            axes[row][0].legend(
                frameon=False, fontsize=6.5, labelcolor=INK2
            )
        title = f"Finetuning validation loss vs steps (Y = {y}% training clips)"
        if not include_baseline:
            title += " - no baseline"
        fig.suptitle(title, color=INK, fontsize=11)
        fig.tight_layout()
        suffix = "" if include_baseline else "_no_baseline"
        path = os.path.join(outdir, f"val_loss_Y{y}{suffix}.png")
        fig.savefig(path, dpi=160, facecolor=SURFACE)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_metrics_vs_y_for_kind(data, outdir, prefix, kind, include_baseline=True):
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
                if entry:
                    s = entry["summary"]
                    if f"{metric}_valid_mean" in s:
                        base_xs.append(y)
                        base_ys.append(s[f"{metric}_valid_mean"])
                    elif metric in s:
                        base_xs.append(y)
                        base_ys.append(s[metric])
            if include_baseline and base_xs:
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
                    arm = arm_id(x, tau, vs, prefix)
                    xs, ys, errs = [], [], []
                    for y in sorted(Y_VALUES):
                        entry = data["finetune"].get(str(y), {}).get(arm)
                        if entry:
                            s = entry["summary"]
                            if f"{metric}_valid_mean" in s:
                                xs.append(y)
                                ys.append(s[f"{metric}_valid_mean"])
                                errs.append(
                                    s.get(f"{metric}_valid_std", 0.0)
                                )
                            elif metric in s:
                                xs.append(y)
                                ys.append(s[metric])
                                errs.append(
                                    s.get(
                                        metric.replace("_mean", "_std"),
                                        0.0,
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
                ax.set_xlabel(
                    "Finetuning data fraction Y (%)", color=INK2, fontsize=8
                )
                ax.set_xticks(sorted(Y_VALUES))
    handles, labels = axes[0][0].get_legend_handles_labels()
    ncol = 4
    n_legend_rows = max(1, math.ceil(len(handles) / ncol))
    bottom = 0.055 + 0.05 * (n_legend_rows - 1)
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=7,
        labelcolor=INK2,
        ncol=ncol,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
    )
    title = f"Finetuning test metrics vs training-data fraction Y ({kind} LR)"
    if not include_baseline:
        title += " - no baseline"
    fig.suptitle(title, color=INK, fontsize=11)
    fig.tight_layout(rect=(0, bottom, 1, 0.97))
    suffix = "" if include_baseline else "_no_baseline"
    path = os.path.join(outdir, f"finetune_metrics_vs_Y_{kind}{suffix}.png")
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_metrics_vs_y_best_ade_vscale(
    data,
    outdir,
    include_baseline=False,
    log_y=False,
    include_pretrain_row=False,
    include_pretrain_train_row=False,
    include_pretrain_final_train_row=False,
):
    """Metric-vs-Y figure with v_scale selected by best ADE per tau.

    Optionally adds the no-pretraining baseline, pretraining validation/training
    loss rows, and/or a log y-axis.
    """
    metrics = [
        ("ade_mean", "ade_mean", "Test ADE (lower is better)"),
        ("fde_mean", "fde_mean", "Test FDE (lower is better)"),
        ("best_val_loss", "best_val_loss", "Best validation loss (lower is better)"),
    ]
    if include_pretrain_row:
        metrics.append(
            (
                "pretrain_best_val",
                None,
                "Pretraining best validation loss (lower is better)",
            )
        )
    if include_pretrain_train_row:
        metrics.append(
            (
                "pretrain_best_train",
                None,
                "Pretraining train loss at best val epoch",
            )
        )
    if include_pretrain_final_train_row:
        metrics.append(
            (
                "pretrain_final_train",
                None,
                "Pretraining train loss at last epoch/step",
            )
        )
    baseline_keys = {
        "ade_mean": ("ade_mean_valid_mean", "ade_mean_mean"),
        "fde_mean": ("fde_mean_valid_mean", "fde_mean_mean"),
        "best_val_loss": (
            "best_val_loss_valid_mean",
            "best_val_loss_mean",
        ),
    }
    height = 10.0 + 2.8 * max(0, len(metrics) - 3)
    fig, axes = plt.subplots(
        len(metrics),
        len(X_VALUES),
        figsize=(14.0, height),
        facecolor=SURFACE,
    )
    for row, (metric, seed_key, title) in enumerate(metrics):
        for col, x in enumerate(X_VALUES):
            ax = axes[row][col]
            style_axes(ax)
            if include_baseline:
                base_xs, base_ys = [], []
                valid_key, raw_key = baseline_keys[metric]
                for y in sorted(Y_VALUES):
                    base_entry = (
                        data["finetune"].get(str(y), {}).get(BASE_ARM)
                    )
                    if not base_entry:
                        continue
                    bsum = base_entry["summary"]
                    if valid_key in bsum:
                        val = bsum[valid_key]
                    elif raw_key in bsum:
                        val = bsum[raw_key]
                    else:
                        continue
                    base_xs.append(y)
                    base_ys.append(float(val))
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
                xs, ys, errs = [], [], []
                for y in sorted(Y_VALUES):
                    y_data = data["finetune"].get(str(y), {})
                    candidates = []
                    for vs in VS_VALUES:
                        entry = y_data.get(arm_id(x, tau, vs, "cos_"))
                        if not entry:
                            continue
                        ade_vals = [
                            m["ade_mean"]
                            for m in entry.get("seeds", [])
                            if m.get("ade_mean") is not None
                        ]
                        if not ade_vals:
                            continue
                        candidates.append(
                            (float(np.mean(ade_vals)), vs, entry)
                        )
                    if not candidates:
                        continue
                    _, chosen_vs, entry = min(
                        candidates, key=lambda z: (z[0], z[1])
                    )
                    if metric in (
                        "pretrain_best_val",
                        "pretrain_best_train",
                        "pretrain_final_train",
                    ):
                        chosen_arm = arm_id(x, tau, chosen_vs, "cos_")
                        pt_entry = data["pretrain"].get(chosen_arm)
                        if not pt_entry:
                            continue
                        if metric == "pretrain_best_val":
                            pt_val = pt_entry.get("best_val_loss")
                        elif metric == "pretrain_best_train":
                            best_record = pt_entry.get("best_record")
                            pt_val = (
                                best_record.get("train_loss")
                                if best_record
                                else None
                            )
                        else:
                            train_losses = [
                                v
                                for v in pt_entry.get("train_loss", [])
                                if v is not None
                            ]
                            pt_val = train_losses[-1] if train_losses else None
                        if pt_val is None:
                            continue
                        xs.append(y)
                        ys.append(float(pt_val))
                        errs.append(0.0)
                        continue
                    vals = [
                        m[seed_key]
                        for m in entry.get("seeds", [])
                        if m.get(seed_key) is not None
                    ]
                    if not vals:
                        continue
                    xs.append(y)
                    ys.append(float(np.mean(vals)))
                    errs.append(
                        float(np.std(vals, ddof=1))
                        if len(vals) > 1
                        else 0.0
                    )
                if xs:
                    if metric in (
                        "pretrain_best_val",
                        "pretrain_best_train",
                        "pretrain_final_train",
                    ):
                        ax.plot(
                            xs,
                            ys,
                            color=COLORS[tau],
                            linewidth=1.6,
                            marker="o",
                            markersize=4,
                            label=(
                                f"τ={tau} (best-ADE v_scale)"
                                if row == 0
                                else None
                            ),
                        )
                    else:
                        ax.errorbar(
                            xs,
                            ys,
                            yerr=errs,
                            color=COLORS[tau],
                            linewidth=1.6,
                            marker="o",
                            markersize=4,
                            capsize=2,
                            label=f"τ={tau} (best-ADE v_scale)",
                        )
            if log_y:
                ax.set_yscale("log")
            if row == 0:
                ax.set_title(f"X = {x}%", color=INK, fontsize=10)
            if col == 0:
                ax.set_ylabel(title, color=INK2, fontsize=8)
            if row == len(metrics) - 1:
                ax.set_xlabel(
                    "Finetuning data fraction Y (%)", color=INK2, fontsize=8
                )
                ax.set_xticks(sorted(Y_VALUES))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=8,
        labelcolor=INK2,
        ncol=4 if include_baseline else 3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
    )
    base_title = "Finetuning test metrics vs Y (cosine LR, "
    base_title += "with baseline" if include_baseline else "no baseline"
    base_title += "; v_scale selected by best ADE per τ"
    if log_y:
        base_title += "; log y"
    base_title += ")"
    fig.suptitle(base_title, color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    suffix = "_with_baseline" if include_baseline else "_no_baseline"
    if log_y:
        suffix += "_log"
    path = os.path.join(
        outdir,
        f"finetune_metrics_vs_Y_cosine{suffix}_best_ade_vscale.png",
    )
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def _seed_mean(entry, key):
    vals = [
        m[key]
        for m in entry.get("seeds", [])
        if m.get(key) is not None
    ]
    if not vals:
        return None
    return float(np.mean(vals))


def _seed_std(entry, key):
    vals = [
        m[key]
        for m in entry.get("seeds", [])
        if m.get(key) is not None
    ]
    if not vals:
        return None
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def _pretrain_final_train(pt_entry):
    vals = [
        v for v in pt_entry.get("train_loss", []) if v is not None
    ]
    return float(vals[-1]) if vals else None


def select_best_tau_vscale(data, x):
    """Select (tau, v_scale) per (X, Y) for the cosine arms.

    For each (X, Y, tau), pick the v_scale in VS_VALUES with the lowest
    3-seed mean finetuning best validation loss. Then, for each (X, Y), pick
    the tau whose selected arm has the lowest pretraining final-epoch train
    loss. Returns {y: {"tau": tau, "vs": vs, "arm": arm}}.
    """
    selected = {}
    for y in sorted(Y_VALUES):
        y_data = data["finetune"].get(str(y), {})
        candidates = []
        for tau in TAU_VALUES:
            best = None
            for vs in VS_VALUES:
                arm = arm_id(x, tau, vs, "cos_")
                entry = y_data.get(arm)
                if not entry:
                    continue
                bvl = _seed_mean(entry, "best_val_loss")
                if bvl is None:
                    continue
                if best is None or (bvl, vs) < (best[0], best[1]):
                    best = (bvl, vs, arm)
            if best is None:
                continue
            pt_entry = data["pretrain"].get(best[2])
            if not pt_entry:
                continue
            pt_final = _pretrain_final_train(pt_entry)
            if pt_final is None:
                continue
            candidates.append((pt_final, tau, best[1], best[2]))
        if not candidates:
            continue
        _, tau, vs, arm = min(candidates, key=lambda c: (c[0], c[1]))
        selected[y] = {"tau": tau, "vs": vs, "arm": arm}
    return selected


def _selection_label(selected):
    groups = {}
    for y in sorted(selected):
        key = (selected[y]["tau"], selected[y]["vs"])
        groups.setdefault(key, []).append(y)
    if len(groups) == 1:
        (tau, vs) = next(iter(groups))
        return f"Ours: τ={tau}, v_scale={vs}"
    parts = []
    for (tau, vs), ys in groups.items():
        if len(ys) == len(selected):
            rng = ""
        elif len(ys) == 1:
            rng = f" (Y={ys[0]})"
        else:
            rng = f" (Y={ys[0]}-{ys[-1]})"
        parts.append(f"• τ={tau}, v_scale={vs}{rng}")
    return "Ours:\n" + "\n".join(parts)


def plot_metrics_vs_y_selected_tau_vscale(data, outdir):
    """Metric-vs-Y figure with v_scale selected by best val loss and tau by
    pretraining final-epoch loss, log y-axis, and baseline included.
    """
    metrics = [
        (
            "ade_mean",
            ("ade_mean_valid_mean", "ade_mean_mean"),
            "Test ADE (lower is better)",
        ),
        (
            "fde_mean",
            ("fde_mean_valid_mean", "fde_mean_mean"),
            "Test FDE (lower is better)",
        ),
        (
            "best_val_loss",
            ("best_val_loss_valid_mean", "best_val_loss_mean"),
            "Best validation loss (lower is better)",
        ),
    ]
    fig, axes = plt.subplots(
        len(metrics),
        len(X_VALUES),
        figsize=(14.0, 10.0),
        facecolor=SURFACE,
    )
    for col, x in enumerate(X_VALUES):
        selected = select_best_tau_vscale(data, x)
        ours_label = _selection_label(selected) if selected else "Ours"
        for row, (metric, base_keys, title) in enumerate(metrics):
            ax = axes[row][col]
            style_axes(ax)
            base_xs, base_ys = [], []
            for y in sorted(Y_VALUES):
                base_entry = data["finetune"].get(str(y), {}).get(BASE_ARM)
                if not base_entry:
                    continue
                bsum = base_entry["summary"]
                val = None
                for key in base_keys:
                    if key in bsum:
                        val = bsum[key]
                        break
                if val is None:
                    continue
                base_xs.append(y)
                base_ys.append(float(val))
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
            xs, ys, errs = [], [], []
            for y in sorted(selected):
                entry = data["finetune"][str(y)].get(selected[y]["arm"])
                if not entry:
                    continue
                mean = _seed_mean(entry, metric)
                if mean is None:
                    continue
                xs.append(y)
                ys.append(mean)
                errs.append(_seed_std(entry, metric) or 0.0)
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=errs,
                    color=COLORS[0],
                    linewidth=1.8,
                    marker="o",
                    markersize=4,
                    capsize=2,
                    label=ours_label,
                    zorder=4,
                )
            ax.set_yscale("log")
            ax.set_xticks(sorted(Y_VALUES))
            if row == 0:
                ax.set_title(f"X = {x}%", color=INK, fontsize=10)
                ax.legend(
                    frameon=False,
                    fontsize=7,
                    labelcolor=INK2,
                    loc="best",
                )
            if col == 0:
                ax.set_ylabel(title, color=INK2, fontsize=8)
            if row == len(metrics) - 1:
                ax.set_xlabel(
                    "Finetuning data fraction Y (%)", color=INK2, fontsize=8
                )
    fig.suptitle(
        "Finetuning test metrics vs Y (cosine LR, with baseline; log y; "
        "v_scale selected by best val loss per τ, τ selected by pretraining "
        "final-epoch loss)",
        color=INK,
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(
        outdir,
        "finetune_metrics_vs_Y_cosine_with_baseline_log_"
        "selected_tau_vscale.png",
    )
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_metrics_vs_y_selected_tau_vscale_no_baseline(data, outdir):
    """Metric-vs-Y figure (ADE/FDE/best val loss) with the same per-(X, Y)
    selection as plot_metrics_vs_y_selected_tau_vscale, but without the
    baseline and on a linear y-axis.
    """
    metrics = [
        (
            "ade_mean",
            "Test ADE (lower is better)",
        ),
        (
            "fde_mean",
            "Test FDE (lower is better)",
        ),
        (
            "best_val_loss",
            "Best validation loss (lower is better)",
        ),
    ]
    fig, axes = plt.subplots(
        len(metrics),
        len(X_VALUES),
        figsize=(14.0, 10.0),
        facecolor=SURFACE,
    )
    for col, x in enumerate(X_VALUES):
        selected = select_best_tau_vscale(data, x)
        ours_label = _selection_label(selected) if selected else "Ours"
        for row, (metric, title) in enumerate(metrics):
            ax = axes[row][col]
            style_axes(ax)
            xs, ys, errs = [], [], []
            for y in sorted(selected):
                entry = data["finetune"][str(y)].get(selected[y]["arm"])
                if not entry:
                    continue
                mean = _seed_mean(entry, metric)
                if mean is None:
                    continue
                xs.append(y)
                ys.append(mean)
                errs.append(_seed_std(entry, metric) or 0.0)
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=errs,
                    color=COLORS[0],
                    linewidth=1.8,
                    marker="o",
                    markersize=4,
                    capsize=2,
                    label=ours_label,
                    zorder=4,
                )
            ax.set_xticks(sorted(Y_VALUES))
            if row == 0:
                ax.set_title(f"X = {x}%", color=INK, fontsize=10)
                ax.legend(
                    frameon=False,
                    fontsize=7,
                    labelcolor=INK2,
                    loc="best",
                )
            if col == 0:
                ax.set_ylabel(title, color=INK2, fontsize=8)
            if row == len(metrics) - 1:
                ax.set_xlabel(
                    "Finetuning data fraction Y (%)", color=INK2, fontsize=8
                )
    fig.suptitle(
        "Finetuning test metrics vs Y (cosine LR, no baseline; "
        "v_scale selected by best val loss per τ, τ selected by pretraining "
        "final-epoch loss)",
        color=INK,
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(
        outdir,
        "finetune_metrics_vs_Y_cosine_no_baseline_selected_tau_vscale.png",
    )
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_metrics_vs_y_best(data, outdir):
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
                if entry:
                    s = entry["summary"]
                    if f"{metric}_valid_mean" in s:
                        base_xs.append(y)
                        base_ys.append(s[f"{metric}_valid_mean"])
                    elif metric in s:
                        base_xs.append(y)
                        base_ys.append(s[metric])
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
            for prefix, kind in ARM_KINDS:
                best_arm = None
                best_score = None
                for tau in TAU_VALUES:
                    for vs in VS_VALUES:
                        arm = arm_id(x, tau, vs, prefix)
                        scores = [
                            entry[arm]["summary"].get(
                                "ade_mean_valid_mean",
                                entry[arm]["summary"].get("ade_mean"),
                            )
                            for entry in data["finetune"].values()
                            if arm in entry
                        ]
                        scores = [s for s in scores if s is not None]
                        if not scores:
                            continue
                        score = float(np.mean(scores))
                        if best_score is None or score < best_score:
                            best_score = score
                            best_arm = arm
                if best_arm is None:
                    continue
                xs, ys = [], []
                for y in sorted(Y_VALUES):
                    entry = data["finetune"].get(str(y), {}).get(best_arm)
                    if entry:
                        s = entry["summary"]
                        if f"{metric}_valid_mean" in s:
                            xs.append(y)
                            ys.append(s[f"{metric}_valid_mean"])
                        elif metric in s:
                            xs.append(y)
                            ys.append(s[metric])
                if xs:
                    ax.plot(
                        xs,
                        ys,
                        color="#7b3294" if prefix else "#2a78d6",
                        linestyle=VS_STYLE[0.1]
                        if prefix == ""
                        else "--",
                        linewidth=1.8,
                        marker="o",
                        markersize=4,
                        label=f"{kind} best ({best_arm})",
                    )
            if row == 0:
                ax.set_title(f"X = {x}%", color=INK, fontsize=10)
            if col == 0:
                ax.set_ylabel(title, color=INK2, fontsize=8)
            if row == len(metrics) - 1:
                ax.set_xlabel(
                    "Finetuning data fraction Y (%)", color=INK2, fontsize=8
                )
                ax.set_xticks(sorted(Y_VALUES))
    handles, labels = axes[0][0].get_legend_handles_labels()
    ncol = 3
    n_legend_rows = max(1, math.ceil(len(handles) / ncol))
    bottom = 0.055 + 0.05 * (n_legend_rows - 1)
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=7,
        labelcolor=INK2,
        ncol=ncol,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Finetuning test metrics vs Y: best cosine-lr arm per X vs baseline (non-exploded seeds)",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, bottom, 1, 0.97))
    path = os.path.join(outdir, "finetune_metrics_vs_Y.png")
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_pretrain_curves(data, outdir):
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
                for prefix, kind in ARM_KINDS:
                    entry = data["pretrain"].get(
                        arm_id(x, tau, vs, prefix)
                    )
                    if not entry:
                        continue
                    ax.plot(
                        entry["steps"],
                        entry["val_loss"],
                        color=VS_COLORS[vs],
                        linestyle=KIND_STYLE[prefix],
                        linewidth=1.7,
                        label=f"v_scale={vs}, {kind}",
                    )
            if row == 0:
                ax.set_title(f"tau = {tau}", color=INK, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"X = {x}%\nval MSE", color=INK2, fontsize=8)
            if row == len(X_VALUES) - 1:
                ax.set_xlabel(
                    "Pretraining optimizer steps", color=INK2, fontsize=8
                )
            ax.legend(frameon=False, fontsize=6.5, labelcolor=INK2)
    fig.suptitle(
        "Pretraining validation MSE vs steps (constant vs cosine LR)",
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
        plot_val_loss_per_y(data, args.outdir, include_baseline=False)
        for prefix, kind in ARM_KINDS:
            if kind_available_in_finetune(data, prefix):
                plot_metrics_vs_y_for_kind(data, args.outdir, prefix, kind)
                plot_metrics_vs_y_for_kind(
                    data, args.outdir, prefix, kind, include_baseline=False
                )
        if kind_available_in_finetune(data, "cos_"):
            plot_metrics_vs_y_best_ade_vscale(
                data,
                args.outdir,
                include_pretrain_row=True,
                include_pretrain_train_row=True,
                include_pretrain_final_train_row=True,
            )
            plot_metrics_vs_y_best_ade_vscale(
                data,
                args.outdir,
                include_baseline=True,
                log_y=True,
            )
            plot_metrics_vs_y_selected_tau_vscale(data, args.outdir)
            plot_metrics_vs_y_selected_tau_vscale_no_baseline(
                data, args.outdir
            )
        if any(
            kind_available_in_finetune(data, prefix)
            for prefix, _ in ARM_KINDS
        ):
            plot_metrics_vs_y_best(data, args.outdir)
        plot_pretrain_curves(data, args.outdir)
    results_path = os.path.join(args.outdir, "results.json")
    with open(results_path, "w") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {results_path}")


if __name__ == "__main__":
    main()
