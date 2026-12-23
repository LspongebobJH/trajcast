"""Collect exp1 results for the seven non-uracil MD17 molecules and plot figures.

Per molecule, the target figure shows Test ADE, Test FDE and Best validation
loss vs finetuning data fraction Y (log y) for X in {100, 60, 20}, with a
baseline curve and one pretrained "ours" curve per X.  For each
(molecule, X, Y) the (tau, v_scale) arm is chosen by the smallest final-epoch
pretraining training loss among the 6 cosine arms at that X; because
pretraining does not depend on Y the selected arm is the same for all Y.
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

MOLECULES = [
    "aspirin",
    "benzene",
    "ethanol",
    "malonaldehyde",
    "naphthalene",
    "salicylic",
    "toluene",
]
X_VALUES = [100, 60, 20]
TAU_VALUES = [0, 1, 2]
VS_VALUES = [0.1, 0.5]
Y_VALUES = [100, 80, 60, 40, 20]
SEEDS = [100, 101, 102]
BASE_ARM = "base"
PT_LOG_ROOT = "logs/trajcast_pretrain"
FT_LOG_ROOT = "logs/trajcast_md17"

COLORS = {0: "#2a78d6", 1: "#eb6834", 2: "#1b9e77"}
BASE_COLOR = "#111111"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def vs_tag(vs):
    return str(vs).replace(".", "p")


def arm_id(x, tau, vs):
    return f"cos_X{x}_tau{tau}_vs{vs_tag(vs)}"


def pt_exp(mol, x, tau, vs):
    return f"PT_cos_{mol}_X{x}_tau{tau}_vs{vs_tag(vs)}"


def ft_exp(mol, arm, y, seed):
    return f"ft_{mol}_{arm}_Y{y}_s{seed}"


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
        "finite_windows": data.get("finite_windows"),
    }


def read_pretrain_metrics(mol, x, tau, vs):
    exp = pt_exp(mol, x, tau, vs)
    exp_dir = os.path.join(PT_LOG_ROOT, exp)
    path = os.path.join(exp_dir, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        metrics = json.load(f)
    history = metrics.get("eval_history", [])
    final = history[-1] if history else {}
    final_train = final.get("train_loss")
    if final_train is not None and not math.isfinite(final_train):
        final_train = None

    def series(key):
        return [record.get(key) for record in history]

    return {
        "exp": exp,
        "n_records": len(history),
        "steps": series("step"),
        "train_loss": series("train_loss"),
        "val_loss": series("val_loss"),
        "val_edge_vector": series("val_edge_vector"),
        "val_edge_length": series("val_edge_length"),
        "val_three_body_angle": series("val_three_body_angle"),
        "best_val_loss": metrics.get("best_val_loss"),
        "final_step": final.get("step"),
        "final_train_loss": final_train,
        "final_val_loss": final.get("val_loss"),
        "final_model_exists": os.path.exists(
            os.path.join(exp_dir, "final_model.pt")
        ),
        "status_done": status_is_done(exp_dir),
    }


def status_is_done(exp_dir):
    path = os.path.join(exp_dir, "status.txt")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    return bool(lines) and "DONE" in lines[-1]


def mean_std(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None, None
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std


def collect_molecule(mol):
    arms = [BASE_ARM] + [
        arm_id(x, tau, vs)
        for x in X_VALUES
        for tau in TAU_VALUES
        for vs in VS_VALUES
    ]
    data = {
        "molecule": mol,
        "arms": arms,
        "pretrain": {},
        "finetune": {},
    }
    for x in X_VALUES:
        for tau in TAU_VALUES:
            for vs in VS_VALUES:
                arm = arm_id(x, tau, vs)
                record = read_pretrain_metrics(mol, x, tau, vs)
                if record is not None:
                    data["pretrain"][arm] = record

    for y in Y_VALUES:
        data["finetune"][str(y)] = {}
        for arm in arms:
            seed_metrics = []
            for seed in SEEDS:
                exp = ft_exp(mol, arm, y, seed)
                exp_dir = os.path.join(FT_LOG_ROOT, exp)
                curve = parse_finetune_log(exp_dir)
                evaluation = read_eval(exp_dir)
                if curve is None and evaluation is None:
                    continue
                entry = {
                    "seed": seed,
                    "exp": exp,
                    "status_done": status_is_done(exp_dir),
                }
                if curve is not None:
                    best_idx = int(np.argmin(curve["val_loss"]))
                    entry.update(
                        {
                            "epochs": curve["epochs"],
                            "train_loss": curve["train_loss"],
                            "val_loss": curve["val_loss"],
                            "best_val_loss": float(
                                curve["val_loss"][best_idx]
                            ),
                            "best_epoch": int(curve["epochs"][best_idx]),
                            "final_train_loss": float(
                                curve["train_loss"][-1]
                            ),
                            "final_val_loss": float(curve["val_loss"][-1]),
                        }
                    )
                if evaluation is not None:
                    entry.update(evaluation)
                seed_metrics.append(entry)
            if not seed_metrics:
                continue
            summary = {"num_seeds": len(seed_metrics)}
            for key in (
                "ade_mean",
                "fde_mean",
                "best_val_loss",
                "final_train_loss",
                "final_val_loss",
                "best_epoch",
            ):
                vals = [
                    m.get(key)
                    for m in seed_metrics
                    if m.get(key) is not None
                ]
                mean, std = mean_std(vals)
                if mean is not None:
                    summary[f"{key}_mean"] = mean
                    summary[f"{key}_std"] = std
            valid = [
                m
                for m in seed_metrics
                if m.get("ade_mean") is not None
                and (m.get("exploded_windows", 0) or 0) == 0
                and (m.get("nan_windows", 0) or 0) == 0
            ]
            if valid:
                for key in (
                    "ade_mean",
                    "fde_mean",
                    "best_val_loss",
                    "final_val_loss",
                ):
                    vals = [m.get(key) for m in valid if m.get(key) is not None]
                    mean, std = mean_std(vals)
                    if mean is not None:
                        summary[f"{key}_valid_mean"] = mean
                        summary[f"{key}_valid_std"] = std
                summary["valid_seeds"] = len(valid)
            summary["nan_windows_total"] = int(
                sum(m.get("nan_windows", 0) or 0 for m in seed_metrics)
            )
            summary["exploded_windows_total"] = int(
                sum(
                    m.get("exploded_windows", 0) or 0
                    for m in seed_metrics
                )
            )
            data["finetune"][str(y)][arm] = {
                "seeds": seed_metrics,
                "summary": summary,
            }
    return data


def select_tau_vscale(data, x):
    """Select (tau, v_scale) per Y for X by minimum final pretraining train loss.

    Pretraining is shared across Y so the selected arm is identical for all Y;
    the selection is still computed per (X, Y) to match the stated rule.
    Ties break on smaller tau then smaller v_scale.
    """
    candidates = []
    for tau in TAU_VALUES:
        for vs in VS_VALUES:
            arm = arm_id(x, tau, vs)
            entry = data["pretrain"].get(arm)
            if not entry or entry.get("final_train_loss") is None:
                continue
            candidates.append(
                (
                    float(entry["final_train_loss"]),
                    tau,
                    vs,
                    arm,
                )
            )
    if not candidates:
        return {}
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    best_loss, best_tau, best_vs, best_arm = candidates[0]
    out = {}
    for y in Y_VALUES:
        if best_arm in data["finetune"].get(str(y), {}):
            out[y] = {
                "arm": best_arm,
                "tau": best_tau,
                "v_scale": best_vs,
                "final_train_loss": best_loss,
            }
    return out


def selection_label(selected):
    if not selected:
        return "Ours"
    by_pair = {}
    for y in sorted(selected):
        pair = (selected[y]["tau"], selected[y]["v_scale"])
        by_pair.setdefault(pair, []).append(y)
    lines = []
    for (tau, vs), ys in by_pair.items():
        if len(ys) == len(selected):
            rng = ""
        elif len(ys) == 1:
            rng = f" (Y={ys[0]})"
        else:
            rng = f" (Y={ys[0]}-{ys[-1]})"
        loss = next(
            selected[y]["final_train_loss"]
            for y in ys
            if selected[y]["tau"] == tau and selected[y]["v_scale"] == vs
        )
        lines.append(
            f"tau={tau}, v_scale={vs}{rng}\n  final train loss={loss:.4f}"
        )
    return "Ours:\n" + "\n".join(f"  • {line}" for line in lines)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def summary_value(summary, metric, stat="mean"):
    valid_key = f"{metric}_valid_{stat}"
    if valid_key in summary:
        return summary[valid_key]
    return summary.get(f"{metric}_{stat}")


def plot_molecule_selected(data, outdir):
    metrics = [
        ("ade_mean", "Test ADE (lower is better)"),
        ("fde_mean", "Test FDE (lower is better)"),
        ("best_val_loss", "Best validation loss (lower is better)"),
    ]
    mol = data["molecule"]
    fig, axes = plt.subplots(
        len(metrics),
        len(X_VALUES),
        figsize=(14.0, 10.0),
        facecolor=SURFACE,
    )
    for col, x in enumerate(X_VALUES):
        selected = select_tau_vscale(data, x)
        ours_label = selection_label(selected)
        for row, (metric, title) in enumerate(metrics):
            ax = axes[row][col]
            style_axes(ax)
            base_xs, base_ys = [], []
            for y in sorted(Y_VALUES):
                entry = data["finetune"].get(str(y), {}).get(BASE_ARM)
                if not entry:
                    continue
                val = summary_value(entry["summary"], metric, "mean")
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
                arm = selected[y]["arm"]
                entry = data["finetune"].get(str(y), {}).get(arm)
                if not entry:
                    continue
                mean = summary_value(entry["summary"], metric, "mean")
                if mean is None:
                    continue
                std = summary_value(entry["summary"], metric, "std") or 0.0
                xs.append(y)
                ys.append(mean)
                errs.append(std)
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
        f"{mol}: Finetuning test metrics vs Y (cosine LR, with baseline; log y; "
        "tau and v_scale selected by final-epoch pretraining training loss)",
        color=INK,
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(
        outdir,
        f"finetune_metrics_vs_Y_cosine_with_baseline_log_"
        f"selected_tau_vscale_{mol}.png",
    )
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outdir", default=".agent/2026-12-20/exp1/figs"
    )
    parser.add_argument("--molecules", nargs="*")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    molecules = args.molecules or MOLECULES

    all_results = {
        "selection_rule": (
            "per (molecule, X, Y) choose (tau, v_scale) arm with minimum "
            "final-epoch pretraining training loss (eval_history[-1] "
            "train_loss); pretraining shared across Y"
        ),
        "metrics": {
            "ade_mean": "test rollout ADE (3-seed mean; valid seeds first)",
            "fde_mean": "test rollout FDE (3-seed mean; valid seeds first)",
            "best_val_loss": "minimum finetuning validation loss per seed",
        },
        "molecules": {},
    }
    for mol in molecules:
        data = collect_molecule(mol)
        for x in X_VALUES:
            selected = select_tau_vscale(data, x)
            data.setdefault("selection", {})[str(x)] = {
                str(y): selected[y] for y in sorted(selected)
            }
        path = None
        if not args.no_plots:
            path = plot_molecule_selected(data, args.outdir)
        data["figure"] = path
        all_results["molecules"][mol] = data
        with open(
            os.path.join(args.outdir, f"results_{mol}.json"), "w"
        ) as f:
            json.dump(data, f, indent=1)
        # print compact summary
        print(f"=== {mol} ===")
        for x in X_VALUES:
            selected = select_tau_vscale(data, x)
            if selected:
                first_y = sorted(selected)[0]
                sel = selected[first_y]
                print(
                    f"  X={x}: selected tau={sel['tau']} v_scale="
                    f"{sel['v_scale']} final_train_loss="
                    f"{sel['final_train_loss']:.4f}"
                )
        if path:
            print(f"  figure: {path}")
    results_path = os.path.join(args.outdir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=1)
    print(f"wrote {results_path}")


if __name__ == "__main__":
    main()
