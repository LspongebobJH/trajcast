"""Plot cosine-LR pilot curves (starting lr 1e-3 vs 1e-4) for user selection."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PT_ROOT = "logs/trajcast_pretrain"
OUT_DIR = ".agent/2026-12-20/pretrain/figs"
PILOTS = [
    ("pilot_cos_lr1e-3", "lr=1e-3, cosine T_max=5000", "#2a78d6"),
    ("pilot_cos_lr1e-4", "lr=1e-4, cosine T_max=5000", "#eb6834"),
]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def load(exp):
    path = os.path.join(PT_ROOT, exp, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    history = [r for r in data.get("eval_history", []) if r.get("val_loss") is not None]
    if not history:
        return None
    return {
        "steps": [r["step"] for r in history],
        "val_loss": [r["val_loss"] for r in history],
        "val_edge_vector": [r.get("val_edge_vector") for r in history],
        "val_edge_length": [r.get("val_edge_length") for r in history],
        "val_three_body_angle": [r["val_three_body_angle"] for r in history],
        "train_loss": [r.get("train_loss") for r in history],
        "lr": [r.get("lr") for r in history],
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    curves = {}
    for exp, label, color in PILOTS:
        curve = load(exp)
        if curve is not None:
            curves[exp] = curve
    if not curves:
        raise SystemExit("no pilot metrics found")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), facecolor=SURFACE)
    panels = [
        (axes[0][0], "val_loss", "Validation total MSE"),
        (axes[0][1], "val_edge_vector", "Validation edge-vector MSE"),
        (axes[1][0], "val_edge_length", "Validation edge-length MSE"),
        (axes[1][1], "val_three_body_angle", "Validation three-body-angle MSE"),
    ]
    for ax, key, title in panels:
        style_axes(ax)
        for exp, label, color in PILOTS:
            c = curves.get(exp)
            if not c:
                continue
            ax.plot(c["steps"], c[key], color=color, linewidth=2.0, marker="o", label=label)
        ax.set_title(title, color=INK, fontsize=10)
        ax.set_xlabel("Pretraining optimizer steps", color=INK2, fontsize=8)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle(
        "Cosine-LR pilots (X=100, tau=1, v_scale=0.1, batch 512, 1500 steps)",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "cosine_lr_pilots.png")
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)

    # also include lr at eval points in a small table
    lines = ["step | " + " | ".join(exp for exp in curves)]
    all_steps = sorted({s for c in curves.values() for s in c["steps"]})
    for step in all_steps:
        row = [str(step)]
        for exp in curves:
            c = curves[exp]
            if step in c["steps"]:
                idx = c["steps"].index(step)
                row.append(
                    f"val={c['val_loss'][idx]:.4f} (lr={c['lr'][idx]:.6g})"
                )
            else:
                row.append("-")
        lines.append(" | ".join(row))
    table_path = os.path.join(OUT_DIR, "cosine_lr_pilots.txt")
    with open(table_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out} and {table_path}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
