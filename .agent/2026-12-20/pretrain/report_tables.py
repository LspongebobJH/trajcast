"""Generate markdown result tables from plot_results.py output."""

import argparse
import json


def fmt(value, digits=4):
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default=".agent/2026-12-20/pretrain/figs/results.json",
    )
    parser.add_argument(
        "--out",
        default=".agent/2026-12-20/pretrain/report_tables.md",
    )
    args = parser.parse_args()
    with open(args.results) as f:
        data = json.load(f)

    lines = ["# Result tables", ""]
    lines += ["## Pretraining summary", ""]
    lines += [
        "| arm | exp | best val MSE | step | edge_vector | edge_length | three_body_angle |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, summary in data["summary"]["pretrain"].items():
        lines.append(
            "| {arm} | `{exp}` | {best} | {step} | {ev} | {el} | {tba} |".format(
                arm=arm,
                exp=summary.get("exp"),
                best=fmt(summary.get("best_val_loss"), 5),
                step=summary.get("best_step"),
                ev=fmt(summary.get("best_val_edge_vector"), 4),
                el=fmt(summary.get("best_val_edge_length"), 4),
                tba=fmt(summary.get("best_val_three_body_angle"), 4),
            )
        )
    lines.append("")

    for y in [100, 80, 60, 40, 20]:
        lines += [f"## Finetuning results at Y={y}%", ""]
        lines += [
            "| arm | seeds | ADE mean±std | FDE mean±std | best val loss mean±std | NaN / exploded windows |",
            "|---|---|---|---|---|---|",
        ]
        for arm in data.get("arms", []):
            entry = data["finetune"].get(str(y), {}).get(arm)
            if not entry:
                continue
            s = entry["summary"]
            lines.append(
                "| {arm} | {n} | {ade}±{ade_s} | {fde}±{fde_s} | {val}±{val_s} | {nan} / {exp} |".format(
                    arm=arm,
                    n=s.get("num_seeds", 0),
                    ade=fmt(s.get("ade_mean_mean"), 5),
                    ade_s=fmt(s.get("ade_mean_std"), 5),
                    fde=fmt(s.get("fde_mean_mean"), 5),
                    fde_s=fmt(s.get("fde_mean_std"), 5),
                    val=fmt(s.get("best_val_loss_mean"), 4),
                    val_s=fmt(s.get("best_val_loss_std"), 4),
                    nan=s.get("nan_windows_total", 0),
                    exp=s.get("exploded_windows_total", 0),
                )
            )
        lines.append("")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
