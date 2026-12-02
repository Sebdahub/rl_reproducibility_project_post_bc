#!/usr/bin/env python3
"""Poster figures for the Square experiment.

1. square_mean_success_4seeds.png: mean success curve +- 1 SE over seeds 42-45 (0-15.12M steps)
2. square_seed42_long_run.png:     seed 42 curves up to 30.24M (one seed, no error band)
3. square_seed45_followups.png:    seed 45, 20 vs 100 denoising steps and POSTBC alpha 1 vs 0.25 (one seed, 0-10.8M)
4. square_ours_vs_paper.png:       per method, our 4-seed mean (+ seed 42 to 30M) vs the paper's Fig. 4 (read off)

Reads the raw DPPO evaluation CSVs via scripts/analyze_square_results.py (same loading and checks).
Needs numpy + matplotlib. Usage (from the repository root):
    python scripts/plot_square_results.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_square_results import (  # noqa: E402
    FOLLOWUP_WINDOW_ITR,
    LABELS,
    METHODS,
    SEED_DIRS,
    WINDOW_ITR,
    load_curve,
    truncate,
)

# Project colours (validated: CVD separation >= 9 dE; sigma-BC green < 3:1 on white -> direct labels)
COLORS = {"bc": "#2a78d6", "postbc": "#eb6834", "sigma_bc": "#1baf7a"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def style_axes(ax, xmax: float) -> None:
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25))
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=11, length=0)
    ax.set_xlabel("Training environment steps (millions)", color=INK_2, fontsize=12)
    ax.set_ylabel("Success rate (%)", color=INK_2, fontsize=12)


def end_labels(ax, ends: dict[str, tuple[float, float]], min_gap: float = 6.0) -> None:
    x_text = ax.get_xlim()[1] * 1.025  # common column right of the plot
    """Direct labels at the line ends, spread apart vertically if needed (leader line back)."""
    order = sorted(ends, key=lambda m: ends[m][1])
    ys = [ends[m][1] for m in order]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for m, y in zip(order, ys):
        x, y0 = ends[m]
        ax.annotate(
            f"{LABELS[m]}  {y0:.0f}%",
            xy=(x, y0),
            xytext=(x_text, y),
            color=INK,
            fontsize=11,
            va="center",
            arrowprops=dict(arrowstyle="-", color=COLORS[m], lw=1) if abs(y - y0) > 0.5 or x_text - x > 0.04 * x_text else None,
            annotation_clip=False,
        )


def plot_mean(root: Path, out: Path) -> None:
    seeds = sorted(SEED_DIRS)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ends = {}
    for m in METHODS:
        curves = [truncate(load_curve(root / SEED_DIRS[s] / f"{m}_eval.csv"), WINDOW_ITR) for s in seeds]
        x = curves[0][1] / 1e6
        y = np.stack([c[2] for c in curves])
        mean = y.mean(axis=0)
        se = y.std(axis=0, ddof=1) / np.sqrt(len(seeds))
        ax.fill_between(x, mean - se, mean + se, color=COLORS[m], alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=COLORS[m], linewidth=2, solid_capstyle="round", label=LABELS[m])
        ends[m] = (x[-1], mean[-1])
    style_axes(ax, 15.12)
    end_labels(ax, ends)
    ax.legend(loc="upper left", frameon=False, fontsize=11, labelcolor=INK)
    ax.set_title(
        "Robomimic Square, DPPO fine-tuning: mean ± 1 SE over 4 training seeds",
        color=INK,
        fontsize=13,
        loc="left",
    )
    fig.text(
        0.01,
        0.01,
        "30 MH demos; 200 evaluation episodes every 0.72M steps; iteration 0 = pretrained policy.",
        color=INK_2,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 0.9, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def plot_long(root: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ends = {}
    for m in METHODS:
        _, steps, succ = load_curve(root / SEED_DIRS[42] / f"{m}_eval.csv")
        x = steps / 1e6
        ax.plot(x, succ, color=COLORS[m], linewidth=2, solid_capstyle="round", label=LABELS[m])
        ends[m] = (x[-1], succ[-1])
    ax.axhline(75, color=INK_2, linewidth=1, linestyle=(0, (1, 0)), alpha=0.4)
    style_axes(ax, 30.24)
    end_labels(ax, ends)
    ax.legend(loc="upper left", frameon=False, fontsize=11, labelcolor=INK)
    ax.set_title("Robomimic Square, seed 42 long run (one seed)", color=INK, fontsize=13, loc="left")
    fig.text(
        0.01,
        0.01,
        "Raw evaluations (200 episodes each, SE ≤ 3.5 points). POSTBC truncated at 29.52M. Line: 75% threshold.",
        color=INK_2,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.03, 0.9, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


# Paper, Fig. 4 (Square, DPPO), read off the plot (about +-3-5 points): success in % at 5M and 10M steps.
PAPER_POINTS = {"bc": ((5.0, 10.0), (10.0, 30.0)), "postbc": ((5.0, 35.0), (10.0, 68.0))}


def plot_followup(root: Path, out: Path) -> None:
    panels = [
        ("20 denoising steps (DPPO default; main runs)", [
            ("seed45_15M", "bc", COLORS["bc"], "-", "BC"),
            ("seed45_15M", "postbc", COLORS["postbc"], "-", "POSTBC α = 1"),
        ]),
        ("100 denoising steps (paper's pretraining table)", [
            ("seed45_td100_10M", "bc", COLORS["bc"], "-", "BC"),
            ("seed45_td100_10M", "postbc", COLORS["postbc"], (0, (4, 3)), "POSTBC α = 1"),
            ("seed45_td100_a0.25_10M", "postbc", COLORS["postbc"], "-", "POSTBC α = 0.25"),
        ]),
    ]
    xmax = FOLLOWUP_WINDOW_ITR * 72_000 / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200, sharey=True)
    for ax, (title, lines) in zip(axes, panels):
        ends = {}
        for d, m, color, style, label in lines:
            _, steps, succ = truncate(load_curve(root / d / f"{m}_eval.csv"), FOLLOWUP_WINDOW_ITR)
            ax.plot(steps / 1e6, succ, color=color, linestyle=style, linewidth=2, label=label)
            ends[label] = (steps[-1] / 1e6, succ[-1])
        for m, pts in PAPER_POINTS.items():
            ax.plot([x for x, _ in pts], [y for _, y in pts], linestyle="none", marker="o", markersize=8,
                    markerfacecolor="white", markeredgecolor=COLORS[m], markeredgewidth=2)
        style_axes(ax, xmax)
        ax.set_title(title, color=INK, fontsize=12, loc="left")
        ax.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=INK)
        for label, (x, y) in ends.items():
            ax.annotate(f"{y:.0f}%", xy=(x, y), xytext=(4, 0), textcoords="offset points", va="center",
                        color=INK, fontsize=10, annotation_clip=False)
    axes[1].set_ylabel("")
    fig.suptitle("Robomimic Square, seed 45: denoising steps and POSTBC noise weight (one seed)",
                 color=INK, fontsize=13, x=0.01, y=0.985, ha="left")
    fig.text(0.01, 0.01, "Same demonstrations, seed and POSTBC ensemble in all runs; 200 evaluation episodes per "
             "point.\nHollow circles: paper Fig. 4 at 5M and 10M (BC blue, PostBC orange), read off the plot.",
             color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 0.98, 0.97))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


# Paper, Fig. 4 (Square, DPPO, 5 seeds), read off the plot at 800 dpi (about +-3-5 points): (steps in M, success %).
PAPER_CURVES = {
    "bc": ((0, 6), (5, 10), (10, 30), (15, 50), (20, 64), (30, 81)),
    "postbc": ((0, 6), (5, 35), (10, 68), (15, 82), (20, 93), (30, 97)),
    "sigma_bc": ((0, 6), (5, 12), (10, 35), (15, 67), (20, 82), (30, 95)),
}


def plot_vs_paper(root: Path, out: Path) -> None:
    seeds = sorted(SEED_DIRS)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=200, sharey=True)
    for ax, m in zip(axes, METHODS):
        curves = [truncate(load_curve(root / SEED_DIRS[s] / f"{m}_eval.csv"), WINDOW_ITR) for s in seeds]
        x = curves[0][1] / 1e6
        y = np.stack([c[2] for c in curves])
        mean = y.mean(axis=0)
        se = y.std(axis=0, ddof=1) / np.sqrt(len(seeds))
        _, steps42, succ42 = load_curve(root / SEED_DIRS[42] / f"{m}_eval.csv")
        late = steps42 / 1e6 >= x[-1]
        ax.plot(steps42[late] / 1e6, succ42[late], color=COLORS[m], linewidth=1.2, alpha=0.55,
                label="Ours, seed 42 only (15-30M)")
        ax.fill_between(x, mean - se, mean + se, color=COLORS[m], alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=COLORS[m], linewidth=2.2, label="Ours, mean ± 1 SE (4 seeds)")
        px, py = zip(*PAPER_CURVES[m])
        ax.plot(px, py, color=INK_2, linewidth=1.6, linestyle=(0, (4, 3)), marker="o", markersize=7,
                markerfacecolor="white", markeredgecolor=INK_2, markeredgewidth=1.6, label="Paper Fig. 4 (read off)")
        style_axes(ax, 30.24)
        ax.set_title(LABELS[m], color=INK, fontsize=13, loc="left")
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
        # Ours at 10M / 15M = M2 of the analysis: mean of the evaluations at itr 130/140/150 and 190/200/210.
        for xm, itrs in ((10, (130, 140, 150)), (15, (190, 200, 210))):
            ours = mean[[i // 10 for i in itrs]].mean()
            paper = dict(PAPER_CURVES[m])[xm]
            ax.annotate(f"{ours - paper:+.0f}", xy=(xm, max(ours, paper) + 4), ha="center",
                        color=INK, fontsize=10)
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.suptitle("Robomimic Square, DPPO fine-tuning: our runs vs the paper (numbers: ours − paper at 10M and 15M)",
                 color=INK, fontsize=13, x=0.01, y=0.985, ha="left")
    fig.text(0.01, 0.01, "Ours: 30 MH demos, 20 denoising steps, 200 evaluation episodes every 0.72M steps; "
             "seed 42 alone continues to 30M (POSTBC truncated at 29.52M). Differences: 3-point means (M2).\nPaper: values read off Fig. 4 "
             "(5 seeds, 100 train denoising steps), accuracy about ±3-5 points; lines between read-off points are "
             "straight segments, not the paper's curve.", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 0.99, 0.97))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results/square"))
    args = parser.parse_args()
    plot_mean(args.results_dir, args.results_dir / "square_mean_success_4seeds.png")
    plot_long(args.results_dir, args.results_dir / "square_seed42_long_run.png")
    plot_followup(args.results_dir, args.results_dir / "square_seed45_followups.png")
    plot_vs_paper(args.results_dir, args.results_dir / "square_ours_vs_paper.png")
    print(f"Wrote {args.results_dir}/square_mean_success_4seeds.png, square_seed42_long_run.png, "
          "square_seed45_followups.png and square_ours_vs_paper.png")


if __name__ == "__main__":
    main()
