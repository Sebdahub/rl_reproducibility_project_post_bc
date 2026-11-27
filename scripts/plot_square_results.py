#!/usr/bin/env python3
"""Poster figures for the Square experiment.

1. square_mean_success_4seeds.png: mean success curve +- 1 SE over seeds 42-45 (0-15.12M steps)
2. square_seed42_long_run.png:     seed 42 curves up to 30.24M (one seed, no error band)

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results/square"))
    args = parser.parse_args()
    plot_mean(args.results_dir, args.results_dir / "square_mean_success_4seeds.png")
    plot_long(args.results_dir, args.results_dir / "square_seed42_long_run.png")
    print(f"Wrote {args.results_dir}/square_mean_success_4seeds.png and square_seed42_long_run.png")


if __name__ == "__main__":
    main()
