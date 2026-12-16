#!/usr/bin/env python3
"""Figures for the A0 poster (also usable in the report), drawn at their printed size.

F1 poster_f1_square_vs_paper:  Square, our 4-seed mean (+ seed 42 alone, 0-30M) vs the paper's Fig. 4, one panel per method
F3 poster_f3_square_per_seed:  Square, paired differences of M1 (average success 0-15.12M) per training seed
F4 poster_f4_square_clues:     Square seed 45, success at 10M for 20 vs 100 denoising steps and POSTBC alpha 1 vs 0.25
F5 poster_f5_lift_diff:        Lift, POSTBC - BC per demonstration count: before practice (CP0) and averaged (AUC)

All numbers come from the tracked result files (same loading as scripts/analyze_square_results.py). Figure sizes are
in printed inches (the poster is A0); font sizes are printed points. Output: SVG (text as paths) and PNG.

Colours (shared with the report): POSTBC = UZH blue, BC = dark grey, sigma-BC = UZH orange, paper = dashed grey.

Usage (from the repository root; needs numpy + matplotlib):
    uv run --no-project --with matplotlib --with numpy python scripts/plot_poster_figures.py \
        [--font-dir DIR_WITH_SourceSans3-{Regular,Semibold}.ttf]
Without --font-dir, matplotlib's default font is used (layout may shift slightly).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_square_results import (  # noqa: E402
    M2_ITRS,
    METHODS,
    PAIRS,
    SEED_DIRS,
    WINDOW_ITR,
    load_curve,
    truncate,
)
from plot_square_results import PAPER_CURVES  # noqa: E402

COLORS = {"bc": "#4D4D4D", "postbc": "#0028A5", "sigma_bc": "#FC4C02"}
LIGHT_BLUE = "#7C90D6"
PAPER = "#8A8A8A"
INK, INK_2, GRID = "#1A1A1A", "#4D4D4D", "#DDDDDD"
LABELS = {"bc": "BC", "postbc": "POSTBC", "sigma_bc": "σ-BC"}

TICK, LABEL, NOTE = 21, 21, 18  # printed points (= 28, 28, 24 px on the 96-px-per-inch canvas, same as poster body and caption text)


def _trapz(y, x) -> float:
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def setup_font(font_dir: Path | None) -> None:
    if font_dir is not None:
        for f in sorted(font_dir.glob("SourceSans3-*.ttf")):
            font_manager.fontManager.addfont(str(f))
        plt.rcParams["font.family"] = "Source Sans 3"
    plt.rcParams.update({"svg.fonttype": "path", "axes.unicode_minus": True})


def clean_axes(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(colors=INK_2, labelsize=TICK, length=0, pad=8)
    if grid_axis:
        getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=1.5)
    ax.set_axisbelow(True)


def save(fig, out_dir: Path, name: str) -> None:
    for ext in ("svg", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", facecolor="white", dpi=150 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def mean_se(root: Path, m: str):
    curves = [truncate(load_curve(root / SEED_DIRS[s] / f"{m}_eval.csv"), WINDOW_ITR) for s in sorted(SEED_DIRS)]
    y = np.stack([c[2] for c in curves])
    return curves[0][1] / 1e6, y.mean(axis=0), y.std(axis=0, ddof=1) / np.sqrt(len(curves))


def f1_vs_paper(root: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(20.3, 6.93), sharey=True)
    for ax, m in zip(axes, ("bc", "postbc", "sigma_bc")):
        x, mean, se = mean_se(root, m)
        _, s42, y42 = load_curve(root / SEED_DIRS[42] / f"{m}_eval.csv")
        ax.axhline(75, color=INK_2, linewidth=1.5, linestyle=(0, (2, 3)))
        ax.plot(s42 / 1e6, y42, color=COLORS[m], linewidth=2.5, alpha=0.45)
        ax.fill_between(x, mean - se, mean + se, color=COLORS[m], alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=COLORS[m], linewidth=5, solid_capstyle="round")
        px, py = zip(*PAPER_CURVES[m])
        ax.plot(px, py, color=PAPER, linewidth=3.5, linestyle=(0, (3, 2)), marker="o", markersize=14,
                markerfacecolor="white", markeredgecolor=PAPER, markeredgewidth=3)
        ax.set_xlim(0, 30.5)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
        clean_axes(ax)
        ax.set_title(LABELS[m], color=COLORS[m], fontsize=27, fontweight="semibold", loc="left", pad=14)
        ax.set_xlabel("Environment steps (millions)", color=INK_2, fontsize=LABEL)
    axes[0].set_ylabel("Success rate (%)", color=INK_2, fontsize=LABEL)
    handles = [
        Line2D([], [], color=INK_2, linewidth=5, label="Ours: mean ± SE of 4 seeds"),
        Line2D([], [], color=INK_2, linewidth=2.5, alpha=0.45, label="Ours: seed 42 alone (run to 30M)"),
        Line2D([], [], color=PAPER, linewidth=3.5, linestyle=(0, (3, 2)), marker="o", markersize=14,
               markerfacecolor="white", markeredgewidth=3, label="Paper (read off its Fig. 4)"),
        Line2D([], [], color=INK_2, linewidth=1.5, linestyle=(0, (2, 3)), label="75% success"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=NOTE, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.77 / 6.93, 1, 1), w_pad=3)
    save(fig, out, "poster_f1_square_vs_paper")


def m1_per_seed(root: Path) -> dict[str, np.ndarray]:
    """M1 = trapezoidal AUC 0-15.12M / 15.12M, per seed (same definition as analyze_square_results.py)."""
    res = {}
    for m in METHODS:
        vals = []
        for s in sorted(SEED_DIRS):
            _, steps, succ = truncate(load_curve(root / SEED_DIRS[s] / f"{m}_eval.csv"), WINDOW_ITR)
            vals.append(_trapz(succ, steps) / steps[-1])
        res[m] = np.array(vals)
    return res


def check_against_csv(root: Path, m1: dict[str, np.ndarray]) -> None:
    """Fail loudly if our M1 differences disagree with the tracked analysis output."""
    with (root / "square_paired_differences.csv").open(newline="") as f:
        rows = {r["difference"]: r for r in csv.DictReader(f) if r["metric"] == "M1_auc_0_15M"}
    for a, b in PAIRS:
        tracked = [float(rows[f"{a}-{b}"][f"seed{s}"]) for s in sorted(SEED_DIRS)]
        if not np.allclose(m1[a] - m1[b], tracked, atol=1e-3):
            raise SystemExit(f"M1 {a}-{b} disagrees with square_paired_differences.csv")


def f3_per_seed(root: Path, out: Path) -> None:
    m1 = m1_per_seed(root)
    check_against_csv(root, m1)
    rows = [("postbc", "POSTBC − BC"), ("sigma_bc", "σ-BC − BC")]
    fig, ax = plt.subplots(figsize=(9.77, 3.4))
    for i, (m, label) in enumerate(rows):
        y = len(rows) - 1 - i
        d = m1[m] - m1["bc"]
        mean, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        ax.plot([mean - 2 * se, mean + 2 * se], [y, y], color=COLORS[m], linewidth=6, alpha=0.3,
                solid_capstyle="round")
        ax.plot([mean, mean], [y - 0.22, y + 0.22], color=COLORS[m], linewidth=4)
        ax.scatter(d, np.full(len(d), y), s=260, color=COLORS[m], edgecolor="white", linewidth=2, zorder=3)
        ax.text(-22.5, y, label, ha="right", va="center", fontsize=LABEL, color=COLORS[m], fontweight="semibold")
    ax.axvline(0, color=INK, linewidth=2)
    ax.set_xlim(-21, 13)
    ax.set_ylim(-0.7, 1.9)
    ax.set_yticks([])
    ax.set_xticks([-20, -10, 0, 10])
    clean_axes(ax, grid_axis="x")
    ax.set_xlabel("Difference in average success (points)", color=INK_2, fontsize=LABEL)
    ax.text(-0.6, 1.62, "← worse than BC", ha="right", va="center", fontsize=NOTE, color=INK_2)
    ax.text(0.6, 1.62, "better →", ha="left", va="center", fontsize=NOTE, color=INK_2)
    # Legend (dots = runs, tick = mean, band = mean +- 2 SE) goes into the poster caption.
    fig.tight_layout()
    fig.subplots_adjust(left=0.27)
    save(fig, out, "poster_f3_square_per_seed")


def success_at_10m(path: Path) -> float:
    itr, _, succ = load_curve(path)
    return float(np.mean([succ[list(itr).index(i)] for i in M2_ITRS["10M"]]))


def f4_clues(root: Path, out: Path) -> None:
    bars = [  # (group, label, file, colour, filled)
        (0, "BC", "seed45_15M/bc_eval.csv", COLORS["bc"], True),
        (0, "POSTBC", "seed45_15M/postbc_eval.csv", COLORS["postbc"], True),
        (1, "BC", "seed45_td100_10M/bc_eval.csv", COLORS["bc"], True),
        (1, "POSTBC\nfull noise", "seed45_td100_10M/postbc_eval.csv", COLORS["postbc"], True),
        (1, "POSTBC\n¼ noise", "seed45_td100_a0.25_10M/postbc_eval.csv", COLORS["postbc"], False),
    ]
    xs = [0, 1, 2.6, 3.6, 4.6]
    plt.rcParams["hatch.color"] = COLORS["postbc"]
    plt.rcParams["hatch.linewidth"] = 2.5
    fig_h = 10.1
    fig, ax = plt.subplots(figsize=(9.77, fig_h))
    for x, (_, label, f, color, filled) in zip(xs, bars):
        v = success_at_10m(root / f)
        ax.bar(x, v, width=0.78, color=color if filled else "white", edgecolor=color, linewidth=4,
               hatch=None if filled else "//")
        # filled bars: label inside the bar top (clear of the dashed paper lines); hatched bar: label above
        if filled:
            ax.text(x, v - 2, f"{v:.0f}%", ha="center", va="top", fontsize=LABEL, color="white",
                    fontweight="semibold", zorder=5)
        else:
            ax.text(x, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=LABEL, color=color,
                    fontweight="semibold", zorder=5)
    handles = []
    for y, color, text in ((30, COLORS["bc"], "paper's BC ≈ 30%"), (68, COLORS["postbc"], "paper's POSTBC ≈ 68%")):
        ax.axhline(y, color=color, linewidth=2.5, linestyle=(0, (4, 3)), zorder=2)
        handles.append(Line2D([], [], color=color, linewidth=2.5, linestyle=(0, (4, 3)), label=text))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              fontsize=NOTE, handlelength=2.2)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[1] for b in bars], fontsize=TICK, color=INK)
    ax.set_xlim(-0.6, 5.2)
    ax.set_ylim(0, 78)
    ax.set_yticks([0, 25, 50, 75])
    clean_axes(ax)
    ax.set_ylabel("Success at 10M (%)", color=INK_2, fontsize=LABEL)
    for xc, text in ((0.5, "20 denoising steps\n(our main runs)"), (3.6, "100 denoising steps\n(paper's setting)")):
        ax.annotate(text, xy=(xc, 0), xycoords=("data", "axes fraction"), xytext=(0, -88), textcoords="offset points",
                    ha="center", va="top", fontsize=LABEL, color=INK, fontweight="semibold", annotation_clip=False)
    fig.tight_layout(rect=(0, 0.81 / fig_h, 1, 1))
    save(fig, out, "poster_f4_square_clues")


def lift_rows(path: Path):
    data = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["training_seed"]), int(r["num_demos"]), r["method"])
            data.setdefault(key, {})[int(r["checkpoint"])] = float(r["success_percent"])
    return data


def f5_lift(lift_csv: Path, out: Path) -> None:
    data = lift_rows(lift_csv)
    seeds = sorted({k[0] for k in data})
    cps = [0, 25, 50, 75, 99]

    def auc(c):
        return _trapz([c[p] for p in cps], cps) / 99

    fig, ax = plt.subplots(figsize=(9.77, 6.45))
    w = 0.36
    for k in range(1, 6):
        before = [data[(s, k, "postbc")][0] - data[(s, k, "bc")][0] for s in seeds]
        avg = [auc(data[(s, k, "postbc")]) - auc(data[(s, k, "bc")]) for s in seeds]
        for dx, vals, color in ((-w / 2 - 0.02, before, LIGHT_BLUE), (w / 2 + 0.02, avg, COLORS["postbc"])):
            ax.bar(k + dx, np.mean(vals), width=w, color=color)
            ax.scatter(np.full(len(vals), k + dx), vals, s=70, color=INK, zorder=3, edgecolor="white", linewidth=1)
    ax.axhline(0, color=INK, linewidth=2)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Number of demonstrations", color=INK_2, fontsize=LABEL)
    ax.set_ylabel("POSTBC minus BC (points)", color=INK_2, fontsize=LABEL)
    ax.set_ylim(-20, 35)
    ax.set_yticks([-20, -10, 0, 10, 20, 30])
    clean_axes(ax)
    handles = [Patch(color=LIGHT_BLUE, label="pretrained (before RL)"), Patch(color=COLORS["postbc"], label="averaged over RL fine-tuning"),
               Line2D([], [], marker="o", linestyle="none", markersize=9, color=INK, label="one seed")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=NOTE, ncol=2,
              handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout()
    save(fig, out, "poster_f5_lift_diff")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results/square"))
    parser.add_argument("--lift-csv", type=Path, default=Path("results/lift/three_seed/checkpoint_by_seed.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/poster"))
    parser.add_argument("--font-dir", type=Path, default=None)
    args = parser.parse_args()
    setup_font(args.font_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    f1_vs_paper(args.results_dir, args.out_dir)
    f3_per_seed(args.results_dir, args.out_dir)
    f4_clues(args.results_dir, args.out_dir)
    f5_lift(args.lift_csv, args.out_dir)
    print(f"Wrote 4 figures (SVG + PNG) to {args.out_dir}/")


if __name__ == "__main__":
    main()
