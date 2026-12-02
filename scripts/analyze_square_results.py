#!/usr/bin/env python3
"""Evaluate the Square experiment (BC vs POSTBC vs sigma-BC) with the metrics of the README.

Implements the "Evaluation plan (fixed before the first results)" of the README Square section:

  M1 (primary)  normalized trapezoidal AUC of the success curve over 0-15.12M training steps
                (area / 15.12M = average success over the first 15.12M steps)
  M2            success at 10M (mean of iterations 130/140/150) and 15M (mean of 190/200/210)
  M3            training steps until the CENTRED 3-point moving average of the success rate first
                reaches 50% / 75% (average at evaluation k = mean of evaluations k-1, k, k+1; only
                defined where both neighbours exist; not reached -> "> last evaluated step")
  M4            pretrained success (iteration 0)
  M5            cost: wall-clock time of ensemble, diffusion pretraining and DPPO per method, read from
                each run's pipeline_log.txt (all phases run one after another on the same GPU slice)

Comparisons are paired by training seed: POSTBC-BC, sigma-BC-BC, POSTBC-sigma-BC, reported per seed
and as mean +- standard error (SE = sample std / sqrt(n)). Decision rule (H1/H2): "supported" if the
mean paired difference is > 2 SE and positive in every seed; "contradicted" if it is < -2 SE;
otherwise "inconclusive". H3 (M4): "comparable" if |mean difference| < 2 SE.

Seed 42 was run to 30.24M steps; for the 4-seed comparison only its first 15.12M steps
(iterations 0-210) are used. The long-run view of seed 42 is reported separately.

Only needs numpy. Usage (from the repository root):
    python scripts/analyze_square_results.py
"""

from __future__ import annotations

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

import numpy as np

METHODS = ("bc", "postbc", "sigma_bc")
LABELS = {"bc": "BC", "postbc": "POSTBC", "sigma_bc": "σ-BC"}
# (minuend, subtrahend): difference = minuend - subtrahend
PAIRS = (("postbc", "bc"), ("sigma_bc", "bc"), ("postbc", "sigma_bc"))
SEED_DIRS = {
    42: "seed42_30M",
    43: "seed43_15M",
    44: "seed44_15M",
    45: "seed45_15M",
}
# Follow-up runs on seed 45 (not part of the 4-seed comparison): 100 denoising steps as in the paper's table, and
# POSTBC with a smaller alpha. Compared with seed 45's main run on the common window 0-10.8M (iterations 0-150).
FOLLOWUP_DIRS = ("seed45_td100_10M", "seed45_td100_a0.25_10M")
FOLLOWUP_CURVES = {  # label: (run directory, method)
    "BC, 20 steps": ("seed45_15M", "bc"),
    "POSTBC α = 1, 20 steps": ("seed45_15M", "postbc"),
    "BC, 100 steps": ("seed45_td100_10M", "bc"),
    "POSTBC α = 1, 100 steps": ("seed45_td100_10M", "postbc"),
    "POSTBC α = 0.25, 100 steps": ("seed45_td100_a0.25_10M", "postbc"),
}
FOLLOWUP_WINDOW_ITR = 150  # 10.8M training steps
FOLLOWUP_5M_ITR = 70  # 5.04M
STEPS_PER_ITR = 72_000  # 80k environment steps per iteration, 0.72M per 10 iterations (DPPO logs)
WINDOW_ITR = 210  # 15.12M training steps
M2_ITRS = {"10M": (130, 140, 150), "15M": (190, 200, 210)}
THRESHOLDS = (50.0, 75.0)
# Long run (seed 42): POSTBC stops at iteration 410 (29.52M, see postbc_TRUNCATED.txt),
# so the common window of all three methods ends there.
LONG_WINDOW_ITR = 410
LONG_POINTS = {"20M": (270, 280, 290), "29M": (390, 400, 410)}


# ---------------------------------------------------------------- loading


def load_curve(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (iterations, training env steps, success in %) from a DPPO eval CSV."""
    itr, steps, success = [], [], []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            itr.append(int(row["itr"]))
            steps.append(int(row["env_steps"]))
            success.append(100.0 * float(row["success_rate"]))
    itr_a, steps_a, succ_a = np.array(itr), np.array(steps), np.array(success)
    if not np.all(np.diff(itr_a) == 10) or itr_a[0] != 0:
        raise ValueError(f"{path}: expected evaluations at iterations 0, 10, 20, ...")
    if not np.array_equal(steps_a, itr_a * STEPS_PER_ITR):
        raise ValueError(f"{path}: env_steps != itr * {STEPS_PER_ITR}")
    return itr_a, steps_a, succ_a


def truncate(curve, max_itr: int):
    itr, steps, succ = curve
    if itr[-1] < max_itr:
        raise ValueError(f"curve ends at iteration {itr[-1]} < required {max_itr}")
    keep = itr <= max_itr
    return itr[keep], steps[keep], succ[keep]


# ---------------------------------------------------------------- metrics


def auc_normalized(curve) -> float:
    """M1: trapezoidal area under the success curve divided by the window length (in %)."""
    _, steps, succ = curve
    area = float(np.sum((succ[1:] + succ[:-1]) / 2.0 * np.diff(steps)))
    return area / float(steps[-1] - steps[0])


def mean_at(curve, itrs) -> float:
    """M2: mean success of the evaluations at the given iterations."""
    itr, _, succ = curve
    idx = [int(np.flatnonzero(itr == i)[0]) for i in itrs]
    return float(np.mean(succ[idx]))


def centred_moving_average(succ: np.ndarray) -> np.ndarray:
    """Centred 3-point moving average; NaN at the first and last evaluation (missing neighbour)."""
    ma = np.full(succ.shape, np.nan)
    ma[1:-1] = (succ[:-2] + succ[1:-1] + succ[2:]) / 3.0
    return ma


def time_to_threshold(curve, threshold: float) -> float | None:
    """M3: training steps of the first evaluation whose centred 3-point average is >= threshold.

    Returns None if never reached (report as "> last evaluated step").
    """
    _, steps, succ = curve
    ma = centred_moving_average(succ)
    hits = np.flatnonzero(ma >= threshold)  # NaN >= x is False
    return float(steps[hits[0]]) if hits.size else None


def seed_metrics(curve) -> dict:
    m = {
        "M1_auc_0_15M": auc_normalized(curve),
        "M2_success_10M": mean_at(curve, M2_ITRS["10M"]),
        "M2_success_15M": mean_at(curve, M2_ITRS["15M"]),
        "M4_pretrained": float(curve[2][0]),
    }
    for thr in THRESHOLDS:
        m[f"M3_steps_to_{int(thr)}"] = time_to_threshold(curve, thr)
    return m


# ---------------------------------------------------------------- cost (M5)

LOG_LINE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] (.*)$")


def run_cost(log_path: Path) -> dict:
    """M5: phase durations from a launcher log (pipeline_log.txt).

    Returns hours for the ensemble (None if it was not trained in this run) with the number of members
    trained in parallel, minutes of diffusion pretraining per method, and per DPPO run the hours, the
    number of iterations and seconds per iteration (None if the run never logged 'complete', e.g. the
    interrupted seed-42 POSTBC run).
    """
    events = []
    for line in log_path.read_text().splitlines():
        m = LOG_LINE.match(line)
        if m:
            events.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(2)))
    member_starts = [t for t, msg in events if re.match(r"Ensemble member \d+ started", msg)]
    ens_done = [t for t, msg in events if msg.startswith("Ensemble complete")]
    cost = {"ensemble_h": None, "ensemble_parallel": None, "pretrain_min": {}, "dppo": {}}
    if member_starts:
        done = next(t for t in ens_done if t >= member_starts[-1])
        cost["ensemble_h"] = (done - member_starts[0]).total_seconds() / 3600
        cost["ensemble_parallel"] = max(member_starts.count(t) for t in member_starts)
    started: dict[str, tuple[datetime, int]] = {}
    pre_start: dict[str, datetime] = {}
    for t, msg in events:
        if m := re.match(r"Pretraining (\w+) \(", msg):
            pre_start[m.group(1)] = t
        elif m := re.match(r"Pretraining (\w+) complete", msg):
            cost["pretrain_min"][m.group(1)] = (t - pre_start.pop(m.group(1))).total_seconds() / 60
        elif m := re.match(r"DPPO (\w+) started: (\d+) iterations", msg):
            started[m.group(1)] = (t, int(m.group(2)))
        elif m := re.match(r"DPPO (\w+) complete", msg):
            t0, n_itr = started.pop(m.group(1))
            sec = (t - t0).total_seconds()
            cost["dppo"][m.group(1)] = {"hours": sec / 3600, "iterations": n_itr, "sec_per_itr": sec / n_itr}
    for method, (_, n_itr) in started.items():  # started but never completed
        cost["dppo"][method] = {"hours": None, "iterations": n_itr, "sec_per_itr": None}
    return cost


# ---------------------------------------------------------------- statistics


def mean_se(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    se = float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")
    return float(np.mean(v)), se


def decision(diffs) -> str:
    """README decision rule for H1/H2 on paired differences."""
    mean, se = mean_se(diffs)
    if mean > 2 * se and all(d > 0 for d in diffs):
        return "supported"
    if mean < -2 * se:
        return "contradicted"
    return "inconclusive"


def comparable(diffs) -> str:
    """README rule for H3: comparable if |mean difference| < 2 SE."""
    mean, se = mean_se(diffs)
    return "comparable" if abs(mean) < 2 * se else "not comparable"


# ---------------------------------------------------------------- formatting


def fmt_steps(value: float | None, last_steps: float) -> str:
    return f"> {last_steps / 1e6:.2f}M" if value is None else f"{value / 1e6:.2f}M"


def md_table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results/square"))
    args = parser.parse_args()
    root: Path = args.results_dir

    # 4-seed comparison on 0-15.12M
    curves = {
        seed: {m: truncate(load_curve(root / d / f"{m}_eval.csv"), WINDOW_ITR) for m in METHODS}
        for seed, d in SEED_DIRS.items()
    }
    seeds = sorted(curves)
    window_end = float(WINDOW_ITR * STEPS_PER_ITR)
    metrics = {s: {m: seed_metrics(curves[s][m]) for m in METHODS} for s in seeds}

    # --- per-seed CSV
    metric_names = list(metrics[seeds[0]]["bc"].keys())
    per_seed_rows = []
    for s in seeds:
        for m in METHODS:
            row = {"seed": s, "method": m}
            row.update({k: ("" if v is None else round(v, 4)) for k, v in metrics[s][m].items()})
            per_seed_rows.append(row)
    with (root / "square_metrics_per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "method", *metric_names])
        w.writeheader()
        w.writerows(per_seed_rows)

    # --- paired differences (M1, M2, M4: in percentage points)
    diff_metrics = ["M1_auc_0_15M", "M2_success_10M", "M2_success_15M", "M4_pretrained"]
    diff_rows = []
    for a, b in PAIRS:
        for k in diff_metrics:
            d = [metrics[s][a][k] - metrics[s][b][k] for s in seeds]
            mean, se = mean_se(d)
            verdict = comparable(d) if k == "M4_pretrained" else decision(d)
            diff_rows.append(
                {
                    "difference": f"{a}-{b}",
                    "metric": k,
                    **{f"seed{s}": round(x, 4) for s, x in zip(seeds, d)},
                    "mean": round(mean, 4),
                    "se": round(se, 4),
                    "mean_over_se": round(mean / se, 3),
                    "all_seeds_positive": all(x > 0 for x in d),
                    "decision": verdict,
                }
            )
    with (root / "square_paired_differences.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys()))
        w.writeheader()
        w.writerows(diff_rows)

    # --- mean curves (for the plot / poster)
    with (root / "square_mean_curves.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["itr", "env_steps", *[f"{m}_{x}" for m in METHODS for x in ("mean", "se")]])
        itr, steps, _ = curves[seeds[0]]["bc"]
        cols = []
        for m in METHODS:
            stack = np.stack([curves[s][m][2] for s in seeds])
            cols.append(stack.mean(axis=0))
            cols.append(stack.std(axis=0, ddof=1) / np.sqrt(len(seeds)))
        for i in range(len(itr)):
            w.writerow([itr[i], steps[i], *[round(float(c[i]), 4) for c in cols]])

    # --- long run (seed 42)
    long_curves = {m: load_curve(root / SEED_DIRS[42] / f"{m}_eval.csv") for m in METHODS}
    long_rows = []
    for m in METHODS:
        c_full = long_curves[m]
        c_common = truncate(c_full, LONG_WINDOW_ITR)
        last = float(c_full[1][-1])
        long_rows.append(
            [
                LABELS[m],
                f"{auc_normalized(c_common):.1f}",
                f"{mean_at(c_full, LONG_POINTS['20M']):.1f}",
                f"{mean_at(c_full, LONG_POINTS['29M']):.1f}",
                fmt_steps(time_to_threshold(c_full, 50.0), last),
                fmt_steps(time_to_threshold(c_full, 75.0), last),
                f"{c_full[2][-1]:.1f} (itr {c_full[0][-1]})",
            ]
        )
    t75 = {m: time_to_threshold(long_curves[m], 75.0) for m in METHODS}

    # --- Markdown summary
    out = ["# Square: evaluation summary (generated by scripts/analyze_square_results.py)", ""]
    out.append(
        "Success rates in %, differences in percentage points. Seeds 42-45; seed 42 restricted to "
        "iterations 0-210 (0-15.12M training steps). SE = sample standard deviation / sqrt(4). "
        "M3 uses the centred 3-point moving average (evaluations k-1, k, k+1)."
    )
    out += ["", "## Per seed (0-15.12M)", ""]
    rows = []
    for s in seeds:
        for m in METHODS:
            v = metrics[s][m]
            rows.append(
                [
                    s,
                    LABELS[m],
                    f"{v['M1_auc_0_15M']:.1f}",
                    f"{v['M2_success_10M']:.1f}",
                    f"{v['M2_success_15M']:.1f}",
                    fmt_steps(v["M3_steps_to_50"], window_end),
                    fmt_steps(v["M3_steps_to_75"], window_end),
                    f"{v['M4_pretrained']:.1f}",
                ]
            )
    header = ["Seed", "Method", "M1 AUC 0-15M", "M2 @10M", "M2 @15M", "M3 50%", "M3 75%", "M4 pretrained"]
    out.append(md_table(header, rows))

    out += ["", "## Mean ± SE over 4 seeds", ""]
    rows = []
    for m in METHODS:
        r = [LABELS[m]]
        for k in ("M1_auc_0_15M", "M2_success_10M", "M2_success_15M", "M4_pretrained"):
            mean, se = mean_se([metrics[s][m][k] for s in seeds])
            r.append(f"{mean:.1f} ± {se:.1f}")
        for thr in THRESHOLDS:
            n_reached = sum(metrics[s][m][f"M3_steps_to_{int(thr)}"] is not None for s in seeds)
            r.append(f"{n_reached}/4 seeds")
        rows.append(r)
    out.append(
        md_table(["Method", "M1 AUC 0-15M", "M2 @10M", "M2 @15M", "M4 pretrained", "reach 50%", "reach 75%"], rows)
    )

    out += ["", "## Paired differences and decision rule", ""]
    rows = []
    for r in diff_rows:
        a, b = r["difference"].split("-")
        rows.append(
            [
                f"{LABELS[a]} − {LABELS[b]}",
                r["metric"],
                *[f"{r[f'seed{s}']:+.1f}" for s in seeds],
                f"{r['mean']:+.1f} ± {r['se']:.1f}",
                r["decision"],
            ]
        )
    out.append(md_table(["Difference", "Metric", *[f"s{s}" for s in seeds], "Mean ± SE", "Decision"], rows))
    out += [
        "",
        "Decision rule (M1/M2): supported = mean > 2 SE and positive in every seed; contradicted = "
        "mean < −2 SE; otherwise inconclusive. M4 (H3): comparable = |mean| < 2 SE. With n = 4 this "
        "is descriptive, not a significance test. The rule is formally defined for M1 (H1, H2); "
        "M2 verdicts are given for information only.",
    ]

    out += ["", "## Seed 42 long run (0-30.24M, one seed)", ""]
    out.append(
        md_table(
            ["Method", "AUC 0-29.52M", "@20M (itr 270-290)", "@29M (itr 390-410)", "M3 50%", "M3 75%", "Last eval"],
            long_rows,
        )
    )
    if t75["bc"] is not None and t75["postbc"] is not None:
        out += ["", f"H4: steps to 75% BC / POSTBC = {t75['bc'] / t75['postbc']:.3f} (paper ≈ 2)."]
    out += [
        "",
        "POSTBC is truncated at 29.52M (iteration 410; see seed42_30M/postbc_TRUNCATED.txt), so the AUC "
        "uses the common window 0-29.52M. M3 uses each method's full curve.",
    ]
    # --- seed-45 follow-ups (one seed, 0-10.8M)
    fu_rows = []
    for label, (d, m) in FOLLOWUP_CURVES.items():
        c = truncate(load_curve(root / d / f"{m}_eval.csv"), FOLLOWUP_WINDOW_ITR)
        fu_rows.append([label, f"{c[2][0]:.1f}", f"{mean_at(c, (FOLLOWUP_5M_ITR,)):.1f}",
                        f"{mean_at(c, M2_ITRS['10M']):.1f}", f"{auc_normalized(c):.1f}"])
    out += ["", "## Seed-45 follow-ups (one seed, 0-10.8M)", ""]
    out.append(
        "Same 30 demonstrations, seed and POSTBC ensemble in every row; rows differ only in the number of denoising "
        "steps (DPPO fine-tunes the last 10 in all runs) and POSTBC's alpha. Paper (Fig. 4, read off): BC ~30% and "
        "PostBC ~68% at 10M."
    )
    out.append("")
    out.append(md_table(["Run", "Pretrained", "@5.04M", "@10M (itr 130-150)", "AUC 0-10.8M"], fu_rows))

    # --- M5: cost (wall-clock, one GPU slice, phases run one after another)
    cost_runs = {d: run_cost(root / d / "pipeline_log.txt") for d in [*SEED_DIRS.values(), *FOLLOWUP_DIRS]}
    cost_rows = []
    for d, c in cost_runs.items():
        if c["ensemble_h"] is not None:
            cost_rows.append({"run": d, "phase": "ensemble", "method": "postbc", "hours": round(c["ensemble_h"], 3),
                              "iterations": "", "sec_per_itr": "", "members_in_parallel": c["ensemble_parallel"]})
        for m, minutes in c["pretrain_min"].items():
            cost_rows.append({"run": d, "phase": "pretraining", "method": m, "hours": round(minutes / 60, 3),
                              "iterations": "", "sec_per_itr": "", "members_in_parallel": ""})
        for m, v in c["dppo"].items():
            cost_rows.append({"run": d, "phase": "dppo", "method": m,
                              "hours": "" if v["hours"] is None else round(v["hours"], 3), "iterations": v["iterations"],
                              "sec_per_itr": "" if v["sec_per_itr"] is None else round(v["sec_per_itr"], 1),
                              "members_in_parallel": ""})
    with (root / "square_cost.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cost_rows[0].keys()))
        w.writeheader()
        w.writerows(cost_rows)

    main_costs = [cost_runs[SEED_DIRS[s]] for s in seeds]
    out += ["", "## M5: cost (wall-clock on one A100 MIG 2g.20gb slice, 24 CPUs)", ""]
    rows = []
    for s in seeds:
        c = cost_runs[SEED_DIRS[s]]
        dppo = [c["dppo"][m] for m in METHODS]
        rows.append([
            s,
            f"{c['ensemble_h']:.2f} h ({c['ensemble_parallel']} parallel)",
            " / ".join(f"{c['pretrain_min'][m]:.0f}" for m in METHODS),
            " / ".join("n/a" if v["hours"] is None else f"{v['hours']:.1f}" for v in dppo),
            " / ".join("n/a" if v["sec_per_itr"] is None else f"{v['sec_per_itr']:.0f}" for v in dppo),
            dppo[0]["iterations"],
        ])
    out.append(md_table(["Seed", "Ensemble (10 members)", "Pretraining min BC / POSTBC / σ-BC",
                         "DPPO h BC / POSTBC / σ-BC", "DPPO s/iteration", "Iterations"], rows))
    sec_itr = {m: [c["dppo"][m]["sec_per_itr"] for c in main_costs if c["dppo"][m]["sec_per_itr"] is not None]
               for m in METHODS}
    pre = {m: [c["pretrain_min"][m] for c in main_costs] for m in METHODS}
    ens5 = [c["ensemble_h"] for c in main_costs if c["ensemble_parallel"] == 5]
    rows = []
    for m in METHODS:
        dppo_h = np.mean(sec_itr[m]) * (WINDOW_ITR + 1) / 3600
        ens_h = float(np.mean(ens5)) if m == "postbc" else 0.0
        pre_h = float(np.mean(pre[m])) / 60
        rows.append([LABELS[m], "-" if m != "postbc" else f"{ens_h:.2f}", f"{pre_h:.2f}",
                     f"{np.mean(sec_itr[m]):.0f} (n={len(sec_itr[m])}, {min(sec_itr[m]):.0f}-{max(sec_itr[m]):.0f})",
                     f"{dppo_h:.1f}", f"{ens_h + pre_h + dppo_h:.1f}"])
    out.append("")
    out.append(md_table(["Method", "Ensemble h (5 parallel)", "Pretraining h", "DPPO s/iteration (range)",
                         f"DPPO h for {WINDOW_ITR + 1} iterations", "Total h per seed (15.12M)"], rows))
    logged = sum(r["hours"] for r in cost_rows if r["hours"] != "" and r["run"] in SEED_DIRS.values())
    out += [
        "",
        f"Sum of all logged phases of the four main runs: {logged:.0f} h. Not included: the interrupted seed-42 "
        "POSTBC DPPO run (no end time in the pipeline log; it ran from 18 Nov 13:10 until the RenkuLab maintenance "
        "pause on 19 Nov at about 08:00, roughly 19 h), setup, data download and idle time. DPPO time includes the "
        "evaluation rounds (every 10th iteration, 200 episodes). Variation between runs (e.g. seed 43 POSTBC/σ-BC "
        "~190-200 s/iteration vs ~155-165 otherwise) most likely reflects load on the shared node, not the method.",
    ]
    fu = []
    for d in FOLLOWUP_DIRS:
        c = cost_runs[d]
        for m, v in c["dppo"].items():
            fu.append([d, LABELS[m], f"{c['pretrain_min'][m]:.0f}", f"{v['hours']:.1f}", f"{v['sec_per_itr']:.0f}",
                       v["iterations"]])
    if fu:
        out += ["", "Follow-up runs (100 denoising steps; ensemble reused, so no ensemble time):", ""]
        out.append(md_table(["Run", "Method", "Pretraining min", "DPPO h", "DPPO s/iteration", "Iterations"], fu))

    (root / "square_summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(
        f"\nWrote {root}/square_summary.md, square_metrics_per_seed.csv, "
        "square_paired_differences.csv, square_mean_curves.csv, square_cost.csv"
    )


if __name__ == "__main__":
    main()
