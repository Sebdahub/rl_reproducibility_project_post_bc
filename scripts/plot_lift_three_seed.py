#!/usr/bin/env python3
"""Reproduce Lift BC/POSTBC/sigma-BC visualizations from W&B-exported CSVs.

Usage:
 python scripts/plot_lift_three_seed.py

Default input: experiments/lift_results_export/three_seed_analysis/wandb_publication/checkpoint_by_seed.csv
Default output: results/lift/three_seed/figures/
Paths are resolved relative to the repository root (parent of scripts/), regardless
of the current working directory. --data-dir and --out-dir can override defaults.

Required input: checkpoint_by_seed.csv (225 rows; columns training_seed,num_demos,
method,checkpoint,success_percent). Optionally auc_by_seed.csv; if absent AUC is
calculated using the normalized trapezoid rule over checkpoint indices 0..99.
No W&B credentials or raw checkpoint files are required.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SEEDS = (43, 44, 45)
KS = (1, 2, 3, 4, 5)
CPS = (0, 25, 50, 75, 99)
METHODS = ('bc', 'postbc', 'sigma_bc')
LABELS = {'bc': 'BC', 'postbc': 'POSTBC', 'sigma_bc': 'σ-BC'}
COLORS = {'bc': '#2563eb', 'postbc': '#dc2626', 'sigma_bc': '#16a34a'}


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load_checkpoints(path):
    if not path.is_file():
        raise SystemExit(f'Missing {path}. Export checkpoint_by_seed.csv from the W&B artifact; see README.')
    out = {}
    for row in read_csv(path):
        key = (int(row['training_seed']), int(row['num_demos']), row['method'].strip().lower(), int(row['checkpoint']))
        if key in out:
            raise ValueError(f'Duplicate checkpoint row: {key}')
        out[key] = float(row['success_percent'])
    expected = {(s, k, m, cp) for s in SEEDS for k in KS for m in METHODS for cp in CPS}
    if set(out) != expected:
        raise ValueError(f'Checkpoint grid incomplete: {len(expected-set(out))} missing, {len(set(out)-expected)} unexpected')
    return out


def summarize(data):
    summary = {}
    auc = {}
    for k in KS:
        for m in METHODS:
            for cp in CPS:
                values = np.array([data[s, k, m, cp] for s in SEEDS], dtype=float)
                summary[k, m, cp] = (float(values.mean()), float(values.std(ddof=1)))
            for s in SEEDS:
                y = np.array([data[s, k, m, cp] for cp in CPS])
                auc[s, k, m] = float(np.trapz(y, x=np.array(CPS)) / (CPS[-1]-CPS[0]))
    return summary, auc


def write_rows(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def style(ax, title, xlabel='DPPO checkpoint', ylabel='Success rate (%)'):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.22, axis='y')
    ax.spines[['top', 'right']].set_visible(False)


def save(fig, dest):
    fig.tight_layout()
    fig.savefig(dest, dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo_root = Path(__file__).resolve().parent.parent
    parser.add_argument('--data-dir', type=Path, default=repo_root / 'experiments' / 'lift_results_export' / 'three_seed_analysis' / 'wandb_publication',
                        help='Directory containing checkpoint_by_seed.csv (default: experiments/lift_results_export/three_seed_analysis/wandb_publication)')
    parser.add_argument('--out-dir', type=Path, default=repo_root / 'results' / 'lift' / 'three_seed' / 'figures',
                        help='Directory for plots and regenerated CSV summaries')
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_checkpoints(args.data_dir / 'checkpoint_by_seed.csv')
    summary, auc = summarize(data)

    for k in KS:
        fig, ax = plt.subplots(figsize=(8, 5))
        for m in METHODS:
            means = [summary[k,m,cp][0] for cp in CPS]
            sds = [summary[k,m,cp][1] for cp in CPS]
            ax.errorbar(CPS, means, yerr=sds, color=COLORS[m], marker='o', capsize=3, label=LABELS[m])
        style(ax, f'Lift | k={k} demonstrations | mean ± SD across 3 training seeds')
        ax.set_ylim(0, 105)
        ax.legend()
        save(fig, args.out_dir / f'mean_sd_k{k}.png')

        fig, ax = plt.subplots(figsize=(8, 5))
        for m in METHODS:
            for s in SEEDS:
                ax.plot(CPS, [data[s,k,m,cp] for cp in CPS], color=COLORS[m],
                        linestyle={43:'-',44:'--',45:':'}[s], marker='o', markersize=3,
                        alpha=.85, label=f'{LABELS[m]} · seed {s}')
        style(ax, f'Lift | k={k} | individual training seeds')
        ax.set_ylim(0, 105)
        ax.legend(ncol=3, fontsize=8, loc='lower right')
        save(fig, args.out_dir / f'individual_seeds_k{k}.png')

    for cp, name, title in [(0, 'pretrained_cp0.png', 'Pretrained actor baseline (CP0)'),
                             (99, 'final_cp99.png', 'Final success (CP99)')]:
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(KS))
        for i,m in enumerate(METHODS):
            means = [summary[k,m,cp][0] for k in KS]
            sds = [summary[k,m,cp][1] for k in KS]
            ax.bar(x + (i-1)*.25, means, width=.24, yerr=sds, capsize=3,
                   color=COLORS[m], alpha=.85, label=LABELS[m])
        ax.set_xticks(x, KS)
        style(ax, f'Lift | {title} | mean ± SD', 'Number of demonstrations')
        ax.set_ylim(0, 110)
        ax.legend()
        save(fig, args.out_dir / name)

    for name, title, measure in [
        ('normalized_auc.png', 'Normalized learning-curve AUC', lambda s,k,m: auc[s,k,m]),
        ('improvement_cp0_cp99.png', 'CP0 → CP99 improvement',
         lambda s,k,m: data[s,k,m,99] - data[s,k,m,0])]:
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(KS))
        for i,m in enumerate(METHODS):
            values = [[measure(s,k,m) for s in SEEDS] for k in KS]
            means = [np.mean(v) for v in values]
            sds = [np.std(v, ddof=1) for v in values]
            ax.bar(x+(i-1)*.25, means, width=.24, yerr=sds, capsize=3,
                   color=COLORS[m], alpha=.85, label=LABELS[m])
        ax.set_xticks(x, KS)
        style(ax, f'Lift | {title} | mean ± SD', 'Number of demonstrations', 'Percentage points' if 'improvement' in name else 'Normalized AUC (%)')
        ax.legend()
        save(fig, args.out_dir / name)

    # Extra: paired per-training-seed effects, rather than treating episodes as independent replicates.
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, (label, measure) in zip(axs, [
        ('CP0', lambda s,k,m: data[s,k,m,0]),
        ('CP99', lambda s,k,m: data[s,k,m,99]),
        ('Normalized AUC', lambda s,k,m: auc[s,k,m])]):
        for s in SEEDS:
            differences = [measure(s,k,'postbc')-measure(s,k,'bc') for k in KS]
            ax.plot(KS, differences, marker='o', label=f'Seed {s}')
        ax.axhline(0, color='black', linewidth=.8)
        ax.set_title(f'POSTBC − BC | {label}')
        ax.set_xticks(KS)
        ax.set_xlabel('Demonstrations')
        ax.grid(alpha=.2)
    axs[0].set_ylabel('Paired difference (pp)')
    axs[-1].legend(fontsize=8)
    save(fig, args.out_dir / 'paired_postbc_minus_bc.png')

    cp_rows = [{'num_demos':k, 'method':m, 'checkpoint':cp, 'n_training_seeds':len(SEEDS),
                'mean_success_percent':summary[k,m,cp][0], 'sd_success_pp':summary[k,m,cp][1]}
               for k in KS for m in METHODS for cp in CPS]
    write_rows(args.out_dir / 'checkpoint_mean_sd.csv', list(cp_rows[0]), cp_rows)
    auc_rows = [{'training_seed':s, 'num_demos':k, 'method':m, 'auc_percent':auc[s,k,m],
                 'pretrained_cp0_percent':data[s,k,m,0], 'final_cp99_percent':data[s,k,m,99],
                 'improvement_pp':data[s,k,m,99]-data[s,k,m,0]}
                for s in SEEDS for k in KS for m in METHODS]
    write_rows(args.out_dir / 'auc_by_seed.csv', list(auc_rows[0]), auc_rows)
    print(f'Created 15 figures + 2 CSV tables in {args.out_dir}')
    print('AUC: normalized trapezoid over checkpoint indices [0,25,50,75,99].')
    print('CP0: actor has zero PPO optimizer updates; critic warm-up iteration has occurred.')

if __name__ == '__main__':
    main()
