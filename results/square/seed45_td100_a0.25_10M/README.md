# Square, seed 45, 100 denoising steps, POSTBC with alpha = 0.25 (10.8M steps)

Follow-up to `seed45_td100_10M`. With the paper's 100 denoising steps, POSTBC at the paper's alpha = 1 learned much
more slowly than BC (15.0% vs 30.5% at 10M). Our measured POSTBC noise at alpha = 1 is about as large as the spread of
all demonstrated actions (`scripts/measure_ensemble_spread.py`), so this run tests whether a smaller noise weight
helps. alpha = 0.25 scales the noise standard deviation by 1/4, to roughly the size of sigma-BC's noise
(sigma = 0.05); the paper uses alpha = 0.25 for Can. This is a tuning experiment, not the paper's Square setting.

Produced on RenkuLab with
`DEVICE=cuda:0 SEED=45 METHODS=postbc DENOISING=100 ALPHA=0.25 N_ITR=151 ENSEMBLE_FROM=outputs/square_30demos_seed45_15M bash scripts/run_square_experiment.sh`
at code version `1dc853a` (`git_commit.txt`), 28 November 2026.

Hardware: NVIDIA A100 80GB, MIG slice 2g.20gb (20 GB), 24 CPUs, 64 GiB RAM; PyTorch 2.8.0+cu128.

| File | Content |
|---|---|
| `postbc_eval.csv` | DPPO's built-in evaluation rounds (every 10th iteration, 200 episodes, no training): iteration, training environment steps, success rate, average episode reward, average best reward |
| `experiment_settings.txt` | All launcher settings of the run |
| `git_commit.txt` | Code version the run started with |
| `dppo_postbc_resolved.yaml` | Resolved DPPO (Hydra) configuration |
| `pipeline_log.txt` | Launcher log with all phase timings |

## Notes

- Same ensemble as `seed45_15M` and `seed45_td100_10M` (copied by the launcher via `ENSEMBLE_FROM` after checking
  that the training data are identical). Settings identical to `seed45_td100_10M` except `alpha=0.25`; the resolved
  DPPO configuration is identical apart from the run directory (alpha only affects pretraining).
- 16 evaluation rounds up to 10.8M steps, no interruptions. Timings: POSTBC pretraining ~26 min, DPPO ~8.5 h.
- Single seed: indicates a direction, not a significant difference.
- Checkpoints and full DPPO logs were kept only in the RenkuLab session (`outputs/square_30demos_seed45_td100_a0.25_10M/`), which no longer exists.

## Summary (seed 45, success in %)

| | pretrained | at 5.04M | at 10M (mean of iterations 130/140/150) | normalized AUC 0–10.8M |
|---|---|---|---|---|
| BC, 20 steps (`seed45_15M`) | 4.5 | 28.5 | 64.3 | 30.9 |
| POSTBC alpha = 1, 20 steps (`seed45_15M`) | 1.5 | 28.0 | 51.7 | 28.9 |
| BC, 100 steps (`seed45_td100_10M`) | 2.0 | 16.0 | 30.5 | 16.4 |
| POSTBC alpha = 1, 100 steps (`seed45_td100_10M`) | 1.5 | 5.0 | 15.0 | 6.6 |
| **POSTBC alpha = 0.25, 100 steps (this run)** | 6.5 | 17.5 | 39.2 | 19.9 |

With 100 denoising steps, reducing alpha from 1 to 0.25 lifts POSTBC from clearly below BC to slightly above it
(39.2% vs 30.5% at 10M, AUC 19.9 vs 16.4). It remains far below the paper's PostBC (about 68% at 10M).
