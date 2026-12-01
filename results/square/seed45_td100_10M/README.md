# Square, seed 45, 100 denoising steps (10.8M steps, BC and POSTBC)

Follow-up experiment to the main Square runs: the paper's pretraining table lists 100 training denoising steps and
DDPM sampling for DPPO, while the main runs use DPPO's Square default of 20 (deliberate, documented deviation).
DPPO fine-tunes the last 10 denoising steps in both cases, i.e. 10 of 100 here versus 10 of 20 in the main runs.

Produced on RenkuLab at code version `e1ae2f8` (`git_commit.txt`) in two calls with the same settings, 27–28 November
2026: `DEVICE=cuda:0 SEED=45 METHODS=bc DENOISING=100 N_ITR=151 bash scripts/run_square_experiment.sh`, then the same
with `METHODS=postbc`. Before the POSTBC call, the 10 ensemble members and bootstrap samples of `seed45_15M` were copied
into the run directory (the ensemble does not depend on the denoising steps; the training data were checked to be
identical), so POSTBC here uses exactly the same ensemble as POSTBC in `seed45_15M`.

Hardware: NVIDIA A100 80GB, MIG slice 2g.20gb (20 GB), 24 CPUs, 64 GiB RAM; PyTorch 2.8.0+cu128.

| File | Content |
|---|---|
| `bc_eval.csv`, `postbc_eval.csv` | DPPO's built-in evaluation rounds (every 10th iteration, 200 episodes, no training): iteration, training environment steps, success rate, average episode reward, average best reward |
| `experiment_settings.txt` | All launcher settings of the run |
| `git_commit.txt` | Code version the run started with |
| `dppo_bc_resolved.yaml`, `dppo_postbc_resolved.yaml` | Resolved DPPO (Hydra) configuration per method |
| `pipeline_log.txt` | Launcher log of both calls with all phase timings |

## Notes

- Both methods complete (16 evaluation rounds each, up to 10.8M steps); no interruptions.
- Same 30 demonstrations, seed and settings as `seed45_15M` except `denoising_steps=100` and `n_itr=151`. The
  resolved DPPO configuration differs from `seed45_15M` only in `denoising_steps`, `n_train_itr` and the
  scheduler cycle length (`first_cycle_steps`), which has no effect because the learning rates are constant.
- Both diffusion policies were pretrained anew with 100 denoising steps (pretrained success BC 2%, POSTBC 1.5%;
  with 20 steps 4.5% and 1.5%).
- Timings: pretraining BC ~17 min, POSTBC ~26 min (ensemble reused); DPPO ~8.2 h (BC), ~8.5 h (POSTBC).

## Summary (seed 45, success in %)

| | pretrained | at 5.04M | at 10M (mean of iterations 130/140/150) | normalized AUC 0–10.8M |
|---|---|---|---|---|
| BC, 20 steps (`seed45_15M`) | 4.5 | 28.5 | 64.3 | 30.9 |
| POSTBC, 20 steps (`seed45_15M`) | 1.5 | 28.0 | 51.7 | 28.9 |
| BC, 100 steps | 2.0 | 16.0 | 30.5 | 16.4 |
| POSTBC, 100 steps | 1.5 | 5.0 | 15.0 | 6.6 |

With 100 denoising steps both methods learn more slowly; BC lands close to the paper's BC curve (about 30% at 10M),
while POSTBC stays far below the paper's PostBC (about 68% at 10M) and below BC.
- Single seed: indicates a direction, not a significant difference.
- Checkpoints and full DPPO logs were kept only in the RenkuLab session (`outputs/square_30demos_seed45_td100_10M/`), which no longer exists.
