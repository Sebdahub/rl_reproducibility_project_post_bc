# Square, seed 45, 100 denoising steps (10.8M steps, BC)

Follow-up experiment to the main Square runs: the paper's pretraining table lists 100 training denoising steps and
DDPM sampling for DPPO, while the main runs use DPPO's Square default of 20 (deliberate, documented deviation).
DPPO fine-tunes the last 10 denoising steps in both cases, i.e. 10 of 100 here versus 10 of 20 in the main runs.

Produced on RenkuLab with
`DEVICE=cuda:0 SEED=45 METHODS=bc DENOISING=100 N_ITR=151 bash scripts/run_square_experiment.sh` at code version
`e1ae2f8` (`git_commit.txt`), 27 November 2026.

Hardware: NVIDIA A100 80GB, MIG slice 2g.20gb (20 GB), 24 CPUs, 64 GiB RAM; PyTorch 2.8.0+cu128.

| File | Content |
|---|---|
| `bc_eval.csv` | DPPO's built-in evaluation rounds (every 10th iteration, 200 episodes, no training): iteration, training environment steps, success rate, average episode reward, average best reward |
| `experiment_settings.txt` | All launcher settings of the run |
| `git_commit.txt` | Code version the run started with |
| `dppo_bc_resolved.yaml` | Resolved DPPO (Hydra) configuration |
| `pipeline_log.txt` | Launcher log with all phase timings |

## Notes

- BC only so far (16 evaluation rounds up to 10.8M steps, no interruptions). A POSTBC run with the same settings,
  reusing the seed-45 ensemble of `seed45_15M`, was started afterwards.
- Same 30 demonstrations, seed and settings as `seed45_15M` except `denoising_steps=100` and `n_itr=151`. The
  resolved DPPO configuration differs from `seed45_15M` only in `denoising_steps`, `n_train_itr` and the
  scheduler cycle length (`first_cycle_steps`), which has no effect because the learning rates are constant.
- The BC policy was pretrained anew with 100 denoising steps (pretrained success 2% vs 4.5% with 20 steps).
- Timings: BC pretraining ~17 min, DPPO ~8.2 h (~196 s per iteration incl. evaluation rounds).
- Single seed: indicates a direction, not a significant difference.
- Checkpoints and full DPPO logs remain in the RenkuLab session (`outputs/square_30demos_seed45_td100_10M/`).
