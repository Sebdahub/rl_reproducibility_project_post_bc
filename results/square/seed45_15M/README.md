# Square, seed 45 (15.12M steps per method)

Raw results of run 4 of the Square plan (see the Square section of the main README). Produced on RenkuLab with
`DEVICE=cuda:0 SEED=45 ENS_PARALLEL=5 bash scripts/run_square_experiment.sh` (default `N_ITR=211`) at code version
`36b5df8` (`git_commit.txt`), 25–26 November 2026.

Hardware: NVIDIA A100 80GB, MIG slice 2g.20gb (20 GB), 24 CPUs, 64 GiB RAM; PyTorch 2.8.0+cu128.

| File | Content |
|---|---|
| `bc_eval.csv`, `postbc_eval.csv`, `sigma_bc_eval.csv` | DPPO's built-in evaluation rounds (every 10th iteration, 200 episodes, no training): iteration, training environment steps, success rate, average episode reward, average best reward |
| `experiment_settings.txt` | All launcher settings of the run |
| `git_commit.txt` | Code version the run started with |
| `dppo_*_resolved.yaml` | Resolved DPPO (Hydra) configuration per method |
| `pipeline_log.txt` | Launcher log with all phase timings |

## Notes

- All three methods complete (22 evaluation rounds each, up to 15.12M steps); no interruptions.
- Same 30 demonstrations (demo seed 42) and settings as seed 42 except `seed=45` and `n_itr=211`
  (seed 42: 421). Resolved DPPO configurations are identical to seeds 43 and 44 apart from the seed. DPPO learning rates are constant, so `n_itr` only sets the run length.
- Code version `36b5df8` vs `7c76b0a` (seed 42): the only change touching the Square pipeline is a new
  `--warmup-steps` argument in the BC and POSTBC trainers whose default (700) equals the old hard-coded value
  → functionally identical for Square.
- Timings: ensemble (10 members, 5 in parallel) ~55 min, diffusion pretraining ~1.1 h for all three methods,
  DPPO ~9.6 h (BC), ~9.4 h (POSTBC), ~9.4 h (σ-BC).
- Checkpoints and full DPPO logs were kept only in the RenkuLab session (`outputs/square_30demos_seed45_15M/`), which no longer exists.
