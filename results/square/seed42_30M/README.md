# Square, seed 42, long run (30.24M steps per method)

Raw results of run 1 of the Square plan (see the Square section of the main README). Produced on RenkuLab with
`DEVICE=cuda:0 N_ITR=421 bash scripts/run_square_experiment.sh` at code version `7c76b0a`
(`git_commit.txt`), 17–20 November 2026.

Hardware: NVIDIA A100 80GB, MIG slice 2g.20gb (20 GB), 24 CPUs, 64 GiB RAM; PyTorch 2.8.0+cu128.

| File | Content |
|---|---|
| `bc_eval.csv`, `postbc_eval.csv`, `sigma_bc_eval.csv` | DPPO's built-in evaluation rounds (every 10th iteration, 200 episodes, no training): iteration, training environment steps, success rate, average episode reward, average best reward |
| `experiment_settings.txt` | All launcher settings of the run |
| `git_commit.txt` | Code version the run started with |
| `dppo_*_resolved.yaml` | Resolved DPPO (Hydra) configuration per method |
| `pipeline_log.txt` | Launcher log with all phase timings |
| `postbc_TRUNCATED.txt` | Note on the interrupted POSTBC run |

## Notes

- **POSTBC is truncated:** a scheduled RenkuLab maintenance (19 Nov, 09:00–10:00 CET) stopped the session after
  iteration 417 of 421. The run has 42 evaluation rounds (up to 29.52M steps) instead of 43; the final evaluation
  at 30.24M is missing. Accepted without a rerun; BC and σ-BC are complete (43 rounds, up to 30.24M).
- The launcher was restarted on 19 Nov 09:25 UTC with the same code; it skipped the finished steps and ran σ-BC.
- Timings: ensemble (10 members, 2 in parallel) ~1.5 h, diffusion pretraining ~1 h for all three methods,
  DPPO ~18.7 h per method.
- Checkpoints and full DPPO logs were kept only in the RenkuLab session (`outputs/square_30demos_seed42_30M/`), which no longer exists.
