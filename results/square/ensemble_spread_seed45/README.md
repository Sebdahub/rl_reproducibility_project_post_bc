# Square, seed 45: POSTBC ensemble spread, 4 vs 3 hidden layers

Measures how much noise the POSTBC ensemble adds (`scripts/measure_ensemble_spread.py`) for two ensemble
architectures trained on the **same** 10 bootstrap resamples of seed 45's 30 demonstrations:

- `spread_4layer.*`: the ensemble of the main runs (`seed45_15M`): DPPO `Gaussian_MLP` structure, four hidden layers.
- `spread_3layer.*`: a new ensemble in the paper's layout (same as the diffusion policy, three hidden layers),
  trained with `--layout diffusion` and otherwise identical settings (`run.sh`, code version `bd1486d`,
  29 November 2026, RenkuLab A100 MIG slice). It was only measured, not used for POSTBC pretraining or DPPO.

| | 4 hidden layers (ours) | 3 hidden layers (paper's layout) |
|---|---|---|
| POSTBC noise, median RMS std (normalized actions, α = 1) | 0.211 | 0.233 |
| Noise / demo-action spread per dimension (x, y, z, rotations) | 0.93–1.18 | 1.01–1.32 |
| Gripper noise / demo spread | 0.42 | 0.42 |
| Member error on demonstrations in its resample (median RMS) | 0.037 | 0.055 |
| Member error on demonstrations not in its resample | 0.340 | 0.378 |

The paper's layout gives slightly larger noise, so the 4-layer deviation does not explain our weak POSTBC results.
In both cases, the noise comes from members that did not see a demonstration in their resample and cannot predict
its actions (error ~0.34–0.38 vs ~0.04–0.06 on seen demonstrations).

| File | Content |
|---|---|
| `spread_4layer.txt` / `.json` | Spread report and machine-readable summary, main-run ensemble |
| `spread_3layer.txt` / `.json` | Same for the 3-layer ensemble |
| `run.sh` | Commands used (training of the 3-layer ensemble, then both measurements) |
| `run_log.txt` | Start/end times |

The trained 3-layer ensemble was kept only in the RenkuLab session (`outputs/ensemble_3layer_seed45/`), which no longer exists.
