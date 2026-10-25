
# Deterministic POSTBC — Robomimic Manipulation

University of Zurich (UZH) · Reinforcement Learning research project · HS 2026

We study whether **Posterior Behavioral Cloning (POSTBC)** provides a more useful initialization than standard **Behavioral Cloning (BC)** for subsequent reinforcement-learning fine-tuning. Our current implementation uses a **deterministic ensemble** to estimate uncertainty in expert actions, then fine-tunes pretrained diffusion policies with **DPPO**.

- [POSTBC paper](https://arxiv.org/abs/2512.16911) · [Upstream DPPO](https://github.com/irom-princeton/dppo)
- Current benchmark: **Robomimic Lift**, low-dimensional observations; CPU-based experiments on RenkuLab
- Planned extensions: Robomimic **Can** and **Square**

## Method

We use the same selected expert demonstrations to train both methods:

1. **BC:** Train a conditional diffusion policy directly on expert state–action sequences.
2. **Deterministic POSTBC:** Train **100 deterministic MLP action predictors**, each on five bootstrapped expert trajectories; estimate action covariance from disagreement among their predictions; perturb demonstration actions using that covariance (**α = 0.5**); then train a diffusion policy.
3. **DPPO fine-tuning:** Initialize a separate DPPO run from each pretrained diffusion policy and evaluate success as a function of environment interactions.

For Lift, the diffusion policies use **19-dimensional observations**, **7-dimensional actions**, action chunks of **4**, and **100 diffusion denoising steps**. Fine-tuning uses **20 environments**, **10 fine-tuned denoising steps**, and up to **2.4 million environment transitions** per policy.

**Controlled seed-43 pretraining:** Both BC and deterministic POSTBC completed **3,000 epochs / 21,000 optimizer updates** with matching AdamW learning-rate schedules (700-update warmup, 21,000-update cycle) and EMA-update rules. POSTBC additionally requires training the ensemble; this extra computational cost is *not* matched by BC. Our deterministic-ensemble method is a research modification, **not an exact reproduction of the paper's Gaussian-ensemble implementation**.

## Results — Robomimic Lift

Each listed checkpoint was evaluated on **200 episodes**. The figure compares two experiments with different pretraining configurations; **seed 42 was exploratory, while seed 43 matched BC and POSTBC diffusion optimizer schedules**.

![BC vs deterministic POSTBC across seed-42 and seed-43 experiments](results/figures/seed42_seed43_bc_vs_postbc.png)

### Controlled experiment: seed 43

| Environment timesteps | BC success | Deterministic POSTBC success | POSTBC − BC |
|---:|---:|---:|---:|
| 24,000 | 53.0% | 42.5% | −10.5 pp |
| 624,000 | 67.5% | 66.0% | −1.5 pp |
| 1,224,000 | 83.0% | 85.5% | +2.5 pp |
| 1,824,000 | 93.0% | 95.0% | +2.0 pp |
| 2,400,000 | 95.5% | 95.5% | 0.0 pp |

Full summary: [`results/seed43_controlled_summary.csv`](results/seed43_controlled_summary.csv).

In both runs, deterministic POSTBC **overtook BC at intermediate fine-tuning checkpoints**, but it did not outperform BC at the final checkpoint. In the controlled seed-43 experiment, BC performed better initially and both finished at **95.5%**. The observations motivate further investigation of **when** POSTBC helps, rather than establishing an overall sample-efficiency advantage. More training seeds are needed to assess robustness.

### Other experiments (historical)

Before switching to the deterministic ensemble, we tested a **100-member Gaussian POSTBC ensemble**. On the initial five-demonstration setup, its pretrained success was **39.5%**, versus **46.0%** for BC; this implementation is retained in the private research archive, **not** the streamlined shared pipeline. Additional BC-only diagnostics explored demonstration selection (including seed 123), normalization, and a nested 20-demonstration dataset. They suggested substantial sensitivity to expert-data selection and preprocessing, but are not controlled BC-versus-deterministic-POSTBC comparisons. Historical details are recorded in [`results/postbc_lift_pretraining.md`](results/postbc_lift_pretraining.md), if retained in the repository.

## Next experiments

- **Demonstration scarcity (primary):** Compare BC and deterministic POSTBC using **1, 3, 5, and 10** expert demonstrations on Lift. Use the *same selected trajectories* for both methods in each condition, match diffusion optimization budgets, and compare fine-tuning success curves.
- **Cross-task comparison (secondary):** Fix the demonstration count (provisionally **10**) and repeat the comparison on **Lift, Can, and Square**. These tasks differ in several ways, not solely in difficulty.
- **Reliability:** Repeat informative configurations across independent seeds and report both checkpoint performance and RL-interaction efficiency with uncertainty estimates.

These experiments are **planned**, not yet completed.

## Repository guide

### Core scripts

| Path | What it does |
|---|---|
| `scripts/select_lift_demos.py` | Selects expert trajectories from the Lift dataset. |
| `scripts/convert_lift_to_dppo.py` | Converts selected demonstrations into diffusion-training data and normalization statistics. |
| `scripts/train_dppo_bc_matched.py` | Trains the matched diffusion BC baseline. |
| `scripts/train_postbc_ensemble_deterministic.py` | Trains bootstrapped deterministic action-prediction ensemble members. |
| `scripts/train_dppo_postbc_deterministic_matched.py` | Trains the diffusion POSTBC policy using ensemble-derived action perturbations and the matched optimizer schedule. |
| `scripts/run_seed43_reproducible.sh` | Runs the seed-43 pipeline with the version-controlled matched trainer; requires external DPPO and prepared data. |
| `scripts/evaluate_dppo_finetuned_safe.py` | Evaluates pretrained/fine-tuned checkpoints and saves episode-level CSVs and metadata. |
| `scripts/smoke_test_robomimic_lift.py` | Verifies basic Robomimic Lift environment execution. |
| `scripts/test_dppo_dataset.py` | Checks the prepared DPPO dataset. |

### Configuration, results, and setup

| Path | What it contains |
|---|---|
| `configs/lift/demo_selection.json` | Recorded expert-demonstration selection for the initial Lift experiment. |
| `configs/lift/env_meta_v15.json` | Robosuite Lift environment metadata. |
| `configs/lift/bc_baseline_manifest.json` | Historical BC baseline configuration record. |
| `configs/finetuning/lift_cpu_20envs.yaml` | CPU-oriented fine-tuning configuration reference; the **resolved Hydra files from each run** are authoritative. |
| `results/figures/` | Selected comparison figures. |
| `results/seed43_controlled_summary.csv` | Controlled seed-43 checkpoint results. |
| `results/finetuning/`, `results/pretraining/` | Selected small evaluation CSVs and metadata, when tracked. |
| `README.md`, `requirements.txt`, `environment.yml`, `.gitignore` | Documentation, dependencies, and Git exclusions. |
| `external/dppo/` | Local upstream DPPO checkout (**not included in Git**). |
| `data/` | Raw and processed datasets/normalization files (**not included in Git**). |

## Setup and reproducibility

The experiments were developed with **Python 3.9**, **MuJoCo 3.2.6**, **Robosuite 1.5.1**, **Robomimic 0.5.0**, and **PyTorch 2.8.0**. The training environment is CPU-oriented. See the dependency files for the broader package set.

A fresh clone **does not yet run end-to-end without additional setup**: obtain the appropriate Robomimic dataset; select and convert demonstrations; obtain a compatible upstream DPPO checkout; and create the required local `data/dppo/robomimic/lift/` files. Verify the environment and dataset before launching expensive runs:

```bash
python scripts/smoke_test_robomimic_lift.py
python scripts/test_dppo_dataset.py
bash -n scripts/run_seed43_reproducible.sh
```

The seed-43 launcher is a **fixed experimental reproduction**, not yet a general `--task` / `--num-demos` ablation runner. Pretrained model weights, full checkpoints, raw datasets, local W&B files, and training logs remain outside Git; collaborators must generate or obtain them separately. Avoid reusing an existing experiment output directory.

**Interpretation:** These are CPU-adapted experiments on our implementation. The deterministic ensemble differs from the original Gaussian POSTBC method, and single-seed results should not be generalized without additional controlled runs.
