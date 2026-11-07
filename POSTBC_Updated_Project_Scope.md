# POSTBC Reproduction and Ablation Study — Updated Project Scope

**University of Zurich | Reinforcement Learning Research Project | HS 2026**  
**Updated:** 7 November 2026  
**Status:** Lift demonstration-count ablation completed; further experiments planned.

## 1. Research objective

We investigate **when and why Posterior Behavioral Cloning (POSTBC) provides a better initialization for reinforcement-learning fine-tuning than standard Behavioral Cloning (BC)**.

Our implementation uses a deterministic ensemble to estimate state-dependent action uncertainty, followed by diffusion-policy pretraining and **Diffusion Policy Policy Optimization (DPPO)** fine-tuning.

Our central research question is:

**Does posterior-based action perturbation improve RL sample efficiency beyond standard BC or inexpensive Gaussian action noise, especially with limited demonstrations?**

Our deterministic-ensemble implementation differs from the original paper's Gaussian-ensemble approach.

## 2. Completed experiments

### A. Controlled BC vs POSTBC comparison

We established a matched seed-43 baseline on Robomimic Lift using:

- Diffusion MLP: 3 × 512 hidden units, 100 denoising steps.
- Observation dimension: 19; action dimension: 7; action chunk: 4.
- Matched diffusion optimization: 21,000 optimizer updates, cosine learning-rate schedule and EMA.
- DPPO: 20 environments, 100 iterations, approximately 2.4 million environment transitions.

Both methods reached **95.5% final success** in the original controlled five-demonstration experiment (200 evaluation episodes).

### B. Demonstration-count ablation — Completed

We compared BC and deterministic POSTBC using **1, 2, 3, 4 and 5 nested expert demonstrations** on Lift.

Configuration:
- Training seed: 43.
- POSTBC ensemble: 10 deterministic MLP members, 3,000 epochs each.
- POSTBC perturbation: α = 0.5.
- Matched BC/POSTBC diffusion training: 21,000 optimizer updates.
- Identical DPPO configurations and evaluation seeds.
- Evaluation: 50 episodes at checkpoints 0, 25, 50, 75 and 99.

**Success rates:**

| Demos | BC pretrained | POSTBC pretrained | BC final | POSTBC final |
|---|---:|---:|---:|---:|
| 1 | 26% | 26% | 92% | 78% |
| 2 | 46% | 68% | 78% | 78% |
| 3 | 56% | 64% | 96% | 98% |
| 4 | 68% | 78% | 98% | 98% |
| 5 | 54% | 40% | 98% | 92% |

**Finding:** POSTBC improves initial performance in some low-data conditions, particularly with two demonstrations, but does not consistently outperform BC after RL fine-tuning. The benefit is sensitive to demonstration count, and single-seed results do not establish general superiority.

Results and learning curves: [Weights & Biases — POSTBC Robomimic Lift](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift).

## 3. Remaining experiments

### A. Fixed-noise BC (σ-BC) — Planned

Implement a third baseline using **fixed, state-independent Gaussian noise** added to expert actions during diffusion pretraining.

Compare **BC vs σ-BC vs POSTBC** under identical demonstration sets, normalization, architecture, optimizer-update budget, DPPO configurations and evaluation seeds.

Select σ using a documented pilot or small predefined grid, without tuning against final evaluation results.

**Goal:** Determine whether POSTBC's computationally expensive ensemble covariance provides value beyond simple action noise.

### B. Action-coverage metric — Planned

Develop a practical proxy for expert-action coverage:

1. Hold out expert trajectories.
2. Generate a fixed number of action chunks from each pretrained policy at held-out observations.
3. Measure the distance between the expert action chunk and its nearest generated action chunk in normalized action space.
4. Report mean/quantile distances and optionally action-sample diversity.

Compare coverage with pretrained success, demonstration count, DPPO learning-curve AUC and time-to-success thresholds.

**Goal:** Test whether better action coverage helps explain fine-tuning performance. This proxy is not a direct verification of the paper's theoretical coverage condition.

### C. Square environment — Planned, subject to feasibility

Extend the comparison to **Robomimic Square**, a more precision-sensitive manipulation task than Lift.

- Prepare low-dimensional Square demonstration data and compatible DPPO configuration.
- Conduct environment and training smoke tests before full runs.
- Compare BC, σ-BC and POSTBC at a fixed demonstration count.
- **Request university GPU access if CPU training is prohibitively slow.**

Square differs from Lift in more than difficulty, so results will be interpreted as a cross-task comparison rather than a controlled difficulty-only experiment.

### D. Robustness and computational cost

Where feasible, repeat informative conditions with additional training seeds and quantify ensemble-training overhead, diffusion-training time and DPPO environment interactions.

Prioritize controlled and interpretable results over an unnecessarily large experimental grid.

## 4. Project priorities

| Priority | Deliverable | Status |
|---|---|---|
| 1 | Lift demonstration-count ablation (k=1–5) | Completed |
| 2 | Matched σ-BC baseline | Planned |
| 3 | Action-coverage metric and analysis | Planned |
| 4 | Square environment and possible GPU access | Planned |
| 5 | Robustness checks, final analysis and poster | Planned |

**Target:** Final report and poster presentation in December 2026.

## 5. References

- [POSTBC paper](https://arxiv.org/abs/2512.16911)
- [DPPO implementation](https://github.com/irom-princeton/dppo)
- [Experiment results on W&B](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift)