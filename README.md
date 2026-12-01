# Deterministic POSTBC — Robomimic Manipulation

University of Zurich (UZH) · Reinforcement Learning Research Project · HS 2026

**Last updated: 30 November 2026 — Complete three-seed Lift BC/POSTBC/σ-BC ablation and analysis; Square results retained**

**Deadlines:** reproducibility package, report and poster in early December 2026; poster session on 15 December 2026.

We investigate **when, why, and at what computational cost Posterior Behavioral Cloning (POSTBC)** provides a better initialization for reinforcement-learning (RL) fine-tuning than standard **Behavioral Cloning (BC)**.

Our implementation uses a **deterministic ensemble** to estimate state-dependent expert-action uncertainty, trains conditional diffusion policies with uncertainty-derived action perturbations, and fine-tunes them using **Diffusion Policy Policy Optimization (DPPO)**.

- [POSTBC paper](https://arxiv.org/abs/2512.16911) · [Upstream DPPO](https://github.com/irom-princeton/dppo)
- **Completed:** Robomimic Lift k=1–5 demonstration-count ablation across training seeds **43, 44 and 45**, comparing BC, deterministic POSTBC and fixed-noise σ-BC (225 checkpoint evaluations; 11,250 episodes). The earlier controlled five-demonstration comparison is retained separately.
- **Lift σ-BC:** Complete for k=1–5 and all three training seeds, with the same five-checkpoint evaluation protocol as BC and POSTBC. The multi-seed results, figures, tables and per-episode records are published to W&B.
- **Updated priorities (supervisor meeting, 10 November):** The two additional Lift training seeds and descriptive variability/AUC analysis are complete. Held-out action coverage, POSTBC suboptimality analysis and further uncertainty/cost analysis were **not carried out**: on 30 November the group decided to run no further experiments.
- **GPU:** All four policy/ensemble trainers support CUDA. The seed-44/45 Lift replication completed on GPU using seed-specific experiment directories; Robosuite/MuJoCo physics and the separate Lift evaluator remain CPU-based. Historical seed-43 BC/POSTBC runs were CPU-based.
- **Square (complete):** BC, POSTBC and σ-BC on Robomimic Square on GPU, four training seeds plus two follow-up settings on one seed; see [Square](#6-square-comparison-on-gpu--parallel-workstream).
- **Weights & Biases:** [POSTBC Robomimic Lift](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift).
- **Reproducible RenkuLab setup:** `bash scripts/setup_renku.sh` (GPU sessions: `TORCH=cu128 bash scripts/setup_renku.sh`).

## Method

We compare three diffusion-policy pretraining approaches using the same expert demonstrations, normalization and matched training budgets.

1. **BC:** Train a conditional diffusion policy directly on expert observation–action chunks.
2. **Deterministic POSTBC:** Train bootstrapped deterministic action-prediction MLPs, estimate state-dependent covariance from ensemble disagreement, perturb expert actions using covariance-derived Gaussian noise (Lift: α = 0.5; Square: α = 1, paper Table 10), then train a matched diffusion policy.
3. **σ-BC:** Add fixed, state-independent Gaussian noise to normalized expert actions before diffusion pretraining (Lift: σ = 0.1; Square: σ = 0.05, paper Table 10). α and σ are taken from the paper, not tuned on our evaluation results.

All three methods use a **diffusion denoising MSE objective**. The distinction is the distribution of training action targets. The deterministic ensemble itself is trained using supervised action-prediction MSE.

After pretraining, policies are fine-tuned with **DPPO**, using a PPO-style clipped policy objective and critic value loss.

Our ensemble members are **deterministic regression MLPs** trained on trajectory-level bootstrap resamples of the demonstrations. This matches the paper's Robomimic description (App. D.1: "we train an MLP to simply predict the action directly", trajectory-level bootstrap, Algorithm 3) and the first author's description in a talk ("in practice we actually just fit deterministic MLPs"). The introduction of App. D mentions a Gaussian parameterization; we did not use it. The ensemble's depth deviates from the paper (four instead of three hidden layers; see the Square configuration).

### Lift configuration

| Parameter | Value |
|---|---|
| Environment | Robomimic Lift |
| Observations | 19 dimensions |
| Actions | 7 dimensions |
| Action chunk horizon | 4 |
| Diffusion architecture | MLP, 3 × 512 hidden units |
| Denoising steps | 100 |
| Diffusion optimizer updates | 21,000 per policy |
| DPPO environments | 20 |
| Fine-tuned denoising steps | 10 |
| DPPO iterations | 100 |
| Environment transitions | Approximately 2.4M per run |
| Evaluation | 50 episodes per checkpoint |
| Evaluation checkpoints | 0, 25, 50, 75, 99 |

### Pretraining configurations

| Experiment | Demonstrations | Ensemble size | Diffusion optimization | Evaluation |
|---|---|---:|---|---|
| Earlier controlled seed-43 comparison | 5 | 100 | 3,000 epochs / 21,000 updates | 200 episodes/checkpoint |
| Completed k-ablation (seed 43) | 1, 2, 3, 4, 5 (nested) | 10 | 21,000 updates per policy | 50 episodes/checkpoint |
| σ-BC k-ablation | 1, 2, 3, 4, 5 | Not applicable | 21,000 updates per policy | 50 episodes/checkpoint |
| Completed multi-seed Lift replication (seeds 44, 45) | 1, 2, 3, 4, 5 (same nested subsets) | 10 for POSTBC | 21,000 updates per policy | 50 episodes/checkpoint |

The original k-ablation uses 3,000 epochs per deterministic ensemble member, α = 0.5, and matched diffusion architecture, optimizer budgets, learning-rate schedules and EMA rules.

Diffusion epochs vary with dataset size because each condition stops at 21,000 optimizer updates.

### Lift normalization reference

All Lift k=1–5 ablation conditions use a shared normalization reference:

`data/dppo/robomimic/lift/normalization.npz`

This contains per-dimension observation and action minima/maxima, computed from:

`data/lift/mh/lift_5_demos.hdf5`

Using demonstrations:

`demo_26`, `demo_129`, `demo_131`, `demo_195`, `demo_229`.

The converter uses min-max normalization to approximately [-1, 1].

```bash
python scripts/convert_robomimic_to_dppo.py \
  --source data/lift/mh/lift_5_demos.hdf5 \
  --output data/dppo/robomimic/lift/train.npz \
  --stats data/dppo/robomimic/lift/normalization.npz \
  --num-demos 5
```

**Caution:** This command writes both output files; use it only in a fresh setup or with new output paths.

For k less than 5, the normalization reference is not fitted exclusively to the training subset. This should be documented when interpreting the results.

The additional training seeds 44 and 45 use the same nested demonstration subsets (selection seed 42) and the same normalization reference as seed 43. Consequently, between-seed variation primarily reflects training randomness, not new demonstration draws.

Square uses its own task-specific reference, computed from its 30 selected demonstrations and written by the Square launcher to `<run directory>/data/normalization.npz` (identical for all Square seeds; see [Square](#6-square-comparison-on-gpu--parallel-workstream)).

---

## Results — Robomimic Lift

### Completed demonstration-count ablation (seed 43)

For each k=1–5, BC and deterministic POSTBC were pretrained and fine-tuned independently with DPPO.

We completed:

- 10 diffusion-policy pretrainings.
- 5 deterministic ensembles.
- 10 DPPO fine-tuning runs.
- 50 checkpoint evaluations.
- 10 separate pretrained-policy evaluations.

Each checkpoint was evaluated over 50 episodes using seeds 42–91.

**Success rate (%) by checkpoint:**

| Demos | Method | CP0 | CP25 | CP50 | CP75 | CP99 | Mean |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | BC | 26 | 42 | 72 | 80 | 92 | 62.4 |
| 1 | POSTBC | 26 | 50 | 54 | 70 | 78 | 55.6 |
| 2 | BC | 46 | 52 | 58 | 62 | 78 | 59.2 |
| 2 | POSTBC | 68 | 76 | 70 | 72 | 78 | 72.8 |
| 3 | BC | 56 | 74 | 72 | 90 | 96 | 77.6 |
| 3 | POSTBC | 64 | 82 | 92 | 88 | 98 | 84.8 |
| 4 | BC | 68 | 82 | 90 | 98 | 98 | 87.2 |
| 4 | POSTBC | 78 | 84 | 92 | 94 | 98 | 89.2 |
| 5 | BC | 54 | 68 | 76 | 96 | 98 | 78.4 |
| 5 | POSTBC | 40 | 68 | 74 | 84 | 92 | 71.6 |

The corresponding environment-interaction counts are approximately 24k, 624k, 1.224M, 1.824M and 2.4M.

**Checkpoint-0 interpretation (verified 30 November):** `state_0.pt` is saved after DPPO iteration 0, during the two-iteration **critic-only warm-up** (`train.n_critic_warmup_itr=2`). In `external/dppo/agent/finetune/train_ppo_diffusion_agent.py`, the actor optimizer steps only when `self.itr >= self.n_critic_warmup_itr`; thus the actor receives **no PPO optimizer update** before CP0. The trainer does update the critic and calls `self.model.step()` before saving, so CP0 is not a byte-for-byte pre-DPPO snapshot of all model state. In the original seed-43 BC/POSTBC experiment, separately evaluated pretrained policies matched CP0 success results exactly. We therefore use **pretrained-policy performance (CP0)** for the three-seed success analysis, distinguishing it from an entirely untouched checkpoint. Approximate environment-interaction counts at CP0/25/50/75/99 are 24k/624k/1.224M/1.824M/2.4M; CP0 is the **zero-actor-update baseline**, not literally zero environment interactions.

### Completed three-method demonstration-count ablation (seed 43)

BC, deterministic POSTBC and fixed-noise σ-BC have now completed
the matched k=1–5 Robomimic Lift comparison. Each checkpoint
was evaluated over 50 episodes with evaluation seeds 42–91.

**Final success at DPPO checkpoint 99 (%):**

| Demonstrations | BC | POSTBC | σ-BC |
|---:|---:|---:|---:|
| 1 | 92 | 78 | 94 |
| 2 | 78 | 78 | 76 |
| 3 | 96 | 98 | 90 |
| 4 | 98 | 98 | 98 |
| 5 | 98 | 92 | 94 |

**Mean success across checkpoints 0, 25, 50, 75 and 99 (%):**

| Demonstrations | BC | POSTBC | σ-BC |
|---:|---:|---:|---:|
| 1 | 62.4 | 55.6 | 66.8 |
| 2 | 59.2 | 72.8 | 59.6 |
| 3 | 77.6 | 84.8 | 72.4 |
| 4 | 87.2 | 89.2 | 85.6 |
| 5 | 78.4 | 71.6 | 75.6 |

The checkpoint mean is a descriptive statistic, **not** the
trapezoidal learning-curve AUC. Formal AUC should use actual
environment-interaction coordinates and trapezoidal integration.

The full σ-BC k=1 success curve was 24%, 38%, 82%, 96%, 94%.
The best observed checkpoint was 75 (48/50 successful episodes);
the final checkpoint achieved 47/50.

**Interpretation:** POSTBC has higher mean checkpoint success for
k=2–4, while σ-BC is stronger for k=1. Final performance often
saturates, and no method dominates all demonstration counts.
These are single-training-seed comparisons and do not establish
statistical significance. Differences of one or two successful
episodes should be interpreted cautiously.

The BC/POSTBC DPPO runs were performed on CPU. The σ-BC
DPPO runs used CUDA, with CPU-based physics simulation.
σ-BC k=1 reused its completed CPU-pretrained checkpoint;
k=2–5 used GPU pretraining. All methods used training seed 43,
the same nested demonstration subsets and common evaluation seeds.

All 75 checkpoint evaluations (3 methods × 5 demonstration
counts × 5 checkpoints) are complete, representing 3,750
evaluation episodes.

**Weights & Biases:**
[POSTBC Robomimic Lift](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift).
The comparison is published as
`lift-seed43-bc-postbc-sigmabc-comparison`, with evaluation
summaries and the original per-episode CSVs as a W&B artifact.

**Local artifacts (excluded from Git):**
- `experiments/lift_demo_ablation_seed43/`
- `experiments/lift_sigma_bc_gpu_seed43_sigma0p1/`

### Completed three-seed Lift replication — 30 November 2026

The planned replication is **complete** for training seeds **43, 44 and 45**, demonstration counts **k=1–5**, and **BC, deterministic POSTBC and fixed-noise σ-BC**. The experiment grid comprises **45 pretraining/DPPO conditions**, **225 checkpoint evaluations** (five checkpoints per condition), and **11,250 evaluation episodes** (50 per checkpoint, common evaluation seeds 42–91). Seeds 44 and 45 contributed 30 diffusion pretrainings, 10 deterministic ensembles, 30 DPPO runs and 7,500 evaluation episodes; all finished. Each POSTBC condition uses 10 bootstrap ensemble members (3,000 epochs/member), α=0.5, and 21,000 diffusion optimizer updates; BC and σ-BC (σ=0.1) also use 21,000 diffusion updates. DPPO uses 100 iterations, 20 environments and 300 rollout decisions/environment/iteration. The same five selected expert demonstrations and nested k-subsets are used for all training seeds.

**Mean success rate across three training seeds (%; CP0 is the pretrained actor baseline):**

| Demos | Method | CP0 | CP25 | CP50 | CP75 | CP99 | Normalized AUC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | BC | 28.7 | 45.3 | 65.3 | 74.7 | 82.7 | 60.1 |
| 1 | POSTBC | 30.7 | 46.0 | 58.7 | 68.0 | 76.0 | 56.3 |
| 1 | σ-BC | 24.7 | 46.7 | 74.0 | 86.0 | 86.7 | 65.4 |
| 2 | BC | 40.7 | 50.0 | 59.3 | 66.7 | 76.7 | 58.5 |
| 2 | POSTBC | 62.7 | 68.7 | 70.7 | 74.7 | 82.7 | 71.6 |
| 2 | σ-BC | 38.7 | 46.7 | 54.0 | 66.0 | 78.0 | 56.1 |
| 3 | BC | 53.3 | 64.7 | 68.7 | 84.0 | 91.3 | 72.3 |
| 3 | POSTBC | 60.0 | 75.3 | 84.0 | 88.7 | 93.3 | 81.1 |
| 3 | σ-BC | 56.7 | 62.7 | 77.3 | 80.7 | 91.3 | 73.5 |
| 4 | BC | 64.0 | 78.7 | 90.0 | 98.0 | 98.7 | 86.9 |
| 4 | POSTBC | 71.3 | 84.0 | 90.0 | 92.7 | 98.0 | 87.8 |
| 4 | σ-BC | 66.0 | 76.7 | 86.7 | 94.7 | 98.0 | 84.9 |
| 5 | BC | 48.0 | 66.7 | 78.0 | 94.0 | 97.3 | 77.7 |
| 5 | POSTBC | 42.0 | 64.7 | 77.3 | 87.3 | 91.3 | 73.8 |
| 5 | σ-BC | 47.3 | 63.3 | 76.0 | 88.7 | 96.0 | 74.7 |

The **normalized learning-curve AUC** is trapezoidal integration of success rate across recorded checkpoints 0, 25, 50, 75 and 99, divided by the checkpoint-index span (99); the equally spaced DPPO rollout budget makes this proportional to the recorded environment-interaction axis, up to its initial offset. This is **not** the unweighted arithmetic mean of checkpoint success rates. AUC is computed for each training seed first, then summarized across seeds. The table rounds three-seed means to one decimal; use the published CSVs for unrounded values and sample standard deviations (SD, `ddof=1`).

**Paired POSTBC minus BC differences in three-seed means (percentage points):**

| Demos | Pretrained CP0 | Final CP99 | Normalized AUC |
|---:|---:|---:|---:|
| 1 | +2.0 | −6.7 | −3.8 |
| 2 | +22.0 | +6.0 | +13.1 |
| 3 | +6.7 | +2.0 | +8.8 |
| 4 | +7.3 | −0.7 | +0.9 |
| 5 | −6.0 | −6.0 | −3.9 |

At **k=2**, POSTBC has the clearest advantage (CP0 +22.0 pp; AUC +13.1 pp; CP99 +6.0 pp), but much of the AUC gap is already present at initialization, so it must not be described as a demonstrated faster **post-initialization learning rate**. At **k=3**, POSTBC improves AUC by +8.8 pp and final success by +2.0 pp. At **k=1**, σ-BC has the highest AUC (65.4%) and final success (86.7%). At **k=4**, all methods approach the Lift success ceiling (98–99% at CP99); at **k=5**, BC has the highest final success (97.3%) and AUC (77.7%). The pattern is not monotonic in demonstration count.

**Training-seed variability matters.** At k=1, final POSTBC−BC differences for seeds 43/44/45 are −14/+16/−22 pp. At k=2 they are 0/+10/+8 pp, and at k=3 they are +2/−2/+6 pp. Three training seeds and 50 evaluation episodes per checkpoint are insufficient to establish statistical significance or robust method superiority. Common evaluation seeds support paired comparisons but do not eliminate rollout stochasticity or training-seed uncertainty. We report the per-seed observations, mean and sample SD rather than treating all 11,250 episodes as independent training replicates.

**Reproduction caveats:** The deterministic POSTBC ensemble uses **four 512-wide hidden layers**, rather than the paper's three (the diffusion-policy layout). This was a design choice, not a requirement: the ensemble reuses the structure of DPPO's `Gaussian_MLP`, whose residual body only accepts an even number of hidden layers, but a three-layer ensemble can be built from the same block (`--layout diffusion`). On Square, three layers gave slightly larger, not smaller, ensemble noise (see Square configuration). The diffusion policy uses three 512-wide hidden layers. The bootstrap ensemble member seeds for neighboring training seeds overlap: member *i* of training seed *s* uses seed *s + i*, so for each k the ensembles of consecutive training seeds (43/44, 44/45) share 9 of their 10 bootstrap resamples (shifted by one member), and seeds 43 and 45 share 8. Demonstration subsets are held fixed. Thus the three training seeds do **not** constitute independent demonstration draws, and ensemble-member RNG streams are not completely disjoint across adjacent runs. Seed-43 BC/POSTBC training was CPU-based while later runs used GPU; hardware numerical effects have not been isolated. No method-specific hyperparameter tuning was performed on evaluation outcomes.

**Published analysis (30 November):** [W&B — three-seed Lift comparison](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift/runs/yqyb6k7a), run `all_43_44_45_ablations_ckpt0_25_50_75_99`, group `lift_multiseed_ablations`. Includes **14 figures** (five mean±SD learning curves, five per-seed curves, CP0 pretrained performance, CP99 final success, normalized AUC and CP0→CP99 improvement), tables with **225 checkpoint rows**, **45 per-seed AUC rows**, **75 checkpoint mean/SD rows**, and **11,250 per-episode rows**. The versioned W&B artifact is `all_43_44_45_ablations_ckpt0_25_50_75_99:v0`. The published plot filename `pretrained_t0.png` refers specifically to CP0 as defined above.

**Data and figures in the repository (`results/lift/three_seed/`):**

- `checkpoint_by_seed.csv`: success per training seed, k, method and checkpoint (225 rows; input of the plotting script).
- `all_episode_results.csv`: every evaluation episode (11,250 rows). Its `seed` column is the *evaluation* seed (42–91); use `training_seed` for comparisons across runs.
- `checkpoint_summary_by_seed.csv`: per-checkpoint summary per training seed (225 rows).
- `figures/`: the 15 figures plus `auc_by_seed.csv` and `checkpoint_mean_sd.csv`, regenerated from `checkpoint_by_seed.csv` by `scripts/plot_lift_three_seed.py` (numpy and matplotlib; no W&B login needed). `scripts/publish_lift_three_seed.py` publishes the same analysis to W&B.

The per-episode records were collected from the original evaluation CSVs in the (Git-ignored) run directories `experiments/lift_demo_ablation_gpu_seed{44,45}/`, `experiments/lift_sigma_bc_gpu_seed{44,45}_sigma0p1/` and, for seed 43, from the W&B artifacts. Checkpoints and raw experiment outputs remain outside Git. The historical seed-43 three-method comparison is preserved above; it should not be mistaken for a separate additional training seed.

### Pretrained success (seed 43; separately evaluated and matched to CP0)

| Demos | BC | POSTBC | POSTBC − BC |
|---:|---:|---:|---:|
| 1 | 26% | 26% | 0 pp |
| 2 | 46% | 68% | +22 pp |
| 3 | 56% | 64% | +8 pp |
| 4 | 68% | 78% | +10 pp |
| 5 | 54% | 40% | −14 pp |

### Current interpretation — updated 30 November 2026

The earlier single-seed conclusion (BC 73.0%, POSTBC 74.8% unweighted mean checkpoint success across k; +1.8 pp) remains historical context **only**. It is superseded for the main Lift comparison by the three-training-seed AUC, final-success and variability results above. POSTBC can improve pretrained initialization and sample-efficiency AUC in some low-demonstration regimes (particularly k=2–3), but no method dominates all k values. The evidence does not establish a statistically significant general POSTBC advantage. Further work should test action coverage and pretrained suboptimality as potential explanations and examine generalization beyond the fixed Lift demonstration subsets.

### Earlier controlled seed-43 experiment

The earlier experiment used five demonstrations, a 100-member ensemble and 200 evaluation episodes per checkpoint.

![BC vs deterministic POSTBC across seed-42 and seed-43 experiments](results/lift/historical/figures/seed42_seed43_bc_vs_postbc.png)

| Environment transitions | BC | POSTBC | Difference |
|---:|---:|---:|---:|
| 24,000 | 53.0% | 42.5% | −10.5 pp |
| 624,000 | 67.5% | 66.0% | −1.5 pp |
| 1,224,000 | 83.0% | 85.5% | +2.5 pp |
| 1,824,000 | 93.0% | 95.0% | +2.0 pp |
| 2,400,000 | 95.5% | 95.5% | 0.0 pp |

This is a separate configuration and should not be pooled with the 10-member ablation as though it were an identical replicate.

The October Lift results (including this run) are kept in `results/lift/historical/` (index: `results/lift/historical/README.md`; status report: `results/lift/historical/postbc_lift_pretraining.md`).

---

## Research roadmap — Supervisor meeting, Tuesday 10 November 2026

**Supervisor direction (10 November):** Prioritize establishing whether POSTBC provides a reliable and explainable advantage over BC. **Status at 30 November:** the three-seed Lift replication and descriptive AUC/variability analysis are complete; further uncertainty, coverage and explanatory analysis remain.

The central next steps are:

### 1. Quantify experimental noise and variability — High priority

Investigate how much of the observed BC/POSTBC performance differences can be explained by randomness.

The k=1 learning curve is a useful starting point because both methods had identical pretrained success (26%), but their subsequent DPPO learning curves differed substantially.

Analysis completed in part (three-seed means, sample SD, per-seed curves, normalized AUC and common-seed comparisons); remaining deeper uncertainty analysis:

- Examine checkpoint-to-checkpoint fluctuations and non-monotonic learning curves.
- Distinguish **evaluation noise** (finite evaluation episodes) from **training variability** (random initialization, demonstrations, diffusion sampling and RL interactions).
- Estimate uncertainty in success rates using the existing per-episode evaluation results.
- Examine paired differences using common evaluation seeds.
- Measure sensitivity to training seeds and demonstration selection.
- Avoid interpreting individual checkpoint crossings as evidence of consistent superiority.

The k=1 curve can motivate the analysis, but **one run cannot quantify between-training-seed variance**. Independent repetitions are necessary.

**Status:** Multi-seed descriptive results and sample SD are published (30 November). Formal interval estimates, paired per-episode analysis and sensitivity to demonstration selection were not done.

### 2. Repeat the Lift k=1–5 ablation with two additional seeds — High priority

**Completed 30 November:** Training seeds **44 and 45** were added to the original seed 43, on GPU for the new runs.

Together with seed 43, this provides three training seeds for the complete Lift BC/POSTBC/σ-BC comparison.

Completed configuration:

- Repeat k=1, 2, 3, 4 and 5.
- Train BC and deterministic POSTBC for every k.
- Maintain the existing 10-member ensemble configuration.
- Preserve the matched 21,000-update diffusion budget.
- Use the same DPPO architecture, environment-transition budget and evaluation protocol.
- Use two additional, explicitly recorded training seeds.
- Keep BC and POSTBC paired within each seed.
- Record demonstration-selection seeds separately from training seeds.
- Store outputs in new seed-specific directories without overwriting existing experiments.

If demonstration subsets change between seeds, report this explicitly because the results then reflect both optimization randomness and demonstration-selection variability.

**GPU adaptation completed for the seed-44/45 replication:**

- Make training device selection configurable (`cpu`/`cuda`).
- Update BC, POSTBC ensemble and diffusion-pretraining scripts.
- Update DPPO fine-tuning and evaluation launchers.
- Verify checkpoint loading across CPU/GPU.
- Check GPU memory usage, environment simulation throughput and numerical reproducibility.
- Smoke-test the full pipeline before expensive runs.
- Keep architectural and experimental hyperparameters matched to the CPU runs.

**Outcome:** Mean learning curves, per-seed curves and sample SD across three training seeds are published. They show substantial variation and no universal winner; see the 30 November results above.

The additional experiments are interpreted alongside the existing run; CPU-versus-GPU numerical effects have not been isolated.

### 3. Action-coverage metric — High priority

Implement the held-out expert-action coverage proxy discussed in the previous supervisor meeting.

For each held-out expert observation \(s\), sample \(N\) action chunks from the pretrained policy and measure the distance to the corresponding expert action chunk \(a^*\):

\[
d_N(s,a^*)=
\min_{j=1,\ldots,N}
\|\hat a_j(s)-a^*\|_2
\]

The metric is computed in normalized action space.

Planned controls:

1. Reserve held-out expert trajectories excluded from policy pretraining and ensemble fitting.
2. Use the same observations and fixed number of generated samples for all policies.
3. Record sampling seeds and normalization statistics.
4. Aggregate mean, median and distribution of nearest-action distances.
5. Add an action-diversity diagnostic.
6. Compare coverage with pretrained success, DPPO AUC, final success and training-seed variability.

**Objective:** Determine whether posterior-based action perturbations improve action coverage and whether improved coverage predicts downstream RL performance.

This is an empirical proxy, not a direct verification of theoretical action coverage.

### 4. Analyze performance against POSTBC suboptimality — High priority

Following the 10 November meeting, we will investigate **POSTBC suboptimality as an explanatory variable and plot it on the x-axis**.

The intention is to study whether POSTBC's effectiveness depends on how suboptimal its pretrained policy is before RL fine-tuning.

A possible empirical proxy, when a binary success objective and an optimal success rate of 100% are assumed, is:

\[
\mathrm{Suboptimality}_{\mathrm{POSTBC}}
=
1-J_{\mathrm{pretrained}}(\pi_{\mathrm{POSTBC}})
\]

where \(J_{\mathrm{pretrained}}\) is the pretrained success probability.

This should be labeled **empirical pretrained success gap**, not theoretical optimality gap, unless an appropriate optimal-performance reference has been established.

Planned plots:

- **X-axis:** POSTBC pretrained suboptimality (or another precisely defined suboptimality measure).
- **Y-axis:** POSTBC − BC performance difference, preferably DPPO AUC or another matched sample-efficiency metric.
- Optionally, plot final-success differences and coverage measures against suboptimality.
- Use different points for k values and training seeds.
- Include uncertainty estimates from the additional seeds.

**Research question:** Does POSTBC become more useful when the pretrained policy is more suboptimal, or when standard BC has difficulty achieving sufficient action coverage?

Before implementing the analysis, agree on the exact definition of suboptimality, the performance metric on the y-axis and the role of pretrained BC quality. Otherwise, the interpretation could be ambiguous.

### 5. Fixed-noise σ-BC baseline — Three-seed experiment complete

We implemented σ-BC as a matched diffusion-policy baseline with fixed, state-independent action noise:

\[
\tilde a=a_{\mathrm{expert}}+\sigma\varepsilon,
\qquad
\varepsilon\sim\mathcal N(0,I)
\]

For Lift, σ = 0.1 in normalized action units.

Implementation:

- `scripts/train_dppo_sigma_bc_matched.py`
- `scripts/run_lift_sigma_bc_ablation.sh`

Current progress:

- [x] Implement σ-BC diffusion pretraining.
- [x] Match the BC architecture, optimizer, scheduler, EMA and training budget.
- [x] Pass dataset preflight for k=1–5.
- [x] Complete end-to-end smoke tests for k=1, 2 and 5, including short DPPO fine-tuning and evaluation.
- [x] Complete full k=1 diffusion pretraining (21,000 updates).
- [x] Complete full k=1 DPPO fine-tuning on GPU and all five 50-episode evaluations (19 November).
- [x] Complete σ-BC k=2–5 GPU pretraining, DPPO and evaluations.
- [x] Publish the seed-43 three-method success comparison to W&B.
- [x] Quantify matched three-seed learning-curve AUC and descriptive training-seed variability (30 November).
- Not done: matched Lift computational-cost analysis and deeper uncertainty estimates.

σ-BC tests whether state-dependent ensemble uncertainty provides value beyond simple Gaussian action augmentation.

This remains a useful complementary comparison, but the supervisor's latest feedback makes **multi-seed reliability and action-coverage analysis the main priorities**.

### 6. Square comparison on GPU — Parallel workstream

**Responsible:** Sebastian, with GPU access and integration coordinated across the team.

We compare BC, deterministic POSTBC and σ-BC on Robomimic Square while the Lift replication and analysis proceed.

Square requires more precise manipulation, potentially exposing differences that are hidden by Lift's high final success rates. It is also the only Robomimic task on which the paper reports a clear DPPO gain (Fig. 4): PostBC reaches 75% success after roughly 12M environment steps, σ-BC after roughly 17M and BC after roughly 25M ("approximately 2× fewer samples", Section 6.1); the largest gap (~38 points) is around 10M steps. These values are read off the paper's plot (±3–5 points).

#### Implementation

- `scripts/run_square_experiment.sh` runs data preparation, ensemble, BC/POSTBC/σ-BC pretraining, DPPO and evaluation; it is resumable and refuses to mix settings in one run directory.
- One call = one training seed. The default run directory is `outputs/square_30demos_seed<SEED>_<steps>M`.
- GPU: `DEVICE=cuda:0 bash scripts/run_square_experiment.sh` runs pretraining and DPPO's networks on the GPU; the simulation always runs on CPU. Device, PyTorch/CUDA versions and GPU name are recorded in the run directory.
- Smoke tests passed on RenkuLab: CPU (BC and POSTBC, 8 November) and GPU (all three methods, 17 November).
- GPU session (RenkuLab, November 2026): NVIDIA A100 80GB, MIG slice with 20 GB GPU memory; 24 CPUs, 64 GiB RAM, 30 GB disk. The disk did not survive every relaunch (it was empty twice), so results were exported after each run; checkpoints and ensembles were not kept.
- Measured DPPO throughput on this session (DPPO's own Square checkpoint, 80k steps per iteration): ~1.74M environment steps/hour with 50 environments × 400 steps (GPU), ~0.93M with 8 × 2500 (GPU), ~0.26M with 8 × 400 (CPU). 50 environments use ~28 GiB RAM including file cache.

#### Configuration

| Parameter | Lift (seed-43 ablation) | Square | Source / note |
|---|---|---|---|
| Demonstrations | 1–5 (MH) | 30 MH demos, random selection with seed 42 (`configs/square/demo_selection_30_seed42.json`), same for every method and seed | Paper App. D.1: 30 trajectories |
| Observations / actions | 19 / 7 | 23 / 7 | |
| Diffusion network | 3 × 512 | 3 × 1024 + observation encoder [512, 64], time dim 32 | DPPO's Square actor; width × depth as paper Table 10 |
| Diffusion training | 21,000 updates, batch 64 | 3,000 epochs, batch 256 (99,000 updates) | Paper Table 10 |
| Denoising steps (pretraining / DPPO fine-tuned) | 100 / 10 | 20 / 10 | DPPO Square default; **deviation from the paper's table (100) and from Lift**; 100 tested as a follow-up (see Results) |
| Ensemble | 10 members × [512], 4 hidden layers | 10 members × [1024], 4 hidden layers, 3,000 epochs | Width as paper; **4 layers deviate from the paper's 3**: the ensemble reuses the structure of DPPO's `Gaussian_MLP` (residual body + separate output layer), whose `ResidualMLP` body only accepts an even number of hidden layers. The paper's layout (same as the diffusion policy) is available as `--layout diffusion`; on seed 45 it gives slightly *larger* noise (median 0.233 vs 0.211 with the same resamples), so this deviation does not explain the POSTBC results (`results/square/ensemble_spread_seed45/`) |
| POSTBC α | 0.5 | 1 | Paper Table 10 |
| σ-BC σ | 0.1 | 0.05 | Paper Table 10 |
| DPPO environments × steps | 20 × 300 | 50 × 400 (80k environment steps per iteration) | DPPO default |
| DPPO length | 100 iterations ≈ 2.4M | 211 iterations = 15.12M (seed runs); 421 = 30.24M (long run) | See run plan |
| Evaluation | Separate evaluator, 50 episodes, fixed seeds 42–91, 5 checkpoints | DPPO built-in evaluation: every 10th iteration, 200 episodes, no training (every 0.72M training steps) | |

All three methods use identical demonstrations, normalization, architecture and budgets within a seed. α and σ are taken from the paper and are not tuned on our evaluation results. The paper additionally sweeps hyperparameters per method and reports the best setting; we do not.

**Normalization:** min-max statistics from the 30 selected demonstrations, written by the launcher to `<run directory>/data/normalization.npz`. The selection is deterministic and checked against the record, so all seeds use identical statistics.

**Evaluation protocol difference:** DPPO seeds each evaluation environment once at the start of the run (`seed + i`); after the first episode, the initial states depend on the run's history. Unlike the Lift evaluator, methods are therefore not evaluated on identical initial states; pairing is by training seed. With 200 episodes per evaluation, the standard error is at most ±3.5 points per evaluation point.

#### Run plan

| Run | Training seed | Length per method | Purpose |
|---|---|---|---|
| 1 | 42 | 30.24M (`N_ITR=421`) | Full curves; time to 75% for all three methods (paper: BC reaches 75% only at ~25M) |
| 2–4 | 43, 44, 45 | 15.12M (default) | Variability across training seeds in the region of the largest gap |
| Follow-ups | 45 | 10.8M (`N_ITR=151`) | BC and POSTBC with 100 denoising steps (`DENOISING=100`); POSTBC with α = 0.25 (`ALPHA=0.25`). Same demonstrations, seed and POSTBC ensemble (`ENSEMBLE_FROM`) as run 4; added after the main results, not part of the pre-registered plan |

Only the training seed changes between runs; the demonstrations stay fixed. DPPO's learning rates are constant (scheduler minimum = maximum) and nothing else depends on the total number of iterations, so the first 15.12M steps of the long run count as an additional seed in the 0–15M analysis. Estimated DPPO time: ~9 h per method for 15M, ~18 h for 30M, plus pretraining.

#### Evaluation plan (fixed before the first results)

Evaluation points are DPPO's evaluation rounds; "10M" and "15M" denote the rounds after 10.08M (iteration 140) and 15.12M (iteration 210) training steps.

| Metric | Definition | Paper (PostBC / σ-BC / BC, approx.) |
|---|---|---|
| **M1 (primary): normalized AUC 0–15M** | Trapezoidal area under the success curve from 0 to 15.12M, divided by 15.12M (= average success over the first 15M steps) | ~49% / ~28% / ~23% (coarse) |
| M2: success at 10M and 15M | Mean of the 3 evaluations around the point (iterations 130/140/150 and 190/200/210) | 10M: 68 / 35 / 30%; 15M: 82 / 67 / 50% |
| M3: time to threshold | First evaluation at which the centred 3-point moving average (mean of evaluations k−1, k, k+1; defined only where both neighbours exist, so not at the first and last evaluation) reaches ≥ 75% (and ≥ 50%); reported as the training steps of evaluation k; not reached = "> 15.1M" (or "> 30.2M") | 75%: ~12M / ~17M / ~25M |
| M4: pretrained success | Evaluation at iteration 0 (200 episodes, before RL) | ~6% for all (start of Fig. 4). *Corrected after the results: we first compared with Table 2 (~18%), but those values belong to the Best-of-N policies (300 demonstrations, action chunk 1), not the DPPO setup.* |
| M5: cost | Wall-clock time of ensemble, diffusion pretraining and DPPO per method | — |

Comparisons are paired by training seed (PostBC − BC, PostBC − σ-BC, σ-BC − BC). We report every seed's value and the mean ± standard error across seeds; with 3–4 seeds this is descriptive, not a significance test.

Hypotheses:

- **H1 (main):** PostBC has a higher M1 than BC.
- **H2:** σ-BC lies in between: M1 of BC < σ-BC < PostBC.
- **H3:** Pretrained success (M4) is comparable for all three methods.
- **H4 (long run only, one seed):** BC needs about twice as many steps as PostBC to reach 75% (M3).

Decision rule for H1 and H2: **supported** if the mean paired difference is positive, larger than 2 standard errors and positive in every seed; **contradicted** if it is negative by more than 2 standard errors; otherwise **inconclusive**. H3: "comparable" if the difference is below 2 standard errors. H4 is reported as consistent or not consistent with the paper, never as confirmed.

#### Next steps

- [x] Adapt Square pretraining and DPPO fine-tuning for GPU execution (evaluation uses DPPO's built-in evaluation rounds).
- [x] Validate the GPU setup with short smoke tests (17 November).
- [x] Benchmark throughput and memory; use DPPO's default of 50 environments × 400 steps.
- [x] Run 1: long run (seed 42, 30.24M; POSTBC truncated at 29.52M by a RenkuLab maintenance pause).
- [x] Runs 2–4: seeds 43–45 (15.12M).
- [x] Compute M1–M4, paired differences and decision rule; plot mean ± standard error curves.
- [x] M5 (cost) from the pipeline logs.
- [x] Follow-ups on seed 45: 100 denoising steps (BC, POSTBC) and POSTBC with α = 0.25.

#### Results

All numbers come from `scripts/analyze_square_results.py` (no tuning after seeing results); the full tables are in `results/square/square_summary.md`, per-seed values and paired differences in the CSV files next to it. Seed 42 enters the 4-seed comparison with its first 15.12M steps only. Success in %, differences in percentage points, mean ± SE over the 4 training seeds.

| Method | M1 AUC 0–15M | M2 @10M | M2 @15M | M4 pretrained | M3: reaches 75% by 15.12M |
|---|---|---|---|---|---|
| BC | 38.6 ± 2.1 | 53.8 ± 4.0 | 66.5 ± 6.0 | 4.5 ± 0.5 | 1 of 4 seeds |
| POSTBC | 33.8 ± 2.5 | 46.7 ± 4.8 | 57.2 ± 5.7 | 2.9 ± 0.6 | 0 of 4 |
| σ-BC | 30.9 ± 2.1 | 40.3 ± 3.1 | 59.3 ± 4.0 | 3.2 ± 0.9 | 0 of 4 |

| Paired difference (M1) | Seeds 42 / 43 / 44 / 45 | Mean ± SE | Decision rule |
|---|---|---|---|
| POSTBC − BC (H1) | +1.9 / −13.0 / −0.8 / −7.0 | −4.7 ± 3.3 | inconclusive |
| σ-BC − BC (H2) | −8.8 / −2.8 / −4.7 / −14.3 | −7.7 ± 2.5 | contradicted |
| POSTBC − σ-BC (H2) | +10.7 / −10.2 / +3.9 / +7.2 | +2.9 ± 4.6 | inconclusive |

- **H1 (PostBC > BC on M1): not supported.** The mean difference is negative, and only seed 42 shows a (small) advantage for POSTBC. With 4 seeds, a gain of the paper's size (~+26 points) would have been clearly visible; a small positive effect cannot be ruled out.
- **H2 (BC < σ-BC < PostBC): contradicted** for its first part: σ-BC is below BC in every seed (−7.7 ± 2.5 points).
- **H3 (comparable pretrained success): supported** (all differences < 2 SE), but all three pretrained policies succeed in only 3–5% of episodes.
- **H4 (long run, seed 42 only): not consistent with the paper.** BC needs 19.44M steps to reach 75%, POSTBC 17.28M (ratio 1.13; paper ≈ 2), σ-BC 20.88M. AUC 0–29.52M: BC 56.5, POSTBC 59.4, σ-BC 52.4; at the end (mean of iterations 390–410) σ-BC 90.8 and POSTBC 90.0 are above BC 85.3.

Variability between training seeds is large: the same method on the same 30 demonstrations ends between 40% and 75% (POSTBC) at 15.12M. Single-seed comparisons are therefore not informative on Square, just as on Lift.

**Comparison with the paper (Fig. 4, values read off the plot, ±3–5 points):**

| Metric | Paper PostBC / σ-BC / BC | Ours POSTBC / σ-BC / BC |
|---|---|---|
| M1 AUC 0–15M | ~49 / ~28 / ~23 (coarse) | 33.8 / 30.9 / 38.6 |
| M2 @10M | 68 / 35 / 30 | 46.7 / 40.3 / 53.8 |
| M2 @15M | 82 / 67 / 50 | 57.2 / 59.3 / 66.5 |
| M3 75% | ~12M / ~17M / ~25M | 17.3M / 20.9M / 19.4M (seed 42 only) |
| M4 pretrained | ~6 for all (Fig. 4 start) | 2.9 / 3.2 / 4.5 |

We do not reproduce the paper's Square DPPO result with DPPO's default settings. Our BC learns much faster than the paper's BC (54% vs ~30% at 10M) and ends up ahead, while our POSTBC learns more slowly than the paper's PostBC (47% vs ~68% at 10M). The seed-45 follow-ups below test the two setup differences that turned out to matter.

**Follow-ups (seed 45 only, 0–10.8M; one seed indicates a direction, not a significant difference):**

| Run | Pretrained | @5.04M | @10M | AUC 0–10.8M |
|---|---|---|---|---|
| BC, 20 steps (main run) | 4.5 | 28.5 | 64.3 | 30.9 |
| POSTBC α = 1, 20 steps (main run) | 1.5 | 28.0 | 51.7 | 28.9 |
| BC, 100 steps | 2.0 | 16.0 | 30.5 | 16.4 |
| POSTBC α = 1, 100 steps | 1.5 | 5.0 | 15.0 | 6.6 |
| POSTBC α = 0.25, 100 steps | 6.5 | 17.5 | 39.2 | 19.9 |

- **Denoising steps explain the strong BC.** With the 100 denoising steps of the paper's pretraining table (DPPO still fine-tunes the last 10, i.e. 10% instead of 50% of the chain), our BC learns about half as fast and matches the paper's BC (30.5% vs ~30% at 10M).
- **They do not explain the strong PostBC.** With 100 steps, POSTBC at the paper's α = 1 is even slower (15.0%), far behind BC.
- **POSTBC's noise is the second factor.** Our ensemble's posterior noise at α = 1 is about as large as the spread of all demonstrated actions (`scripts/measure_ensemble_spread.py`: median 0.21–0.23 in normalized units over seeds 43–45, about 4.4× σ-BC's σ; the seed-45 measurement is in `results/square/ensemble_spread_seed45/spread_4layer.json`, the seed-43/44 outputs were not archived). With α = 0.25 (a tuning step, not the paper's Square value), POSTBC improves to 39.2% and ends slightly above BC, but stays far below the paper's PostBC (~68%).

The ensemble depth is ruled out: a 3-hidden-layer ensemble in the paper's layout, trained on the same resamples, gives slightly larger noise (median 0.233 vs 0.211). Remaining candidate explanations (not tested): the paper's per-method hyperparameter sweeps, a smaller ensemble spread on the authors' side, and the robosuite/dataset version (we use robosuite 1.5.1 and the v1.5 datasets; DPPO's own Square checkpoint reaches 0% in our environment because two 7-dimensional parts of the observation are swapped between robosuite 1.4 and 1.5, and 25.5% (200 episodes) after swapping them back, instead of ~42% in the DPPO paper; the script and output of this check were not archived). The result is a partial reproduction: the claim is testable in our setting and not confirmed there; it is not shown to be false in the paper's setting.

![Square seed-45 follow-ups](results/square/square_seed45_followups.png)

![Square mean success curves](results/square/square_mean_success_4seeds.png)

Seed-42 long run: `results/square/square_seed42_long_run.png`.

**Interpretation safeguard:** Square changes task geometry, precision requirements and demonstration distributions. It is a cross-task comparison, not a controlled manipulation of difficulty alone. When Lift and Square appear in one plot (e.g. the suboptimality analysis), their AUCs come from different windows (2.4M vs 15M) and evaluation protocols and must be normalized or shown in separate panels.

GPU runs use CUDA's random number generator, so they are not bit-identical to CPU runs; this is documented rather than avoided.

---

## Reproducibility, robustness and analysis

For all new experiments:

- Preserve completed checkpoints and experiment artifacts.
- Use separate seed-specific output directories.
- Record random seeds, demonstration IDs, normalization files, resolved Hydra configurations and hardware information.
- Keep training and evaluation budgets matched between methods.
- Report pretrained success, final success, trapezoidal learning-curve AUC and time-to-success thresholds where appropriate.
- Report variability across independent training seeds, not only across evaluation episodes.
- Record ensemble-training, diffusion-training and DPPO computation costs.
- Prioritize controlled and interpretable results over an unnecessarily large experimental grid.
- Avoid tuning hyperparameters against final evaluation episodes.

Our main scientific objective is to distinguish **genuine POSTBC improvements from noise, initialization effects and Lift saturation**.

---

## Repository guide

### Data preparation, training and evaluation

| Path | Purpose |
|---|---|
| `scripts/select_robomimic_demos.py` | Selects expert trajectories at random (Lift and Square). |
| `scripts/convert_robomimic_to_dppo.py` | Converts demonstrations into DPPO-compatible datasets; supports configurable task dimensions. |
| `scripts/train_dppo_bc_matched.py` | BC diffusion pretraining with configurable network architecture. |
| `scripts/train_postbc_ensemble_deterministic.py` | Deterministic ensemble pretraining; saves checkpoint architecture metadata. |
| `scripts/train_dppo_postbc_deterministic_matched.py` | POSTBC diffusion pretraining with ensemble-derived perturbations. |
| `scripts/train_dppo_sigma_bc_matched.py` | Fixed-Gaussian-noise BC diffusion pretraining. |
| `scripts/run_lift_demo_ablation.sh` | Resumable Lift k=1–5 BC/POSTBC experiment pipeline (one training seed per call). |
| `scripts/run_lift_sigma_bc_ablation.sh` | σ-BC k=1–5 preflight, smoke and full experiment launcher. |
| `scripts/run_lift_multiseed_gpu.sh` | Runs the two launchers above for training seeds 44 and 45 on GPU; expects the Python environment `/home/renku/work/.venv39` created by `scripts/setup_renkulab_postbc.sh`. |
| `scripts/run_lift_multiseed_protected.py`, `scripts/backup_lift_live_wandb.py` | Run the seed-44/45 launcher while backing up finished evaluations to W&B (needs a W&B login with access to the project). |
| `scripts/evaluate_dppo_finetuned_safe.py` | Evaluates fine-tuned DPPO checkpoints and exports per-episode CSVs. Supports `bc`, `postbc` and `sigma_bc`. |
| `scripts/plot_lift_three_seed.py` | Lift three-seed figures and summary tables from `results/lift/three_seed/checkpoint_by_seed.csv`. |
| `scripts/publish_lift_three_seed.py` | Publishes the Lift three-seed analysis to W&B (needs a W&B login). |
| `scripts/evaluate_lift_pretrained.py` | Diagnostic: evaluates pretrained diffusion EMA policies (used to show that seed-43 pretrained success equals CP0). |
| `scripts/run_lift_pretrained_evaluations.sh` | Diagnostic: launches the pretrained Lift evaluations above. |
| `scripts/run_seed43_reproducible.sh` | Historical: earlier controlled 5-demo seed-43 comparison (100-member ensemble). |
| `scripts/publish_lift_seed43_wandb.py` | Historical: seed-43 W&B upload, superseded by `publish_lift_three_seed.py`. |
| `scripts/run_square_experiment.sh` | Resumable Square data preparation, BC/POSTBC/σ-BC pretraining, DPPO and evaluation pipeline; `DEVICE` selects CPU or GPU. |
| `scripts/device_utils.py` | Shared device selection (`--device cpu/cuda`) and CPU-portable checkpoint saving for all trainers. |
| `scripts/summarize_dppo_eval.py` | Converts built-in DPPO evaluation rounds into CSV learning curves. |
| `scripts/analyze_square_results.py` | Square metrics M1–M5 (M5 = cost from the pipeline logs), paired differences and decision rule; writes `results/square/square_summary.md` and CSVs (numpy only). |
| `scripts/plot_square_results.py` | Square figures (needs matplotlib): 4-seed mean ± SE curves, seed-42 long run, seed-45 follow-ups, and ours vs the paper's Fig. 4. |
| `scripts/measure_ensemble_spread.py` | Size and structure of the POSTBC ensemble noise for a run (read-only; `--ensemble-dir` for another ensemble). |
| `scripts/action_coverage_postbc.py` | Held-out expert-action coverage of pretrained BC and POSTBC policies (nearest sampled action chunk to the expert chunk). |
| `scripts/square_dppo_speedtest.sh` | One-off Square DPPO throughput benchmark (8 and 17 November) that chose 50 environments × 400 steps; not needed to reproduce the results. |
| `scripts/summarize_dppo_speedtest.py` | Splits the benchmark's time per iteration into simulation and network training (used by the benchmark only). |
| `scripts/smoke_test_robomimic_lift.py` | Diagnostic: Lift environment smoke test. |
| `scripts/test_dppo_dataset.py` | Diagnostic: DPPO dataset validation. |

**Evaluation metadata note:** Before commit `cf8d9f4`, BC evaluations recorded an incorrect fixed checkpoint path in `evaluation_metadata.json`; the actual evaluated checkpoint was always the one passed through `--checkpoint`. The saved success results were unaffected. The metadata-writing issue has been corrected.

### Configurations and artifacts

| Path | Purpose |
|---|---|
| `configs/lift/demo_selection.json` | Record of the five Lift demonstrations selected with seed 42 (`demo_26`, `demo_129`, `demo_131`, `demo_195`, `demo_229`). |
| `configs/lift/env_meta_v15.json` | Lift environment metadata. |
| `configs/square/env_meta_v15.json` | Square environment metadata compatible with Robosuite 1.5.1. |
| `configs/square/demo_selection_30_seed42.json` | Record of the 30 Square demonstrations; the Square launcher checks its data against it. |
| `configs/lift/historical/` | October settings records (`bc_baseline_manifest.json`, `lift_cpu_20envs.yaml`); not used by any script. |
| `results/lift/three_seed/` | Final Lift results (CSVs and figures). |
| `results/lift/historical/` | October Lift results, kept for provenance (see its README). |
| `results/square/` | Square results: one folder per run, summary, CSVs and figures. |
| `experiments/…` (not in Git) | Lift run directories with checkpoints and raw evaluations, only in the RenkuLab sessions where they were produced. |
| `external/dppo/` | Local pinned upstream DPPO checkout; ignored by Git. |
| `data/` | Source and converted datasets; ignored by Git. |
| `scripts/setup_renku.sh` | RenkuLab setup, pinned DPPO checkout, dataset downloads and Python dependencies. |
| `scripts/setup_renkulab_postbc.sh` | For RenkuLab images without Python 3.9 (used for Lift seeds 44/45): creates `/home/renku/work/.venv39` (Python 3.9.25 via `uv`), runs `TORCH=cu128 scripts/setup_renku.sh` in it and prepares the Lift data. |
| `patches/dppo_diffusion_forward.patch` | Tracked upstream compatibility patch. |
| `requirements-renku.txt` | Pinned Python package versions (the one complete list; CPU build of PyTorch). |
| `requirements-renku-cuda.txt` | GPU add-on: replaces only torch/torchvision with the CUDA 12.8 builds and adds the CUDA libraries. |

The Lift σ-BC launcher supports configurable `DEVICE`, separate GPU smoke/full output directories, and non-overwriting completion checks. The seed-44/45 replication was run with `scripts/run_lift_multiseed_gpu.sh`, which calls the two Lift launchers. Local experimental outputs remain excluded from Git.

---

## Setup and reproducibility

The original Lift experiments were developed on RenkuLab using:

- Python 3.9.
- MuJoCo 3.2.6.
- Robosuite 1.5.1.
- Robomimic 0.5.0.
- PyTorch 2.8.0.
- CPU-based training and evaluation.

### Fresh RenkuLab setup

From the repository root:

```bash
bash scripts/setup_renku.sh
```

On a GPU session, install the CUDA build of PyTorch instead:

```bash
TORCH=cu128 bash scripts/setup_renku.sh
```

The setup script:

1. Clones `https://github.com/irom-princeton/dppo.git` at pinned commit `cc7234ad7ff39a8f32de3af903606723a16f0648`.
2. Applies and verifies `patches/dppo_diffusion_forward.patch`.
3. Downloads checksum-verified Lift and Square Robomimic MH low-dimensional v1.5 datasets from Hugging Face revision `74fa018461f479cd9fd15b924a16103012096203`.
4. Installs pinned Python dependencies from `requirements-renku.txt` into the active Python 3.9 virtual environment. With `TORCH=cu128`, torch/torchvision come from `requirements-renku-cuda.txt` instead; this needs at least 7 GiB of free disk (the CUDA packages take 6.3 GB) and ends with a short test computation on the GPU.

The DPPO patch removes an unsupported `deterministic` keyword passed to `p_mean_var()` during direct pretrained-policy evaluation.

Keep repositories and important files under `/home/renku/work/` where persistent storage is configured, but confirm persistence in the actual RenkuLab session. Different sessions or resource classes may not share the same workspace automatically.

For CPU headless rendering, OSMesa may be required. The historical `.local-apt/` and `.local-mesa/` workaround is not installed by the setup script; non-rendering simulation can work without it.

### GPU migration

GPU execution must preserve the existing CPU experiment semantics.

Done:

- [x] All four trainers (BC, deterministic ensemble, POSTBC, σ-BC) accept `--device cpu|cuda|cuda:N` (default `cpu`) and fail early if CUDA is requested but unavailable.
- [x] Checkpoints are always saved with CPU tensors, so they load on CPU and GPU machines.
- [x] With the default device, saved weights and bootstrap samples are bit-identical to the previous CPU scripts (tested on Lift and Square dimensions); the saved config only gains a `device` entry.
- [x] The Square launcher passes `DEVICE` to all trainers and to DPPO; Robosuite/MuJoCo simulation stays on CPU.
- [x] `setup_renku.sh` can install the CUDA build of PyTorch (`TORCH=cu128`).

Remaining:

- [x] Square: end-to-end GPU smoke test and throughput benchmark on RenkuLab (17 November; see [Square](#6-square-comparison-on-gpu--parallel-workstream)).
- [x] Lift σ-BC: end-to-end CUDA smoke test, full k=1 fine-tuning and 50-episode checkpoint evaluations.
- [x] Add `DEVICE` selection to `run_lift_sigma_bc_ablation.sh`, forwarding CUDA to diffusion pretraining and DPPO while retaining the existing CPU evaluator.
- [x] Complete BC/POSTBC Lift replication for independent training seeds 44 and 45 on GPU.
- [x] Seed-44/45 workflow: `scripts/run_lift_multiseed_gpu.sh`.

Not done (no further experiments after 30 November): numerical differences between CPU and GPU runs were not measured; evaluation stays on CPU.

### Persistent GPU environment and measured performance

The verified RenkuLab Lift GPU session uses Python 3.9.25, PyTorch 2.8.0+cu128, CUDA 12.8, MuJoCo 3.2.6, Robosuite 1.5.1 and Robomimic 0.5.0, with an A100 MIG slice exposing approximately 19.5 GiB VRAM.

On the matched σ-BC k=1 DPPO configuration (20 environments, 300 rollout decisions per iteration), the historical CPU run averaged 123.5 seconds per iteration over 85 iterations; an initial four-iteration GPU sample averaged approximately 68 seconds. This corresponds to an indicative 1.82× improvement, not a controlled hardware benchmark. CPU simulation and separate evaluation remain outside CUDA.

**RenkuLab persistence:** Keep both the Python interpreter and virtual environment under `/home/renku/work`, not `/home/renku/.local`, which may disappear after a session restart. The working configuration uses `/home/renku/work/.uv-python` for the interpreter and `/home/renku/work/.venv39` for dependencies; `scripts/setup_renkulab_postbc.sh` creates both. RenkuLab's inherited `PYTHONPATH` can point to Python 3.13 packages and should be cleared when activating Python 3.9. `tmux` survives terminal disconnections but does not prevent RenkuLab from pausing the compute session. Jobs are preferable for unattended runs once their environment and storage access are verified.

For the σ-BC launcher, use `DEVICE=cuda:0 bash scripts/run_lift_sigma_bc_ablation.sh --preflight` for a read-only preflight. Full runs use `--full --k N`. Never start a full run into an existing incomplete training directory without inspecting and preserving it.

### CPU smoke checks

```bash
python scripts/smoke_test_robomimic_lift.py
python scripts/test_dppo_dataset.py

bash -n scripts/setup_renku.sh
bash -n scripts/run_lift_demo_ablation.sh
bash -n scripts/run_lift_sigma_bc_ablation.sh

python -m py_compile \
  scripts/train_dppo_bc_matched.py \
  scripts/train_dppo_postbc_deterministic_matched.py \
  scripts/train_postbc_ensemble_deterministic.py \
  scripts/train_dppo_sigma_bc_matched.py
```

For σ-BC:

```bash
bash scripts/run_lift_sigma_bc_ablation.sh --preflight
bash scripts/run_lift_sigma_bc_ablation.sh --smoke --k 2
```

The k=1, k=2 and k=5 end-to-end σ-BC smoke tests have already passed in the original CPU environment.

**Experiment safety:** Never rerun completed experiments into existing output directories. Keep raw datasets, checkpoints, model weights and W&B local logs outside Git. Archive incomplete runs when necessary, rather than deleting them without investigation.

---

## Interpretation and limitations

- **Uncertain POSTBC advantage:** Current Lift results do not demonstrate consistent superiority over BC.
- **Limited training seeds:** The k-ablation now uses seeds 43, 44 and 45, but n=3 still limits uncertainty estimation; the same expert demonstration subsets are reused across seeds.
- **Evaluation uncertainty:** Fifty episodes provide limited precision, particularly when method differences are small.
- **Training variability:** Three seeds reveal substantial between-run variation, but do not isolate each source of randomness.
- **Overlapping ensemble seeds (Lift and Square):** POSTBC ensemble member *i* of training seed *s* uses random seed *s + i*. Consecutive training seeds therefore share 9 of 10 bootstrap resamples (Lift seeds 43–45; Square seeds 42–45, where seeds 42 and 45 share 7). Only the POSTBC ensembles are affected; BC, σ-BC, diffusion pretraining and DPPO use independent randomness per seed. The means are unbiased, but the spread across seeds understates the variability that comes from drawing a different ensemble. We document this rather than rerun (no further experiments after 30 November).
- **Lift saturation:** High final success rates may hide differences in learning efficiency.
- **Normalization:** All Lift ablation conditions use a common five-demo reference; for k less than 5, this reference is not fitted exclusively to that training subset.
- **Non-monotonic behavior:** Performance does not consistently improve as demonstration count increases.
- **Ensemble cost:** POSTBC requires additional ensemble training, unlike BC or σ-BC.
- **Coverage and suboptimality analyses not done:** the held-out action-coverage metric (`scripts/action_coverage_postbc.py`) and the performance-versus-suboptimality plots were planned but not carried out; the coverage metric would in any case be an empirical proxy, not proof of theoretical action coverage.
- **GPU reproducibility:** GPU execution may introduce numerical differences; these were not measured.
- **Unarchived checks (Square):** three diagnostic checks were run in a RenkuLab session that no longer exists and only their numbers survive: the ensemble noise for seeds 43 and 44 (seed 45 is archived), the DPPO-checkpoint environment check (0% / 25.5%) and a gripper-sign check of the pretrained policies.
- **Task comparability:** Square differs from Lift along several dimensions, not just difficulty.
- **Reproduction fidelity:** The 4-layer ensemble, 20 instead of 100 denoising steps in the main Square runs, the absence of per-method hyperparameter sweeps, robosuite 1.5.1 with the v1.5 datasets and the CPU/GPU-adapted training are not exact reproductions of every setting in the original paper.
- **Evaluation protocols:** Lift uses a separate evaluator with fixed evaluation seeds; Square uses DPPO's built-in evaluation, where initial states are not identical across methods.

## Updated research objective

Following the **10 November 2026 supervisor meeting**, the project's immediate goal is no longer simply to obtain better POSTBC success rates.

Instead, we aim to determine:

**Does deterministic POSTBC provide a reproducible improvement over BC, under which demonstration and task conditions, and can that improvement be explained by pretrained suboptimality and expert-action coverage?**

This includes the original research question: does posterior-based action perturbation improve RL sample efficiency **beyond standard BC and beyond inexpensive Gaussian action noise (σ-BC)**, especially with limited demonstrations?

The next major deliverables and their status are therefore:

1. **Completed (30 November):** Two additional Lift training seeds (44 and 45), covering BC, POSTBC and σ-BC at k=1–5.
2. **Completed:** Three-seed AUC, mean/SD and per-seed comparisons. **Not done:** further quantitative noise and uncertainty analysis.
3. **Not done:** held-out action-coverage measurements for pretrained policies.
4. **Not done:** performance-versus-POSTBC-suboptimality plots.
5. **Completed:** GPU-based BC/POSTBC/σ-BC comparison on Square (four training seeds; see Square results).
6. **Completed:** three-seed σ-BC comparison on Lift and Square computational-cost analysis (M5). **Not done:** matched Lift computational-cost analysis.

Items marked "not done" were dropped when the group decided on 30 November to run no further experiments.

The final outcome should establish not only whether POSTBC performs better, but **whether any improvement is robust, how much it costs, and which measurable properties explain it**.
