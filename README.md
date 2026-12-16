# Reproducing Posterior Behavioral Cloning (POSTBC) with DPPO on Robomimic

University of Zurich (UZH) · Reinforcement Learning Research Project · HS 2026

**Last updated: 1 December 2026.**

- [POSTBC paper](https://arxiv.org/abs/2512.16911) (Wagenmaker et al., arXiv 2512.16911) · [Upstream DPPO](https://github.com/irom-princeton/dppo)

## Overview

**Claim tested.** POSTBC pretrains a diffusion policy on expert actions perturbed with noise from an ensemble's
uncertainty about the demonstrator. The paper reports that this gives a better starting point for RL fine-tuning than
standard behavioral cloning (BC). For DPPO fine-tuning on Robomimic, the paper claims "substantial gains on Square
(approximately 2× fewer samples to reach 75% performance compared to BC)", with a simple Gaussian-noise baseline
(σ-BC) in between; on Lift and Can the curves overlap (Section 6.1, Fig. 4).

**What we ran.** BC, POSTBC and σ-BC, pretrained with matched budgets and fine-tuned with DPPO:

- **Square** (the paper's main DPPO result): 30 demonstrations, 4 training seeds, 15.12M environment steps per method
  (one seed to 30.24M), plus two follow-up settings on one seed.
- **Lift** (beyond the paper): demonstration counts k = 1–5, 3 training seeds, 2.4M environment steps per run.

**Main results.**

- **Square: the paper's result is not reproduced in our setup.** Over the first 15M steps, POSTBC is not better than
  BC (normalized AUC difference −4.7 ± 3.3 points, 4 seeds); σ-BC is below BC in every seed. Our BC learns much faster
  than the paper's BC, and our POSTBC more slowly than the paper's PostBC.
- **Why:** with the paper's 100 denoising steps instead of DPPO's default of 20, our BC slows down to the paper's BC
  (one seed). This explains our strong BC but not the paper's strong PostBC: POSTBC slows down even more. A smaller
  POSTBC noise (α = 0.25) helps but stays far below the paper. The remaining gap is unexplained.
- **Lift:** no method is better across all demonstration counts. POSTBC's clearest advantage is at k = 2–3, and most
  of it is already present before RL fine-tuning.

---

## Method

All three methods train the same conditional diffusion policy (denoising objective) on observation–action chunks of
the same demonstrations, with the same normalization, architecture, optimizer, schedule, EMA and number of updates.
They differ only in the action targets:

1. **BC:** the expert actions.
2. **POSTBC:** expert actions plus Gaussian noise whose covariance comes from the disagreement of a bootstrap ensemble
   (scaled by α). Where the ensemble members agree, the noise is small; where the demonstrations leave the action
   uncertain, it is large.
3. **σ-BC:** expert actions plus fixed, state-independent Gaussian noise of standard deviation σ (in normalized
   action units).

The pretrained policies are then fine-tuned with **DPPO** (PPO on the last denoising steps of the diffusion chain).

**Ensemble.** The ensemble members are **deterministic regression MLPs** (squared error, tanh output) trained on
trajectory-level bootstrap resamples of the demonstrations. This matches the paper's Robomimic description (App. D.1:
"we train an MLP to simply predict the action directly", trajectory-level bootstrap, Algorithm 3) and the first
author's description in a talk ("in practice we actually just fit deterministic MLPs"). The introduction of App. D
mentions a Gaussian parameterization; we did not use it. Our ensemble has four hidden layers instead of the paper's
three (see [Deviations](#deliberate-deviations)).

### Settings

| | Lift | Square | Source / note |
|---|---|---|---|
| Demonstrations | k = 1–5, nested subsets of 5 Multi-Human (MH) demos selected with seed 42 (`demo_26, 129, 131, 195, 229`; `configs/lift/demo_selection.json`) | 30 MH demos selected at random with seed 42 (`configs/square/demo_selection_30_seed42.json`) | Paper App. D.1: Square 30 trajectories, MH data |
| Observations / actions | 19 / 7 | 23 / 7 | Robomimic low-dim, action chunk 4 |
| Normalization | Min-max from the 5 demos, shared by all k | Min-max from the 30 demos | One fixed reference per task, identical for all methods and seeds |
| Diffusion network | MLP 3 × 512 | MLP 3 × 1024 + observation encoder [512, 64], time dim 32 (= DPPO's Square actor) | Paper Table 10 (width × depth) |
| Diffusion training | 21,000 updates, batch 64 | 3,000 epochs, batch 256 (99,000 updates) | Square: paper Table 10 |
| **Denoising steps** (pretraining / fine-tuned by DPPO) | **100 / 10** | **20 / 10** | Square: DPPO's Square default; the paper lists 100 (see [Deviations](#deliberate-deviations)) |
| Ensemble | 10 members, width 512, 4 hidden layers, 3,000 epochs | 10 members, width 1024, 4 hidden layers, 3,000 epochs | Paper: 100 members (Lift), 10 (Square), 3 hidden layers |
| POSTBC α | 0.5 | 1 | Paper Table 10 |
| σ-BC σ | 0.1 | 0.05 | Paper Table 10 |
| DPPO environments × steps per iteration | 20 × 300 | 50 × 400 (80k environment steps) | Square: DPPO default |
| DPPO length | 100 iterations ≈ 2.4M steps | 211 iterations = 15.12M (seeds 43–45); 421 = 30.24M (seed 42) | |
| Evaluation | Separate evaluator, 50 episodes, fixed evaluation seeds 42–91, checkpoints 0/25/50/75/99 | DPPO's built-in evaluation: every 10th iteration (every 0.72M training steps), 200 episodes, no training | |
| Training seeds | 43, 44, 45 | 42, 43, 44, 45 | Paper: 5 seeds |
| Hardware | Seed 43 BC/POSTBC on CPU; seed 43 σ-BC mostly and seeds 44/45 fully on GPU | GPU (A100 MIG slice) | Simulation and the Lift evaluator always on CPU |

α and σ are taken from the paper and were not tuned on our evaluation results (except the explicitly marked α = 0.25
follow-up). The paper sweeps RL hyperparameters per method and reports the best; we use DPPO's defaults.

---

## Results: Robomimic Lift

Lift goes beyond the paper, which reports no DPPO gain on Lift. We vary the number of demonstrations (k = 1–5) to see
whether POSTBC helps when demonstrations are scarce. Grid: 3 methods × 5 demonstration counts × 3 training seeds =
45 pretraining + DPPO runs, 225 checkpoint evaluations, 11,250 evaluation episodes. All training seeds use the same
demonstrations; only the training randomness changes.

**Checkpoint 0 (CP0)** is the checkpoint saved after DPPO iteration 0, which belongs to a two-iteration critic-only
warm-up: the actor has received **no PPO update** (verified in `train_ppo_diffusion_agent.py`, 30 November). In the
seed-43 BC/POSTBC runs, separately evaluated pretrained policies matched CP0 exactly. We therefore use CP0 as the
pretrained performance. CP0 is not literally zero environment interactions: the first rollout (~24k steps) has
happened. CP0/25/50/75/99 correspond to about 24k / 624k / 1.224M / 1.824M / 2.4M environment steps.

**Normalized AUC:** trapezoidal integration of success over checkpoints 0, 25, 50, 75 and 99, divided by the span
(99). The checkpoints are equally spaced in environment steps, so this is proportional to the area over the
environment-step axis. It is computed per training seed and then averaged; it is **not** the plain mean of the five
checkpoint values.

**Mean success over three training seeds (%):**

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

Values are rounded to one decimal; unrounded values and sample standard deviations (SD, `ddof=1`) are in
`results/lift/three_seed/figures/checkpoint_mean_sd.csv` and `auc_by_seed.csv`.

**POSTBC minus BC, difference of three-seed means (percentage points):**

| Demos | Pretrained CP0 | Final CP99 | Normalized AUC |
|---:|---:|---:|---:|
| 1 | +2.0 | −6.7 | −3.8 |
| 2 | +22.0 | +6.0 | +13.1 |
| 3 | +6.7 | +2.0 | +8.8 |
| 4 | +7.3 | −0.7 | +0.9 |
| 5 | −6.0 | −6.0 | −3.9 |

**Interpretation.**

- At **k = 2**, POSTBC has the clearest advantage (CP0 +22.0, AUC +13.1, CP99 +6.0 points), but much of the AUC gap is
  already present at initialization. It must not be described as faster learning *during* RL.
- At **k = 3**, POSTBC improves AUC by +8.8 and final success by +2.0 points.
- At **k = 1**, σ-BC has the highest AUC (65.4%) and final success (86.7%).
- At **k = 4**, all methods approach the success ceiling (98–99% at CP99); at **k = 5**, BC has the highest final
  success (97.3%) and AUC (77.7%).
- The pattern is not monotonic in the number of demonstrations, and no method is best for every k.

**Training-seed variability is large.** Final POSTBC − BC differences for seeds 43/44/45 are −14/+16/−22 points at
k = 1, 0/+10/+8 at k = 2 and +2/−2/+6 at k = 3. Three training seeds and 50 episodes per checkpoint cannot establish
statistical significance. Common evaluation seeds allow paired comparisons but do not remove rollout or training
randomness. We report per-seed values, means and sample SD rather than treating the 11,250 episodes as independent
replicates.

![Lift: normalized AUC per method and demonstration count](results/lift/three_seed/figures/normalized_auc.png)

![Lift: paired POSTBC − BC differences per training seed](results/lift/three_seed/figures/paired_postbc_minus_bc.png)

All 15 Lift figures (mean ± SD curves and per-seed curves for each k, CP0, CP99, AUC, improvement) are in
`results/lift/three_seed/figures/`.

**Data in the repository (`results/lift/three_seed/`):**

- `checkpoint_by_seed.csv`: success per training seed, k, method and checkpoint (225 rows; input of the plotting
  script).
- `all_episode_results.csv`: every evaluation episode (11,250 rows). Its `seed` column is the *evaluation* seed
  (42–91); use `training_seed` for comparisons across runs.
- `checkpoint_summary_by_seed.csv`: per-checkpoint summary per training seed (225 rows).

The per-episode records were collected from the original evaluation CSVs in the (Git-ignored) run directories
`experiments/lift_demo_ablation_gpu_seed{44,45}/`, `experiments/lift_sigma_bc_gpu_seed{44,45}_sigma0p1/` and, for
seed 43, from a backup in a private Weights & Biases (W&B) project, because the local seed-43 files had been lost.

---

## Results: Robomimic Square

Square is the only Robomimic task on which the paper reports a clear DPPO gain (Fig. 4). Read off the paper's plot
(±3–5 points): PostBC reaches 75% success after about 12M environment steps, σ-BC after about 17M and BC after about
25M; the largest gap is around 10M steps.

### Evaluation plan (fixed before the first results)

Evaluation points are DPPO's evaluation rounds; "10M" and "15M" denote the rounds after 10.08M (iteration 140) and
15.12M (iteration 210) training steps.

| Metric | Definition | Paper (PostBC / σ-BC / BC, approx.) |
|---|---|---|
| **M1 (primary): normalized AUC 0–15M** | Trapezoidal area under the success curve from 0 to 15.12M, divided by 15.12M (= average success over the first 15M steps) | ~49% / ~28% / ~23% (coarse) |
| M2: success at 10M and 15M | Mean of the 3 evaluations around the point (iterations 130/140/150 and 190/200/210) | 10M: 68 / 35 / 30%; 15M: 82 / 67 / 50% |
| M3: time to threshold | First evaluation at which the centred 3-point moving average (mean of evaluations k−1, k, k+1; defined only where both neighbours exist, so not at the first and last evaluation) reaches ≥ 75% (and ≥ 50%); reported as the training steps of evaluation k; not reached = "> 15.1M" (or "> 30.2M") | 75%: ~12M / ~17M / ~25M |
| M4: pretrained success | Evaluation at iteration 0 (200 episodes, before RL) | ~6% for all (start of Fig. 4) |
| M5: cost | Wall-clock time of ensemble, diffusion pretraining and DPPO per method | — |

Comparisons are paired by training seed (PostBC − BC, PostBC − σ-BC, σ-BC − BC). We report every seed's value and the
mean ± standard error across seeds; with 4 seeds this is descriptive, not a significance test. The first 15.12M steps
of the seed-42 long run count as one of the four seeds: DPPO's learning rates are constant and nothing else depends on
the total number of iterations.

Hypotheses:

- **H1 (main):** PostBC has a higher M1 than BC.
- **H2:** σ-BC lies in between: M1 of BC < σ-BC < PostBC.
- **H3:** Pretrained success (M4) is comparable for all three methods.
- **H4 (long run only, one seed):** BC needs about twice as many steps as PostBC to reach 75% (M3).

Decision rule for H1 and H2: **supported** if the mean paired difference is positive, larger than 2 standard errors
and positive in every seed; **contradicted** if it is negative by more than 2 standard errors; otherwise
**inconclusive**. H3: "comparable" if the difference is below 2 standard errors. H4 is reported as consistent or not
consistent with the paper, never as confirmed.

### Results

All numbers come from `scripts/analyze_square_results.py`; full tables are in `results/square/square_summary.md`, the
runs are listed in [`results/square/README.md`](results/square/README.md). Success in %, differences in percentage
points, mean ± SE over the 4 training seeds.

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

- **H1 (PostBC > BC on M1): not supported.** The mean difference is negative, and only seed 42 shows a (small)
  advantage for POSTBC. With 4 seeds, a gain of the paper's size (~+26 points) would have been clearly visible; a small
  positive effect cannot be ruled out.
- **H2 (BC < σ-BC < PostBC): contradicted** for its first part: σ-BC is below BC in every seed (−7.7 ± 2.5 points).
- **H3 (comparable pretrained success): supported** (all differences < 2 SE), but all three pretrained policies
  succeed in only 3–5% of episodes.
- **H4 (long run, seed 42 only): not consistent with the paper.** BC needs 19.44M steps to reach 75%, POSTBC 17.28M
  (ratio 1.13; paper ≈ 2), σ-BC 20.88M. AUC 0–29.52M: BC 56.5, POSTBC 59.4, σ-BC 52.4; at the end (mean of iterations
  390–410) σ-BC 90.8 and POSTBC 90.0 are above BC 85.3.

Variability between training seeds is large: the same method on the same 30 demonstrations ends between 40% and 75%
(POSTBC) at 15.12M. Single-seed comparisons are therefore not informative on Square, just as on Lift.

![Square: mean success over 4 seeds](results/square/square_mean_success_4seeds.png)

**Comparison with the paper (Fig. 4, values read off the plot, ±3–5 points):**

| Metric | Paper PostBC / σ-BC / BC | Ours POSTBC / σ-BC / BC |
|---|---|---|
| M1 AUC 0–15M | ~49 / ~28 / ~23 (coarse) | 33.8 / 30.9 / 38.6 |
| M2 @10M | 68 / 35 / 30 | 46.7 / 40.3 / 53.8 |
| M2 @15M | 82 / 67 / 50 | 57.2 / 59.3 / 66.5 |
| M3 75% | ~12M / ~17M / ~25M | 17.3M / 20.9M / 19.4M (seed 42 only) |
| M4 pretrained | ~6 for all (Fig. 4 start) | 2.9 / 3.2 / 4.5 |

Our BC learns much faster than the paper's BC (54% vs ~30% at 10M), our POSTBC more slowly than the paper's PostBC
(47% vs ~68%), and our σ-BC roughly matches the paper's σ-BC. The differences concern speed in the first 15M steps;
late in the seed-42 long run (~29M) BC reaches 85, POSTBC 90 and σ-BC 91%, against ~81 / ~97 / ~95% in the paper at
30M.

![Square: ours vs the paper's Fig. 4, per method](results/square/square_ours_vs_paper.png)

The seed-42 long run is shown in `results/square/square_seed42_long_run.png`.

### Follow-ups (seed 45 only, added after the main results)

Two settings that turned out to matter, tested on seed 45 with the same demonstrations and the same POSTBC ensemble
(0–10.8M steps; one seed indicates a direction, not a significant difference):

| Run | Pretrained | @5.04M | @10M | AUC 0–10.8M |
|---|---|---|---|---|
| BC, 20 steps (main run) | 4.5 | 28.5 | 64.3 | 30.9 |
| POSTBC α = 1, 20 steps (main run) | 1.5 | 28.0 | 51.7 | 28.9 |
| BC, 100 steps | 2.0 | 16.0 | 30.5 | 16.4 |
| POSTBC α = 1, 100 steps | 1.5 | 5.0 | 15.0 | 6.6 |
| POSTBC α = 0.25, 100 steps | 6.5 | 17.5 | 39.2 | 19.9 |

- **Denoising steps explain the strong BC.** With the 100 denoising steps of the paper's pretraining table (DPPO still
  fine-tunes the last 10, i.e. 10% instead of 50% of the chain), our BC learns about half as fast and matches the
  paper's BC (30.5% vs ~30% at 10M).
- **They do not explain the strong PostBC.** With 100 steps, POSTBC at the paper's α = 1 is even slower (15.0%), far
  behind BC.
- **POSTBC's noise is the second factor.** Our ensemble's noise at α = 1 is about as large as the spread of all
  demonstrated actions (`scripts/measure_ensemble_spread.py`: median 0.21–0.23 in normalized units over seeds 43–45,
  about 4.4× σ-BC's σ; the seed-45 measurement is in `results/square/ensemble_spread_seed45/spread_4layer.json`, the
  seed-43/44 outputs were not archived). With α = 0.25 (a tuning step, not the paper's Square value), POSTBC improves
  to 39.2% and ends slightly above BC, but stays far below the paper's PostBC (~68%).

![Square: seed-45 follow-ups](results/square/square_seed45_followups.png)

---

## Why our Square results differ from the paper

We looked for three kinds of causes: errors in our implementation, details the paper does not specify, and settings
where we deliberately deviate from the paper.

### Checks of our implementation

- **Code review** of the Square pipeline against the pinned DPPO code (27 November): observation keys and order,
  normalization formula, environment-step counting (DPPO's own counter, evaluation rounds excluded), success
  definition of the built-in evaluation, equality of the three pretraining scripts except for the target noise, EMA
  export and weight loading (the launcher checks that every pretrained tensor matches DPPO's actor). No bug found.
- **Ensemble noise:** measured on our ensembles (above). Its mechanism matches the authors' description: each member
  fits the demonstrations in its own resample closely (median error 0.037) but not the others (0.340), and only about
  2–3% of training samples are seen by all members. With 30 demonstrations, the noise is therefore large almost
  everywhere. This is how the method is meant to work, not a bug; whether the authors' spread was similar is
  unknown.
- **Demonstrations:** our 30 demos are average (8 "better", 11 "okay", 11 "worse" operators; mean length 284 vs 269
  steps for all 300), so an unusually easy selection does not explain our strong BC.
- **Gripper:** pretrained POSTBC gives about 1.5 points more wrong-sign gripper commands than BC and σ-BC on the
  training states (≈8% vs ≈6.5%); at most a minor factor (check not archived).
- **One real flaw: overlapping ensemble seeds.** Ensemble member *i* of training seed *s* uses random seed *s + i*, so
  the POSTBC ensembles of consecutive training seeds share most of their bootstrap resamples. This reduces the
  independence of ensemble construction across training runs
  and may affect between-seed uncertainty estimates (see [Limitations](#limitations)).
- **DPPO patch:** our one-line patch to DPPO (`patches/dppo_diffusion_forward.patch`) only affects direct evaluation
  of pretrained policies, which the Square pipeline never runs; it changes no Square number.

### Details the paper leaves open

The paper does not state, and we had to choose:

- the denoising steps DPPO fine-tunes and samples with (only "100 train denoising steps" and DDPM are given), and the
  minimum sampling noise;
- the robosuite / robomimic / dataset version (the first author's public DPPO fork pins robosuite 1.4.1; we use
  1.5.1 with the v1.5 datasets);
- whether the x-axis counts single environment steps (4 per action chunk) and excludes evaluation rollouts;
- whether all 5 seeds use the same 30 demonstrations, and which ones;
- which RL hyperparameters the per-method sweep selected.

Two apparent inconsistencies turned out not to be errors: the pretrained success in Table 2 (~18%) belongs to the
Best-of-N setup, not to the DPPO runs of Fig. 4 (~6%); and the "Gaussian" ensemble in App. D's introduction is
described as deterministic regression in App. D.1 and in the first author's talk. We found nothing in the paper that
is clearly wrong.

**Contact with the authors:** on 27 November 2026 we emailed the first author with four questions (ensemble spread on
Square, DPPO configuration including denoising steps, x-axis definition, environment and dataset version). No reply as
of 1 December. No code for POSTBC is public.

### Deliberate deviations

| Setting | Paper | Ours | Why | Effect tested? |
|---|---|---|---|---|
| Denoising steps (Square) | 100 (training) | 20, of which DPPO fine-tunes 10 | DPPO's Square default; 100 costs ~1.5× more DPPO time | **Yes** (seed 45): with 100 steps our BC matches the paper's BC; POSTBC gets slower too |
| Ensemble depth | 3 hidden layers (= diffusion policy) | 4 | Design choice: reused the structure of DPPO's `Gaussian_MLP` (its residual body needs an even number of hidden layers); the paper's layout is available as `--layout diffusion` | **Yes** (seed 45, noise only): 3 layers give slightly *larger* noise (median 0.233 vs 0.211), so depth does not explain the results |
| Per-method RL hyperparameter sweep | Swept, best reported | DPPO defaults; paper's α and σ | Cost; avoid tuning on evaluation results | No. A sweep can only improve the paper's BC, so it cannot explain why their BC is slower than ours |
| robosuite / datasets | Not stated (likely 1.4.1) | robosuite 1.5.1, robomimic v1.5 datasets | Current versions | Partly: DPPO's own Square checkpoint reaches 0% in our environment (two 7-dimensional observation parts are swapped between 1.4 and 1.5) and 25.5% after swapping them back, vs ~42% in the DPPO paper → the environments differ; effect on the method comparison unknown (check not archived) |
| Seeds and length (Square) | 5 seeds, ~50M steps | 4 seeds, 15.12M (one seed 30.24M) | Compute | Precision only; the paper's largest gap (~10M) lies inside our window |
| Normalization (Square) | Not stated (DPPO: full dataset) | Min-max from the 30 selected demos | One fixed reference for all methods and seeds | No (minor) |
| Pretraining warm-up / EMA start | DPPO: 100 epochs / epoch 20 | 700 updates / update 140 (shared trainers from Lift) | Kept identical to the Lift runs | No (minor) |
| Ensemble size (Lift) | 100 | 10 (the earlier 5-demo run used 100) | – | No |
| DPPO environments (Lift) | DPPO default 50 | 20 | CPU memory (the Lift runs started on CPU) | No |
| Normalization (Lift) | Not stated | One reference from the 5 demos for all k | One fixed reference across k | No; for k < 5 the reference is not fitted to the training subset |

**Conclusion.** The denoising steps explain why our BC is much faster than the paper's. They do not explain the
paper's fast PostBC: in our setup POSTBC's noise at α = 1 is as wide as the demonstrated actions, and smaller noise
helps but does not close the gap. Remaining candidates (untested): the paper's per-method tuning, a smaller ensemble
spread on the authors' side, and the environment version. Our result is a partial reproduction: the claim is testable
in our setting and not confirmed there; it is not shown to be false in the paper's setting.

---

## Limitations

- **Few training seeds:** 3 (Lift) and 4 (Square). Results are descriptive; mean ± SD/SE over seeds is not a
  significance test.
- **Overlapping ensemble seeds (Lift and Square):** POSTBC ensemble member *i* of training seed *s* uses random seed
  *s + i*. Consecutive training seeds therefore share 9 of 10 bootstrap resamples (Lift seeds 43–45; Square seeds
  42–45, where seeds 42 and 45 share 7). Only the POSTBC ensembles are affected; BC, σ-BC, diffusion pretraining and
  DPPO use independent randomness per seed. The ensemble construction is therefore not fully independently seeded
  across runs. This may affect the estimated between-seed variability, but
  the magnitude and direction of this effect have not been quantified.
  We document this limitation rather than rerun the experiments.
- **Fixed demonstrations:** all training seeds use the same demonstrations, so the variation across seeds is training
  randomness, not demonstration choice.
- **Evaluation:** Lift uses 50 episodes per checkpoint with fixed evaluation seeds (same initial states for all
  methods); Square uses DPPO's built-in evaluation (200 episodes), which seeds each environment once per run, so the
  initial states are not identical across methods and pairing is by training seed only. With 200 episodes the standard
  error is at most ±3.5 points per evaluation point.
- **Lift saturation:** final success near 100% at k ≥ 4 can hide differences in learning speed.
- **Different windows:** Lift AUCs cover 2.4M steps, Square AUCs 15M, with different evaluation protocols; they are not
  directly comparable.
- **CPU and GPU:** seed-43 Lift BC/POSTBC ran on CPU, everything else on GPU; numerical differences were not measured.
- **Ensemble cost:** POSTBC needs an additional ensemble (Square: ~0.9 h per seed with 5 members in parallel).
- **Unarchived checks (Square):** three checks ran in a compute session (RenkuLab) that no longer exists; only their numbers
  survive: the ensemble noise for seeds 43 and 44 (seed 45 is archived), the DPPO-checkpoint environment check (0% /
  25.5%) and the gripper check.
- **Not done:**
  - deeper analysis of noise and variability (interval estimates, per-episode paired analysis, sensitivity to the
    demonstration choice);
  - the held-out action-coverage metric (`scripts/action_coverage_postbc.py` exists but was not run for the results);
  - plots of performance against POSTBC's pretrained suboptimality;
  - a matched Lift cost analysis.

---

## Reproduce

### Environment

All experiments ran on [RenkuLab](https://renkulab.io), the cloud platform for interactive Linux sessions (CPU or GPU)
used in the course. That is why several files carry "renku" in their name; they do not depend on RenkuLab itself
(exceptions are noted below).

Software: Linux, Python 3.9, PyTorch 2.8.0 (CPU or CUDA 12.8), MuJoCo 3.2.6, robosuite 1.5.1, robomimic 0.5.0, DPPO at
commit `cc7234ad7ff39a8f32de3af903606723a16f0648`. All package versions are pinned in `requirements-renku.txt` (CUDA
add-on: `requirements-renku-cuda.txt`). No OpenGL/OSMesa is needed (rendering is off).

Hardware: Square ran on an NVIDIA A100 80GB MIG slice (2g.20gb, 20 GB GPU memory) with 24 CPUs and 64 GiB RAM; DPPO with
50 environments uses about 28 GiB RAM (including file cache). The simulation always runs on CPU. A Square run takes
about 10 h per method and seed, and an interrupted DPPO run cannot be resumed (DPPO saves no optimizer state), so use a
machine where long jobs are not interrupted.

All four trainers accept `--device cpu|cuda|cuda:N` (default `cpu`) and always save checkpoints as CPU tensors, so they
load on either machine. With the default device, saved weights are bit-identical to the original CPU scripts (tested on
Lift and Square dimensions). GPU runs are not bit-identical to CPU runs.

### Setup

From the repository root, in an active Python 3.9 virtual environment (needs `git`, `curl` and a C/C++ compiler; tested
on RenkuLab only):

```bash
bash scripts/setup_renku.sh              # CPU build of PyTorch
TORCH=cu128 bash scripts/setup_renku.sh  # GPU machines (CUDA 12.8 build)
```

The setup script:

1. clones DPPO at the pinned commit into `external/dppo/` and applies `patches/dppo_diffusion_forward.patch` (removes
   an unsupported `deterministic` keyword in DPPO's base `DiffusionModel.forward()`; needed only for direct
   evaluation of pretrained policies, changes no results);
2. downloads the Lift and Square MH low-dim v1.5 datasets from Hugging Face (revision
   `74fa018461f479cd9fd15b924a16103012096203`) and checks their SHA-256;
3. installs the pinned packages (`TORCH=cu128`: CUDA builds; needs ≥ 7 GiB free disk) and ends with a short test.

**RenkuLab-specific:** `scripts/setup_renkulab_postbc.sh` and `scripts/run_lift_multiseed_gpu.sh` (Lift seeds 44/45) use
fixed RenkuLab paths. The first creates a Python 3.9.25 environment at `/home/renku/work/.venv39` (via `uv`) for
RenkuLab images that ship a different Python, runs `TORCH=cu128 scripts/setup_renku.sh` in it and prepares the Lift
data; the second expects that environment. Elsewhere, create any Python 3.9 environment, run `setup_renku.sh`, and adapt
the environment path in `run_lift_multiseed_gpu.sh`. `scripts/run_lift_multiseed_protected.py` (optional W&B backup
during the seed-44/45 runs) also uses RenkuLab paths and RenkuLab's secret store for the W&B login. On RenkuLab, clear an
inherited `PYTHONPATH` (`env -u PYTHONPATH …`) when using Python 3.9.

### Square

One call runs one training seed: data selection (checked against `configs/square/demo_selection_30_seed42.json`),
ensemble, BC/POSTBC/σ-BC pretraining, DPPO and the evaluation CSVs. The launcher is resumable and refuses to reuse a run
directory with different settings.

```bash
DEVICE=cuda:0 N_ITR=421 bash scripts/run_square_experiment.sh                 # seed 42, 30.24M
DEVICE=cuda:0 SEED=43 ENS_PARALLEL=5 bash scripts/run_square_experiment.sh    # seeds 43, 44, 45: 15.12M
```

Other settings via environment variables: `METHODS` (default `bc postbc sigma_bc`), `DENOISING` (default 20), `ALPHA`
(default 1.0), `ENSEMBLE_FROM` (reuse a finished ensemble after checking the data are identical), `N_ENVS`, `SIGMA`.
The exact commands of every run are in [`results/square/README.md`](results/square/README.md). The run directory
`outputs/square_30demos_seed<SEED>[_td<N>][_a<α>]_<steps>M/` records settings, code version and logs.

Cost per seed (15.12M steps, measured, `results/square/square_cost.csv`): BC 9.9 h, POSTBC 11.3 h (incl. ensemble
0.9 h), σ-BC 10.2 h; 135 h logged for the four main runs plus ~19 h for the interrupted seed-42 POSTBC run. DPPO's
default of 50 environments × 400 steps was chosen after a throughput benchmark (`scripts/square_dppo_speedtest.sh`:
~1.74M environment steps per hour on the GPU).

### Lift

**1. Shared normalization reference (once).** All Lift runs use the min-max statistics of the five demonstrations
selected with seed 42. The launchers expect this file and stop if it is missing. On RenkuLab,
`scripts/setup_renkulab_postbc.sh` creates it; elsewhere:

```bash
python scripts/select_robomimic_demos.py --input data/lift/mh/low_dim_v15.hdf5 \
  --output data/lift/mh/lift_5_demos.hdf5 --num-demos 5 --seed 42
python scripts/convert_robomimic_to_dppo.py --source data/lift/mh/lift_5_demos.hdf5 \
  --output data/dppo/robomimic/lift/train.npz --stats data/dppo/robomimic/lift/normalization.npz --num-demos 5
```

**2. Experiments.** Seed 43 must run (or be prepared with `--prepare-only`) first: the σ-BC launcher reuses the
seed-43 datasets for every training seed. Seeds 44 and 45 need their datasets prepared before the multi-seed launcher
starts.

```bash
# Seed 43: BC and POSTBC (CPU)
bash scripts/run_lift_demo_ablation.sh

# Seed 43: σ-BC (GPU)
DEVICE=cuda:0 bash scripts/run_lift_sigma_bc_ablation.sh --full

# Seeds 44 and 45: prepare the datasets, then run BC, POSTBC and σ-BC (GPU)
SEED=44 DEVICE=cuda:0 bash scripts/run_lift_demo_ablation.sh --prepare-only
SEED=45 DEVICE=cuda:0 bash scripts/run_lift_demo_ablation.sh --prepare-only
bash scripts/run_lift_multiseed_gpu.sh
```

All training seeds use the same five demonstrations, the same nested k = 1–5 subsets and the same normalization;
the training seed changes only initialization and training randomness.

- **Outputs:** `experiments/lift_demo_ablation_seed<SEED>/` (BC/POSTBC on CPU) or
  `experiments/lift_demo_ablation_gpu_seed<SEED>/` (on GPU), and `experiments/lift_sigma_bc_gpu_seed<SEED>_sigma0p1/`
  (σ-BC on GPU; `…_seed<SEED>_sigma0p1/` on CPU).
- **Evaluation:** each checkpoint (0, 25, 50, 75, 99) is evaluated by `scripts/evaluate_dppo_finetuned_safe.py` with 50
  episodes and evaluation seeds 42–91.
- **Options:** the BC/POSTBC launcher reads `SEED` (default 43) and `DEVICE` (default `cpu`) and supports
  `--preflight-only` and `--prepare-only`; the σ-BC launcher supports `--preflight`, `--smoke --k N` and
  `--full [--k N]`.
- **W&B:** off by default in all Lift launchers. To log, set `WANDB_MODE=online` and `WANDB_ENTITY` /
  `WANDB_PROJECT` for a W&B project you can write to (without the last two, the launchers default to the group's
  private project).
- **Safety:** these are long runs. The launchers never overwrite existing runs; check existing experiment directories
  and do not delete `.complete` markers or incomplete runs to force a rerun. The published figures and tables can be
  regenerated without any training (below).

On the σ-BC k = 1 DPPO configuration, a CPU iteration took on average 123.5 s (85 iterations) and an initial GPU sample
about 68 s; an indication, not a controlled benchmark.

### Regenerate tables and figures (no training, no W&B login)

```bash
python scripts/analyze_square_results.py                                                     # Square tables and CSVs
uv run --no-project --with matplotlib --with numpy python scripts/plot_square_results.py     # Square figures
uv run --no-project --with matplotlib --with numpy python scripts/plot_lift_three_seed.py    # Lift figures and tables
uv run --no-project --with matplotlib --with numpy python scripts/plot_poster_figures.py    # poster figures (see results/poster/README.md for fonts)
```

On 1 December 2026 all three commands reproduced the tracked outputs (Square byte-identical; Lift CSVs byte-identical,
PNGs pixel-identical).

### Quick checks

```bash
bash -n scripts/setup_renku.sh scripts/run_square_experiment.sh scripts/run_lift_demo_ablation.sh scripts/run_lift_sigma_bc_ablation.sh
python -m py_compile scripts/train_dppo_bc_matched.py scripts/train_dppo_postbc_deterministic_matched.py \
  scripts/train_postbc_ensemble_deterministic.py scripts/train_dppo_sigma_bc_matched.py
python scripts/smoke_test_robomimic_lift.py   # needs the installed environment
python scripts/test_dppo_dataset.py           # needs prepared Lift data
```

---

## Repository guide

### Scripts

| Path | Purpose |
|---|---|
| `scripts/setup_renku.sh` | Setup (written for RenkuLab, no RenkuLab paths): pinned DPPO checkout and patch, dataset downloads, Python packages. |
| `scripts/setup_renkulab_postbc.sh` | RenkuLab-specific setup variant: creates `/home/renku/work/.venv39` (Python 3.9.25), runs `setup_renku.sh`, prepares the Lift data. |
| `scripts/select_robomimic_demos.py` | Selects expert trajectories at random (Lift and Square). |
| `scripts/convert_robomimic_to_dppo.py` | Converts demonstrations into DPPO datasets with min-max normalization; configurable dimensions. |
| `scripts/train_dppo_bc_matched.py` | BC diffusion pretraining. |
| `scripts/train_postbc_ensemble_deterministic.py` | One bootstrap ensemble member; `--layout diffusion` for the paper's three-layer layout. |
| `scripts/train_dppo_postbc_deterministic_matched.py` | POSTBC diffusion pretraining with ensemble-derived noise. |
| `scripts/train_dppo_sigma_bc_matched.py` | σ-BC diffusion pretraining. |
| `scripts/device_utils.py` | Shared device selection (`--device cpu/cuda`) and CPU-portable checkpoint saving. |
| `scripts/run_square_experiment.sh` | Square pipeline (one training seed per call). |
| `scripts/summarize_dppo_eval.py` | DPPO's built-in evaluation rounds (`result.pkl`) → CSV learning curve. |
| `scripts/analyze_square_results.py` | Square metrics M1–M5, paired differences, decision rule → `results/square/` (numpy only). |
| `scripts/plot_square_results.py` | The four Square figures (needs matplotlib). |
| `scripts/plot_poster_figures.py` | The four data figures of the A0 poster, at printed size → `results/poster/` (needs matplotlib). |
| `scripts/measure_ensemble_spread.py` | Size and structure of the POSTBC ensemble noise (read-only). |
| `scripts/run_lift_demo_ablation.sh` | Lift k = 1–5 BC/POSTBC pipeline (one training seed per call). |
| `scripts/run_lift_sigma_bc_ablation.sh` | Lift σ-BC k = 1–5 launcher (preflight, smoke, full). |
| `scripts/run_lift_multiseed_gpu.sh` | Runs both Lift launchers for training seeds 44 and 45 on GPU. |
| `scripts/run_lift_multiseed_protected.py`, `scripts/backup_lift_live_wandb.py` | Optional W&B upload: run the seed-44/45 launcher while backing up finished evaluations to the group's private W&B project (needs access to it; not needed to reproduce). |
| `scripts/evaluate_dppo_finetuned_safe.py` | Lift checkpoint evaluator, per-episode CSVs (`bc`, `postbc`, `sigma_bc`). |
| `scripts/plot_lift_three_seed.py` | Lift three-seed figures and summary tables from `results/lift/three_seed/checkpoint_by_seed.csv`. |
| `scripts/publish_lift_three_seed.py` | Optional W&B upload: publishes the Lift three-seed analysis to the private W&B project (needs access to it; not needed to reproduce). |
| `scripts/action_coverage_postbc.py` | Held-out expert-action coverage of pretrained policies (not run for the results). |
| `scripts/evaluate_lift_pretrained.py`, `scripts/run_lift_pretrained_evaluations.sh` | Diagnostic: separate evaluation of pretrained Lift policies (showed that seed-43 pretrained success equals CP0). |
| `scripts/smoke_test_robomimic_lift.py`, `scripts/test_dppo_dataset.py` | Diagnostic: environment and dataset checks. |
| `scripts/square_dppo_speedtest.sh`, `scripts/summarize_dppo_speedtest.py` | One-off Square throughput benchmark (8 and 17 November); not needed to reproduce the results. |
| `scripts/run_seed43_reproducible.sh` | Historical: earlier 5-demo seed-43 comparison (100-member ensemble). |
| `scripts/publish_lift_seed43_wandb.py` | Historical: seed-43 W&B upload, superseded by `publish_lift_three_seed.py`. |

**Evaluation metadata note:** before commit `cf8d9f4`, Lift BC evaluations recorded a wrong fixed checkpoint path in
`evaluation_metadata.json`; the evaluated checkpoint was always the one passed with `--checkpoint`, and the success
results are unaffected.

### Configurations, results and other files

| Path | Purpose |
|---|---|
| `configs/lift/demo_selection.json` | Record of the five Lift demonstrations selected with seed 42. |
| `configs/lift/env_meta_v15.json`, `configs/square/env_meta_v15.json` | Environment metadata for robosuite 1.5.1 (DPPO's own configs are for robosuite 1.4). |
| `configs/square/demo_selection_30_seed42.json` | Record of the 30 Square demonstrations; the Square launcher checks its data against it. |
| `configs/lift/historical/` | October settings records; not used by any script. |
| `results/lift/three_seed/` | Final Lift results (CSVs and figures). |
| `results/lift/historical/` | October Lift results, kept for provenance (see its README). |
| `results/square/` | Square results: one folder per run, summary, CSVs and figures (index: `results/square/README.md`). |
| `results/poster/` | Poster figures (SVG + PNG; see its README). |
| `patches/dppo_diffusion_forward.patch` | DPPO compatibility patch (applied by the setup script). |
| `requirements-renku.txt`, `requirements-renku-cuda.txt` | Pinned packages (CPU) and the CUDA 12.8 add-on. |
| `environment.yml` | Conda environment from which RenkuLab builds the session image; not needed elsewhere. |
| `external/dppo/`, `data/`, `outputs/`, `experiments/` | Not in Git: DPPO checkout, datasets, Square and Lift run directories. |

---

## History

- **Earlier controlled Lift run (October):** 5 demonstrations, 100-member ensemble, 200 evaluation episodes per
  checkpoint, seed 43. BC and POSTBC both ended at 95.5%; POSTBC started lower (42.5% vs 53.0% at the first
  checkpoint). A separate configuration, not pooled with the k-ablation.
- **Single-seed k-ablation (seed 43):** the first version of the Lift k = 1–5 comparison; its numbers are part of the
  three-seed results above. Its single-seed conclusion (POSTBC +1.8 points in mean checkpoint success) is superseded.
- **Exploratory seed-42 run:** a 5-demo precursor with *unequal* BC/POSTBC pretraining schedules. It looked more
  favourable to POSTBC at intermediate checkpoints, but seed and schedule changed together, and its values come from
  old plots that were not rechecked against raw data. It shows nothing about the effect of matching the schedules.

The October results, figures and status report are in `results/lift/historical/` (see its README).

---

## AI use

AI assistants (Claude Code, ChatGPT) were used for planning, code, debugging on RenkuLab, analysis scripts and
documentation. All results come from the scripts and logs in this repository; the group checked the outputs and is
responsible for their correctness.
