# Martin's POSTBC Reproducibility Project — Private AI-to-AI Handoff Context

**Context frozen:** 30 November 2026 (end-of-experiment phase)  
**For:** Luca, Sebastian, other teammates, their AI coding/writing assistants, and the final-report/editorial workflow  
**Project:** University of Zurich (UZH), Reinforcement Learning Research Project, HS 2026  
**Working project:** `rl_reproducibility_project_post_bc`  
**Primary methods:** standard diffusion Behavioral Cloning (BC), deterministic-ensemble Posterior Behavioral Cloning (POSTBC), fixed-noise Gaussian-augmented Behavioral Cloning (σ-BC), and Diffusion Policy Policy Optimization (DPPO) fine-tuning  
**Tasks:** Robomimic Lift and Robomimic Square  
**Status:** **NO MORE EXPERIMENTS.** Clean up repository on a teammate-created branch; finalize figures/reproducibility; write final report using the supplied TMLR-style reproducibility report template.

> **Read this first.** This is a context-transfer memorandum, NOT a new experimental result, repository manifest, or proof that every listed artifact is on GitHub. It intentionally preserves information from discussions, terminal sessions, local RenkuLab work, W&B publication, old project documents, and collaboration decisions that may not be obvious in the public repository. Check the actual cleanup branch, W&B artifacts, resolved configs, and source files before claiming a path exists or that an experimental detail has been revalidated. No AI assistant should silently manufacture missing data or treat a proposed analysis as completed.

> **Corrections added by Sebastian (30 Nov 2026).** The points below override the statements marked
> *[corrected, see Corrections]* further down. Martin's original text is left in place. Details and evidence:
> `temp_context/sebastian_square.md` (§5, §7, §8) and `results/square/`.
>
> 1. **Square pretrained comparator.** The paper's Table 2 (~18% pretrained success on Square for all methods)
>    belongs to the **Best-of-N** experiment (300 demonstrations, action chunk 1), not to the DPPO setting
>    (30 demonstrations, chunk 4). The correct comparator for our 2.9–4.5% is the start of the paper's Fig. 4,
>    about **6%**. The low Square initialization is therefore **not** a "huge issue" or a leading explanation.
> 2. **Deterministic vs Gaussian ensemble.** The paper's App. D.1 (Robomimic) says the ensemble members are MLPs that
>    "predict the action directly" with "the same architecture and dimensions as the diffusion policies", and the first
>    author says in a recorded talk "in practice we actually just fit deterministic MLPs, just regression". Our
>    deterministic bootstrap ensemble therefore **matches what the authors did**; it is not a fidelity caveat. (App. D's
>    intro and the OpenReview rebuttal still say "Gaussian"; treat that as wording.)
> 3. **4 vs 3 hidden ensemble layers.** DPPO's `ResidualMLP` does require an even number of hidden layers in the body
>    of the Gaussian_MLP structure we copied, but 3 layers were possible with the same class
>    (`ResidualMLP([obs, H, H, H, out])`, the diffusion-policy layout; now `--layout diffusion` in
>    `train_postbc_ensemble_deterministic.py`). So 4 layers was a design choice, not a forced one. A check on Square
>    (seed 45, same bootstrap resamples) gave slightly **more** noise with 3 layers (median 0.233 vs 0.211), so depth
>    does not explain our results (`results/square/ensemble_spread_seed45/`). The README's Lift caveat should say
>    "design choice" instead of "due to the even-layer requirement".
> 4. **Author contact.** We **did** contact the original authors: Sebastian emailed the first author on 27 Nov 2026 with
>    four questions (ensemble spread, DPPO config incl. denoising steps, x-axis definition, environment/dataset version).
>    No reply yet. The report's discussion should mention this.
> 5. **Square M2 definition.** Success at 10M / 15M = mean of the evaluations at iterations **130/140/150** and
>    **190/200/210** (`M2_ITRS` in `scripts/analyze_square_results.py`).
> 6. **Missing Square findings.** This file does not cover the Square follow-ups and investigations (100 denoising steps,
>    POSTBC α = 0.25, ensemble noise measurement, environment version, author's DPPO fork). The most important one: with
>    the paper's **100 denoising steps** our BC drops to the paper's BC (~30% at 10M, vs 64% with our 20 steps; one
>    seed), so the denoising-step deviation likely explains our strong BC. See `temp_context/sebastian_square.md` §6–7.
> 7. **Cleanup branch.** Sebastian created it (`repo-cleanup`), not Luca.

---

## 0. The current marching orders (highest priority; supersedes old roadmaps)

On **30 November 2026**, Martin set the final project plan:

1. **Run no more experiments.** That means no additional seeds, action-coverage experiments, retraining, benchmark runs, held-out policy sampling experiments, altered hyperparameter searches, or new DPPO evaluations without a new explicit team decision. It is fine to inspect historical outputs, verify result counts, reanalyze existing data, regenerate plots, and run quick *software validation* (syntax/import checks or tests that do not train/evaluate policies).
2. **Clean up the Git repository so that a marker can understand it and rerun the documented experiments.** A teammate will create a **dedicated cleanup branch**. *[corrected, see Corrections 7]* Do not assume Martin will create branches, commit, or push. He previously explicitly wanted Luca to review/commit/push the Lift handoff. Preserve existing Square material and historic results; avoid destructive mass edits.
3. **Write the report** using the supplied TMLR-style reproducibility template. The focus is scientific clarity, faithful reproduction claims, transparent deviations, existing experiments, reproducibility and limitations, not trying to make the results look positive.

An older README has sections calling action coverage, suboptimality plots, more runs, GPU migration, or cost studies “next steps.” Those are **historical intentions**, not current authorization. A teammate AI should update status wording accordingly. **Never launch a large job just because an older checklist contains `[ ]`.**

### Desired final handoff to a marker

- One understandable root `README.md` with a short quick-start, experiment map, reproducibility commands, environment requirements, exact settings, source-of-truth result locations, limitations, report/figure links and W&B links.
- Clearly identified **Lift** versus **Square** workflows (they are meaningfully different).
- Scripts that do what the README says, preferably a few canonical entry points rather than a thicket of near-duplicate historical scripts.
- All lightweight source/result tables needed for plots under version control **or** a documented, stable, accessible artifact download that a fresh clone can use. Do not imply ignored local `experiments/` folders are present in a public clone.
- A deterministic output naming convention; plotting can be rerun without W&B credentials if the input CSVs are present.
- Historical scripts/output safely separated or labeled rather than misleadingly presented as current experiments.
- No secrets, W&B API keys, huge model checkpoints, full raw datasets, temporary environments or indiscriminate force-adds to Git.
- Research report agrees with code, figures, data and actual available artifacts.

---

## 1. People and ownership / coordination context

- **Martin:** worked extensively on the Lift POSTBC/BC/σ-BC pipeline, recovery of missing seed-43 evaluations, GPU seed-44/45 replication, W&B publication, result analysis and visualization. Martin requested a consolidated context file for teammate AIs. Do not confuse Martin's three-seed Lift experimental seeds with the older, exploratory `seed42` experiments.
- **Luca:** teammate intended to receive Lift analysis handoff, README and visualization script; expected to review and integrate the materials into Git. In earlier discussions Martin preferred **not** to make the branch or push commits himself. Ownership details should be confirmed by the team, not invented.
- **Sebastian:** responsible for the parallel Square workstream, Square experiments, results and integration; the Git branch/main already included his Square work by 30 November. **Never remove or overwrite his Square documentation and figures when replacing the README.**
- **Supervisor:** meeting on Tuesday **10 November 2026** set priorities around reproducibility, multi-seed reliability, action coverage, suboptimality, simple Gaussian-noise controls and Square. Older artifacts refer to supervisor feedback (sometimes “Antoine”). These historical priorities motivated experiments but do **not** override the final no-more-experiments plan.
- **Team:** the report template has four member placeholders; do not fabricate the identity, email, student ID or contribution of the remaining member. Request those details before final publication, or leave clear placeholders.

### Communication preference

Martin commonly works **incrementally** in a terminal: give one well-motivated command or small group of commands, inspect the exact output, then advise the next step. Avoid giant risky terminal scripts and never destroy an incomplete experiment folder without inspection. RenkuLab is Linux, so macOS `pbcopy` is **not** available on the remote server. On Martin's *local macOS* shell, previous instructions requested clipboard-copy piping (`| tee >(pbcopy)` where applicable); don't insert that into remote Linux commands.

---

## 2. Project scientific question and what was actually implemented

The core inquiry is whether posterior-driven, state-dependent action augmentation creates a better initial diffusion policy for subsequent online DPPO RL than ordinary BC, and whether it offers value beyond fixed isotropic Gaussian action noise (σ-BC), especially with scarce demonstrations.

**BC**: diffusion policy learns to denoise expert observation-conditioned action chunks with a denoising MSE loss.

**Deterministic POSTBC**: train bootstrap ensembles of supervised deterministic residual MLP action predictors; for a given expert observation estimate a state-dependent action covariance from *disagreement between member predictions*. Perturb normalized expert actions with Gaussian samples scaled using that covariance and POSTBC coefficient α; train a diffusion policy from those augmented targets with the **same denoising MSE objective** as BC. Ensemble is a pretraining-time uncertainty model, **not** an actor used directly by DPPO.

**σ-BC**: perturb normalized expert actions with **state-independent** `σ * ε`, `ε ~ N(0,I)`; train the same diffusion-policy architecture and objective.

**DPPO**: initialize from each pretrained diffusion policy and fine-tune online with diffusion PPO's clipped policy loss and critic value loss. The same DPPO environment and optimization configurations are used within each matched task comparison.

**Critical reproduction fidelity caveat** *[corrected, see Corrections 2, 3]*: this is a **deterministic-ensemble POSTBC variant**, not a fully architecture-exact implementation of the original paper's Gaussian-ensemble posterior. The old implementation history is not equivalent to a controlled Gaussian-vs-deterministic ablation. The 4-hidden-layer residual ensemble (versus the paper's 3-layer ensemble) is a further deviation. Do not describe the results as a strict reproduction of every paper component.

### Paper references and where not to overclaim

- Original work: POSTBC paper, `https://arxiv.org/abs/2512.16911` (check full authoritative bibliographic information before final bibliography).
- DPPO upstream: `https://github.com/irom-princeton/dppo`.
- The original paper's Square Fig. 4 and Table 2 are the relevant comparisons. Numbers digitized visually from curves are approximate with a few percentage points uncertainty; label them as figure estimates, not exact tabulated measurements.
- Paper's Square pretraining specifies 3,000 epochs per method (BC/POSTBC/σ-BC), common data, effectively matched update budgets. **Our Square already matches these budgets**; optimizer mismatch is not an explanation for the Square paper-reproduction discrepancy.

---

## 3. Experiment chronology that the current repository may obscure

### A. Earliest Gaussian-ensemble reproduction attempt (historical, abandoned)

An initial five-demonstration Lift run used **100 Gaussian MLP ensemble members**, different from the later deterministic variant. Historical observations:

| Historical method | Pretrained success | Final PPO success |
|---|---:|---:|
| BC | 46.0% (92/200) | 99.0% (99/100) |
| 100-member Gaussian POSTBC | 39.5% (79/200) | 69.0% (69/100) |

Pretrained evaluations used 200 episodes; listed final PPO values used 100. These are **not** the main deterministic-ensemble Lift ablation results, **not** a comparison isolated to estimator type and **not** evidence that optimizer-budget matching caused deterioration. The method and likely other details changed. Old experimental reports may mention `scripts/train_postbc_ensemble.py`, `scripts/train_dppo_postbc.py`; treat them as historical.

### B. Early deterministic POSTBC comparison: exploratory seed 42

An exploratory deterministic-ensemble five-demo Lift experiment using training seed 42 used **unequal BC/POSTBC diffusion-pretraining schedules**. It was a precursor to the matched run. The following historical numbers came from recorded plots in an old `UPDATED_POSTBC_README.md`, **not recently rechecked against raw seed-42 evaluation CSVs**:

| Environment transitions | BC | deterministic POSTBC | POSTBC−BC |
|---:|---:|---:|---:|
| 24,000 | 52.0% | 45.5% | −6.5 pp |
| 624,000 | 58.0% | 67.5% | +9.5 pp |
| 1,224,000 | 71.0% | 84.0% | +13.0 pp |
| 1,824,000 | 88.0% | 94.0% | +6.0 pp |
| 2,400,000 | 99.0% | 97.5% | −1.5 pp |

This appeared *more favorable* to POSTBC at intermediate checkpoints. It **does not show that matching optimizer steps reduced POSTBC performance causally**, because both the **training seed (42→43)** and pretraining optimizer/scheduler settings changed together. We recovered evidence that the old methods' learning-rate scheduling was **not equivalent**, but not definitive archived code proof of exactly how many effective updates the early POSTBC received or at what scheduler frequency. Do not assert POSTBC definitely got more updates. Also no proof that these differences exceed seed-to-seed noise.

### C. Controlled deterministic comparison: seed 43, 100-member ensemble

The subsequently controlled five-demo comparison trained **both diffusion policies for 3,000 epochs and 21,000 optimizer updates** with matched AdamW learning-rate scheduling and EMA. POSTBC used a **100-member deterministic ensemble**; 200 evaluation episodes/checkpoint. Results:

| Environment transitions | BC | deterministic POSTBC | POSTBC−BC |
|---:|---:|---:|---:|
| 24,000 | 53.0% | 42.5% | −10.5 pp |
| 624,000 | 67.5% | 66.0% | −1.5 pp |
| 1,224,000 | 83.0% | 85.5% | +2.5 pp |
| 1,824,000 | 93.0% | 95.0% | +2.0 pp |
| 2,400,000 | 95.5% | 95.5% | 0.0 pp |

Matched optimizer details recovered from historical records: AdamW LR `1e-4`, weight decay `1e-6`, cosine warm-up/restart schedule with 700 warm-up updates and 21,000-update cycle, minimum LR `1e-5`, EMA decay `0.995`, EMA starts after 140 updates and updates every 10 minibatches. Earlier values extracted from `overnight_seed43/evaluation/{bc,postbc_deterministic}/state_*/evaluation_200episodes.csv`; historical summary referenced `results/seed43_controlled_summary.csv`. **These are a separate experimental condition, not a fourth replicate in the later three-seed grid.**

### D. Lift k=1..5 seed-43 demonstration-count ablation, 10-member ensemble

Five **nested** demonstration subsets, three methods, ten-member deterministic POSTBC ensemble, 21k diffusion updates and 100 DPPO iterations; five checkpoints each, 50 evaluation episodes/checkpoint. Note that the original seed-43 BC+POSTBC ablation and later σ-BC integration were executed in separate batches; they were assembled into a three-method analysis. Initial method comparison had 75 checkpoints (3 methods × 5 k × 5 checkpoints), 3,750 episodes.

The seed-43 BC/POSTBC separate **pretrained diffusion-policy evaluations** used 50 episodes, evaluation seeds 42–91, and matched CP0 results **exactly** for each of the ten policy/k combinations. This was an important diagnostic subsequently reconciled with the trainer code; see CP0 section.

### E. Lift seeds 44 and 45 GPU replication, completed 30 November

Two additional training seeds, **44 and 45**, completed **all** k/method/checkpoint cells. Combined final grid has:

- **3 training seeds**: 43, 44, 45.
- **5 nested demo counts**: k=1,2,3,4,5.
- **3 diffusion pretraining methods**: BC, deterministic POSTBC, σ-BC.
- **5 evaluation checkpoints**: 0,25,50,75,99.
- **45 trained/finetuned method×k×seed conditions**.
- **225 checkpoint evaluations**.
- **50 episodes each** → **11,250 evaluation episodes**.
- Common evaluator environment seeds **42–91** for each checkpoint.
- Additional seeds 44 and 45 alone: 30 diffusion pretrainings, 10 POSTBC ensembles, 30 DPPO runs and 7,500 evaluation episodes.
- Local evaluations, W&B publication and analysis were verified finished before handoff.

**Important caveats:** Demonstration subsets are **identical across training seeds**, so the 3 seeds probe training randomness conditional on those examples, **not independent demonstration-selection randomness**. Bootstrap ensemble seeds are computed as `training_seed + member_index`, causing neighboring training-seed member RNG streams to overlap; report this transparently. Historical seed-43 BC/POSTBC runs were CPU; later training used GPU. Do not call this a controlled CPU-vs-GPU ablation.

### F. Square comparison, undertaken in parallel by Sebastian

Four training seeds 42–45, common 30-demonstration selection, pretrained BC/POSTBC/σ-BC, long seed-42 run and shorter seeds 43–45. Major experimental differences from Lift are documented later. The Square work was merged into `main` before the final cleanup decision, so **preserve its scripts, summaries, figures and paper comparison**.

---

## 4. Lift method details and subtle experimental choices

| Property | Lift k-ablation |
|---|---|
| Task | Robomimic Lift low-dimensional MH v1.5 |
| Observation / action dimensions | 19 / 7 |
| Action chunk | 4 |
| Diffusion network | 3 hidden layers × width 512 |
| Denoising | 100 total steps, last 10 DPPO-fine-tuned |
| Deterministic POSTBC ensemble | 10 members; residual MLP, 4 hidden layers × width 512; 3,000 epochs/member |
| POSTBC perturbation | α=0.5 |
| σ-BC perturbation | σ=0.1 normalized action units |
| Diffusion optimization | 21,000 optimizer steps per policy, not equal epochs for different k |
| DPPO | 20 environments, 300 rollout decisions/environment/iteration, 100 iterations |
| Executed action steps | 4 per decision; 20×300×4=24,000 physical transitions/iteration |
| Checkpoints | 0, 25, 50, 75, 99 |
| Evaluation | Separate evaluator; 50 episodes/checkpoint, seeds 42–91 |
| Training seeds | 43,44,45 |
| Expert selection seed | 42, fixed for all methods and all training seeds |

### Exactly which expert demonstrations and normalization

The nested five-demo reference uses Robomimic Lift expert trajectory IDs:

`demo_26`, `demo_129`, `demo_131`, `demo_195`, `demo_229`.

The shared min/max observation/action normalization is based on **all five demos**, not recalculated independently for k=1..4. The reference file is:

`data/dppo/robomimic/lift/normalization.npz` from `data/lift/mh/lift_5_demos.hdf5`.

Normalization approximately maps features to `[-1,1]`. This is *not* strictly “train-subset-only preprocessing” when k<5: the normalization statistics incorporate data from demonstrations outside that k-subset. Do not say the k=1 policy is based on zero information about the other four trajectories in all preprocessing stages. This is a controlled and consistent reference across methods; document its limitation.

Historical initial five-demo data were reported as 414 state–action transitions yielding 399 four-step training sequences. A 20-demo exploratory BC dataset contained 1,864 transitions/1,804 four-step sequences, but this is **not** a main 3-seed k-ablation condition.

### Optimizer-matching rationale

The team explicitly decided to control **diffusion optimizer updates** (21,000) and schedule/EMA settings across BC/POSTBC/σ-BC. Merely training equal *epochs* would not be a matched update budget across k when dataset size varies. This was introduced after an early exploratory seed-42 result seemed relatively favorable to POSTBC, and made the study scientifically more controlled. **Do not revert matching to chase a better number.** The original seed-42 run cannot isolate the matching decision because the seed also changed.

### CP0 is PRETRAINED ACTOR, not an already fine-tuned actor — verified in source 30 Nov

We directly inspected `external/dppo/agent/finetune/train_ppo_diffusion_agent.py` and `external/dppo/agent/finetune/train_agent.py` on 30 Nov. The relevant lines:

```python
# PPO update loop, after loss.backward()
if self.itr >= self.n_critic_warmup_itr:
    self.actor_optimizer.step()
self.critic_optimizer.step()

# Later in iteration
self.model.step()
if self.itr % self.save_model_freq == 0 or self.itr == self.n_train_itr - 1:
    self.save_model()
```

`train.n_critic_warmup_itr=2`. Therefore, during iterations **0 and 1**, only the critic optimizer steps. **Actor optimizer begins at iteration 2**. `state_0.pt` is saved at the end of iteration 0 with pretrained actor weights, **after environment interactions, critic training and `model.step()`**. Saved payload from `train_agent.py` is `{'itr': self.itr, 'model': self.model.state_dict()}`. It is not byte-identical to an untouched initialization in all state; a model sampling/schedule state might have advanced. The ten standalone pretrained evaluations exactly matching CP0 provide supporting empirical evidence for equivalent observed success.

Use precise labels:

- Good: “CP0: pretrained-actor baseline”, “CP0 is saved during critic-only warm-up before any PPO actor optimizer step.”
- Bad: “CP0 is after one actor fine-tuning iteration”, “CP0 is exactly zero environment interactions”, or “all bytes of CP0 are identical to pretrained checkpoint.”

DPPO iteration checkpoint abscissa for Lift when using actual environment steps:

`(checkpoint_index + 1) × 20 × 300 × 4` = **24k, 624k, 1.224M, 1.824M, 2.4M**. For a *zero-actor-update* baseline, CP0 can be plotted as pretrained initialization with careful captioning. The normalized trapezoidal AUC computed across CP0→CP99 uses checkpoint indices 0,25,50,75,99 (span 99); translation of the x-axis by 24k does not change normalized area across that interval.

---

## 5. Lift FINAL three-seed results — central numbers

The table below contains **rounded three-seed means**, not individual raw values, and reflects the published W&B analysis. **Source CSVs are authoritative for exact numbers and SD.** AUC = per-seed trapezoidal success-vs-checkpoint-index area divided by 99, then averaged across training seeds. All success/AUC values are percentages; differences are percentage points (pp).

| k | Method | CP0 | CP25 | CP50 | CP75 | CP99 | Normalized AUC |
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

### Paired POSTBC − BC difference (difference of three-seed means)

| k | CP0 | CP99 | AUC |
|---:|---:|---:|---:|
| 1 | +2.0 | −6.7 | −3.8 |
| 2 | +22.0 | +6.0 | +13.1 |
| 3 | +6.7 | +2.0 | +8.8 |
| 4 | +7.3 | −0.7 | +0.9 |
| 5 | −6.0 | −6.0 | −3.9 |

### How to narrate without overclaiming

- POSTBC's **largest mean AUC advantage vs BC** is at **k=2 (+13.1 pp)**, followed by **k=3 (+8.8 pp)**. From k=2 through k=5, the *observed mean* difference declines monotonically (+13.1, +8.8, +0.9, −3.9), but **do not call this a proven monotonic population trend**.
- At **k=2**, POSTBC already has a **+22 pp advantage at pretrained CP0**. Therefore high AUC does **not** establish a superior *post-initialization learning slope* or policy-gradient efficiency. Much of its lead is an initialization effect.
- At **k=1**, **σ-BC wins** both mean AUC (65.4%) and final success (86.7%). This suggests no simple law that fewer demos always favor POSTBC; one-demo trajectory bootstrapping has no trajectory-level sample diversity.
- At **k=4**, final success is near ceiling (~98–99%); gap small, interpret cautiously.
- At **k=5**, **BC** has the highest mean AUC (77.7%) and CP99 success (97.3%).
- At k=3–5, effects are small compared with between-training-seed variability (especially near final ceiling). Overlapping ±SD bars do **not** prove no effect; with n=3 they also do not establish a significant positive effect. Preferred terms: **“descriptive pattern,” “suggestive concentration of benefit at k=2–3,” “not statistically established.”**
- Do not describe all three seeds × 50 evaluation episodes as 150 independent *training* seeds. Distinguish within-checkpoint finite-episode uncertainty from across-training-seed uncertainty.
- Some figures show mean ± **sample SD** (`ddof=1`); Square figures often use mean ± **standard error**. Label explicitly, and never conflate SD, SE and confidence intervals.
- Differences of 1–2 successful episodes in a 50-episode evaluation are especially unstable.

### Concrete per-seed CP99 final success (percent)

| training seed | k | BC | POSTBC | σ-BC |
|---:|---:|---:|---:|---:|
| 43 | 1 | 92 | 78 | 94 |
| 43 | 2 | 78 | 78 | 76 |
| 43 | 3 | 96 | 98 | 90 |
| 43 | 4 | 98 | 98 | 98 |
| 43 | 5 | 98 | 92 | 94 |
| 44 | 1 | 66 | 82 | 70 |
| 44 | 2 | 74 | 84 | 80 |
| 44 | 3 | 98 | 96 | 92 |
| 44 | 4 | 98 | 98 | 100 |
| 44 | 5 | 98 | 90 | 98 |
| 45 | 1 | 90 | 68 | 96 |
| 45 | 2 | 78 | 86 | 78 |
| 45 | 3 | 80 | 86 | 92 |
| 45 | 4 | 100 | 98 | 96 |
| 45 | 5 | 96 | 92 | 96 |

At k=1, POSTBC−BC CP99 across seeds 43/44/45 = **−14 / +16 / −22 pp**. At k=2 = **0 / +10 / +8 pp**. At k=3 = **+2 / −2 / +6 pp**. This is why a 3-seed descriptive pattern is more responsible than a strong significance claim.

### Historical seed-43 checkpoint table (BC/POSTBC; NOT three-seed mean)

| k | Method | CP0 | CP25 | CP50 | CP75 | CP99 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BC | 26 | 42 | 72 | 80 | 92 |
| 1 | POSTBC | 26 | 50 | 54 | 70 | 78 |
| 2 | BC | 46 | 52 | 58 | 62 | 78 |
| 2 | POSTBC | 68 | 76 | 70 | 72 | 78 |
| 3 | BC | 56 | 74 | 72 | 90 | 96 |
| 3 | POSTBC | 64 | 82 | 92 | 88 | 98 |
| 4 | BC | 68 | 82 | 90 | 98 | 98 |
| 4 | POSTBC | 78 | 84 | 92 | 94 | 98 |
| 5 | BC | 54 | 68 | 76 | 96 | 98 |
| 5 | POSTBC | 40 | 68 | 74 | 84 | 92 |

The original seed-43 single-seed unweighted average across k/checkpoints (BC 73.0%, POSTBC 74.8%, +1.8 pp) is **historical and must not replace three-seed normalized AUC**. Unweighted checkpoint averages are not trapezoidal AUC.

---

## 6. Square experiment details (Sebastian) — not interchangeable with Lift

Square addresses the paper's more central reported DPPO sample-efficiency advantage in precision manipulation. It differs materially in dataset size, architecture, denoising, DPPO rollout budget, evaluator and computation. **Do not simply transfer Lift methodology or axes to Square.**

| Property | Square |
|---|---|
| Task | Robomimic Square low-dimensional MH v1.5 |
| Demonstrations | 30 selected using demo seed 42, fixed across methods and training seeds |
| Demo selection record | `configs/square/demo_selection_30_seed42.json` |
| Observation/action dimensions | 23 / 7 |
| Diffusion architecture | 3×1024 hidden layers + observation encoder [512,64], time embedding dim 32 |
| Diffusion training | 3,000 epochs, batch 256 → **99,000 optimizer updates** per method |
| POSTBC ensemble | 10 deterministic members, width 1024, 4 hidden layers, 3,000 epochs |
| POSTBC α | 1 (paper Table 10) |
| σ-BC σ | 0.05 (paper Table 10) |
| Denoising | 20 total steps; final 10 fine-tuned |
| DPPO | 50 environments × 400 decision steps, 80,000 executed env transitions per iteration |
| Short runs | 211 DPPO iterations = 15.12M steps, training seeds 43,44,45 |
| Long run | seed 42 target 421 iterations=30.24M; POSTBC interrupted at 29.52M |
| Evaluation | DPPO built-in, every tenth iteration, 200 episodes, not the Lift evaluator |
| Comparison window | 0–15.12M steps; seed 42 truncated to first 15.12M for 4-seed comparisons |
| Platform | RenkuLab A100 MIG slice / CPU MuJoCo physics |

### The optimizer step question — important recent clarification

On **30 Nov**, a teammate analysis verified **all three Square methods are already optimizer-budget matched**. Same launcher, same 30 demos, batch 256, 3,000 epochs = 99,000 updates each. Each run has `max_updates=99000` in `experiment_settings.txt`. `verify_pretraining` in `scripts/run_square_experiment.sh` checks checkpoint updates and aborts if short. The trainers also match LR, cosine schedule, 700-update warm-up and EMA settings; target-action perturbation is the intended difference. The original paper likewise specifies 3,000 epochs for each method on the same demonstration set. Thus the **historical Lift optimizer mismatch is not a plausible *new* explanation for Square's failure to reproduce the paper's effect**. No point rerunning Square for this reason, especially under the no-more-experiments directive.

### Square evaluation protocol and metrics

Square's built-in evaluator seeds evaluation environments initially with `training_seed + i`, but after the first episodes initial conditions depend on each run's history. Thus methods are **paired by training seed, not by identical episode initial states** as in the separate Lift evaluation. Square and Lift cannot simply be pooled in one AUC regression: their tasks, budgets, measurement windows and evaluation systems differ.

Prespecified Square metrics:

- **M1 (primary):** normalized trapezoidal success-rate AUC from 0 to 15.12M steps. Per-seed AUC, then mean and SE over four seeds.
- **M2:** *[corrected, see Corrections 5]* smoothed success at ~10M and ~15M (three evaluation rounds centered at iterations 140 and 210; positions 10.08M and 15.12M).
- **M3:** first *centered three-point moving average* of success reaching 75% (or 50%); must have neighbors (not initial/final point).
- **M4:** pretrained success (iteration 0), 200 episodes.
- **M5:** measured runtime cost by phase.

Square's decision rule (historically prespecified before results): H1/H2 support if paired mean difference is positive, >2 standard errors and positive every seed; contradiction if negative beyond 2 SE; otherwise inconclusive. This is **the team's descriptive decision rule**, not a universally valid proof of statistical significance.

### Square final 4-seed summary (mean ± SE across seeds 42–45)

| Method | M1 AUC 0–15M | M2 @10M | M2 @15M | M4 pretrained | Reached 75% within 15.12M |
|---|---:|---:|---:|---:|---|
| BC | 38.6 ± 2.1 | 53.8 ± 4.0 | 66.5 ± 6.0 | 4.5 ± 0.5 | 1/4 |
| POSTBC | 33.8 ± 2.5 | 46.7 ± 4.8 | 57.2 ± 5.7 | 2.9 ± 0.6 | 0/4 |
| σ-BC | 30.9 ± 2.1 | 40.3 ± 3.1 | 59.3 ± 4.0 | 3.2 ± 0.9 | 0/4 |

| M1 paired difference | Seed 42/43/44/45 | Mean ± SE | Prespecified verdict |
|---|---|---|---|
| POSTBC−BC | +1.9 / −13.0 / −0.8 / −7.0 pp | −4.7 ± 3.3 pp | inconclusive (positive POSTBC superiority not supported) |
| σ-BC−BC | −8.8 / −2.8 / −4.7 / −14.3 pp | −7.7 ± 2.5 pp | contradicted (σ-BC below BC in each seed) |
| POSTBC−σ-BC | +10.7 / −10.2 / +3.9 / +7.2 pp | +2.9 ± 4.6 pp | inconclusive |

**Key Square outcome:** We **do not reproduce** the paper's claim that POSTBC significantly outperforms BC in DPPO fine-tuning/sample efficiency on Square under our implementation. In our 0–15M runs, **BC leads** on mean AUC and success at 10M/15M. This is a legitimate partial reproduction with a negative result under this variant, **not a refutation of the authors' original setting**.

### Paper Square comparison, approximate source interpretation

Original paper Fig. 4 values visually read off the figure (approximate ±3–5 pp), unless Table 2 explicitly supplies value:

| Metric | Paper POSTBC / σ-BC / BC | Ours POSTBC / σ-BC / BC |
|---|---|---|
| M1 0–15M AUC | ~49 / ~28 / ~23 | 33.8 / 30.9 / 38.6 |
| M2 @10M | ~68 / ~35 / ~30 | 46.7 / 40.3 / 53.8 |
| M2 @15M | ~82 / ~67 / ~50 | 57.2 / 59.3 / 66.5 |
| M3 threshold 75% | ~12M / ~17M / ~25M | 17.3M / 20.9M / 19.4M (ours seed 42 only) |
| M4 pretrained *[corrected, see Corrections 1]* | 18.1 / 17.8 / 17.9 (Table 2) | 2.9 / 3.2 / 4.5 |

**Huge issue:** *[corrected, see Corrections 1]* Our Square pretrained policies only have ~3–5% success, against ~18% in the paper's Table 2. The gap at initialization is a leading *possible* contributor to different downstream curves, but causality was not isolated. BC also learns faster in our configuration than the paper's BC (~54% vs ~30% at 10M); POSTBC learns slower (~47% vs ~68% at 10M).

### Square seed-42 long-run specifics

- Long seed 42 intended 30.24M steps; POSTBC stopped at **29.52M** because of a RenkuLab maintenance pause.
- First smoothed threshold crossing at 75%: BC **19.44M**, POSTBC **17.28M**, σ-BC **20.88M** (BC/POSTBC threshold ratio 1.13, nowhere near paper's ~2×).
- Through common 29.52M window, normalized AUC: BC **56.5**, POSTBC **59.4**, σ-BC **52.4**.
- End-of-run means over iterations 390–410: BC **85.3%**, POSTBC **90.0%**, σ-BC **90.8%**.
- This is **one seed**, not a confirmed mean 30M reversal of the 4-seed 15M result. Do not extrapolate.

### Square costs / computational requirements

Measured on A100 MIG 2g.20gb (24 CPUs); representative 15.12M-step run:

| Method | Ensemble | Diffusion pretraining | DPPO | Total |
|---|---:|---:|---:|---:|
| BC | – | 0.3 h | 9.6 h (164 s/iteration) | 9.9 h |
| POSTBC | 0.9 h | 0.4 h | 10.0 h (170 s/iteration) | 11.3 h |
| σ-BC | – | 0.3 h | 9.9 h (169 s/iteration) | 10.2 h |

POSTBC overhead ≈1 h or ~14% per 15M seed. Dominant cost is DPPO. Four main Square seed runs logged ~135 h total plus ~19 h for interrupted seed-42 POSTBC. Variations in DPPO iteration time reflect node load; avoid method speed causality from small differences. Square throughput test: 50 envs × 400 steps GPU ~1.74M physical transitions/hour; 8×2500 GPU ~0.93M; 8×400 CPU ~0.26M. Do not confuse these *benchmark rates* with results tables.

### Square figures and authoritative analysis scripts

- `scripts/run_square_experiment.sh` — one seed per call, resumable, refusing to mix incompatible settings; source of settings and verification.
- `scripts/analyze_square_results.py` — metrics M1–M5 and paired differences; authoritative local analysis.
- `scripts/plot_square_results.py` — mean±SE curves and seed-42 long-run figures.
- `results/square/square_summary.md` — detailed per-seed/decision-rule/cost readout.
- `results/square/square_cost.csv` — per-run cost data.
- `results/square/square_mean_success_4seeds.png` — mean curve.
- `results/square/square_seed42_long_run.png` — long run.

Check actual checked-out files after teammate's merge, not just remembered paths.

---

## 7. Lift W&B archive and the NON-Git files teammates might not have

### Published W&B run (main evidence package)

- Project: `martin-soldani-the-university-of-sydney/postbc-robomimic-lift`
- Project URL: `https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift`
- 30 November publication run URL: `https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift/runs/yqyb6k7a`
- Run name: `all_43_44_45_ablations_ckpt0_25_50_75_99`
- Group: `lift_multiseed_ablations`
- Job type: `analysis`
- W&B artifact version: `all_43_44_45_ablations_ckpt0_25_50_75_99:v0` (27 files, reported)
- Published plots: **14** main analysis PNGs: five mean±SD curves, five individual-seed curves, CP0, CP99, normalized AUC, CP0→CP99 improvement.
- Published tables: **225 checkpoint rows**, **45 per-seed AUC rows**, **75 mean/SD checkpoint rows**, and **11,250 per-episode rows**.
- Earlier W&B artifact/run from seed-43: historical `lift-seed43-bc-postbc-sigmabc-comparison` and `lift-seed43-three-method-evaluations:latest` / equivalent versions. Verify exact artifact version before citing; the current 30-Nov three-seed run is primary.

**Do not reveal, print, commit or forward the W&B token itself.** A previous RenkuLab secret file was `/secrets/wandb_api_key.txt`. This is a credentials *location* for old working sessions, not an artifact to package, and may not be available in teammate environments.

### Original Martin RenkuLab workspace paths

Workspace root: `/home/renku/work` with repository at:

`/home/renku/work/rl_reproducibility_project_post_bc`

Export root **outside the repository** at the time of creation:

`/home/renku/work/lift_results_export/`

Important contents:

```text
lift_results_export/
├── publish_three_seed_analysis.py  # W&B publication tool, may require wandb auth
├── seed43/                        # recovered original seed43 per-eval CSVs from W&B
│   └── k{k}/{bc,postbc,sigma_bc}/state_{cp}/evaluation_50episodes.csv
└── three_seed_analysis/
    ├── all_episode_results.csv
    ├── checkpoint_summary_by_seed.csv
    ├── three_seed_learning_curves.csv
    ├── three_seed_comparison.csv
    └── wandb_publication/
        ├── checkpoint_by_seed.csv
        ├── auc_by_seed.csv
        ├── checkpoint_mean_sd.csv
        ├── mean_sd_k1.png ... mean_sd_k5.png
        ├── individual_seeds_k1.png ... individual_seeds_k5.png
        ├── pretrained_t0.png
        ├── final_t99.png
        ├── learning_auc.png
        └── improvement_t0_t99.png
```

There may be other files in this folder. **Do not assume the public repo contains it**, even if the README references it. The folder had to be explicitly transferred as an archive or downloaded from W&B. The results_export folder was recommended for teammate handoff; keep its original layout intact.

Seed-44/45 original evaluation locations (inside local, often Git-ignored experimental runs):

```text
experiments/lift_demo_ablation_gpu_seed{44,45}/k{k}/evaluation/{bc,postbc}/state_{cp}/evaluation_50episodes.csv
experiments/lift_sigma_bc_gpu_seed{44,45}_sigma0p1/k{k}/evaluation/sigma_bc/state_{cp}/evaluation_50episodes.csv
```

Original seed43 runs include:

```text
experiments/lift_demo_ablation_seed43/
experiments/lift_sigma_bc_gpu_seed43_sigma0p1/
```

Check whether these directories are actually present in the current environment before claiming local reproducibility.

### Precise compact CSV schemas

`checkpoint_by_seed.csv` — **225 rows**; columns:

```text
training_seed,num_demos,method,checkpoint,success_percent,mean_reward
```

`auc_by_seed.csv` — **45 rows**:

```text
training_seed,num_demos,method,auc_percent,pretrained_success_percent,final_success_percent,improvement_pp
```

`checkpoint_mean_sd.csv` — **75 rows**:

```text
num_demos,method,checkpoint,n_training_seeds,mean_success_percent,sd_success_pp,mean_reward,sd_mean_reward
```

`three_seed_comparison.csv`:

```text
num_demos,method,n_training_seeds,pretrained_success_percent,final_success_percent,improvement_pp,mean_auc_percent,sd_auc_pp
```

`all_episode_results.csv` — **11,250 rows**:

```text
training_seed,num_demos,method,checkpoint,episode,seed,success,total_reward,first_success_step
```

**Beware `seed` in the last file**: it is the **evaluation environment seed 42–91**, not the training seed! Use `training_seed` for across-run statistics. `mean_reward` fields are useful additional information even if report emphasizes success rate.

### How the seed43 dataset was recovered

A previous RenkuLab session lost local seed43 artifacts. Git does not store massive outputs/checkpoints, so earlier evidence had to be downloaded from W&B. This is **not** evidence that the experiment was not done; it is a reproducibility/artifact-retention issue. Do not insist everything is on Git main or trust local file existence without checking. W&B project had a set of finished runs (27 was observed before more uploads); artifacts are the primary source of missing evaluation CSVs. The final three-seed W&B artifact aggregates all 225 evals.

### Teammate handoff / plotted scripts

The shared ZIP created 30 November included **`plot_lift_three_seed.py`** (Python 3.9+, NumPy and Matplotlib), and a visualization `README_VISUALIZATION.md`. A **revised package** makes plotting work with the **entire `lift_results_export` folder placed inside `experiments/`** rather than directly under workspace root:

```text
rl_reproducibility_project_post_bc/
├── README.md
├── scripts/
│   └── plot_lift_three_seed.py
└── experiments/
    └── lift_results_export/
        └── three_seed_analysis/
            └── wandb_publication/
                └── checkpoint_by_seed.csv
```

Run from repo root with installed Python requirements:

```bash
python -m pip install numpy matplotlib
python scripts/plot_lift_three_seed.py
```

On remote RenkuLab Python 3.9 venv:

```bash
env -u PYTHONPATH /home/renku/work/.venv39/bin/python scripts/plot_lift_three_seed.py
```

Outputs default to `results/lift/three_seed/figures/` (15 PNGs, including a new paired POSTBC−BC figure, plus two summary CSVs). The plotting script supports optional `--data-dir` and `--out-dir` overrides. The revised ZIP was tested with a **synthetic** complete grid, not verified against original 225 real rows inside this conversation; running on the actual CSV is a handoff validation step. It **does not train or evaluate an RL policy** and is allowed under the no-new-experiments rule.

**The initial ZIP also included `checkpoint_mean_reference_rounded.csv`, which is NOT necessary for Luca**. That table was only a manually rounded reference; the real `checkpoint_by_seed.csv` is authoritative and required. Do not substitute rounded means if raw per-seed results are present.

**Essential Git trap:** `experiments/` may be in `.gitignore`. Copying the entire export under `experiments/lift_results_export/` makes it available on the teammate's local machine, **not automatically to other people cloning GitHub**. The cleanup branch must choose either (a) track a curated compact CSV in a non-ignored results directory and adjust script default/fallback, or (b) document a robust W&B artifact download procedure including correct version and destination. Ideally do both. Avoid force-adding all huge raw files and temporary material. Check `git status --ignored` and `git check-ignore -v <path>`.

The W&B **publication** script `publish_three_seed_analysis.py` is not the same as the offline visualization script and may require credentials; it should not be the only way a marker can regenerate plots.

---

## 8. Reproducibility environment, constraints and gotchas learned the hard way

### Baseline environment

- RenkuLab remote Linux.
- Python **3.9.25** in `/home/renku/work/.venv39`; base Python was **3.13.15**, which is incompatible with some project requirements.
- Optional Python interpreter installed under `/home/renku/work/.uv-python`, persistent across sessions.
- PyTorch **2.8.0+cu128**, CUDA 12.8 in GPU sessions.
- MuJoCo **3.2.6**; Robosuite **1.5.1**; Robomimic **0.5.0**.
- GPU: NVIDIA A100 80GB PCIe **MIG 2g.20gb** slice, exposing ~19.5 GiB usable VRAM.
- Typical Square resource instance: 24 CPUs / 64 GiB RAM. Different RenkuLab sessions had different disk sizes; do not assume all sessions identical.
- Robosuite/MuJoCo environment stepping executes on **CPU** even when PyTorch networks run on GPU. The separate Lift evaluator is CPU-based.

### Nonobvious Python import issue

RenkuLab inherited `PYTHONPATH` sometimes pointed at Python 3.13 site-packages despite activating Python 3.9. Use `env -u PYTHONPATH ...` (or `unset PYTHONPATH` in a controlled shell) before running Python3.9, otherwise imports/ABI issues masquerade as package failures.

### Persistence and interrupted jobs

RenkuLab sessions can be paused/deleted after idle or maintenance. `tmux` protects against a lost terminal **connection**, not removal of the whole compute session. Keep persistent artifacts under `/home/renku/work` and confirm actual mount/storage persistence. Earlier attempts to mount Google Drive via rclone/OAuth caused authentication scope errors (`ACCESS_TOKEN_SCOPE_INSUFFICIENT`) and session-start complications; project ultimately proceeded using persistent storage plus W&B rather than relying on a live Drive mount. **Do not suggest setting up a new Drive mount as a prerequisite to repository cleanup.**

### Source dependency reproducibility

- `scripts/setup_renku.sh` pins DPPO to commit `cc7234ad7ff39a8f32de3af903606723a16f0648`.
- Applies `patches/dppo_diffusion_forward.patch`, which fixes a call passing unsupported `deterministic` to `p_mean_var()` during direct pretrained evaluation.
- Downloads checksum-verified Robomimic Lift/Square MH v1.5 low-dimensional datasets from pinned Hugging Face revision `74fa018461f479cd9fd15b924a16103012096203`.
- `requirements-renku.txt` pins dependency versions; `requirements-renku-cuda.txt` replaces CPU PyTorch/torchvision with CUDA 12.8 builds.
- Fresh GPU setup: `TORCH=cu128 bash scripts/setup_renku.sh` from root, in the expected Python3.9 environment. Reproducibility instructions should not imply that this is zero-cost: CUDA packages need several GB of disk.
- `external/dppo/` is an ignored local checkout; not always present in a fresh clone until setup completes.
- All four pretraining trainers were made device-configurable, and checkpoint tensors were saved CPU-portably. GPU and CPU training do **not** produce bit-identical stochastic trajectories.
- Lift historical CPU σ-BC 123.5 sec/DPPO iteration (85 iterations); a short preliminary GPU sample ~68 sec/iteration (~1.82× indicative), not a controlled speed benchmark.
- Check available RAM/VRAM, headless MuJoCo renderer and optional OSMesa if attempting a complete rerun.

### Repo data and runtime safety

- `scripts/convert_lift_to_dppo.py` can overwrite output and normalization files. It must be used in a clean setup or with new target paths.
- `run_lift_demo_ablation.sh` and `run_lift_sigma_bc_ablation.sh` implement stop-if-partial/non-overwrite behavior. **Respect their safety guards.** Do not erase `.complete` markers or incomplete runs to make a launcher silently rerun.
- If rerun is documented for a marker, give a fresh output destination and separate training seed/condition. Current team members are **not** authorized to rerun existing expensive experiments.
- Prior metadata bug: before commit `cf8d9f4` BC `evaluation_metadata.json` recorded a misleading fixed checkpoint path; the actual evaluation used the CLI `--checkpoint` and success numbers were unaffected. Fixed later. Warn marker if inspecting historical JSON paths.

### W&B access

Login/secret in original environment included `/secrets/wandb_api_key.txt` and W&B project `martin-soldani-the-university-of-sydney/postbc-robomimic-lift`. **Never embed credentials in repo, PDF, logs or this handoff.** A teammate may need their own authorized W&B access. For plot reruns, prefer offline CSVs so no credentials are necessary.

---

## 9. Specific script and artifact map (verify branch before claiming present)

| Script/asset | Likely role | Context for teammate AI |
|---|---|---|
| `scripts/train_dppo_bc_matched.py` | BC diffusion pretraining | 21k updates on Lift, parameterized architecture |
| `scripts/train_postbc_ensemble_deterministic.py` | Bootstrap residual MLP ensemble | Architecture metadata; 4 hidden layers; independent member seeds have overlap across training seeds |
| `scripts/train_dppo_postbc_deterministic_matched.py` | POSTBC diffusion pretraining | α noise from ensemble covariance, matched BC optimizer/EMA |
| `scripts/train_dppo_sigma_bc_matched.py` | σ-BC diffusion pretraining | Fixed σ action noise, matched optimizer |
| `scripts/run_lift_demo_ablation.sh` | Lift BC/POSTBC | Original seed43 pretraining+DPPO+checkpoint evaluation |
| `scripts/run_lift_sigma_bc_ablation.sh` | Lift σ-BC | `--preflight`, `--smoke`, `--full --k`; CPU evaluator, optional CUDA networks |
| `scripts/evaluate_dppo_finetuned_safe.py` | Lift checkpoint evaluator | 50 episodes, writes per-episode CSV; handles BC/POSTBC/σ-BC |
| `scripts/evaluate_lift_pretrained.py` | Standalone pretrained evaluator | Used to establish CP0 match in seed43 BC/POSTBC |
| `scripts/run_lift_pretrained_evaluations.sh` | Standalone Lift pretrained eval launcher | Historical diagnostic, not mandatory new work |
| `scripts/run_seed43_reproducible.sh` | Historical five-demo comparison | 100-member ensemble and 200-eval episodes, separate from 10-member grid |
| `scripts/run_square_experiment.sh` | Square all-method orchestrator | 30 demos, 99k updates, 211/421 iterations; verify_pretraining prevents short runs |
| `scripts/analyze_square_results.py` | Square M1–M5 results | Numerical source for report; no W&B dependency for summary |
| `scripts/plot_square_results.py` | Square plots | Mean±SE and seed42 long run |
| `scripts/plot_lift_three_seed.py` | New offline Lift plotting script | Teammate handoff; requires actual 225-row CSV, not rounded reference |
| `publish_three_seed_analysis.py` in original export | W&B upload/analysis | Outside repo originally, optional credentials for publication |
| `scripts/device_utils.py` | Device config, CPU-portable checkpoints | CPU/GPU portability |
| `scripts/setup_renku.sh` | Full environment/bootstrap setup | Pinned DPPO checkout, patch and data checksums |
| `patches/dppo_diffusion_forward.patch` | Upstream compatibility | Prevents direct pretrained eval crash |
| `results/square/square_summary.md` | Square final results | Preserve; ensure citations to figures, exact costs |
| `results/figures/seed42_seed43_bc_vs_postbc.png` | Historical five-demo plot | Not same as three-seed grid; label historical |
| `configs/square/demo_selection_30_seed42.json` | Square 30-demo selection | Fixed across all Square seeds/methods |
| `configs/lift/env_meta_v15.json` | Lift environment metadata | Robosuite v1.5 compatibility |
| `configs/square/env_meta_v15.json` | Square environment metadata | Robosuite v1.5 compatibility |

**As-of-30-Nov Git status:** Martin had local clean `main` synchronized with `origin/main` after merging Sebastian's Square work; commit was reported as `4627d31`. This is only a historical anchor, not the authoritative head once Luca creates cleanup branch. Avoid resetting or force-pushing to that hash.

---

## 10. Paper/report writing context and the provided template

### Template actually provided on 30 November

Martin supplied a **six-page example PDF** (`main.pdf`), TMLR style assets `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty`, `main.bib`, and a terse placeholder `README(1).md`. The actual editable `main.tex` source was **not** among those uploads. For report production, either ask for a real `main.tex` if it exists or construct one matching the provided PDF, using the style/bibliography assets. **Do not pretend that a provided PDF is editable LaTeX source.**

### Required sections in order

1. Abstract (~150–250 words; one paragraph; specify paper, testable claims, implementation, environments, findings and degree of support).
2. Introduction (~1 page; context, original contribution, our work, optional roadmap).
3. Scope of reproducibility (~0.5 page; claims specific enough to test, linked to paper Fig/Table; every main experiment mapped to a claim).
4. Methodology (~2–3 pages; algorithms/model objectives, environments/datasets/reward/horizon/wrappers, hyperparameters and source, seeds/evaluation/uncertainty, code, compute).
5. Results (~3–4 pages; claims in Section 2 order; compare paper vs ours; figures with labeled axes, error definitions and exact n; separate subsection for **results beyond original paper**).
6. Discussion (~1–1.5 pages; causes of reproduction mismatch, what was easy/difficult, communication with original authors, strengths/limitations).
7. Conclusion (~0.5 page; no new results).
8. **Member Contributions** (mandatory; contribution for each of four members, actual truthful duties).
9. **AI Use Disclosure** (mandatory; tools, which tasks/sections, how outputs were checked; group responsible for correctness).
10. Optional acknowledgments, references, appendix (appendix not counted toward main page limit).

**Note:** The example PDF labels main sections `1 Introduction`, `2 Scope of reproducibility`, `3 Methodology`, `4 Results`, `5 Discussion`, `6 Conclusion`; the list above counts the abstract separately but must preserve those numbering conventions in LaTeX.

### Recommended report story (aligned with finished evidence)

- **Main reproduction:** Square paper comparison — our 4-seed BC/POSTBC/σ-BC does **not** reproduce the positive POSTBC sample-efficiency advantage reported in the original paper. Report honest negative finding and fidelity limits.
- **Beyond-paper analysis:** Lift k=1..5, 3 training seeds, comparison with σ-BC, normalized AUC, CP0, CP99, seed variability, descriptive k=2–5 decline in relative POSTBC advantage; precise uncertainty wording.
- **Historical sanity checks:** earlier 100-member matched Lift seed43 and unmatched seed42 only as supporting context (probably appendix, not presented as an isolated causal ablation).
- **Explainable causes that are HYPOTHESES, not established:** *[corrected, see Corrections 1, 2, 3, 6]* deterministic-vs-Gaussian ensemble, 4-layer-vs-3-layer architecture, lower Square pretrained success, unmatched demonstration identity vs authors, no per-method hyperparameter sweep, GPU/CPU differences, limited seeds, environment/preprocessing details. Optimizer-step mismatch **not** a Square issue.
- **Costs:** report measured Square M5 and if available truthful Lift wall-clock figures; never invent total GPU hours or calculate from imagined logs.
- **Reproducibility:** cite pinned versions, exact seeds and assets, code repository link once team supplies actual URL, executable commands tested on cleanup branch; don't invent a GitHub URL.
- **Significance:** follow paper/reproduction reporting best practices; sample SD/SE of training seeds and methods, small-n limitations. Never call a descriptive trend “clear proven monotonic advantage.”

### Potential well-scoped claim mapping

Claim A (original paper, Square): POSTBC improves downstream DPPO sample efficiency over BC/σ-BC in Square; paper Fig. 4 (approximately 2× faster to 75% for POSTBC vs BC). Primary test M1 0–15M AUC + secondary threshold/10M/15M. **Our result not supported in 0–15M four-seed experiment.**

Claim B (method control): state-dependent posterior noise provides value beyond state-independent Gaussian σ-BC; test POSTBC vs σ-BC in Square and Lift under task-specific matched budgets. Results mixed; do not oversimplify.

Additional hypothesis (our extension, NOT a direct original-paper quantitative claim): relative POSTBC benefit depends on demonstration scarcity (Lift k=1..5). k=2–3 AUC advantage is observed, but no robust monotonic general rule established.

Make sure report's Section 2 scopes claims based on **what the paper actually claims**; check Fig. 4/Table 2 wording and appendix directly. The map above is an authoring proposal, not a substitute for citing primary paper.

### Authorship and disclosure safeguards

- Do not fill fake group member names, IDs or emails; four placeholders in example PDF are not real identities.
- Do not claim authors were contacted unless actual correspondence exists. *[corrected, see Corrections 4]* Default “We did not contact the original authors” only after team confirmation.
- AI tools were used throughout planning, understanding DPPO/code behavior, debugging/troubleshooting RenkuLab, drafting READMEs, interpreting curves, preparing plot scripts and this handoff. The **AI Use Disclosure must truthfully identify actual tools and validation methods**, not merely assert outputs were validated if they were not. This handoff itself was prepared with ChatGPT; teammate AI use should be recorded as well.
- Do not represent AI-supplied hypotheses as observed experimental facts.

---

## 11. Known misconceptions and why they are wrong

1. **“CP0 contains one PPO actor update.”** False for inspected Lift trainer/config: iterations 0–1 are critic warm-up, actor optimizer starts at 2. CP0 contains critic update and may have changing model schedule state.
2. **“CP0 is literally at zero environment interactions.”** False as a checkpoint location. It has experienced 24k environment steps through the first rollout, but no actor update.
3. **“Three-seed Lift = different demonstration selections.”** False: demonstration selection seed 42 and nested subsets are fixed across training seeds.
4. **“POSTBC consistently beats BC in Lift.”** False: it leads mainly in k2–3 mean AUC, not all k, not all seeds; σ-BC beats it at k1, BC at k5.
5. **“k2 AUC advantage proves PPO learns faster from POSTBC.”** Not established: POSTBC starts 22pp ahead in CP0; distinguish initialization from learning slope.
6. **“Overlapping standard deviations prove there is no effect.”** False. They indicate uncertainty/variability but not a specific hypothesis-test result.
7. **“Lift checkpoints average = trapezoidal AUC.”** False: unweighted mean over five points is not weighted trapezoidal integration.
8. **“Historical seed42 vs controlled seed43 proves optimizer matching harmed POSTBC.”** False: confounded by seed; old seed42 data were plot-extracted, not raw rechecked.
9. **“Square failed due to unmatched BC/POSTBC steps.”** False: all methods verified 99k updates and matched schedules.
10. **“Historical Gaussian 46.0 vs 39.5 is the modern deterministic result.”** False: different method/configuration and only pretrained metric.
11. **“Square and Lift evaluation seeds imply identical pairing.”** False: Square internal eval reset/history differs; Lift separate eval uses fixed seeds 42–91.
12. **“Downloaded export under ignored `experiments/` is available on GitHub.”** False unless tracked/alternative artifact-fetch path documented.
13. **“README roadmap says action coverage pending, so we must run it.”** False: final user instruction forbids new experiments.
14. **“Negative Square reproduction refutes paper.”** Not valid: this is a specified implementation variant, with material fidelity differences.
15. **“The repo already contains complete raw experiment data and models.”** Often false; artifacts live in RenkuLab and W&B. A marker needs explicit retrieval directions.
16. **“The updated README and plotting ZIP were integrated automatically.”** No: generated artifacts were delivered for teammate review; they are not proof of a Git commit.
17. **“The plotted Lift x-axis denotes exactly zero physical interactions at CP0.”** Avoid this; identify CP0 as zero-actor-update baseline.
18. **“Model checkpoint loading equals model architecture reproduction.”** Not enough; exact hidden depth, normalization, ensemble semantics and denoising scheme matter.

---

## 12. Cleanup branch work plan that does not require new experiments

**Please implement on the dedicated teammate-created cleanup branch, after an inventory.**

### Phase A — Inventory and preserve

- Confirm branch, git status, tracked files, ignored paths and repo head.
- Identify all duplicate/historical scripts and **which launcher actually created the published results**. Do not simply delete a similarly named older script.
- Check `results/square` is complete and intact; compare important tables with existing summary before modifying.
- Identify `lift_results_export` physical location, size, structure, secrets/temp files; get the actual 225-row CSV and optionally 11,250-row episode CSV.
- Distinguish reproducible **source** vs immutable **results artifact** vs checkpoint vs generated plot. Include provenance.
- Validate that scripts referenced in README exist at current checkout and that names match the handoff ZIP.

### Phase B — Minimal quick-start and automated checks

- Put a clear project-level “What was tested? What did we find? How do I reproduce results/figures?” early in README.
- Use a method×task×training-seed matrix. Clearly mark historical seed42 and 100-member seed43 comparisons as historical.
- For every final figure, note the input CSV, script and one-line regeneration command.
- Have one output directory convention and keep plots generated from data rather than manually pasted summaries.
- Test plotting scripts on the **real** data CSVs. Check that 225 rows are complete, and AUC aggregates match W&B to rounding; check Square's script output against tracked results.
- Review `.gitignore` so it does not prevent a marker from accessing the **necessary small CSVs**. Avoid committing huge binary data.
- A few small `python -m py_compile`, `bash -n`, or plot-regeneration checks are fine and **not** new scientific experiments. Never start training as a cleanup smoke test without explicit authorization.

### Phase C — Documentation fidelity

- Record actual dependency versions, DPPO pinned commit, patch, hardware and runtime constraints.
- State CPU-vs-GPU lineage: seed43 original BC/POSTBC CPU, σ-BC mixed GPU/CPU pretraining origins, seed44/45 GPU; Square GPU.
- Add CP0 semantics and AUC definition exactly.
- Mark unresolved: some historical raw data only on W&B; whether public W&B artifact can be downloaded anonymously; numeric-vs-figure approximations from paper; environment setup needs significant compute.
- Check readme says no new experiments, but documents how a marker could **rerun** the original experiments if they choose.
- Preserve supervisor-driven research hypotheses as background rather than claiming action-coverage/suboptimality tests were done.

### Phase D — Collaborator review and merge

- Luca/team reviews Martin's new README and plotting scripts; Sebastian reviews Square sections; team confirms report figures and code links.
- Don't force-push to main; use standard branch/PR review.
- Ensure PDFs and LaTeX references agree with actual current repo structure.

---

## 13. Concrete validation snippets (safe and non-destructive)

These are examples for another AI to adapt *after inspecting actual paths*. They are **not** commands to rerun the RL experiments.

```bash
# From the repo root; check status before any edits.
git status --short --branch
git status --ignored --short | head -n 80

# Check how ignore rules apply to the transferred export.
git check-ignore -v experiments/lift_results_export/three_seed_analysis/wandb_publication/checkpoint_by_seed.csv || true

# Verify expected actual source data exists.
ls -lh experiments/lift_results_export/three_seed_analysis/wandb_publication/checkpoint_by_seed.csv

# Offline plotting; no RL training and no W&B auth required.
env -u PYTHONPATH /home/renku/work/.venv39/bin/python scripts/plot_lift_three_seed.py

# Syntax checks only.
bash -n scripts/run_square_experiment.sh
bash -n scripts/run_lift_demo_ablation.sh
bash -n scripts/run_lift_sigma_bc_ablation.sh
```

If the user is on a non-RenkuLab machine, invoke that machine's Python 3.9+ environment instead of the `/home/renku/work/.venv39` path. Confirm CLI options against the **actual** `--help` for the committed script.

For safety, do not run `git add -f experiments/` indiscriminately. Review excluded files for credentials and large weights. Do not run commands that delete incomplete `experiments/` trees.

---

## 14. Source-of-truth hierarchy / what was personally verified

**Most authoritative for finalized numbers:** underlying evaluation CSVs for each training seed × k × method × checkpoint; resolved experiment settings; checked-in analysis script; W&B published artifact; team-verified result summaries.

**Reliable but rounded:** 30 November updated README's 15-row three-seed table and 4-seed Square table, derived from analysis and rounded to 1 decimal. Source exact CSV for all actual statistical calculations.

**Direct source-code inspection performed on 30 November:** Lift DPPO actor/critic update and save order in `train_ppo_diffusion_agent.py` and `train_agent.py`; verified CP0 critic warm-up semantics. The code snippets/interpretation above are grounded in actual displayed terminal output.

**Historical reconstruction:** seed42 exploratory curve values from older `UPDATED_POSTBC_README.md`; do not publish as independently re-verified CSV results without checking origin. The exact unmatched scheduler bug remains partly unresolved.

**Teammate-reported review:** Square 99k update verification across runs; settings recorded and pretraining-check logic in `run_square_experiment.sh` were described by teammate. Teammate AIs should inspect the actual launcher and experiment settings before making literal implementation claims in the final paper.

**Plot-generation testing caveat:** ZIP plotting script had been run against complete **synthetic** 225-row mock grid and rendered PNGs, but was not proven on the original CSV bytes in this chat session. When cleaning Git, a local run on the transferred real export must be performed.

**Paper extraction caution:** paper's Fig. 4 numbers approximate ±3–5 pp, not accurate point-level primary CSV. Paper Table 2 pretraining values are more directly specified. Verify final bibliography/year if citing author identities.

**Direct resources visible in recent work:** old README from 20 Nov; updated README dated 30 Nov (delivered as `README_updated_2026-11-30.md`); the TMLR-style report template PDF; `README_VISUALIZATION.md` and script ZIP; command output confirming DPPO CP0. This context file is a **synthesis** of these plus historical discussions and project memory, not a replacement for the sources.

---

## 15. If another AI continues this project, do these things first

1. Read the final no-more-experiments directive in Section 0.
2. Identify which teammate owns Lift, Square, cleanup, report sections and review; do not invent unknown members or student IDs.
3. Inspect current branch and README plus actual `scripts/` and `results/` trees. Never assume the context document reflects the latest commit.
4. For Lift, obtain the **real** 225-row `checkpoint_by_seed.csv` from transferred `lift_results_export` or W&B and validate plot recreation. Do not use `checkpoint_mean_reference_rounded.csv` as source.
5. For Square, inspect `results/square/square_summary.md` and `scripts/analyze_square_results.py` before editing any number.
6. Preserve two separate stories: **Square reproduction not supported in our implementation**, and **Lift demonstration-scarcity descriptive pattern** (strongest k2, not robust everywhere).
7. Treat CP0 and optimizer matching accurately; avoid the historical seed42 confounding error.
8. Report exact `n`, SD versus SE, actual evaluation protocol and limitations. Never upgrade “descriptive” to “significant” based only on error-bar overlap.
9. Use TMLR template sections, mandatory contributions and AI disclosure, accurate paper citations and refs. If there is no `main.tex`, don't pretend there is one.
10. The mission is **reviewability, reproducibility and faithful communication of finished research**—not chasing a more favorable score.

---

## 16. Quick reference — key links and identifiers

| Item | Value |
|---|---|
| Original paper | `https://arxiv.org/abs/2512.16911` |
| DPPO upstream | `https://github.com/irom-princeton/dppo` |
| Pinned DPPO commit | `cc7234ad7ff39a8f32de3af903606723a16f0648` |
| W&B Lift project | `https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift` |
| W&B 3-seed final publication | `https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift/runs/yqyb6k7a` |
| W&B publication name | `all_43_44_45_ablations_ckpt0_25_50_75_99` |
| W&B artifact | `all_43_44_45_ablations_ckpt0_25_50_75_99:v0` |
| Original Martin repo (RenkuLab) | `/home/renku/work/rl_reproducibility_project_post_bc` |
| Export (source workspace) | `/home/renku/work/lift_results_export/` |
| Export (teammate drop-in) | `experiments/lift_results_export/` |
| Lift canonical compact source | `experiments/lift_results_export/three_seed_analysis/wandb_publication/checkpoint_by_seed.csv` after transfer |
| Lift plot command | `python scripts/plot_lift_three_seed.py` after setup/transfer |
| Lift training seeds | 43,44,45 |
| Square training seeds | 42,43,44,45 |
| Both demo-selection seed | 42 (fixed sets; tasks have different demos) |
| Lift evaluation seeds | 42–91 |
| Lift success evaluation budget | 50 episodes per checkpoint |
| Square evaluation budget | 200 episodes per DPPO evaluation round |
| Lift per-method diffusion updates | 21,000 |
| Square per-method diffusion updates | 99,000 |
| Last historical `main` commit observed | `4627d31` (before cleanup branch) |
| Final plan date | 30 November 2026 |
| Report style | TMLR-style reproducibility template (uploaded `main.pdf`/`.sty`/`.bst`/`.bib`) |

---

## 17. Final scientific statement for aligned team communication

> Our project evaluates whether deterministic-ensemble POSTBC improves diffusion-policy initialization and downstream DPPO learning relative to BC and simple fixed Gaussian action noise. Across four training seeds on Robomimic Square, our matched implementation does not reproduce the original paper's reported POSTBC sample-efficiency advantage: BC has higher mean AUC over 0–15.12 million steps, although method differences vary by seed and one longer seed exhibits a different late-training pattern. A complementary three-seed Robomimic Lift demonstration-count ablation reveals a descriptive concentration of POSTBC's relative AUC advantage at two and three demonstrations, with smaller or negative differences at four and five, but substantial variability, initialization confounding and success ceilings prevent a strong general superiority claim. Our contribution is a transparent, controlled and reproducible investigation, including matched σ-BC controls, multiple training seeds, detailed evaluation artifacts and explicit discussion of implementation fidelity. As of 30 November 2026 we are running no new experiments; our remaining work is repository cleanup, plot/result verification and final reporting.

**End of Martin context handoff.**
