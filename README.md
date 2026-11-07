
# Deterministic POSTBC — Robomimic Manipulation

University of Zurich (UZH) · Reinforcement Learning research project · HS 2026

We investigate **when, why, and at what computational cost Posterior Behavioral Cloning (POSTBC)** provides a better initialization for reinforcement-learning (RL) fine-tuning than standard **Behavioral Cloning (BC)**. Our current approach uses a **deterministic ensemble** to estimate state-dependent expert-action uncertainty, trains a conditional diffusion policy with uncertainty-derived action perturbations, and fine-tunes with **Diffusion Policy Policy Optimization (DPPO)**.

- [POSTBC paper](https://arxiv.org/abs/2512.16911) · [Upstream DPPO](https://github.com/irom-princeton/dppo)
- **Completed benchmark:** state-based Robomimic **Lift**, including a controlled five-demonstration experiment and a **1–5 expert-demonstration ablation**.
- **Next priorities (supervisor feedback):** fixed-noise **σ-BC** baseline; **action-coverage** analysis; optional harder **Square** task, subject to compute and potentially GPU access.
- **Weights & Biases:** [postbc-robomimic-lift project](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift). The seed-43 training runs and, where uploaded, analysis runs/interactive plots are under this project. Local episode-level CSVs remain the authoritative evaluation artifacts.

## Method

We compare policies trained from **the same selected expert demonstrations** within each condition:

1. **BC:** Fit a conditional diffusion policy directly to expert observation–action chunks.
2. **Deterministic POSTBC:** Train bootstrapped deterministic MLP action predictors; estimate state-dependent action covariance from ensemble prediction disagreement; perturb expert actions with covariance-derived Gaussian noise (**α = 0.5**); then fit an otherwise matched diffusion policy.
3. **DPPO fine-tuning:** Initialize separate online RL runs from the pretrained policies and compare success as a function of environment interactions.
4. **Planned σ-BC baseline:** Add *fixed, state-independent* Gaussian noise to expert actions before diffusion pretraining, to test whether expensive ensemble-derived covariance offers any benefit over simple noise.

This deterministic ensemble is an **investigated implementation variant**, **not** an architecture-exact reproduction of the POSTBC paper's Gaussian-ensemble posterior.

For Lift, policies use **19-dimensional observations**, **7-dimensional actions**, **4-action chunks**, a diffusion MLP with **three 512-unit hidden layers**, and **100 denoising steps**. DPPO uses **20 parallel environments**, **10 optimized denoising steps**, **100 iterations**, and approximately **2.4 million environment transitions per run**.

### Pretraining configurations

| Experiment | Demonstrations | Ensemble size | Diffusion optimization | Evaluation |
|---|---|---:|---|---|
| Earlier controlled seed-43 comparison | 5 | 100 | 3,000 epochs / 21,000 updates per policy | 200 episodes/checkpoint |
| **Completed demonstration-count ablation (seed 43)** | **1, 2, 3, 4, 5 (nested)** | **10** | **21,000 updates per policy** | **50 episodes/checkpoint**, seeds 42–91 |

The ablation used **3,000 epochs per deterministic ensemble member** (10 members per demonstration count), **α = 0.5**, and matched diffusion architecture, optimizer update budget, cosine schedule, and EMA rules for BC and POSTBC. The *number of diffusion epochs varies with dataset size* because each condition stops at 21,000 optimizer updates. Ensemble training adds computational cost not incurred by BC. Record and verify selected trajectory IDs and normalization references when reproducing the dataset.

## Results — Robomimic Lift

### Completed: demonstration-count ablation (seed 43)

For each number of expert demonstrations (k = 1–5), both BC and deterministic POSTBC were pretrained, fine-tuned separately with DPPO, and evaluated on **50 episodes at checkpoints 0, 25, 50, 75, and 99**. All **50 checkpoint evaluations** completed. The **10 pretrained-policy evaluations** were also completed separately; their success rates matched checkpoint 0 for all 10 conditions.

**Success rate (%) by checkpoint:**

| Demos | Method | CP0 | CP25 | CP50 | CP75 | CP99 | Mean of five checkpoints |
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

The corresponding environment-interaction counts are approximately **24,000**, **624,000**, **1,224,000**, **1,824,000**, and **2,400,000** for checkpoints 0, 25, 50, 75, and 99, respectively. The pretrained baseline corresponds to **0 RL interactions**; checkpoint-0 save timing should be audited before describing it as literally zero-update.

**Pretrained success (%):**

| Demos | BC | POSTBC | POSTBC − BC |
|---:|---:|---:|---:|
| 1 | 26 | 26 | 0 pp |
| 2 | 46 | 68 | +22 pp |
| 3 | 56 | 64 | +8 pp |
| 4 | 68 | 78 | +10 pp |
| 5 | 54 | 40 | −14 pp |

**Interpretation:** POSTBC yields a stronger pretrained policy at k=2–4 and has higher intermediate checkpoint performance in some settings, particularly k=2–3. However, it **does not consistently outperform BC**, and the final success rates are similar or worse in most conditions. The average success over the five recorded checkpoints is **73.0% for BC** and **74.8% for POSTBC** across k=1–5 (**+1.8 percentage points**, an unweighted descriptive average, *not* a statistical significance result). Initial policy quality explains part of the apparent early advantage; the data do not establish an RL sample-efficiency benefit independent of initialization. One training seed and only 50 evaluation episodes per checkpoint limit inference.

**Where to view results:** [W&B project — `postbc-robomimic-lift`](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift). Look for the demonstration-count ablation fine-tuning runs and analysis runs named **`demo-count-ablation-seed43-analysis`** or **`lift-demo-ablation-pretrained-and-dppo-analysis`**, *if these analysis uploads were executed*. These contain or are intended to contain comparisons and learning curves. The source results are stored locally under:

- `experiments/lift_demo_ablation_seed43/k{k}/evaluation/{bc,postbc}/state_{0,25,50,75,99}/evaluation_50episodes.csv`
- `experiments/lift_demo_ablation_seed43/pretrained_evaluation/k{k}/{bc,postbc}/evaluation_50episodes.csv`

These experiment directories, checkpoints, logs, raw datasets, and local W&B files are **not automatically tracked in Git**. To publish reproducible lightweight results, export a curated CSV summary or selected episode-level evaluation CSVs without committing entire runtime directories.

### Earlier controlled seed-43 experiment (five demonstrations)

This **separate experiment used a 100-member ensemble and 200 evaluation episodes per checkpoint**; it must not be pooled with the 10-member/50-episode demonstration-count ablation as if configurations were identical.

![BC vs deterministic POSTBC across seed-42 and seed-43 experiments](results/figures/seed42_seed43_bc_vs_postbc.png)

| Environment transitions | BC success | Deterministic POSTBC success | POSTBC − BC |
|---:|---:|---:|---:|
| 24,000 | 53.0% | 42.5% | −10.5 pp |
| 624,000 | 67.5% | 66.0% | −1.5 pp |
| 1,224,000 | 83.0% | 85.5% | +2.5 pp |
| 1,824,000 | 93.0% | 95.0% | +2.0 pp |
| 2,400,000 | 95.5% | 95.5% | 0.0 pp |

Full summary: [`results/seed43_controlled_summary.csv`](results/seed43_controlled_summary.csv), if retained in the repository. The exploratory seed-42 run used different pretraining schedules and is **not an equivalent independent replicate**.

### Historical context

Earlier exploration included a 100-member Gaussian ensemble and BC-only tests of demonstration selection and normalization. Those results are not matched deterministic-POSTBC comparisons. Historical details, where retained, are in [`results/postbc_lift_pretraining.md`](results/postbc_lift_pretraining.md).

## Next experiments — supervisor-feedback roadmap

The priorities below reflect Antoine's revised feedback: test whether **state-dependent posterior noise contributes beyond simple noise**, whether a measurable **action-coverage proxy** helps explain performance, and whether additional task difficulty reveals differences hidden by Lift saturation.

### 1. Demonstration-count ablation — **completed**

- [x] Prepare nested Lift datasets with **k = 1, 2, 3, 4, 5** demonstrations.
- [x] Train matched BC and POSTBC diffusion policies (21,000 updates) with a **10-member** deterministic POSTBC ensemble per k.
- [x] Run 100 DPPO fine-tuning iterations per method and k and evaluate all five checkpoints (50 episodes each).
- [x] Evaluate all 10 pretrained diffusion policies as a supplementary check.
- [ ] Curate compact result summaries/figures for GitHub and verify W&B analysis uploads and plot links.
- [ ] Quantify **trapezoidal AUC** over the measured environment-step range, **time-to-prespecified success threshold** where reached, and uncertainty/sensitivity; do not infer behavior between checkpoints or treat evaluation episodes as independent training seeds.

### 2. Fixed-noise σ-BC baseline — **planned; next controlled comparison**

Implement a matched diffusion BC baseline with **fixed, state-independent Gaussian action noise**:

\[
\tilde a = a_{\mathrm{expert}} + \sigma\varepsilon, \qquad \varepsilon \sim \mathcal N(0,I).
\]

- Use the **same demonstrations, action normalization, diffusion architecture, 21,000 optimizer updates, EMA/scheduler configuration, DPPO budget, and evaluation seeds** as BC and POSTBC.
- Choose **σ in normalized action units**, from a declared pilot or small transparent grid; **do not tune σ using the final test episodes**.
- Start with a controlled **five-demonstration Lift comparison**: **BC vs σ-BC vs deterministic POSTBC**. Examine pretrained success, checkpoint learning curves, AUC, final success, and compute cost.
- If useful, extend σ-BC to the demonstration-count settings or other tasks. Distinguish meaningful benefits of **state-dependent covariance** from benefits of adding noise in general.

### 3. Harder manipulation task: Square — **conditional / planned**

**Responsible:** Sebastian (branch `square_task`), including the GPU access request.

- Assess feasibility of **Robomimic Square**, a more precision-sensitive manipulation setting, using compatible low-dimensional observations, demonstration datasets, normalization, and DPPO configuration. **Can** remains an alternative if Square setup or compute is prohibitive.
- Select a **fixed, documented expert-demonstration count** for fair three-way comparison; do not assume the Lift count transfers directly without checking task-specific data and difficulty.
- Begin with environment/dataset smoke tests and a short training/evaluation pilot. Proceed with full BC/σ-BC/POSTBC comparisons **only if the Lift evidence and feasibility justify the expense**.
- **Investigate/request GPU access** (e.g., suitable RenkuLab allocation or other university compute) to accelerate the harder task. The current pipeline is CPU-oriented; GPU access is a **request, not yet secured**. Record any changed hardware, wall-clock and software configurations.

### 4. Action-coverage metric and analysis — **planned; high priority**

Implement a reproducible **held-out expert-action coverage proxy** for pretrained BC, σ-BC, and POSTBC:

1. Reserve **held-out expert trajectories** that are excluded from policy pretraining and (preferably) ensemble fitting; prevent train/test leakage.
2. For each held-out state, sample a **fixed number N of action chunks** from each pretrained diffusion policy, using common sampling settings and recorded RNG seeds.
3. In **normalized action space**, compute the Euclidean distance between the expert action chunk and the **closest policy-generated chunk**:

   \[
   d_N(s,a^*) = \min_{j=1,\ldots,N}\left\|\hat a_j(s)-a^*\right\|_2.
   \]

4. Aggregate distances across held-out states and trajectories (mean, median, distribution and confidence/variability summaries). **Smaller distances indicate better local coverage** under this proxy, not proof of the paper's theoretical coverage condition.
5. Add a **sample-diversity** diagnostic and relate coverage to **pretrained success**, **demonstration count**, **DPPO AUC/time-to-threshold**, and **final success**. State explicitly if the proxy fails to predict subsequent RL outcomes.

**Controls:** fix `N`, policy sampling protocol, trajectory split, normalization and action-chunk dimensionality; document whether differences persist after accounting for pretrained policy quality.

### Additional robustness and efficiency checks

- Measure ensemble pretraining time versus downstream gains; compare **10 vs 20 members** and only revisit **100 members** if informative. Distinguish ensemble training cost from diffusion and DPPO cost.
- Repeat selected informative conditions with independent training seeds **if compute and decision-gate results justify it**; report uncertainty and avoid claims of statistical significance from a single training seed.
- Preserve existing experiments, use isolated output directories, record manifests/configuration and never overwrite a completed checkpoint.

## Repository guide

### Data preparation, training, and evaluation

| Path | Purpose |
|---|---|
| `scripts/select_lift_demos.py` | Selects Lift expert trajectories. |
| `scripts/convert_lift_to_dppo.py` | Converts demonstrations into DPPO-compatible sequences and normalization/statistics artifacts. |
| `scripts/train_dppo_bc_matched.py` | Matched BC diffusion pretraining. |
| `scripts/train_postbc_ensemble_deterministic.py` | Bootstrapped deterministic posterior ensemble pretraining. |
| `scripts/train_dppo_postbc_deterministic_matched.py` | POSTBC diffusion pretraining with covariance-based perturbations. |
| `scripts/run_lift_demo_ablation.sh` | **New:** resumable k=1–5 ablation orchestrator: preparation, pretraining, DPPO, checkpoint evaluations. |
| `scripts/evaluate_dppo_finetuned_safe.py` | Evaluates DPPO fine-tuned checkpoints; outputs per-episode CSVs and metadata. |
| `scripts/evaluate_lift_pretrained.py` | **New:** evaluates pretrained diffusion EMA policies directly. |
| `scripts/run_lift_pretrained_evaluations.sh` | **New:** launches ten pretrained evaluations. |
| `scripts/run_seed43_reproducible.sh` | Earlier controlled seed-43 pipeline (distinct from ablation). |
| `scripts/smoke_test_robomimic_lift.py` | Robomimic Lift environment smoke test. |
| `scripts/test_dppo_dataset.py` | DPPO dataset validation. |

### Configuration and artifacts

| Path | Contents / availability |
|---|---|
| `configs/lift/demo_selection.json` | Historical Lift demonstration selection. |
| `configs/lift/env_meta_v15.json` | Lift environment metadata. |
| `configs/lift/bc_baseline_manifest.json` | Historical BC reference settings. |
| `configs/finetuning/lift_cpu_20envs.yaml` | CPU-oriented reference; **resolved Hydra configs within each run are authoritative**. |
| `results/figures/` | Selected comparison figures, if committed. |
| `results/seed43_controlled_summary.csv` | Earlier five-demo controlled experiment summary, if committed. |
| `experiments/lift_demo_ablation_seed43/` | Local ablation artifacts; **untracked by default** (do not commit wholesale). |
| `external/dppo/` | Compatible local DPPO checkout, **not included in Git**. |
| `data/` | Source and converted datasets, **not included in Git**. |
| `README.md`, `requirements.txt`, `environment.yml`, `.gitignore` | Documentation, dependencies, ignore rules. |

## Setup and reproducibility

The experiments were developed with **Python 3.9**, **MuJoCo 3.2.6**, **Robosuite 1.5.1**, **Robomimic 0.5.0**, and **PyTorch 2.8.0**, using CPU-based RenkuLab runs. A fresh clone **is not yet fully self-contained**: collaborators must supply the Robomimic dataset, compatible external DPPO checkout, prepared normalization/data files, and suitable local environment.

```bash
# Environment and data smoke checks
python scripts/smoke_test_robomimic_lift.py
python scripts/test_dppo_dataset.py

# Syntax checks before launching expensive work
bash -n scripts/run_lift_demo_ablation.sh
bash -n scripts/run_lift_pretrained_evaluations.sh

# Main experimental launcher (after data and DPPO setup)
bash scripts/run_lift_demo_ablation.sh

# Supplementary direct pretrained-policy evaluations
bash scripts/run_lift_pretrained_evaluations.sh
```

**Critical DPPO compatibility note:** The local `DiffusionModel.forward()` path initially forwarded an unsupported `deterministic` keyword to `p_mean_var()` during direct pretrained inference. A minimal local fix removed this unsupported keyword from the internal call. Because **`external/dppo/` is not part of this repository's tracked Git changes**, fresh checkouts may require an equivalent documented compatibility patch. Verify behavior before the full evaluations; do not silently change sampling semantics.

**Experiment safety:** Large model weights, checkpoints, raw data, W&B local runs, and full logs should stay outside Git. Never reuse or delete an output directory with completed work; archive partial failed runs when needed. Check that dataset selection, normalization, pretrained checkpoint provenance, checkpoint timing, and evaluation seeds are recorded before comparing runs.

## Interpretation and limitations

- **No consistent superiority established:** The 1–5-demo ablation shows heterogeneous POSTBC effects. Intermediate advantages can reflect **better pretrained initialization**, not necessarily improved RL optimization efficiency.
- **Small sample and single training seed:** 50 evaluation episodes per checkpoint do not substitute for independent training-seed replications.
- **Non-monotonic success:** Increasing k did not always increase success; selected trajectory identity, bootstrap variability, and optimizer dynamics may matter.
- **Ensemble size and compute:** The new ablation used 10 members versus 100 in the earlier controlled study; these experiments differ in cost and method configuration.
- **Coverage interpretation:** The planned nearest-sample metric is a **proxy**, not a direct verification of theoretical coverage.
- **Task comparability:** Square or Can would change multiple factors beyond task difficulty, so cross-task comparisons need independent controls.
- **Reproduction fidelity:** These are CPU-adapted experiments using a deterministic POSTBC variant, not a claim of exact reproduction of the source paper.
