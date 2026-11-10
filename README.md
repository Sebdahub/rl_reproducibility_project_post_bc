
# Deterministic POSTBC — Robomimic Manipulation

University of Zurich (UZH) · Reinforcement Learning research project · HS 2026

We investigate **when, why, and at what computational cost Posterior Behavioral Cloning (POSTBC)** provides a better initialization for reinforcement-learning (RL) fine-tuning than standard **Behavioral Cloning (BC)**. Our current approach uses a **deterministic ensemble** to estimate state-dependent expert-action uncertainty, trains a conditional diffusion policy with uncertainty-derived action perturbations, and fine-tunes with **Diffusion Policy Policy Optimization (DPPO)**.

- [POSTBC paper](https://arxiv.org/abs/2512.16911) · [Upstream DPPO](https://github.com/irom-princeton/dppo)
- **Completed benchmark:** state-based Robomimic **Lift**, including a controlled five-demonstration experiment and a **1–5 expert-demonstration ablation**.
- **Next priorities (supervisor feedback):** fixed-noise **σ-BC** baseline; **action-coverage** analysis; **Square** task feasibility and pilot experiments, subject to compute and potentially GPU access.
- **Reproducible setup:** `bash scripts/setup_renku.sh` pins upstream DPPO, applies our tracked patch, downloads checksum-verified Lift and Square datasets, and installs the pinned Python packages (`requirements-renku.txt`) into the active Python 3.9 virtual environment.
- **Weights & Biases:** [postbc-robomimic-lift project](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift). The seed-43 training runs and, where uploaded, analysis runs/interactive plots are under this project. Local episode-level CSVs remain the authoritative evaluation artifacts.

## Method

We compare policies trained from **the same selected expert demonstrations** within each condition:

1. **BC:** Fit a conditional diffusion policy directly to expert observation–action chunks.
2. **Deterministic POSTBC:** Train bootstrapped deterministic MLP action predictors; estimate state-dependent action covariance from ensemble prediction disagreement; perturb expert actions with covariance-derived Gaussian noise (**α = 0.5**); then fit an otherwise matched diffusion policy.
3. **DPPO fine-tuning:** Initialize separate online RL runs from the pretrained policies and compare success as a function of environment interactions.
4. **Planned σ-BC baseline:** Add *fixed, state-independent* Gaussian noise to expert actions before diffusion pretraining, to test whether expensive ensemble-derived covariance offers any benefit over simple noise.

This deterministic ensemble is an **investigated implementation variant**, **not** an architecture-exact reproduction of the POSTBC paper's Gaussian-ensemble posterior.

For Lift, policies use **19-dimensional observations**, **7-dimensional actions**, **4-action chunks**, a diffusion MLP with **three 512-unit hidden layers**, and **100 denoising steps**. DPPO uses **20 parallel environments**, **10 optimized denoising steps**, **100 iterations**, and approximately **2.4 million environment transitions per run**. The updated pretraining scripts retain Lift defaults but accept task-specific dimensions and model architectures for Square (23-dimensional observations, 7-dimensional actions).

### Pretraining configurations

| Experiment | Demonstrations | Ensemble size | Diffusion optimization | Evaluation |
|---|---|---:|---|---|
| Earlier controlled seed-43 comparison | 5 | 100 | 3,000 epochs / 21,000 updates per policy | 200 episodes/checkpoint |
| **Completed demonstration-count ablation (seed 43)** | **1, 2, 3, 4, 5 (nested)** | **10** | **21,000 updates per policy** | **50 episodes/checkpoint**, seeds 42–91 |

The ablation used **3,000 epochs per deterministic ensemble member** (10 members per demonstration count), **α = 0.5**, and matched diffusion architecture, optimizer update budget, cosine schedule, and EMA rules for BC and POSTBC. The *number of diffusion epochs varies with dataset size* because each condition stops at 21,000 optimizer updates. Ensemble training adds computational cost not incurred by BC. Record and verify selected trajectory IDs and normalization references when reproducing the dataset.

**Lift normalization reference.** All Lift runs, including every condition of the k = 1–5 ablation, use one shared normalization file, `data/dppo/robomimic/lift/normalization.npz`, passed with `--reference-stats`. It holds per-dimension observation and action minima/maxima (min-max scaling to approximately [-1, 1]) computed from the five-demonstration file `data/lift/mh/lift_5_demos.hdf5` (`demo_26`, `demo_129`, `demo_131`, `demo_195`, `demo_229`; the seed-42 selection). Reproduce it in a fresh setup with:

```bash
python scripts/convert_lift_to_dppo.py \
  --source data/lift/mh/lift_5_demos.hdf5 \
  --output data/dppo/robomimic/lift/train.npz \
  --stats data/dppo/robomimic/lift/normalization.npz \
  --num-demos 5
```

This command overwrites both `train.npz` and `normalization.npz`; do not run it inside an existing experiment directory. Consequence for the ablation: for k < 5, the statistics come from the five-demonstration set, not from the k demonstrations actually used for training, so those training sets may not span the full [-1, 1] range. **Square** uses one fixed reference computed from its 30 selected demonstrations (`data/dppo/robomimic/square_30demos_seed42/normalization.npz`), shared by BC, σ-BC and POSTBC.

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
| `scripts/convert_lift_to_dppo.py` | Converts demonstrations into DPPO sequences and normalization artifacts; accepts `--obs-dim` (Lift 19, Square 23) and `--action-dim` (7). |
| `scripts/train_dppo_bc_matched.py` | Matched BC diffusion pretraining; accepts `--obs-dim`, `--action-dim`, `--time-dim`, `--mlp-dims`, `--cond-mlp-dims` and validates dataset dimensions. |
| `scripts/train_postbc_ensemble_deterministic.py` | Deterministic ensemble pretraining; configurable dimensions/width and architecture metadata saved in checkpoints. |
| `scripts/train_dppo_postbc_deterministic_matched.py` | POSTBC diffusion pretraining with matching configurable architecture; loads and validates ensemble-member checkpoint architectures. |
| `scripts/run_lift_demo_ablation.sh` | **New:** resumable k=1–5 ablation orchestrator: preparation, pretraining, DPPO, checkpoint evaluations. |
| `scripts/evaluate_dppo_finetuned_safe.py` | Evaluates DPPO fine-tuned checkpoints; outputs per-episode CSVs and metadata. **Note:** before commit `cf8d9f4`, `evaluation_metadata.json` of `--method bc` evaluations recorded a fixed, wrong checkpoint path (`outputs/dppo_bc/lift_100steps/bc_ema_eval.pt`); the evaluated checkpoint was always `--checkpoint`, so success results are unaffected. For existing Lift runs, the evaluated checkpoint follows from the directory structure (e.g. `evaluation/bc/state_25` ↔ `finetuning/bc/checkpoint/state_25.pt`). Use `--method sigma_bc` for σ-BC. |
| `scripts/run_square_experiment.sh` | Square pipeline (resumable, never overwrites finished results): data selection/conversion, 10-member ensemble, BC and POSTBC pretraining (3000 epochs, batch 256, 20 denoising steps, α = 1), checked export to DPPO, DPPO fine-tuning with 8 envs × 2500 steps per iteration (= DPPO default 50 × 400) for 141 iterations, every 10th a 200-episode evaluation round (~10M training environment steps per method). Tested end-to-end on RenkuLab with tiny settings. |
| `scripts/summarize_dppo_eval.py` | Writes DPPO's built-in evaluation rounds (`result.pkl`) as a CSV learning curve. |
| `scripts/evaluate_lift_pretrained.py` | **New:** evaluates pretrained diffusion EMA policies directly. |
| `scripts/run_lift_pretrained_evaluations.sh` | **New:** launches ten pretrained evaluations. |
| `scripts/run_seed43_reproducible.sh` | Earlier controlled seed-43 pipeline (distinct from ablation). |
| `scripts/smoke_test_robomimic_lift.py` | Robomimic Lift environment smoke test. |
| `scripts/test_dppo_dataset.py` | DPPO dataset validation. |
| `scripts/square_dppo_speedtest.sh` | Short DPPO fine-tuning run on Square (DPPO's own pretrained checkpoint) to measure environment steps per hour; settings via `N_ENVS`, `THREADS`, `DENOISING_STEPS`, `N_ITR`. Timing only, not an experiment result. |
| `scripts/summarize_dppo_speedtest.py` | Summarizes a DPPO log: time per iteration, split into simulation and network training. |

### Configuration and artifacts

| Path | Contents / availability |
|---|---|
| `configs/lift/demo_selection.json` | Historical Lift demonstration selection. |
| `configs/lift/env_meta_v15.json` | Lift environment metadata (identical to the `env_args` stored in the Lift MH v1.5 dataset). |
| `configs/square/env_meta_v15.json` | Square environment metadata for Robosuite 1.5.1, taken from the `env_args` stored in the Square MH v1.5 dataset (identical to the Lift file except `env_name`). Use this instead of DPPO's `cfg/robomimic/env_meta/square.json`, which uses the Robosuite 1.4 controller format. |
| `configs/lift/bc_baseline_manifest.json` | Historical BC reference settings. |
| `configs/finetuning/lift_cpu_20envs.yaml` | CPU-oriented reference; **resolved Hydra configs within each run are authoritative**. |
| `results/figures/` | Selected comparison figures, if committed. |
| `results/seed43_controlled_summary.csv` | Earlier five-demo controlled experiment summary, if committed. |
| `experiments/lift_demo_ablation_seed43/` | Local ablation artifacts; **untracked by default** (do not commit wholesale). |
| `external/dppo/` | Local checkout of pinned upstream DPPO (ignored by Git); created and patched by `scripts/setup_renku.sh`. |
| `data/` | Downloaded source HDF5 datasets and converted task-specific data; ignored by Git. |
| `scripts/setup_renku.sh` | Idempotent setup: clone/pin DPPO, verify/apply patch, download/checksum-verify Lift and Square MH low-dim v1.5 datasets, install and verify pinned Python packages. |
| `patches/dppo_diffusion_forward.patch` | Tracked one-line patch for upstream `DiffusionModel.forward()` incompatibility. |
| `requirements-renku.txt` | Exact Python package versions for RenkuLab (installed by `setup_renku.sh`). |
| `README.md`, `requirements.txt`, `environment.yml`, `.gitignore` | Documentation, dependencies, ignore rules. `environment.yml` defines the RenkuLab image's base conda environment; `requirements.txt` is an older, incomplete list (use `requirements-renku.txt`). |

## Setup and reproducibility

The Lift experiments were developed in RenkuLab with **Python 3.9**, **MuJoCo 3.2.6**, **Robosuite 1.5.1**, **Robomimic 0.5.0**, and **PyTorch 2.8.0**. Keep the repository under `/home/renku/work/` for RenkuLab persistent storage (confirm persistence in your own session). In our experience, **launching a new session (e.g. with a different resource class) started with an empty `/home/renku/work/`**: rerun `setup_renku.sh` and keep results you need outside the session (Git, W&B, download). The `data/` and `external/` directories are local and **not shared automatically by Git**.

### Fresh RenkuLab setup

```bash
# From repository root, under /home/renku/work/
bash scripts/setup_renku.sh
```

The script is designed to be **safe to rerun**. It:

1. Clones `https://github.com/irom-princeton/dppo.git` into `external/dppo/`, pins commit **`cc7234ad7ff39a8f32de3af903606723a16f0648`**, and applies `patches/dppo_diffusion_forward.patch` only when needed. It checks the file fingerprint and refuses unexpected modifications.
2. Downloads **Lift and Square** Robomimic **multi-human low-dimensional v1.5** datasets from the pinned Hugging Face dataset revision **`74fa018461f479cd9fd15b924a16103012096203`**, verifies SHA-256 checksums, and stores them at `data/{lift,square}/mh/low_dim_v15.hdf5`. The script checks existing files instead of downloading them again.
3. Installs the exact package versions of the working Lift environment from `requirements-renku.txt` (CPU PyTorch 2.8.0, MuJoCo 3.2.6, Robosuite 1.5.1, Robomimic 0.5.0, ...) into the **active Python 3.9 virtual environment** (on RenkuLab: `/home/renku/work/.venv`), then checks for conflicts and verifies key package versions. Packages are installed with `--no-deps`, so `opencv-python-headless` replaces Robosuite's declared `opencv-python`, which needs system OpenGL libraries.

The patch removes an unsupported `deterministic=deterministic` keyword passed to `p_mean_var()` inside upstream `DiffusionModel.forward()`. This is necessary for direct pretrained-policy evaluation; the upstream checkout is otherwise unchanged. Keep `external/dppo/` outside Git and do not separately reapply this patch after running the setup script.

For headless CPU-only RenkuLab sessions, MuJoCo may require **OSMesa** libraries. Our original session used local `.local-apt/` and `.local-mesa/` installations rather than system-wide packages. This workaround is **not installed by `setup_renku.sh`**. Simulation without rendering does not need it: with the packages from `setup_renku.sh`, the Lift smoke test and DPPO Square fine-tuning ran in a session without any OpenGL libraries. It may still be needed for rendering (videos, image observations).

### Lift compatibility and Square adaptation

The existing Lift pipeline continues to use its original defaults. For Square, pass **`--obs-dim 23 --action-dim 7`** to the conversion and policy-pretraining scripts, and choose a Square-compatible architecture. The configurable arguments include `--mlp-dims`, `--time-dim`, and `--cond-mlp-dims` for diffusion policies, plus `--hidden-dim` for ensemble members. Ensemble checkpoints now record their architecture; older Lift checkpoints without that metadata fall back to the original Lift specification.

**Important:** Match the pretrained diffusion network to the **Square DPPO fine-tuning config** (`external/dppo/cfg/robomimic/finetune/<task>/ft_ppo_diffusion_mlp.yaml`, `model.actor`). Use Square-specific demonstration selection, conversion, normalization and environment metadata (`configs/square/env_meta_v15.json`). **Square end-to-end training/evaluation has not yet been validated** by the completed Lift results.

### Smoke checks (after installing Python dependencies)

```bash
python scripts/smoke_test_robomimic_lift.py
python scripts/test_dppo_dataset.py
bash -n scripts/setup_renku.sh
bash -n scripts/run_lift_demo_ablation.sh
bash -n scripts/run_lift_pretrained_evaluations.sh
python -m py_compile scripts/train_dppo_bc_matched.py \
  scripts/train_dppo_postbc_deterministic_matched.py \
  scripts/train_postbc_ensemble_deterministic.py \
  scripts/evaluate_lift_pretrained.py
```

Existing Lift experiment launchers (only after confirming paths and output directories): `bash scripts/run_lift_demo_ablation.sh` and `bash scripts/run_lift_pretrained_evaluations.sh`. **Do not rerun completed training into existing output directories.**

**Experiment safety:** Large model weights, checkpoints, raw data, W&B local runs, and full logs should stay outside Git. Never reuse or delete an output directory with completed work; archive partial failed runs when needed. Check that dataset selection, normalization, pretrained checkpoint provenance, checkpoint timing, and evaluation seeds are recorded before comparing runs.

## Interpretation and limitations

- **No consistent superiority established:** The 1–5-demo ablation shows heterogeneous POSTBC effects. Intermediate advantages can reflect **better pretrained initialization**, not necessarily improved RL optimization efficiency.
- **Small sample and single training seed:** 50 evaluation episodes per checkpoint do not substitute for independent training-seed replications.
- **Non-monotonic success:** Increasing k did not always increase success; selected trajectory identity, bootstrap variability, and optimizer dynamics may matter.
- **Shared Lift normalization:** All ablation conditions use the five-demonstration normalization reference (see *Pretraining configurations*), so for k < 5 the normalization is not fitted to the training subset itself.
- **Ensemble size and compute:** The new ablation used 10 members versus 100 in the earlier controlled study; these experiments differ in cost and method configuration.
- **Coverage interpretation:** The planned nearest-sample metric is a **proxy**, not a direct verification of theoretical coverage.
- **Task comparability:** Square or Can would change multiple factors beyond task difficulty, so cross-task comparisons need independent controls.
- **Reproduction fidelity:** These are CPU-adapted experiments using a deterministic POSTBC variant, not a claim of exact reproduction of the source paper.
