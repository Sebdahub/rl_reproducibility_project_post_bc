# POSTBC Reproduction — Robomimic Lift

University of Zurich (UZH), Reinforcement Learning research project, HS 2026.

We investigate whether **Posterior Behavioral Cloning (POSTBC)** produces a better starting policy for reinforcement-learning fine-tuning than standard **Behavioral Cloning (BC)**. The key question is not simply which pretrained policy succeeds more often, but **which initialization allows RL to improve more efficiently**.

- [POSTBC paper](https://arxiv.org/abs/2512.16911)
- [Official DPPO implementation](https://github.com/irom-princeton/dppo)
- Environment: **Robomimic Lift**, low-dimensional observations
- Hardware: **CPU-only RenkuLab**

## 1. Experimental approach

Our experiments follow three stages:

1. **Pretrain BC and POSTBC** on the same small expert-demonstration dataset.
2. **Fine-tune each pretrained policy with PPO**, holding the intended RL configuration constant.
3. **Investigate discrepancies** by varying the demonstration sample, normalization statistics, dataset size, and training budget.

The original five-demonstration comparison is our main BC-versus-POSTBC experiment. Later BC-only experiments are **diagnostic ablations** intended to explain why the reproduction differs from the paper; they are not additional POSTBC-versus-BC comparisons.

### Policies

**Diffusion BC.** A conditional diffusion model learns to generate expert-like actions from observations. Our Lift setup uses 19-dimensional observations, 7-dimensional actions, an action horizon of 4, one observation-conditioning step, and 100 diffusion denoising steps. The principal training script is `scripts/train_dppo_bc.py`.

**POSTBC.** We first train an ensemble of **100 Gaussian MLP policies**, each using whole-trajectory bootstrap resampling. We then use ensemble-based perturbations to train a diffusion policy (`scripts/train_postbc_ensemble.py`, `scripts/train_dppo_postbc.py`). The perturbation coefficient is **α = 0.5**. Our intention is to **reproduce the authors’ method as faithfully as possible**, not to substitute a simplified algorithm. Some low-level ensemble architecture and training details were insufficiently specified in the materials available to us, and we do not have the authors’ POSTBC implementation code to check against. We therefore implemented those unspecified details using documented, reasonable choices (including a four-hidden-layer Gaussian MLP ensemble). **Whether those choices exactly match the authors’ implementation is unknown**, rather than a confirmed deliberate deviation. These choices should be checked and revised if authoritative implementation details become available.

**PPO fine-tuning.** We initialize DPPO with either pretrained diffusion policy and compare success against environment interactions. The completed runs use 20 parallel environments, 100 total diffusion denoising steps, 10 fine-tuned denoising steps, and **2.4 million environment transitions** per method. These **known experimental-protocol adaptations** were made for CPU-only compute and must be distinguished from uncertainties in the POSTBC implementation. They mean the completed PPO experiment is not yet an exact replication of the paper’s full training protocol.

## 2. Main experiment: five demonstrations

### Why only five?

The paper studies learning from a small expert dataset. We selected five expert demonstrations from the **Robomimic Lift Multi-Human low-dimensional v1.5** dataset using seed 42. These contain **414 state–action transitions**, yielding **399 four-step training sequences** after preprocessing. Both BC and POSTBC were trained using this initial selection so that the intended comparison is the pretraining method, not different expert data.

Selection information is recorded in `configs/lift/demo_selection.json`; environment metadata is in `configs/lift/env_meta_v15.json`.

### Final results

| Initialization | Pretrained success | After 2.4M PPO environment steps |
|---|---:|---:|
| **BC** | **46.0%** (92/200) | **99%** (99/100) |
| **POSTBC** | **39.5%** (79/200) | **69%** (69/100) |

Pretrained policies were evaluated on **200 episodes**; final PPO checkpoints on **100 episodes (seeds 42–141)**. Thus, the two columns use different evaluation sample sizes and should not be interpreted as a paired before/after estimate.

**Interpretation.** In our completed single-seed PPO comparison, BC outperformed POSTBC throughout the measured fine-tuning checkpoints and finished 30 percentage points higher. This **does not establish that POSTBC is generally worse**: some unspecified implementation details cannot yet be verified against the authors’ code, our CPU-constrained PPO protocol differs in known ways from the full published protocol, and one training seed is insufficient for a general conclusion.

The gap motivated the diagnostic experiments below.

## 3. Why we ran additional BC experiments

We wanted to separate several possible explanations for the lower-than-expected pretrained performance: **which demonstrations were sampled**, **how inputs and actions were normalized**, **how many demonstrations were available**, and **how many optimizer updates training received**.

### What “normalization” means here

The diffusion policy trains on **normalized observations and actions**, rather than their raw numeric values. The preprocessing pipeline uses per-coordinate scaling to approximately **[-1, 1]**, with statistics computed from a chosen reference dataset. Those statistics are saved in a `normalization.npz` file and must be used consistently at evaluation time.

For the **seed-123 dataset**, we tested two alternatives:

- **Own normalization:** compute normalization statistics from the *newly selected seed-123 demonstrations*.
- **Original normalization:** reuse the normalization statistics from the *original seed-42 five-demonstration dataset*, rather than recomputing them from seed 123.

“Original” therefore means **our first experiment's reference statistics**—not unnormalized data, and not necessarily the official paper's normalization.

This matters because, with very few demonstrations, different sampled trajectories can have quite different observed ranges. The resulting scaling changes what the model sees during training and can affect action generation. The normalization comparison is informative, but should not be treated as a fully isolated causal test unless all other settings and evaluation transformations are verified identical.

### BC ablation results

All success rates below are from **200 evaluation episodes**.

| Dataset / configuration | Optimizer updates | Success |
|---|---:|---:|
| 5 demos, seed 42 (initial baseline) | 21,000 | **46.0%** |
| 5 demos, seed 123, own normalization | 21,000 | **12.5%** |
| 5 demos, seed 123, original seed-42 normalization | 21,000 | **28.0%** |
| 20 demos, nested seed 42 | **21,000** | **88.5% (177/200)** |
| 20 demos, nested seed 42 | **~87,000** | **85.5%** |

#### Experiment A — Change demonstration selection

**Question:** Does the particular set of five expert trajectories matter?

We changed the selection seed from 42 to 123 while retaining the five-demo budget. Success fell from **46.0% to 12.5%** in the run using its own normalization. This suggests **demonstration selection is an important source of variability**. It does not isolate selection perfectly because normalization also differed.

#### Experiment B — Reuse the initial normalization

**Question:** Is some of the seed-123 performance gap related to normalization rather than only the sampled trajectories?

With the seed-123 demonstrations, reusing the seed-42 reference statistics yielded **28.0%** instead of **12.5%**. The improvement suggests that normalization choices matter in this low-data regime, though the result does not by itself explain the full difference from the initial 46.0% baseline.

#### Experiment C — Increase the demonstration count

**Question:** Does BC improve substantially with more expert data?

We constructed a **nested 20-demonstration dataset**: the original seed-42 five demonstrations plus 15 additional trajectories. It contains **1,864 transitions** and **1,804 four-step sequences**. At 3,000 epochs, the larger dataset requires roughly **87,000 optimizer updates**, versus **21,000** for five demonstrations.

This first 20-demo model achieved **85.5%** success. However, it changed **both data quantity and training-update count**, so the improvement could not be attributed to more demonstrations alone.

#### Experiment D — Match the optimizer-update budget

**Question:** Is the 20-demo improvement simply because the model received more gradient updates?

We trained the nested 20-demo dataset for **21,000 optimizer updates**, matching the five-demo baseline rather than matching epochs. It achieved **88.5% (177/200)** success.

At the matched update count, the difference between five and 20 demonstrations was **42.5 percentage points** (46.0% → 88.5%). This provides stronger evidence that the larger dataset is helpful, **subject to verifying the remaining configuration details**.

The 20-demo model also scored **88.5% at 21k** versus **85.5% at ~87k** updates. That 3-point difference over 200 episodes is not enough to conclude that longer training harms performance or that the model has converged.

**Relevant scripts:** `scripts/select_lift_20_nested.py`, `scripts/train_dppo_bc_matched.py`, and `scripts/evaluate_dppo_compare.py`.

## 4. What remains uncertain

The experiments show that small-data BC is sensitive to dataset and preprocessing choices, but several questions remain:

- **Training convergence:** We have final success rates, but not yet sufficient training/validation and gradient diagnostics to determine whether BC optimization has converged.
- **Unspecified POSTBC implementation details:** We aim to reproduce the paper exactly. Where the publication does not give sufficient low-level detail and author code is unavailable to us, our choices are **best-effort reconstructions**, not intentional simplifications. In particular, the four-hidden-layer Gaussian ensemble implementation must be checked against any newly available authoritative specification. We cannot currently claim bit-for-bit or architecture-exact equivalence.
- **Known CPU-driven PPO protocol changes:** We used 20 parallel environments and a 2.4-million-transition budget rather than the full reference training setup. These are documented resource adaptations, not choices to alter the POSTBC algorithm.
- **Unverified evaluation details:** Environment versions, action execution, normalization, and **environment-step counting** need to be checked against the published experiments.
- **Statistical confidence:** Most comparisons use one training seed; evaluation across 200 episodes does not replace independent training-seed repetitions.
- **Paper comparison:** The published BC/POSTBC pretraining results are higher than our initial five-demo results. We should not attribute the discrepancy to one cause without controlled tests.

## 5. Next research steps

**Priority 1 — BC convergence diagnostics.** Extend training to log loss against **optimizer updates**, held-out validation loss (with a trajectory-level split), global and per-layer gradient norms, learning rate, and checkpoint success. These measurements will help distinguish undertraining, instability, and overfitting. Gradient plots alone do not prove convergence.

**Priority 2 — DSRL reproduction.** Inspect the public DSRL implementation and reproduce its Lift protocol where computationally feasible. Compare BC- and POSTBC-initialized policies using learning curves and environment interactions to reach a target success rate (provisionally **75%**). **DSRL has not yet been implemented in this project.**

**Priority 3 — Matched and multi-seed comparisons.** Verify evaluation preprocessing and action-step conventions, then repeat key runs across multiple demonstration selections and training seeds.

## 6. Setup and repository structure

Tested on CPU-only RenkuLab with **Python 3.9**, **MuJoCo 3.2.6**, **Robosuite 1.5.1**, **Robomimic 0.5.0**, and **PyTorch 2.8.0 (CPU)**.

```bash
python -m pip install torch==2.8.0+cpu torchvision==0.23.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On headless systems, `opencv-python-headless` may be required. Basic environment checks:

```bash
python scripts/smoke_test_lift.py
python scripts/smoke_test_robomimic_lift.py
```

| Path | Contents |
|---|---|
| `scripts/` | Dataset conversion, BC/POSTBC training, evaluation, PPO utilities |
| `configs/` | Lift metadata, demonstration selection, fine-tuning configuration |
| `results/postbc_lift_pretraining.md` | More detailed experiment notes |
| `results/pretraining/`, `results/finetuning_overnight/` | Selected evaluation CSV/JSON results |
| `requirements.txt`, `environment.yml` | Dependencies |
| `external/dppo/` | Local upstream DPPO checkout (not committed) |

### Reproduction fidelity and evidence

Our scientific objective is **exact replication of the published method and protocol wherever the paper specifies them**. We distinguish three categories rather than describing the whole implementation as an “approximation”:

1. **Paper-specified choices:** Implement these as written and verify them in code and configuration.
2. **Underspecified choices:** Record our implementation and its rationale; do not assert that it matches the authors’ unpublished code. We have not been able to verify the authors’ original POSTBC implementation against our reconstruction.
3. **Known resource adaptations:** Clearly label CPU-driven changes to the PPO experimental protocol and avoid presenting those runs as an exact reproduction of the full reported experiment.

The clean collaboration branch intentionally **excludes raw datasets, model checkpoints, generated videos, logs, and local system dependencies**. The earlier `setup/robomimic-lift` branch retains historical research artifacts in Git history. Teammates will need to obtain the Robomimic dataset and generate or separately obtain checkpoints before reproducing evaluations.

**Scope:** All reported performance is from our CPU-adapted reproduction. Distinguish completed measurements from hypotheses, and avoid interpreting single-seed differences as universal BC-versus-POSTBC conclusions.
