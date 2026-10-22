# rl_reproducibility_project_post_bc

Reproduction of **Posterior Behavioral Cloning (PostBC)** (Wagenmaker et al.) for the Reinforcement Learning course at the University of Zurich (UZH), HS 2026.

**Paper:** [Posterior Behavioral Cloning: Pretraining BC Policies for Efficient RL Finetuning](https://arxiv.org/abs/2512.16911)

This project investigates whether PostBC provides a better initialization for reinforcement learning fine-tuning than standard Behavioral Cloning (BC).

Our primary experiment uses the **Robomimic Lift** task with diffusion policies and PPO fine-tuning, based on the official Diffusion Policy Policy Optimization (DPPO) implementation.

## 1. Environment and installation

The environment has been tested on CPU-only RenkuLab with:

| Dependency | Version |
|---|---|
| Python | 3.9 |
| MuJoCo | 3.2.6 |
| Robosuite | 1.5.1 |
| Robomimic | 0.5.0 |
| PyTorch | 2.8.0+cpu |
| OpenCV Headless | 4.11.0.86 |

The RenkuLab instance provides approximately 2 CPU cores, 10 GB RAM and 15 GB persistent storage.

### Installation

Install CPU-only PyTorch:

```bash
python -m pip install \
  torch==2.8.0+cpu \
  torchvision==0.23.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu
```

Install the robotics dependencies:

```bash
python -m pip install -r requirements.txt
```

**Note:** Robosuite declares `opencv-python` as a dependency. On headless RenkuLab, the regular OpenCV package may need to be replaced with `opencv-python-headless`.

### Smoke tests

From the repository root:

```bash
python scripts/smoke_test_lift.py
python scripts/smoke_test_robomimic_lift.py
```

Both tests should run without requiring a display or GPU.

## 2. Dataset preparation

We use the **Robomimic Lift Multi-Human low-dimensional dataset (v1.5)**.

Following the paper's Lift demonstration budget, we select five expert demonstrations using seed 42.

| Demonstration | Trajectory length |
|---|---:|
| `demo_26` | 47 |
| `demo_129` | 79 |
| `demo_131` | 74 |
| `demo_195` | 89 |
| `demo_229` | 125 |
| **Total** | **414** |

The processed data contains:

- 414 state-action transitions
- 19-dimensional observations
- 7-dimensional actions
- Action horizon of 4
- Observation conditioning horizon of 1

Relevant files:

```text
configs/lift/demo_selection.json
configs/lift/env_meta_v15.json
data/lift/mh/lift_5_demos.hdf5
data/dppo/robomimic/lift/train.npz
data/dppo/robomimic/lift/normalization.npz
```

Large datasets and generated training artifacts are not intended to be committed to Git.

## 3. Behavioral Cloning pretraining

The baseline is a diffusion-based Behavioral Cloning policy trained on the selected five demonstrations.

The configuration follows the paper's Robomimic Lift pretraining setup:

| Parameter | Value |
|---|---:|
| Network | Diffusion MLP |
| Hidden dimension | 512 |
| Hidden layers | 3 |
| Action horizon | 4 |
| Diffusion denoising steps | 100 |
| BC training epochs | 3,000 |
| Seed | 42 |

Training script:

```text
scripts/train_dppo_bc.py
```

Generated checkpoints:

```text
outputs/dppo_bc/lift_100steps/bc_checkpoint.pt
outputs/dppo_bc/lift_100steps/bc_ema_eval.pt
```

The EMA policy is used for evaluation and initialization of PPO fine-tuning.

## 4. Posterior Behavioral Cloning pretraining

PostBC aims to improve the policy initialization by incorporating uncertainty from an ensemble of behavioral cloning models.

Our implementation consists of two stages.

### Stage A: Bootstrap ensemble

We train an ensemble of Gaussian MLP policies using whole-trajectory bootstrap resampling and Gaussian negative log-likelihood.

| Parameter | Value |
|---|---:|
| Ensemble members | 100 |
| Training epochs per member | 3,000 |
| Bootstrap unit | Complete demonstration trajectory |
| Training objective | Gaussian negative log-likelihood |

Training script:

```text
scripts/train_postbc_ensemble.py
```

Output:

```text
outputs/postbc/ensemble_full_100x3000/
```

**Implementation note:** The ensemble uses a four-hidden-layer Gaussian MLP implementation. This is an architectural approximation and should not be described as an exact reproduction of every ensemble detail in the paper.

### Stage B: PostBC diffusion policy

We train a diffusion policy using the ensemble-based perturbation mechanism.

| Parameter | Value |
|---|---:|
| Ensemble members | 100 |
| Perturbation coefficient α | 0.5 |
| Diffusion denoising steps | 100 |
| Training epochs | 3,000 |

Training script:

```text
scripts/train_dppo_postbc.py
```

Output checkpoint:

```text
outputs/postbc/lift_full_100x3000/postbc_checkpoint.pt
```

## 5. Pretraining evaluation

We evaluated both pretrained policies on **200 Robomimic Lift episodes**, using matched evaluation seeds and the environment's official task-success detector.

| Method | Successful episodes | Success rate |
|---|---:|---:|
| BC | 92 / 200 | 46.0% |
| PostBC | 79 / 200 | 39.5% |

Evaluation script:

```text
scripts/evaluate_dppo_compare.py
```

Results:

```text
results/pretraining/lift/
results/postbc_lift_pretraining.md
```

These results are from one pretraining seed and do not establish whether PostBC will outperform BC after reinforcement learning fine-tuning. The primary comparison is the downstream PPO learning curve.

## 6. PPO fine-tuning with DPPO

For reinforcement learning fine-tuning, we use the official DPPO implementation.

**Official DPPO repository:** https://github.com/irom-princeton/dppo

Pinned DPPO commit:

```text
cc7234ad7ff39a8f32de3af903606723a16f0648
```

The external DPPO implementation is maintained separately under:

```text
external/dppo/
```

This directory is excluded from Git tracking in our project.

### PPO initialization

We converted the pretrained BC and PostBC diffusion weights into the checkpoint format expected by DPPO.

```text
outputs/rl_initialization/bc_pretrained.pt
outputs/rl_initialization/postbc_pretrained.pt
```

Both initializations successfully passed CPU checkpoint-loading and short PPO training smoke tests.

### Fine-tuning configuration

The official DPPO Lift configuration uses 50 parallel environments. Since our RenkuLab instance is CPU-only and memory-constrained, we benchmarked smaller environment counts.

Our selected configuration is recorded in:

```text
configs/finetuning/lift_cpu_20envs.yaml
```

| Parameter | Planned value |
|---|---:|
| Parallel environments | 20 |
| Rollout decisions per environment | 300 |
| Action steps per decision | 4 |
| PPO update epochs | 10 |
| PPO minibatch size | 6,000 |
| Critic warmup iterations | 2 |
| Total diffusion denoising steps | 100 |
| Fine-tuned denoising steps | 10 |
| Target environment steps | 15,000,000 |
| Device | CPU |
| Initial seed | 42 |

The 100 total / 10 fine-tuned denoising-step setting is an adaptation intended to retain the 100-step pretrained diffusion process. It should not be interpreted as a separately verified fine-tuning setting from the PostBC paper.

At 20 parallel environments, each PPO iteration corresponds to 24,000 environment transitions, so 625 iterations would reach 15 million steps.

**Status:** The full-scale training runner and reliable checkpoint resumption are not yet implemented. The 20-environment configuration is planned, not yet benchmarked.

## 7. CPU parallel-environment benchmarks

We benchmarked the official PPO training loop on RenkuLab using different numbers of parallel Robomimic environments.

Each benchmark used three PPO iterations, 300 rollout decisions per environment, 10 PPO update epochs, and CPU execution.

| Environments | Total environment steps | Wall-clock time | Overall throughput |
|---|---:|---:|---:|
| 1 | 3,600 | 79.3 s | 45.4 steps/s |
| 2 | 7,200 | 103.6 s | 69.5 steps/s |
| 4 | 14,400 | 125.2 s | 115.0 steps/s |
| 8 | 28,800 | 187.1 s | 153.9 steps/s |
| 16 | 57,600 | 331.6 s | 173.7 steps/s |
| 25 | 90,000 | 496.1 s | 181.4 steps/s |

The 32-environment benchmark crashed. The 25-environment benchmark completed but triggered a RenkuLab resource warning above 90%.

We selected **20 environments as a compromise between throughput and resource headroom**. Its actual throughput and long-run memory stability still need to be measured.

The benchmarks are short-run measurements, not guarantees of sustained performance. They also use a different environment count and minibatch configuration from the official DPPO reference.

## 8. PPO pilot experiment

Before committing to full-scale fine-tuning, we conducted a short PPO pilot with W&B logging.

The pilot used:

- One parallel environment
- 75 rollout decisions per environment
- Two PPO update epochs
- 20 training iterations
- Matched evaluation seeds
- 20 evaluation episodes per checkpoint

Training wrapper:

```text
run_lift_ppo_wandb.py
```

Evaluation script:

```text
scripts/evaluate_dppo_finetuned.py
```

### Pilot results

| Environment steps | BC success | PostBC success |
|---|---:|---:|
| 300 | 45% | 45% |
| 1,800 | 55% | 50% |
| 3,300 | 60% | 30% |
| 4,800 | 60% | 30% |
| 6,000 | 45% | 45% |

Results:

```text
results/finetuning_pilot/lift/
```

W&B runs:

- [BC PPO pilot](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift/runs/grvr155j)
- [PostBC PPO pilot](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift/runs/iintckw9)

**Important:** The pilot is a functionality test, not a reproduction of the paper's main learning curves. It covers only 6,000 environment steps, uses one training seed, and evaluates only 20 episodes per checkpoint.

## BC → PPO fine-tuning: 2.4M-step experiment

We completed a longer DPPO reinforcement learning fine-tuning experiment initialized from the standard BC-pretrained diffusion policy.

### Training configuration

| Parameter | Value |
|---|---:|
| Task | Robomimic Lift |
| Initialization | Standard BC |
| Training seed | 42 |
| Parallel environments | 20 |
| Rollout decisions per environment | 300 |
| Action steps per decision | 4 |
| PPO iterations | 100 |
| Total environment steps | 2,400,000 |
| PPO update epochs | 10 |
| PPO minibatch size | 6,000 |
| Critic warmup iterations | 2 |
| Diffusion denoising steps | 100 |
| Fine-tuned denoising steps | 10 |
| Hardware | CPU-only RenkuLab |

The experiment used the official DPPO PPO training implementation, with CPU-adapted environment parallelism and a learning-rate schedule spanning 100 iterations.

### Evaluation results

We evaluated saved checkpoints on 100 Robomimic Lift episodes using evaluation seeds 42–141.

| Environment steps | PPO checkpoint | Success rate | Mean reward |
|---|---|---:|---:|
| 24,000 | `state_0.pt` | 52% | 64.27 |
| 624,000 | `state_25.pt` | 58% | 71.84 |
| 1,224,000 | `state_50.pt` | 71% | 100.50 |
| 1,824,000 | `state_75.pt` | 88% | 151.18 |
| 2,400,000 | `state_99.pt` | 99% | 193.39 |

The final policy successfully completed 99 out of 100 evaluation episodes.

**Important:** The initial 200-episode pretrained BC evaluation achieved 46% success. The results above use 100 evaluation episodes, so a strictly matched baseline comparison requires evaluating the pretrained policy on the same 100 seeds.

### Files

Training checkpoints:

```text
outputs/rl_overnight/bc_20envs/checkpoint/
```

Evaluation results:

```text
results/finetuning_overnight/lift/bc/
```

W&B logging script:

```text
scripts/log_finetuning_curve_wandb.py
```

The W&B learning curve uses environment steps on the X-axis and evaluation success percentage on the Y-axis.

### Interpretation

Standard BC followed by DPPO fine-tuning reached 99% success within 2.4 million environment steps in this experiment.

This establishes a baseline for comparing the sample efficiency of PostBC initialization.

It does not yet establish whether PostBC is better or worse, and the result represents one training seed rather than a multi-seed reproduction of the paper.

## Next experiment: PostBC → PPO fine-tuning

We will repeat the same 2.4-million-step PPO experiment starting from the PostBC-pretrained diffusion checkpoint.

The following settings will remain identical:

- Training seed and PPO hyperparameters
- Number of parallel environments
- Training duration and checkpoint intervals
- Evaluation episode count and seeds
- Success-rate calculation

The primary comparison will be success rate as a function of environment steps. We will also compare the number of steps required to reach specific success thresholds and the area under the learning curve.

The 2.4-million-step budget is a shortened, CPU-adapted comparison. It is not presented as an exact reproduction of the paper's full experimental protocol.

## 9. Full-scale experiment plan

The next experiment will compare BC and PostBC fine-tuning using the same PPO configuration, evaluation procedure, environment-step budget and random seeds.

Planned work:

1. Implement resumable PPO training with restoration of model, optimizer, scheduler and training-progress state.
2. Integrate W&B logging and periodic evaluation throughout training.
3. Validate the 20-environment configuration for memory stability.
4. Train BC and PostBC toward approximately 15 million environment steps.
5. Generate learning curves showing task success against environment steps.
6. Extend to multiple independent seeds as compute resources permit.
7. Compare results against the paper, explicitly documenting differences in hardware, environment count, architecture and training settings.

The final objective is a scientifically interpretable comparison of **BC versus PostBC as an initialization for reinforcement learning fine-tuning**, rather than simply comparing pretrained success rates.

## 10. Reproducibility notes

Several differences from the original experimental setup must be considered when interpreting results:

- Training is performed on a CPU-only RenkuLab instance rather than GPU hardware.
- The number of parallel PPO environments is reduced from the official DPPO reference configuration from 50 to 20.
- The ensemble architecture is an approximation.
- The pretrained diffusion policies use 100 denoising steps; the matching PPO fine-tuning setting is an implementation adaptation.
- The initial experiments use seed 42 rather than the full multi-seed evaluation.
- Short PPO pilot results are not statistically sufficient to establish comparative performance.

All reported measurements should distinguish **completed experiments**, **pilot results**, **benchmarks**, and **planned experiments**.
---

## BC vs. PostBC: DPPO Reinforcement Learning Fine-Tuning

### Experiment overview

We fine-tuned two diffusion policies on the Robomimic Lift task using the official DPPO PPO implementation:

1. **BC → PPO:** Standard behavioral cloning pretrained policy.
2. **PostBC → PPO:** Posterior behavioral cloning pretrained policy.

Both experiments used the same PPO configuration, training seed, environment interaction budget, checkpoint intervals, and evaluation seeds. The only intended difference was the pretrained policy initialization.

This is a CPU-adapted, single-seed reproduction experiment, not an exact replication of the paper's full experimental protocol.

### Fine-tuning configuration

| Parameter | Value |
|---|---|
| Environment | Robomimic Lift |
| Training seed | 42 |
| Parallel environments | 20 |
| PPO iterations | 100 |
| Rollout decisions per environment per iteration | 300 |
| Environment steps per decision | 4 |
| Total environment steps | 2,400,000 |
| PPO update epochs | 10 |
| PPO minibatch size | 6,000 |
| Critic warmup iterations | 2 |
| Diffusion denoising steps | 100 |
| Fine-tuned denoising steps | 10 |
| Actor learning rate | 1e-4 |
| Critic learning rate | 1e-3 |
| Learning-rate scheduler cycle | 100 iterations |
| Scheduler warmup | 10 iterations |
| Hardware | CPU-only RenkuLab |

Checkpoints were saved at PPO iterations 0, 25, 50, 75, and 99.

### Evaluation results

Each checkpoint was evaluated over 100 episodes with seeds 42–141.

| Environment steps | BC success | PostBC success | BC mean reward | PostBC mean reward |
|---:|---:|---:|---:|---:|
| 24,000 | 52% | 39% | 64.27 | 11.09 |
| 624,000 | 58% | 45% | 71.84 | 15.68 |
| 1,224,000 | 71% | 44% | 100.50 | 26.59 |
| 1,824,000 | 88% | 57% | 151.18 | 54.81 |
| 2,400,000 | **99%** | **69%** | **193.39** | **109.36** |

Standard BC achieved higher success rates at all five measured checkpoints.

At 2.4 million environment steps, BC reached 99% success, while PostBC reached 69%.

### Weights & Biases

The fine-tuning learning curves are logged to the following project:

[W&B: PostBC Robomimic Lift](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift)

PostBC fine-tuning run:

[PostBC → PPO](https://wandb.ai/martin-soldani-the-university-of-sydney/postbc-robomimic-lift/runs/jaf4wukn)

The W&B curves log:

- `eval/env_steps`: cumulative environment transitions
- `eval/success_percent`: evaluation success rate
- `eval/mean_reward`: mean evaluation reward

To upload the results again:

```bash
python scripts/log_finetuning_curve_wandb.py \
  --method bc \
  --results-dir results/finetuning_overnight/lift/bc

python scripts/log_finetuning_curve_wandb.py \
  --method postbc \
  --results-dir results/finetuning_overnight/lift/postbc

---

## Research Update — 22 October 2026

### Current experimental status

We have implemented and evaluated diffusion BC and POSTBC pretraining
on Robomimic Lift, followed by PPO finetuning using DPPO.

**Completed PPO finetuning comparison (2.4 million environment steps):**

| Method | Initial success | Final success |
|---|---:|---:|
| BC | 46.0% | 99% |
| POSTBC | 39.5% | 69% |

The final PPO evaluation used 100 episodes per method. The initial
pretraining evaluations used 200 episodes, so these are not identical
evaluation protocols.

### Additional BC pretraining investigations

| Dataset | Optimizer updates | Success rate |
|---|---:|---:|
| 5 demonstrations, seed 42 | 21,000 | 46.0% |
| 5 demonstrations, seed 123 | 21,000 | 12.5% |
| 5 demonstrations, seed 123, original normalization | 21,000 | 28.0% |
| 20 demonstrations, nested seed 42 | ~87,000 | 85.5% |
| 20 demonstrations, nested seed 42 | 21,000 | 88.5% |

All listed BC evaluations used 200 episodes.

These experiments suggest that demonstration selection, dataset size,
and normalization can substantially affect pretrained performance.

The matched-update comparison indicates that the improvement from
five to twenty demonstrations cannot be explained solely by the
larger number of optimizer updates in the original 20-demo run.

See `results/postbc_lift_pretraining.md` for additional details.

### Current limitations

- Our results differ substantially from the published POSTBC results.
- The experiments do not yet establish whether BC training has converged.
- The POSTBC ensemble architecture is an implementation approximation.
- Existing PPO comparisons use one training seed.
- Environment-step counting, evaluation conventions, and implementation
  differences require further verification.

### Next research priorities

**1. BC convergence diagnostics**

Extend pretraining logs to include training and validation loss,
global and per-layer gradient norms, gradient distributions,
learning rates, and periodic checkpoint evaluations.

Use these diagnostics to investigate convergence, optimization
stability, and possible overfitting.

**2. DSRL reproduction**

Investigate the public DSRL implementation and reproduce its
Robomimic Lift training and evaluation protocol where feasible.

Compare BC and POSTBC initialization, with particular attention
to success rates, learning curves, and environment steps needed
to reach 75% success.

The DSRL implementation has not yet been completed.

**3. Reproducibility and collaboration**

Prepare a clean team branch containing essential source code,
configurations, documentation, and installation instructions.

Preserve exploratory experiments and historical outputs separately.
