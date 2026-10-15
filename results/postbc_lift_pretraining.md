# PostBC Reproduction — Robomimic Lift

## Status

**Completed for one pretraining seed (42):**
- Selected 5 Robomimic Lift Multi-Human demonstrations.
- Trained standard diffusion BC for 3,000 epochs.
- Trained the full PostBC ensemble: 100 members, 3,000 epochs each.
- Trained the full PostBC diffusion policy for 3,000 epochs.
- Evaluated BC and full PostBC over 200 episodes each, using seeds 42–241.
- Used Robomimic's built-in task-success detector.

**Not yet completed:**
- DPPO reinforcement-learning fine-tuning.
- Evaluation of RL sample efficiency.
- Five independent pretraining and fine-tuning seeds.
- Verification of all architectural details against the authors' implementation.

This is a completed single-seed pretraining comparison, not yet
a full reproduction of the paper's RL fine-tuning results.

## Experimental setup

Paper: *Posterior Behavioral Cloning: Pretraining BC Policies for Efficient RL Finetuning*

Environment: Robomimic Panda Lift, low-dimensional observations.

Dataset: 5 Multi-Human demonstration trajectories, selected using seed 42.

DPPO dependency commit:
`cc7234ad7ff39a8f32de3af903606723a16f0648`

| Parameter | Paper DPPO Lift | Our full experiment |
|---|---:|---:|
| Demonstration trajectories | 5 | 5 |
| Action chunk length | 4 | 4 |
| Diffusion denoising steps | 100 | 100 |
| Diffusion training epochs | 3,000 | 3,000 |
| PostBC ensemble members | 100 | 100 |
| Ensemble epochs per member | 3,000 | 3,000 |
| Posterior noise coefficient | 0.5 | 0.5 |

The ensemble is trained using whole-trajectory bootstrap resampling.
It predicts Gaussian action distributions and estimates covariance
from the ensemble's predicted action means.

The covariance is computed over 28-dimensional action chunks
(4 timesteps × 7 action dimensions). Posterior noise is sampled
from the empirical ensemble covariance and added to demonstration
actions before diffusion training.

The Gaussian ensemble architecture and some implementation details
remain approximations that have not been verified against the
authors' original code.

## Training results

| Metric | Standard BC | Full PostBC |
|---|---:|---:|
| Diffusion training epochs | 3,000 | 3,000 |
| Final training loss | 0.10205 | 0.10639 |
| Ensemble size | N/A | 100 |
| Ensemble epochs per member | N/A | 3,000 |

The training losses are not directly comparable because PostBC
uses posterior-perturbed demonstration actions.

### Checkpoint locations

Standard BC:
`outputs/dppo_bc/lift_100steps/bc_checkpoint.pt`

BC EMA evaluation weights:
`outputs/dppo_bc/lift_100steps/bc_ema_eval.pt`

Full PostBC:
`outputs/postbc/lift_full_100x3000/postbc_checkpoint.pt`

Full ensemble:
`outputs/postbc/ensemble_full_100x3000/member_000.pt`
through `member_099.pt`.

Model checkpoints are stored locally and are not intended
to be committed to GitHub.

## Pretrained-policy evaluation

Both policies were evaluated using:
- 200 episodes per policy.
- Identical episode seed identifiers, 42–241.
- A 300-environment-step horizon.
- Four actions per predicted action chunk.
- 100 diffusion denoising steps.
- Robomimic's built-in `is_success()["task"]` detector.
- Success defined as reaching the task-success condition
  at least once during the episode.

The 300-step horizon matches the official DPPO Lift
fine-tuning configuration.

### Main results

| Metric | Standard BC | Full PostBC |
|---|---:|---:|
| Successful episodes | 92 / 200 | 79 / 200 |
| Success rate | 46.0% | 39.5% |
| Mean cumulative reward | 56.51 | 12.29 |

PostBC minus BC success-rate difference:
**-6.5 percentage points**.

### Paired episode outcomes

| Outcome | Episodes |
|---|---:|
| Both succeeded | 64 |
| BC only succeeded | 28 |
| PostBC only succeeded | 15 |
| Neither succeeded | 93 |
| Total | 200 |

An exact two-sided McNemar test on the 43 discordant
outcomes gives approximately p = 0.066.

This is not conventionally statistically significant at
the 0.05 level. More importantly, these 200 evaluation
episodes do not replace independent training seeds.

BC performed better in this pretrained-policy evaluation.
The results do not establish whether BC or PostBC is more
sample-efficient during subsequent reinforcement learning.

### Evaluation files

Standard BC:
`results/pretraining/lift/bc/evaluation_200episodes.csv`

Full PostBC:
`results/pretraining/lift/postbc_full_100x3000/evaluation_200episodes.csv`

Each experiment also has an `evaluation_metadata.json` file.

## Historical reduced-compute prototype

Before training the full ensemble, we tested a smaller
PostBC prototype:

- 10 ensemble members.
- 500 training epochs per member.
- 3,000 diffusion training epochs.
- 20 preliminary evaluation episodes.

The prototype achieved 10/20 successes (50%).
Standard BC achieved 11/20 successes (55%) in the
corresponding preliminary evaluation.

These preliminary evaluations used a reward-based
success proxy and are superseded by the 200-episode
built-in-success-detector evaluations above.

The prototype is retained only as development history,
not as the main experimental result.

## Limitations

1. Only one independent pretraining seed has been completed.
2. The ensemble architecture is not confirmed to be identical
   to the paper authors' implementation.
3. The covariance implementation uses predicted action-chunk
   means; exact agreement with the paper's implementation
   remains to be established.
4. DPPO RL fine-tuning has not yet been performed.
5. No RL success-versus-environment-interactions curves
   are available.
6. Evaluation seed identifiers are paired, but full
   equivalence of simulator initial states and stochastic
   sampling across policies has not been established.
7. Experiments were performed in a CPU-only RenkuLab
   environment with limited compute and storage.

## Next steps

1. Inspect the official DPPO fine-tuning implementation.
2. Adapt the 100-denoising-step pretrained checkpoints
   for a controlled BC-versus-PostBC RL comparison.
3. Establish a feasible CPU-only fine-tuning configuration.
4. Run matched fine-tuning experiments with equal
   environment-interaction budgets.
5. Evaluate success-rate learning curves.
6. Repeat experiments with independent training seeds
   when computationally feasible.
7. Document deviations from the paper and avoid claiming
   exact reproduction where implementations differ.

## Reproducibility

Git branch: `setup/robomimic-lift`

DPPO commit:
`cc7234ad7ff39a8f32de3af903606723a16f0648`

Execution environment: CPU-only RenkuLab.

The repository should track scripts, configurations,
evaluation CSVs, metadata, and this report.

Large model checkpoints, bootstrap datasets, and generated
training artifacts should remain outside normal Git commits.
