# PostBC Reproduction — Robomimic Lift

## Status

Completed: Initial BC and PostBC pretraining and preliminary evaluation.

Not yet completed:
- Full paper-specified PostBC ensemble: 100 members trained for 3,000 epochs each.
- DPPO reinforcement-learning fine-tuning.
- Evaluation across five independent pretraining seeds.
- Full paper-scale evaluation (200 rollouts per evaluation).

**These results are a reduced-compute prototype, NOT a full
reproduction of the paper's DPPO Lift experiment.**

## Experimental setup

Paper: Posterior Behavioral Cloning
Experiment: Robomimic Lift, DPPO configuration
Dataset: 5 Multi-Human demonstration trajectories
Action chunk length: 4
Diffusion denoising steps: 100
Diffusion policy training: 3,000 epochs
PostBC posterior noise coefficient: 0.5

### Ensemble comparison

| Parameter | Paper (DPPO Lift) | Current prototype |
|---|---:|---:|
| Ensemble members | 100 | 10 |
| Ensemble training epochs per member | 3,000 | 500 |
| Diffusion BC epochs | 3,000 | 3,000 |
| Demonstration trajectories | 5 | 5 |
| Posterior noise coefficient | 0.5 | 0.5 |

The current ensemble uses trajectory-level bootstrap sampling.
The covariance is estimated from the ensemble's predicted action
means over 28-dimensional action chunks.

The Gaussian ensemble architecture is an implementation
approximation and has not yet been verified as an exact match
to the authors' implementation.

## Preliminary pretrained-policy evaluation

20 rollout seeds: 42 through 61.

| Metric | Standard BC | PostBC prototype |
|---|---:|---:|
| Final diffusion training loss | 0.10205 | 0.12023 |
| Successful episodes | 11 / 20 | 10 / 20 |
| Success rate | 55% | 50% |
| Mean cumulative reward | 88.85 | 61.70 |

The two training losses are not directly comparable because
PostBC trains on perturbed demonstration actions.

Success was measured using the evaluation script's reward >= 1
proxy. This still needs verification against Robomimic's built-in
success detector.

These results are descriptive only. Twenty episodes are
insufficient for a reliable statistical comparison.

The paper's primary claim concerns RL fine-tuning sample
efficiency, which has NOT yet been evaluated.

## Required next steps

1. Preserve the current prototype as a computational baseline.
2. Implement and validate DPPO RL fine-tuning for BC and PostBC.
3. Compare success-rate learning curves against environment steps.
4. Train the full 100-member PostBC ensemble for 3,000 epochs
   per member, using the paper's DPPO Lift configuration.
5. Repeat pretraining and fine-tuning over five independent seeds.
6. Evaluate using Robomimic's built-in success detector and
   the paper's 200-rollout evaluation protocol.
7. Document all remaining implementation deviations.

## Reproducibility notes

DPPO dependency pinned to:
cc7234ad7ff39a8f32de3af903606723a16f0648

Current experiments were performed on a CPU-only RenkuLab
environment.

The full 100 x 3,000 ensemble remains REQUIRED for our
planned paper-faithful reproduction, but is not required
for testing the reduced-compute implementation.
