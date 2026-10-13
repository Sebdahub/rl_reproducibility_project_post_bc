# PostBC Reproduction – Core Setup Proposal

Oct 12, 2026 · @Sebastian

## Summary

We test two of the paper's claims on one Robomimic task (Lift - Pick up a cube and lift it). We compare PostBC against standard BC and use DSRL as the finetuning method.

We choose DSRL because it is the simplest finetuning method to get running: its code is public, and the paper's authors used it unmodified on Robomimic. We start with the simplest possible setup and only add complexity once it works.

## The two claims

|  | Claim 1: better finetuning | Claim 2: no loss before finetuning |
| --- | --- | --- |
| Statement | PostBC pretraining leads to better RL finetuning than BC pretraining | The PostBC policy performs no worse than BC before any finetuning |
| Paper evidence (Lift) | Figure 3 (DSRL): modest gains over BC; PostBC needs roughly 2× fewer environment steps to reach 75 % success | Table 2: BC 71.0 ± 0.5 %, PostBC 69.7 ± 1.5 % |
| Our test | Learning curves during DSRL finetuning, PostBC vs. BC; main measure: environment steps until 75 % success (proposal, see Protocol) | Success rate of the pretrained policies, PostBC vs. BC |
| Supported if | PostBC reaches 75 % in clearly fewer steps than BC, beyond the seed-to-seed noise | The lower end of the 95 % interval for the gap (PostBC − BC) stays above a margin we fix in advance, e.g. −5 points |
| Extra cost | The main experiment | Almost none: 200 evaluation rollouts per pretrained policy |

We compare our methods with each other, not with the paper's absolute numbers, because our implementation and budget differ. We do report how our result compares to the paper's roughly 2× sample-efficiency gain.

Statistical power: under DSRL, the paper's Lift gain is modest; the clear advantage shows up on Square. With 3 seeds on Lift, our result may well be inconclusive. We chose Lift in advance for simplicity and cost, before seeing any of our own results, and we will report the outcome either way.

Table 2 most likely uses the DSRL pretraining configuration (5 demos, action chunks of 4), which is also our configuration. So for Claim 2 our numbers are directly comparable to Table 2.

## Setup

All values follow the paper's DSRL configuration for Lift (Tables 5–7).

| Component | Choice | Source / status |
| --- | --- | --- |
| Environment | Robomimic Lift, state-based observations | Public: robomimic installs via pip. Open: does it run headless on RenkuLab? DPPO expects Python 3.8 and a separate MuJoCo install |
| Data | 5 demos, randomly drawn from the Multi-Human Lift dataset; the same 5 for every method and seed | Public: robomimic's download script provides multi-human Lift (300 demos, state-based). May need converting into DPPO's preprocessed format |
| Policy | Diffusion policy, MLP with 3 layers × 512, 100 denoising steps in training and 8 at inference, action chunks of 4, 3000 epochs | Public: the DSRL repository (ajwagen/dsrl) uses the diffusion policy implementation from the DPPO codebase (irom-princeton/dppo), which has Robomimic Lift pretraining configs. We use only DPPO's pretraining part, not its RL algorithm |
| PostBC ensemble | K = 100 MLPs, same size, trajectory-level bootstrap, 10000 epochs; full covariance matrix (as in the paper's DSRL runs) | We implement it (Algorithm 1) |
| PostBC training | Add noise α·w with w \~ N(0, cov(s)) to target actions, α = 1 | We implement it (Algorithm 2), as a change to DPPO's pretraining loop |
| Finetuning | DSRL (SAC variant): RL over the diffusion policy's latent noise, about 4 × 10⁵ environment steps on Lift; actor and critic 3 layers × 2048, 20 gradient steps per update, 4 parallel environments, −1/0 success reward, discount 0.99 | Public: DSRL repository, used unmodified by the paper's authors. Our main integration task: plugging our own pretrained BC and PostBC policies into it |
| Baseline | Standard BC, identical except no added noise | Comes free with our PostBC code (α = 0) |

σ-BC (fixed noise σ = 0.1 instead of cov(s)) is a one-line change of the same code. We add it if the core runs smoothly. ValueDICE is out of scope.

## Protocol

Under DSRL, both methods may eventually reach close to 100 % on Lift, so final success alone may not separate them. The paper's DSRL claim is about sample efficiency: how quickly finetuning reaches high success. We therefore propose learning curves as the main metric, to be confirmed by the group:

- **Main measure:** environment steps until 75 % success, the measure the paper itself uses.
- **Secondary measures:** average success over the whole run, and final success rate.
- **Evaluation:** success rate at regular checkpoints during finetuning, with 200 rollouts for the final evaluation. How often and with how many rollouts we evaluate during training is set after the test run, since it costs compute.

All results are reported as mean ± standard error across 3 seeds. One seed means a full pipeline: new pretraining, a new ensemble for PostBC, and its own DSRL run. Hyperparameters are fixed to the paper's values for both methods; we do not tune.

| Aspect | Paper | Us | Why |
| --- | --- | --- | --- |
| Seeds | 5 | 3 | Compute budget |
| Tasks | Lift, Can, Square (+ Libero, real robot) | Lift | Simplest and cheapest task; agreed in the group |
| Finetuning methods | Best-of-N, DSRL, DPPO | DSRL | Public code, used unmodified by the authors; agreed with the TA |
| Hyperparameter sweeps | Swept per method, best reported | None, paper values | Compute budget; same rule for both methods keeps it fair |
| Environment steps per DSRL run | About 4 × 10⁵ on Lift (Figure 3) | Same if affordable; set after the test run | Possibly slow on CPU |
| Code | PostBC: authors' own, not public. DSRL: public | Our own PostBC implementation; DSRL from its public repository | No official PostBC code available |
| Hardware | GPU | CPU (RenkuLab) | No GPU available |

Fewer seeds widen our error bars. So if the PostBC advantage is real but small, we may not be able to confirm it. We will state that limitation rather than overclaim.

## Compute estimate

The core needs 6 full pipelines: 3 seeds × 1 task × 2 methods. Wall-clock time per pipeline is unknown until we measure one test run.

Each pipeline consists of:

1. Train the diffusion policy (3000 epochs on 5 demos).
2. PostBC only: train the 100-network ensemble (10000 epochs).
3. Evaluate the pretrained policy: 200 rollouts (Claim 2).
4. Run DSRL finetuning for about 4 × 10⁵ environment steps, with evaluations at regular checkpoints (Claim 1).
5. Final evaluation: 200 rollouts.

The likely bottleneck is step 4: DSRL trains large networks (2048 units wide, 20 gradient steps per update) and runs the diffusion sampler at every environment step, all on CPU. Plan: run one shortened pipeline first, time each step, multiply by 6, and send the estimate to the course staff. Compute requests are possible at any time, so we can also ask later if needed.

The small RenkuLab session class has only 1 GB of memory, which is too little for training. We need to check what the medium and large classes provide.

If the total is too large, we cut in this order: environment steps per run (if the curves flatten earlier), evaluation frequency and rollouts during training, and ensemble size K = 100 → 10. We do not cut seeds below 3, and every reduction applies identically to BC and PostBC.

## Optional extension

We start one extension only once the core runs.

The recommended extension comes from the TA meeting: compare a setting where exploration matters little with one where it matters a lot ("high entropy"). Entropy measures how spread out the demonstrator's action distribution is. When many different actions are plausible in a state, BC trained on few demos misses parts of that distribution, which is where PostBC should help most. The paper's theory predicts that PostBC's advantage grows with this spread, so the extension tests that prediction directly.

How to build the two settings is still open. Candidates:

- Demos from a single proficient operator vs. demos from several operators (Robomimic provides proficient-human and multi-human datasets).
- Different tasks.
- A small toy environment where the entropy can be controlled directly.

Backup options if the entropy idea proves impractical:

| Option | What it tests | Extra cost |
| --- | --- | --- |
| Second task (Square) | Whether the result holds where the paper reports the clearest DSRL gain | High: 6 more pipelines, more demos (30), longer runs |
| σ-BC baseline | Whether state-dependent noise beats fixed noise | Medium: 3 more pipelines |
| Sensitivity to α | How robust PostBC is to its key hyperparameter | Medium to high: 3 more pipelines per α value |

## Risks and open questions

The biggest risk is setup: if Robomimic and DSRL do not run on RenkuLab within the first one or two weeks, the whole schedule slips.

Do Robomimic (robosuite + MuJoCo) and DSRL install and run headless on RenkuLab? This needs a custom environment, since the default session runs Python 3.13 and DPPO expects 3.8.

Which session class do we need? Small has only 1 GB of memory; check medium and large.

How do RenkuLab sessions behave during runs of many hours, for example do they shut down when idle?

How do we plug our own pretrained policies into DSRL?

The ensemble outputs Gaussians on Robomimic. Do we compute cov(s) from the predicted means only?

Learning curves as the main metric: does the group agree, and how often do we evaluate during training?

Which margin do we fix in advance for Claim 2?

Do we email the authors for code or missing details?

## Division of work and timeline

We propose four roles, one per person, to be assigned. Everyone reviews everyone else's code, and everyone must be able to explain the whole project at the poster session.

| Role | Responsibility |
| --- | --- |
| Infrastructure | RenkuLab environment, Robomimic setup, data loading, run scripts, logging of seeds and configs |
| Pretraining | Diffusion policy training, PostBC ensemble and noise, BC baseline |
| Finetuning | DSRL integration: plugging our pretrained policies into DSRL, running finetuning, logging learning curves |
| Evaluation and writing | Evaluation rollouts, statistics and plots, report and poster structure |

Internal milestones (the course has no intermediate deliverables):

1. 13 October: scope discussed with the TA
2. End of October: Robomimic and DSRL run on RenkuLab; one shortened end-to-end pipeline timed; compute request sent if needed.
3. Mid-November: all 6 core pipelines done; decide on the extension.
4. End of November: extension done, or core results double-checked.
5. Early December: report, poster, code package.
6. 15 December: poster session.
