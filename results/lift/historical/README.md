# Historical Lift results (October 2026)

Early Lift experiments by Martin (14–25 Oct 2026), kept for provenance. They are **not** the final Lift results and
use different settings (5 demos, single seeds, 100-member ensembles in places, early POSTBC variants). The final Lift
results are in `results/lift/three_seed/`. Do not pool these numbers with the three-seed results.

Files were moved here unchanged from `results/` on 1 Dec 2026 (repository cleanup); `git log --follow` shows their
history.

| Path | Content |
|---|---|
| `postbc_lift_pretraining.md` | October status report: 5-demo Lift, BC vs 100-member POSTBC pretraining, 200-episode evaluations |
| `pretraining/lift/` | Pretrained-policy evaluations (200 episodes, seeds 42–241) for BC and several early POSTBC variants |
| `finetuning_pilot/lift/` | First DPPO pilot, seed 42, BC and POSTBC (20 episodes per evaluation) |
| `finetuning_overnight/lift/` | Overnight DPPO run, BC and POSTBC, checkpoints 0/25/50/75/99 (100 episodes each) |
| `finetuning/lift/postbc_deterministic_20envs_matched/` | Controlled seed-43 run, deterministic POSTBC, 200 episodes per checkpoint |
| `seed43_controlled_summary.csv` | Controlled seed-43 run: BC vs deterministic POSTBC per checkpoint (200 episodes) |
| `figures/seed42_seed43_bc_vs_postbc.png` | Exploratory seed-42 vs controlled seed-43 comparison (seed-confounded; see README) |
| `analysis/lift_initial_coverage/` | Initial cube positions and success vs cube distance (200 evaluation seeds) |
| `visualizations/lift/five_expert_trajectories_raw.png` | The 5 selected expert trajectories |

Related historical configs: `configs/lift/historical/` (`bc_baseline_manifest.json`, `lift_cpu_20envs.yaml`; settings
records, not executable configs).
