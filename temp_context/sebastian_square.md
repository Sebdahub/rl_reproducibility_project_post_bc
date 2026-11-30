# TEMPORARY handover context — Sebastian's workstream (Square, setup, GPU)

> **Temporary file.** Written on 30 Nov 2026 so that coding agents and group members doing the repository cleanup
> and writing the report or poster have the full context of the Square workstream. Martin adds the Lift context as
> `temp_context/martin_lift.md`. **Delete the `temp_context/` folder once its content has been moved into the README,
> report and poster.**
>
> This is a condensed version of Sebastian's working notes (a local, untracked agent context file), written between
> 8 and 30 Nov 2026. Statements are as of 30 Nov 2026. Where a fact lives in a tracked file, the file is named; the
> tracked files are the source of truth if they disagree with this note.
> Wording conventions: "paper" = PostBC (Wagenmaker et al., arXiv 2512.16911, v1); "DPPO paper" = Ren et al. 2024;
> "M" = million environment steps; success in %; "pp" = percentage points.

---

## 1. Project frame

- UZH RL course HS 2026, reproduction project P22 "Posterior Behavioral Cloning" (MLRC style). Group: Sebastian,
  Martin, Kelvin, Luca; TA: Antoine. Poster session **15 Dec 2026**; report + reproducibility package early December.
- Course deliverables: code, environment info, configs, instructions, concise report (claim, what we did, deviations,
  results, limitations), poster. Every member must be able to explain the methodology. A partial reproduction is a
  valid outcome if the scope reduction is stated explicitly.
- **Division of work:** Martin = Lift pipeline, σ-BC, Lift multi-seed + W&B; Kelvin = action-coverage metric
  (and, from 29 Nov, report + poster); Luca = Lift scripts/analysis (pushed the three-seed Lift figures on 30 Nov);
  **Sebastian = Robomimic Square (NutAssemblySquare) on GPU, RenkuLab setup script, GPU migration.**
- Handover goal (29 Nov): Kelvin must be able to write the report and make the poster from the repository alone.

### Why Square
- Paper Fig. 4 (DPPO fine-tuning): Lift and Can curves overlap for BC / σ-BC / PostBC; **only Square shows a clear
  gap**. Paper text: "substantial gains on Square (approximately 2× fewer samples to reach 75% performance compared to
  BC)". Lift on its own cannot test the paper's main DPPO claim.

## 2. Repository state (30 Nov 2026)

- Branch **`repo-cleanup`** = `origin/main` (656b988, incl. Luca's three-seed Lift results from 30 Nov) merged
  (4e6fab3) + 10 commits: `.gitignore` tidy, Square follow-up analysis + figures, README Square updates, ensemble
  wording, speed-test scripts labelled one-off, `action_coverage_postbc.py` moved to `scripts/`, 3-layer ensemble
  option + check, ours-vs-paper figure. **No PR to main yet.**
- `square_task` is fully contained in `repo-cleanup`. All other remote branches (`docs/update-readme-plan`,
  `experiment/*`, `setup/robomimic-lift`, `team/clean-baseline`, `three-demo-data-preparation`) are merged into main
  and can be deleted (group decision pending).
- Square code and results tracked in the repo:
  - `scripts/run_square_experiment.sh` — whole Square pipeline (data → ensemble → BC/POSTBC/σ-BC pretraining → DPPO → eval CSVs)
  - `scripts/analyze_square_results.py` — metrics M1–M5, paired differences, decision rule → `results/square/square_summary.md` + CSVs (numpy only)
  - `scripts/plot_square_results.py` — 4 figures (needs matplotlib; locally: `uv run --no-project --with matplotlib --with numpy python scripts/plot_square_results.py`)
  - `scripts/measure_ensemble_spread.py` — POSTBC noise size/structure diagnostic (read-only)
  - `scripts/summarize_dppo_eval.py` — DPPO `result.pkl` → eval CSV
  - `scripts/setup_renku.sh`, `requirements-renku.txt`, `requirements-renku-cuda.txt`, `patches/dppo_diffusion_forward.patch`, `scripts/device_utils.py`
  - `scripts/square_dppo_speedtest.sh`, `scripts/summarize_dppo_speedtest.py` — one-off throughput benchmark (not needed to reproduce)
  - `configs/square/env_meta_v15.json`, `configs/square/demo_selection_30_seed42.json`
  - `results/square/seed42_30M/`, `seed43_15M/`, `seed44_15M/`, `seed45_15M/` (main runs), `seed45_td100_10M/`,
    `seed45_td100_a0.25_10M/` (follow-ups), `ensemble_spread_seed45/` (4 vs 3 layers); each run dir has eval CSVs,
    `experiment_settings.txt`, `git_commit.txt`, resolved DPPO yaml, `pipeline_log.txt`, README.
  - Figures: `square_mean_success_4seeds.png`, `square_seed42_long_run.png`, `square_seed45_followups.png`,
    `square_ours_vs_paper.png`.
- Shared trainers (used by Lift and Square, every Lift constant became an argument whose default is the old Lift
  value, so Lift runs are unchanged — verified bit-identical in tests): `train_dppo_bc_matched.py`,
  `train_postbc_ensemble_deterministic.py`, `train_dppo_postbc_deterministic_matched.py`,
  `train_dppo_sigma_bc_matched.py` (Martin), `convert_lift_to_dppo.py`, `select_lift_demos.py` (names still say
  "lift"; renaming is a cleanup item).

## 3. Environment and setup (RenkuLab)

- DPPO = `irom-princeton/dppo` pinned at **cc7234ad** (= upstream's latest commit, Feb 2025) in `external/dppo/`
  (gitignored; cloned + patched by `scripts/setup_renku.sh`).
- **DPPO patch** (`patches/dppo_diffusion_forward.patch`): deletes `deterministic=deterministic,` from the
  `p_mean_var()` call in base `DiffusionModel.forward()`. It is a latent upstream bug (base `p_mean_var` has no such
  parameter → TypeError). DPPO itself never runs that line (fine-tuning uses `PPODiffusion`→`VPGDiffusion`, which
  override it). Only the Lift evaluator `evaluate_lift_pretrained.py` (and one ad-hoc check) call it. → **Changes no
  numbers**; report it as a compatibility fix, not as a deviation. DPPO's official robomimic eval configs are also
  broken upstream (`diffusion_eval_ft` module renamed).
- Python 3.9.23, torch 2.8.0 (+cpu or +cu128), mujoco 3.2.6, **robosuite 1.5.1**, robomimic v0.5.0 (git ae5799f0),
  gym 0.26.2, hydra 1.3.2. `setup_renku.sh` installs with `--no-deps` from pinned lists; `TORCH=cu128` for GPU
  sessions (adds ~6.3 GB; needs ≥ 7 GiB free disk). Datasets downloaded from the official robomimic HF repo at a
  pinned revision and sha256-checked (Lift + Square MH `low_dim_v15.hdf5`).
- robosuite 1.5.1 does **not** convert DPPO's robosuite-1.4 env configs → Square needs `configs/square/env_meta_v15.json`
  (= HDF5 `env_args`). No OpenGL/OSMesa needed for training (render off).
- **GPU session** (granted ~10 Nov): A100 80GB MIG slice 2g.20gb (20 GB), 24 CPUs, 64 GiB RAM, ~28 GB disk
  (relaunch with bigger disk needed; 9.8 GB was too small).
- Renku gotchas: a new launch can give a fresh, empty disk (happened ~20–22 Nov: seed-42 checkpoints and ensemble
  lost; results had been exported to the repo before). Renku maintenance windows pause sessions (19 Nov) → check
  renkulab.statuspage.io before long runs. Export results right after each run (browser folder download fails; a
  `tar.gz` works). On a fresh disk, `outputs/` must exist before `> outputs/x.log` redirects.

## 4. Square experiment design (decisions and reasons)

Paper settings verified in the PDF (App. D.1, Table 10/11): 30 trajectories from the **Multi-Human** dataset, same
trajectories for every method; diffusion MLP 3 × 1024; 3000 epochs; chunk 4; ensemble 10 members, 3000 epochs;
**α = 1**; **σ-BC σ = 0.05**; DPPO "default hyperparameters as stated in Ren et al. (2024)", DDPM, 0/1 success
reward, **train denoising steps 100**; 5 seeds, 200 eval rollouts, error bars 1 SE; RL hyperparameters swept per
method and the best reported.

| Item | Ours | Reason / note |
|---|---|---|
| Demos | 30 of 300 MH demos, random, selection seed 42 (8,534 transitions → 8,444 training samples); `configs/square/demo_selection_30_seed42.json` | paper; its selection seed unknown |
| Normalization | min-max from the 30 selected demos, same for all methods and seeds | one fixed reference (Martin's Lift recommendation) |
| Diffusion policy | DPPO square actor: time_dim 32, mlp [1024]×3, cond_mlp [512, 64], residual (2,305,212 params); weights checked tensor-by-tensor against DPPO's actor (DPPO loads with `strict=False`, so missing layers would be silently random) | must equal DPPO's fine-tuning actor |
| Pretraining | batch 256, 3000 epochs = **99,000 updates** for BC, POSTBC and σ-BC; AdamW 1e-4 / wd 1e-6, cosine + 700 warmup updates, EMA 0.995 every 10 from update 140 | paper epochs; trainers identical except the target noise; launcher verifies each checkpoint reports exactly 99,000 updates. Warmup/EMA start differ from DPPO's own (100 epochs, epoch 20) — minor |
| Ensemble | 10 deterministic regression MLPs (MSE, tanh), width 1024, trajectory-level bootstrap, 3000 epochs | paper D.1 + author talk ("we just fit deterministic MLPs"). **4 hidden layers** (DPPO Gaussian_MLP structure) vs the paper's 3 — see §7.6 |
| POSTBC | α = 1 | paper Table 10 |
| σ-BC | σ = 0.05 (normalized action space, fresh noise per batch) | paper Table 10 |
| **Denoising steps** | **20** (fine-tuned 10) | decided 8 Nov: DPPO default + DPPO's square config; 100 would cost ~1.5×. **Deviation from paper's 100 — turned out to matter a lot (§7.2)** |
| DPPO | 50 envs × 400 steps per iteration (= DPPO default), actor lr 1e-4, batch 10000, 10 update epochs, built-in eval every 10 iterations with 200 episodes, constant lr | DPPO defaults; GPU speed test: 50×400 = 1.74M steps/h vs 8×2500 = 0.93M |
| Budget | seeds 43–45: 211 iterations = **15.12M** training steps; seed 42: 421 iterations = 30.24M | cost; paper's x-axis goes to ~50M |
| Seeds | 4 (42–45) | paper 5 |
| Env | robosuite 1.5.1 + v1.5 data | paper likely robosuite 1.4.1 (§7.1) |

- Env-step axis = DPPO's own `cnt_train_step` (excludes eval iterations): 80k per training iteration, 72k per
  iteration on average. Eval initial states are seeded once per run (seed + i) → not common across methods.
- Launcher env vars (defaults reproduce the main runs): `SEED`, `METHODS` ("bc postbc sigma_bc"), `N_ITR` (211),
  `DEVICE` (cpu; runs used cuda:0), `DENOISING` (20; tag `_td<N>` in run dir otherwise), `ALPHA` (1.0; tag `_a<α>`),
  `ENSEMBLE_FROM` (copy a finished ensemble after checking the training data are identical), `ENS_PARALLEL`,
  `N_ENVS`, `SIGMA` (0.05). Run dir: `outputs/square_30demos_seed<SEED>[_td..][_a..]_<steps>M`.
- Example: `DEVICE=cuda:0 SEED=43 ENS_PARALLEL=5 bash scripts/run_square_experiment.sh`.

### Metrics and hypotheses (fixed before results; in README Square section)
- M1 (primary) normalized trapezoidal AUC 0–15.12M; M2 success at 10M / 15M (3-point mean of evals itr
  130/140/150 and 190/200/210); M3 steps to 50% / 75% (centred 3-point moving average); M4 pretrained success (itr 0);
  M5 cost.
- H1 POSTBC > BC (M1); H2 σ-BC between; H3 pretrained comparable; H4 POSTBC reaches 75% ~2× faster.
- Decision rule: supported = mean paired difference > 2 SE **and** positive in every seed; contradicted = mean < −2 SE;
  otherwise inconclusive (n = 4 → descriptive, not a significance test).

## 5. Square results (main runs; full tables in `results/square/square_summary.md`)

4-seed mean ± SE, 0–15.12M, BC / POSTBC / σ-BC:
- M1 AUC 38.6 ± 2.1 / 33.8 ± 2.5 / 30.9 ± 2.1
- M2 @10M 53.8 / 46.7 / 40.3; @15M 66.5 / 57.2 / 59.3
- M4 pretrained 4.5 / 2.9 / 3.2
- Paired M1: POSTBC − BC −4.7 ± 3.3 → **inconclusive** (H1 not supported; 3 of 4 seeds negative);
  σ-BC − BC −7.7 ± 2.5 → **contradicted** (H2); POSTBC − σ-BC +2.9 ± 4.6 inconclusive; M4 differences comparable (H3).
- Seed 42 long run (30M): 75% reached at 19.44M (BC) / 17.28M (POSTBC) / 20.88M (σ-BC) → ratio 1.125 vs paper ~2
  (H4 not consistent). Late values converge: at ~29M BC ~85, POSTBC ~90, σ-BC ~91 (3-pt means).
- Large seed variation: POSTBC @15.12M final eval 74.5 / 40 / 49 / 61 for seeds 42–45.
- M5 cost (per seed, 15.12M, GPU): BC 9.9 h, POSTBC 11.3 h (incl. ensemble 0.9 h with 5 in parallel), σ-BC 10.2 h;
  135 h logged in total + ~19 h for the truncated seed-42 POSTBC run (`results/square/square_cost.csv`).
- Seed-42 POSTBC run was stopped by a Renku maintenance pause after iteration 417 → accepted as truncated at 29.52M
  (`results/square/seed42_30M/postbc_TRUNCATED.txt`).

### Ours vs paper (figure `square_ours_vs_paper.png`)
Paper values read off Fig. 4 at 800 dpi, ±3–5 pts (PostBC / σ-BC / BC): 5M 35/12/10, 10M 68/35/30, 15M 82/67/50,
20M 93/82/64, 30M 97/95/81, 50M ~99/99/96; start ~6; 75% at ~12M / ~17M / ~25M.

| | @10M paper → ours | @15M paper → ours | M1 paper → ours |
|---|---|---|---|
| BC | 30 → 54 (+24) | 50 → 67 (+17) | ~23 → 39 |
| POSTBC | 68 → 47 (−21) | 82 → 57 (−25) | ~49 → 34 |
| σ-BC | 35 → 40 (+5) | 67 → 59 (−8) | ~28 → 31 |

→ our BC much stronger, our POSTBC much weaker, σ-BC roughly matches (an "anchor" against "our task is just easier").
Differences are about speed in the first 15M; late values converge.
- **Pretrained comparator:** the paper's Table 2 (~18% for all methods on Square) belongs to the Best-of-N pretraining
  configs (300 demos, action chunk 1), not to the DPPO configs → the right comparator for our 3–4.5% is the start of
  Fig. 4 (~6%). Earlier notes and README text that compared with 18% were corrected on 29 Nov.

## 6. Follow-up runs (seed 45 only; `results/square/seed45_td100_10M/`, `seed45_td100_a0.25_10M/`, figure `square_seed45_followups.png`)

Success @10M (M2, 3-pt mean), AUC 0–10.8M:

| Setting | BC | POSTBC |
|---|---|---|
| 20 denoising steps (main runs, seed 45) | 64.3 / AUC 30.9 | 51.7 / 28.9 |
| 100 denoising steps (paper's) | **30.5** / 16.4 | 15.0 / 6.6 |
| 100 steps, POSTBC α = 0.25 (reused seed-45 ensemble) | – | 39.2 / 19.9 (pretrained 6.5) |
| Paper | ~30 | ~68 |

- 100 denoising steps make our BC match the paper's BC (both ~30 @10M) → likely explains our strong BC. Mechanism
  (hypothesis): with 100 steps only the last 10 of 100 are fine-tuned (ours: 10 of 20), so RL changes the pretrained
  behaviour more slowly. The authors' OpenReview reply supports this: PostBC helps DPPO "so long as the behavior of
  the policy is not changed too quickly during training (which is the case for DPPO)".
- It does **not** explain the paper's strong PostBC: with 100 steps our POSTBC got even worse (flat 2–7% until ~7M).
- Smaller POSTBC noise (α = 0.25 → noise ≈ σ-BC size) helps a lot (+24 pts vs α = 1) and puts POSTBC slightly above
  BC (+8.7 @10M, one seed, within seed noise), but still far below the paper's ~68.
- Framing: α = 0.25 is tuning ("what would help"), not the paper's setting. One seed each — direction, not precision.

## 7. Investigations of the discrepancy (framing: (1) our mistake, (2) their mistake, (3) legitimate setup difference)

1. **Environment version (B1).** DPPO's own Square checkpoint gets **0%** in our robosuite-1.5.1 env, because in v1.5
   the two 7-dim halves of the `object` observation are **swapped** relative to v1.4 (robot dims identical).
   With the halves swapped back (monkeypatched wrapper): **25.5%** (200 ep) vs ~42% in DPPO's Fig. 5 → a real
   env difference remains (likely MuJoCo 2.x → 3.2.6 / controller refactor), direction for PostBC unknown. Harmless
   for training from scratch (our data and env are consistent). The author's DPPO fork pins robosuite v1.4.1 /
   robomimic 0.3.0. σ-BC anchor speaks against a big effect. → limitation; author question D.
2. **Denoising steps 20 vs 100** → strongest finding, see §6.
3. **DPPO version / actor lr** (DPPO paper Table A9: Square actor lr 1e-5, batch 100000; DPPO v0.6+ code: 1e-4,
   batch 10000, different update) → **ruled out as likely**: the author's DPPO fork `github.com/ajwagen/dppo-dsrl`
   (on the same commit cc7234ad) uses the same values as ours. The fork otherwise uses denoising 100, ft 8, DDIM 8
   (that fork is for DSRL; DPPO there is a baseline).
4. **Ensemble type**: deterministic regression vs "Gaussian" → **ruled out**. Paper App. D.1 + author talk
   (~1:01:41, 1:13:00: "in practice we actually just fit deterministic MLPs, just regression"). App. D intro and the
   OpenReview rebuttal still say "Gaussian" — wording.
5. **POSTBC noise size** (`scripts/measure_ensemble_spread.py`, seeds 43–45): median noise ~0.21–0.23 (RMS std,
   normalized) ≈ spread of the demo actions over the whole dataset (per-dim ratio 0.93–1.22; gripper 0.43), ~4.4× σ-BC.
   Mechanism matches the author's description: only ~2–3% of samples are seen by all members (noise there ~0.025);
   members fit their own demos (in-bag error 0.037) but not unseen demos (out-of-bag 0.34). With 30 continuous demos
   the posterior is broad almost everywhere. Not evidence of a bug; whether the paper's spread was similar is
   author question A. The authors never evaluated uncertainty quality (rebuttal), so this measurement is new.
6. **Ensemble depth (4 vs 3 hidden layers)**: our layout copies DPPO's Gaussian_MLP (ResidualMLP body with 4 hidden
   layers + head). Martin's reason: DPPO's ResidualMLP asserts an even number of hidden layers in that body — true,
   but 3 layers were possible with `ResidualMLP([obs, H, H, H, out])` (= the diffusion policy layout, the paper's
   "same architecture"), so it was a design choice, not forced. Added `--layout diffusion` (bd1486d). Check with the
   same bootstrap resamples (seed 45): 3-layer median noise **0.233 vs 0.211** (4-layer) — slightly **more** noise →
   depth **ruled out** as the cause (`results/square/ensemble_spread_seed45/`). **The Lift README text on main still
   says the 4 layers were "due to the even-layer requirement" → inconsistent with the Square text; fix in cleanup.**
7. **Gripper**: robosuite 1.5.1 uses only the sign of the gripper command. Pretrained POSTBC has ~1.5 pts (≈25%
   relative) more wrong-sign gripper commands than BC / σ-BC on training states (8.1% vs 6.5%) → at most a minor
   contributor. (Ad-hoc check, script not in repo.)
8. **Demo quality**: our 30 demos = 8 better / 11 okay / 11 worse, mean length 284 vs 269 for all 300 → average or
   slightly harder → "easy demos" unlikely as the reason for strong BC.
9. **Code review** (27 Nov, Square pipeline vs DPPO cc7234ad): no bug found that explains the result (obs order,
   normalization, env-step counting, eval success definition, trainer equality, EMA export, weight loading all OK).
10. **Seed overlap (real flaw, both Lift and Square)**: ensemble member i of training seed s uses seed s + i
    (`np.random.default_rng` and `torch.manual_seed` in `train_postbc_ensemble_deterministic.py`; launchers pass
    `--seed $SEED`). Consecutive training seeds 43/44/45 therefore share 9 of 10 bootstrap resamples (42 and 45
    share 7). Only the POSTBC ensemble is affected; BC, σ-BC, diffusion pretraining and DPPO are independent per seed.
    Effect: error bars understate the variance from "which ensemble", means unbiased. Report wording: "ensemble member
    seeds overlap across consecutive training seeds". Fix (group decision): `SeedSequence([seed, member])` with a flag
    for the old behaviour.
11. **Pretraining-budget matching (Martin, 30 Nov, Lift history)**: Square is matched by construction (all methods
    99,000 updates, identical schedules; paper: 3000 epochs for all methods on the same data → also matched). Not a
    discrepancy source for Square.
12. **Per-method RL hyperparameter sweep** (paper reports best per method; we use DPPO defaults) → open. Can only make
    the paper's BC better, so it cannot explain their BC being weaker than ours; could help their PostBC.

Overall verdict so far: denoising steps explain the strong BC; the remaining gap sits in POSTBC itself (noise size /
tuning / unknown details). σ-BC matches the paper.

## 8. Author contact

- Email sent 27 Nov 2026 to Andrew Wagenmaker (address from the paper). No reply as of 30 Nov; not expected soon.
- Questions (only things not in the paper): **A** ensemble spread on Square (we measure ~0.22 normalized, ≈ demo
  action spread) — similar on their side? **B** DPPO config on Square: inference and fine-tuned denoising steps, min
  sampling std, actor lr / batch (DPPO code version), and which swept values were chosen per method. **C** x-axis
  "Timesteps": single env steps (4 per action chunk)? eval rollouts excluded? **D** robosuite / robomimic / dataset
  version (v1.4 vs v1.5 hdf5); same 30 demos for all 5 seeds?
- No public PostBC code. OpenReview (ICML 2026 spotlight): the supplementary zip only has a video; the "wall-clock"
  answer in the discussion (Square RL 50 h, PostBC pretraining 8 h) refers to DSRL (Fig. 2), not DPPO.

## 9. Things that are only on Renku (not in the repo)

- Ensemble spread JSONs for seeds 43–45 (`outputs/ensemble_spread_seed4x.json`); the B1 swapped-observation script
  (`outputs/b1_dppo_checkpoint/run_swapped.py`); the gripper check. Checkpoints of seeds 43–45 and the follow-ups
  (~1.2 GB per run). Seed-42 checkpoints and ensemble were lost (disk reset). No rollout videos exist (not logged).

## 10. Known open items for the cleanup (Square side + shared)

- README: link `square_ours_vs_paper.png` in the Square results; update the repository-guide row of
  `plot_square_results.py` (now 4 figures); add a row for Luca's `scripts/plot_lift_three_seed.py`.
- README: make the ensemble description consistent (Lift caveat says the 4 layers were forced; they were not).
- README restructure proposal: claim → setup → reproduce → results (Lift / Square / follow-ups) → deviations →
  limitations → repo guide; drop the roadmap / status log.
- Lift: per-seed result CSVs and the W&B publish script live outside the repo (`/home/renku/work/lift_results_export/`)
  → bring into the repo or state where they are.
- Martin-related (agreed to discuss together): his setup wrapper `setup_renkulab_postbc.sh` (`.venv39` via uv,
  wraps `setup_renku.sh`); W&B scripts with a hard-coded personal entity; 4 Lift launchers; October Lift results
  (`results/pretraining`, `finetuning*`, `analysis`, `figures`, `visualizations`, `postbc_lift_pretraining.md`,
  `seed43_controlled_summary.csv`) → archive or delete; stale configs (`configs/finetuning/lift_cpu_20envs.yaml`,
  `configs/lift/bc_baseline_manifest.json`); renaming `select_lift_demos.py` / `convert_lift_to_dppo.py`; seed-overlap
  fix; deleting merged branches. Lift evaluation = external fixed-seed evaluator (DPPO built-in eval off) vs Square
  = DPPO built-in eval → different protocols, both justified, document.
- Kelvin's action-coverage docstring says "RMS distance" while the code computes plain L2 (`np.linalg.norm`) → clarify.

## 11. Ideas not done

- Pretraining-only α check (0.25 / 0.5); σ-BC with σ = 0.22 (noise structure vs size); a second seed for the
  follow-ups; rerunning POSTBC with fresh (non-overlapping) ensembles; poster panel paper-vs-ours (done as figure).
