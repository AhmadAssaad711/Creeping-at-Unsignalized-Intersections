# Learning to Creep at Occluded Intersections

> Part of [agv_Unstructured_Labs](https://github.com/AhmadAssaad711/agv_Unstructured_Labs) · `research/creeping/` · project page: [ahmadassaad711.github.io/Creeping-at-Unsignalized-Intersections](https://ahmadassaad711.github.io/Creeping-at-Unsignalized-Intersections/) (source in [`website/`](website/README.md))

Reinforcement learning of creeping for unprotected left turns at unsignalised intersections in HighwayEnv.

## Abstract

Creeping is a slow approach to an intersection that lets the driver see the cross traffic while still being able to stop. We train a PPO policy with vehicle attention to make an unprotected left turn.

- **MDP (fully observed).** A progress-and-safety reward leads to rushing or freezing. Adding four creeping reward terms (band bonus, too-fast penalty, needless-stop penalty, conflict term) produces creeping.
- **POMDP (corner building, mutual occlusion).** Without the creeping terms the policy mostly freezes; with them it creeps.
- **Attention.** Creeping and non-creeping policies both attend to a car and brake for it when it comes into view. The creeping policy is slower and further from the conflict zone at that moment, so it can still stop.

## Paper structure

| part | question | main material |
|---|---|---|
| 1. MDP | Does the creeping reward shape behaviour? Base reward (C4) vs creeping reward (C5), from scratch, 5 seeds each. | `reports/continuous_left_turn_methods_and_results.md` §10–11 |
| 2. POMDP | Under mutual occlusion: does creeping help, which terms matter, and how does the policy use what it sees? | `reports/pomdp_v2_information_structure.md` §3.23–3.26 |
| Appendix | Behaviour-cloned creeping starts (C1–C3). | continuous report §6–9 |

- **All tables:** `reports/paper_results.md` (Markdown) and `reports/publication_tables/tables.tex` (LaTeX).
- **All figures:** `reports/publication_figures/academic/`, one graph per file, PDF + PNG.

## Layout

| folder | contents |
|---|---|
| `src/creeping/` | The package. `route_continuous.py`: continuous-acceleration environment, reward (incl. creeping terms), observation, PPO training. `pomdp.py`: occlusion, line of sight, visibility features, mutual occlusion. `route_attention.py`: attention feature extractor. |
| `experiments/continuous_ablations/` | MDP runs. `scratch_terms.sh`: C4/C5 queue. `select_and_test.py`: checkpoint selection and the 250-episode test. `negotiation.py`: §11 analysis. |
| `experiments/pomdp_v2/` | POMDP runs. `run_training.py`: all arms (`OCM_creep`, `OCM_base`, term ablations `OCM_K*` and `OCM_L*`); `train` and `select`. `creep_info.py`: behaviour metrics. `inside_policy.py` / `inside_analysis.py`: attention and attribution. `term_ablation.py`: §3.24/3.26 tests. |
| `experiments/pomdp_v1/` | Earlier corner-occlusion study (D vs E). |
| `reports/` | Methods-and-results reports, written with pre-registrations before each run, plus the paper tables and figures. `publication_figures/scripts/` regenerates every figure. |
| `website/` | Project page. `scripts/make_videos.py` selects (by a fixed rule) and renders every clip. |
| `tests/` | Unit tests for the package. |
| `runners/`, `notebooks/`, `baselines/`, `results/` | Legacy (discrete-action formulation, June 2026 reports). Kept for provenance; not used by the paper. |

## Reproducing

1. **Environment.** Use the lab environment from the root README; it installs this package. Set `HIGHWAY_ENV_FAST=1` for the simulator fast paths, which are verified bit-identical.
2. **Training outputs** go to `~/agv-artifacts/` (checkpoints, test CSVs, logs), not to git.
3. **Commands:**

   | step | command |
   |---|---|
   | MDP (Part 1) | `bash experiments/continuous_ablations/scratch_terms.sh` (absolute paths at the top) |
   | POMDP training (Part 2) | `cd experiments/pomdp_v2 && python run_training.py train --arms OCM_creep OCM_base --seeds 0 1 2 3 4 --jobs 4` |
   | POMDP selection and test | `python run_training.py select --arms OCM_creep OCM_base --seeds 0 1 2 3 4` |
   | Behaviour | `python creep_info.py run --mutual --policies OCM_creep_s0 ...` |
   | Term ablations | `python term_ablation.py --set K` (or `--set L`) |
   | Figures | `reports/publication_figures/scripts/` (`academic_plots.py`; `academic_attention.py` with `--chain`, `--react` or `--timelapse`, one per run) |
   | Website videos | `cd website/scripts && python make_videos.py` |

4. **Selection and test.** The top 3 checkpoints by 20-episode validation are re-validated on 100 episodes; the best goes to a 250-episode test on fixed seeds.
5. **Seeds.** Seeds 0–4 are training seeds; traffic seeds are listed in each report section.

## Conventions

- Every experiment is pre-registered in its report section (arms, tests, predictions) before training or running. Results are appended underneath, including failed predictions.
- Ego collisions are the ego's fault.
- The other creeping work (SUMO, CARLA) is in `decision-making/negotiation-and-creeping` in agv_Unstructured_Labs; the rule-based skill is in `av-orchestrator/skills/creeping/`.
