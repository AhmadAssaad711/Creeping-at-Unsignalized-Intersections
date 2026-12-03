# Creeping at unsignalised intersections

> Part of [agv_Unstructured_Labs](https://github.com/AhmadAssaad711/agv_Unstructured_Labs) · `research/creeping/` · project page: [ahmadassaad711.github.io/Creeping-at-Unsignalized-Intersections](https://ahmadassaad711.github.io/Creeping-at-Unsignalized-Intersections/) (source in [`website/`](website/README.md))

A reinforcement-learning driver that turns left across dense traffic at an unsignalised intersection by
*creeping*: it approaches slowly, edges forward to see, and commits when a gap appears. No hand-written
safety shield acts on it.

## Abstract

Turning left across priority traffic at an unsignalised intersection is a gap-acceptance problem: commit
too early and the ego meets crossing traffic; wait too long and it never clears. Human drivers resolve it
by creeping. We study whether a policy that controls longitudinal acceleration through the intersection
learns to creep, and whether doing so makes it safer than scripted and discrete-action policies, first
with full observation (MDP) and then with occlusion and imperfect perception (POMDP).

The ego follows its route in HighwayEnv's intersection (12 initial vehicles, spawn probability 0.5,
22 s limit) and chooses one continuous acceleration in [-6, 3] m/s² at 5 Hz. An attention encoder reads
up to 15 vehicle tokens and 8 route features. The policy is initialised by behaviour cloning from a
privileged creeping teacher and fine-tuned with PPO, with an optional creeping reward in the 22 m before
the intersection. In the fully observed setting, PPO cuts collisions from 14 % (behaviour cloning) to
1-6 % at 86-93 % success, below every unshielded baseline.

Under occlusion, a corner building hides the first crossing approach and each visible vehicle is
detected with probability 0.7 per step. An explicit belief over hidden traffic adds nothing when the
corner is the only source of uncertainty: a policy that creeps already sees what the belief would infer.
With missed detections, the full observation architecture (Bayesian track tokens for missed vehicles, a
phantom car at the end of the visible road, conflict-zone features) halves collisions against an equally
trained memoryless policy (2.9 % vs 6.0 %), at the cost of more timeouts. The trained policy creeps
longer when the approach is hidden, but its commitment does not follow what creeping reveals, so
creeping is not yet information gathering.

## Results

Left turn (`o1`), 250 test episodes per policy (seeds 201000-201049 and 430000-430199), success /
collision / timeout in %. Collisions include every contact with the ego.

| Fully observed (MDP) | success | collision | timeout |
| --- | --- | --- | --- |
| Scripted fast driver (discrete) | 76.4 | 23.6 | 0.0 |
| Discrete PPO + attention, creeping (orig) | 83.2 | 16.8 | 0.0 |
| Discrete PPO safety policy + shield | 65.6 | 4.8 | 29.6 |
| Continuous creeping teacher (privileged, scripted) | 78.4 | 15.6 | 6.0 |
| Behaviour cloning of the teacher | 81.6 | 14.0 | 4.4 |
| PPO, base reward (mean of 3 seeds) | 88.8 | 3.5 | 7.7 |
| PPO, creeping reward (mean of 2 seeds) | 89.2 | 4.4 | 6.4 |

| Occlusion + missed detections (POMDP v2) | success | collision | timeout |
| --- | --- | --- | --- |
| MDP policy (creeping reward, seed 1), frozen | 89.6 | 6.4 | 4.0 |
| Memoryless fine-tune, 300k steps (D300, 3 seeds) | 88.4 | 6.0 | 5.6 |
| Full observation, 300k steps (F300, 3 seeds) | 88.8 | 2.9 | 8.3 |

F300 vs D300 on paired episodes: collisions 16 vs 39 (pooled exact McNemar p = 0.003). Removing the track
tokens from F300 triples its collisions.

Findings in order:
1. Continuous PPO beats the teacher, behaviour cloning and every unshielded discrete policy on safety;
   the shielded discrete policy matches it only by timing out 30 % of the time.
2. With full observation the creeping reward changes behaviour (slower in the creeping zone, about 2 s
   later), not safety. The creeping start (behaviour cloning) produces the creeping.
3. POMDP v1: with the corner as the only occluder, nothing seen is ever hidden again, so the belief is a
   function of the current observation. The belief policy ignores it, as it should.
4. POMDP v2: of the candidate information structures, only missed detections make the observation
   history predictive. At 100k fine-tuning steps no added input (belief summaries, raw memory, track
   tokens, the full architecture) makes the policy safer than the memoryless one. At 300k steps the full
   architecture does, and it relies on the track tokens.
5. Creeping is learned to depend on occlusion (+0.14 to +0.20 s dwell when hidden, all three F300
   seeds), but commitment does not depend on what the reveal shows.

Full records: [`reports/continuous_left_turn_methods_and_results.md`](reports/continuous_left_turn_methods_and_results.md)
(MDP), [`reports/pomdp_v1_corner_occlusion.md`](reports/pomdp_v1_corner_occlusion.md),
[`reports/pomdp_v2_information_structure.md`](reports/pomdp_v2_information_structure.md) (pre-registered
steps, every test and its outcome), [`reports/formulation_mdp_and_pomdp_plan.md`](reports/formulation_mdp_and_pomdp_plan.md).

## Current paper (pomdp_v2 sections 3.20-3.26, continuous report sections 10-11)

From-scratch PPO with the creeping reward against the base reward, 5 seeds each, 250 test episodes per seed.

- **MDP (C5 vs C4):** the creeping reward gives 87.8 / 10.6 / 1.6 % success / collision / timeout against
  65.0 / 14.2 / 20.8 %, mainly by removing freezing.
- **POMDP with mutual occlusion (OCM_creep vs OCM_base):** 88.8 / 4.6 / 6.6 % against 13.1 / 7.2 / 79.7 %. Without
  the creeping terms, 4 of 5 seeds freeze and 1 rushes; with them, all 5 creep.
- **Term ablation (3.24):** removing any one term keeps creeping in at least 4 of 5 seeds. Only the too-fast
  penalty's removal lowers success (-5.5 points), and only the needless-stop penalty's removal lets a seed freeze.
  The keep-one-term ablation (3.26) is pre-registered; its runs are incomplete (training stopped 2026-12-03).
- **Inside the policy:** creeping and non-creeping policies both attend to a car and brake for it when it comes
  into view. The creeping policy is slower and further from the conflict zone at that moment, so it can still stop.
- **Implicit negotiation (continuous report 11):** null. The creeping reward does not raise the share of priority
  vehicles that give way.

Tables: [`reports/paper_results.md`](reports/paper_results.md), [`reports/publication_tables/tables.tex`](reports/publication_tables/tables.tex).
Figures (one graph per file): [`reports/publication_figures/academic/`](reports/publication_figures/academic/).

## Layout

| Path | Contents |
| --- | --- |
| [`src/creeping/route_continuous.py`](src/creeping/route_continuous.py) | Continuous-acceleration environment, observation, base and creeping reward, teacher, evaluation; every POMDP option (off by default) |
| [`src/creeping/pomdp.py`](src/creeping/pomdp.py) | Occlusion geometry, detection model, conflict zone and commitment, belief filters, track tokens, phantom vehicle |
| [`src/creeping/pomdp_policy.py`](src/creeping/pomdp_policy.py) | Extended attention extractor: loads an MDP checkpoint exactly and adds inputs through zero-initialised weights |
| [`src/creeping/route_attention.py`](src/creeping/route_attention.py), [`ppo_creeping.py`](src/creeping/ppo_creeping.py) | Earlier discrete-action formulations (route-aware attention PPO, BC creeping, safety shield) |
| [`runners/`](runners/) | `run_continuous_bc.py`, `run_continuous_ppo.py`, `run_continuous_eval.py`, `run_pomdp_eval.py`, `fit_approach_prior.py`; discrete runners and the 12/0.5 benchmark |
| [`experiments/continuous_ablations/`](experiments/continuous_ablations/) | MDP ablation queue (start x reward), selection and test; BC policies in `inputs/` |
| [`experiments/pomdp_v1/`](experiments/pomdp_v1/) | Corner-occlusion study (D vs E); MDP start checkpoint and belief prior in `inputs/` |
| [`experiments/pomdp_v2/`](experiments/pomdp_v2/) | Information probe, filters, training arms (D, Dm, E, token arms, F, D300/F300), usage ablations, creeping-information test |
| [`reports/`](reports/) | Method and result records (above) and the earlier report notebooks |
| [`website/`](website/README.md) | Project page (Jekyll, as published on GitHub Pages); `scripts/make_videos.py` and `make_more_videos.py` select clips by fixed rules and render them, `make_figures.py` draws the scenario and reward figures |
| [`reports/publication_figures/`](reports/publication_figures/) | Paper figures and the scripts that generate them (`scripts/academic_plots.py`, `academic_attention.py`) |
| [`tests/`](tests/) | `test_pomdp_occlusion.py` (geometry, detection, reward equivalence across observation modes, checkpoint transfer) |
| `results/` | Historical outputs of the discrete work. New runs write outside the repository |

## Reproduce

Use the lab's shared environment (root `requirements.txt`; it installs this package and the local
`simulation/highway-env`, whose intersection fixes every policy here uses). Run from the lab root.

```bash
# MDP: behaviour cloning from the creeping teacher, then PPO with the creeping reward
python research/creeping/runners/run_continuous_bc.py --out <dir>/bc --workers 14
python research/creeping/runners/run_continuous_ppo.py --init <dir>/bc/bc_policy.zip --out <dir>/C1_s1 --seed 1 \
  --timesteps 300000 --n-envs 6 --n-steps 512 --eval-every 50000 --eval-episodes 20 \
  --cfg w_creep=1 --critic-warmup-steps 15360
python research/creeping/experiments/continuous_ablations/select_and_test.py C1_s1   # top-3 -> 100-ep revalidation -> 250-ep test

# POMDP v2: train the arms from the MDP checkpoint (experiments/pomdp_v1/inputs/c1_seed1_final.zip), select, test
python research/creeping/experiments/pomdp_v2/run_training.py train --arms D F --seeds 0 1 2
python research/creeping/experiments/pomdp_v2/run_training.py select
python research/creeping/experiments/pomdp_v2/creep_info.py run && python research/creeping/experiments/pomdp_v2/creep_info.py analyse

python -m pytest research/creeping/tests/test_pomdp_occlusion.py -q
```

Runs write to `~/agv-artifacts/` (outside the repository; on the L5 PC the outputs were moved to the X: home drive on 2026-12-03). Seed partitions are disjoint: training 400000 + 1000 x seed, validation 410000-410119, behaviour cloning
420000-420299, test 201000-201049 and 430000-430199, POMDP probes and analyses 450000 and above.

## Benchmark conventions

The dense benchmark is 12 initial vehicles, spawn probability 0.5, 22 s and `negotiating_traffic=False`;
left maps to `o1`, straight to `o2`. Every episode is one of success, collision or timeout; simulator or
worker crashes are not episodes. Report delay and creeping metrics next to safety, since a short crashed
episode has a low delay. Use explicit CPU settings and small budgets for smoke checks.

## Other creeping work

SUMO and CARLA creeping are in [`decision-making/negotiation-and-creeping`](../decision-making/negotiation-and-creeping/README.md);
the orchestrator's rule-based creeping skill is `av-orchestrator/skills/creeping/`. Script catalogue:
[`docs/catalogs/intersections.md`](../../docs/catalogs/intersections.md); workflow and caveats:
[`docs/modules/intersections.md`](../../docs/modules/intersections.md).
