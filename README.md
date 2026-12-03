# Learning to Creep at Unsignalized Intersections Under Occlusion via Reward Shaping

Ahmad Assaad, Khaled Ammoura, Naseem Daher · American University of Beirut

> Part of [agv_Unstructured_Labs](https://github.com/AhmadAssaad711/agv_Unstructured_Labs) · `research/creeping/` · project page: [ahmadassaad711.github.io/Creeping-at-Unsignalized-Intersections](https://ahmadassaad711.github.io/Creeping-at-Unsignalized-Intersections/) (source in [`website/`](website/README.md))

## Abstract

At unsignalized intersections, buildings can hide approaching traffic until the ego vehicle has little room
left to brake. Creeping allows the ego to advance at low speed, revealing more of the crossing road while
preserving room to yield. We design a reward that encourages this behavior in an attention-based
reinforcement learning policy for unprotected left turns. We evaluate the policy with visible traffic and
under mutual occlusion, and use reward ablations to examine how individual terms shape the approach. Across
five training seeds, the creeping reward increases mean crossing success from 65.0% to 87.8% with visible
traffic and from 13.1% to 88.8% under mutual occlusion. Under mutual occlusion, fewer timeouts account for
most of the gain, and the collision rate also falls from 7.2% to 4.6%. In a matched rollout, both policies
shift attention to the same vehicle once it becomes visible. The creeping policy can still brake and yield
because it has already slowed on approach. Together, these results illustrate two roles of creeping under
uncertainty: forward motion reveals traffic that waiting would leave hidden, and low speed preserves the
ability to yield once that traffic is visible.

## Method

- **Task:** unprotected left turn (`o0` to `o1`) at an unsignalized four-way intersection in `highway-env`; the
  policy sets one longitudinal acceleration in [-6, 3] m/s² every 0.2 s, steering follows the route.
- **Policy:** PPO with an attention extractor over the ego token and up to eight neighbour tokens, trained from
  scratch for 500k steps, five seeds per arm.
- **Settings:** MDP (all vehicles within 60 m observed) and POMDP with mutual occlusion (a corner building hides
  the road from the left; hidden drivers react to the ego 1.5 s after they can see it; two visibility features).
- **Creeping reward** (inside the creep zone, added to the base reward):

| Term | Definition | Code switch |
| --- | --- | --- |
| Creep-band bonus | +0.05 when 0.8 ≤ v ≤ 4.8 m/s | `creep_band_bonus` |
| Overspeed penalty | −0.10 (v − 4.8)⁺ | `creep_fast_penalty` |
| Needless-stop penalty | −0.10 (0.8 − v)⁺ when path TTC ≥ 3.5 s | `creep_idle_penalty` |
| TTC conflict term | when path TTC < 3.5 s: +0.05 if v ≤ 4.8 m/s, else −0.10 | `creep_conflict_bonus`, `creep_conflict_penalty` |

## Layout

| Path | Contents |
| --- | --- |
| [`src/creeping/route_continuous.py`](src/creeping/route_continuous.py) | Continuous-acceleration environment, observation, base and creeping reward, teacher, evaluation; every POMDP option (off by default) |
| [`src/creeping/pomdp.py`](src/creeping/pomdp.py) | Occlusion geometry, detection model, conflict zone and commitment, belief filters, track tokens, phantom vehicle |
| [`src/creeping/pomdp_policy.py`](src/creeping/pomdp_policy.py) | Extended attention extractor: loads an MDP checkpoint exactly and adds inputs through zero-initialised weights |
| [`src/creeping/route_attention.py`](src/creeping/route_attention.py), [`ppo_creeping.py`](src/creeping/ppo_creeping.py) | Earlier discrete-action formulations (route-aware attention PPO, BC creeping, safety shield) |
| [`runners/`](runners/) | `run_continuous_bc.py`, `run_continuous_ppo.py`, `run_continuous_eval.py`, `run_pomdp_eval.py`, `fit_approach_prior.py`; discrete runners and the 12/0.5 benchmark |
| [`experiments/continuous_ablations/`](experiments/continuous_ablations/) | MDP runs: C4/C5 from scratch (`scratch_terms.sh`), selection and test (`select_and_test.py`); earlier behaviour-cloning arms |
| [`experiments/pomdp_v1/`](experiments/pomdp_v1/) | Corner-occlusion study (D vs E); MDP start checkpoint and belief prior in `inputs/` |
| [`experiments/pomdp_v2/`](experiments/pomdp_v2/) | POMDP runs: `run_training.py` (arms OCM_base, OCM_creep, OCM_K1-K4), `term_ablation.py`; earlier information-structure arms |
| [`reports/`](reports/) | Method and result records (above) and the earlier report notebooks |
| [`website/`](website/README.md) | Project page (Jekyll, as published on GitHub Pages); `scripts/make_videos.py` and `make_more_videos.py` select clips by fixed rules and render them, `make_figures.py` draws the scenario and reward figures |
| [`reports/publication_figures/`](reports/publication_figures/) | Paper figures and the scripts that generate them (`scripts/academic_plots.py`, `academic_attention.py`) |
| [`tests/`](tests/) | `test_pomdp_occlusion.py` (geometry, detection, reward equivalence across observation modes, checkpoint transfer) |
| `results/` | Historical outputs of the discrete work. New runs write outside the repository |

## Reproduce

Use the lab's shared Python 3.12 environment. The policies were trained with the lab's local
`simulation/highway-env` (intersection fixes), which stock `highway-env` does not include.

```bash
export PYTHONPATH="$PWD/src:$PWD/runners"

# MDP: base reward (C4) and creeping reward (C5), from scratch, seeds 0-4
cd runners
python run_continuous_ppo.py --out ~/agv-artifacts/continuous/ablations/C5_scratch_creepR_seed0 --seed 0 \
  --timesteps 500000 --n-envs 6 --n-steps 512 --eval-every 50000 --eval-episodes 20 --cfg w_creep=1 --lr-start 3e-4
python run_continuous_ppo.py --out ~/agv-artifacts/continuous/ablations/C4_scratch_baseR_seed0 --seed 0 \
  --timesteps 500000 --n-envs 6 --n-steps 512 --eval-every 50000 --eval-episodes 20 --lr-start 3e-4
cd ..
python experiments/continuous_ablations/select_and_test.py C5_scratch_creepR_seed0   # top-3 -> 100-episode revalidation -> 250-episode test

# POMDP with mutual occlusion: base (OCM_base), creeping (OCM_creep), one term removed (OCM_K1-K4)
cd experiments/pomdp_v2
python run_training.py train  --arms OCM_base OCM_creep OCM_K1 OCM_K2 OCM_K3 OCM_K4 --seeds 0 1 2 3 4
python run_training.py select --arms OCM_base OCM_creep OCM_K1 OCM_K2 OCM_K3 OCM_K4 --seeds 0 1 2 3 4
python term_ablation.py --set K
```

`select_and_test.py` reads runs from the directory set at its top. Seed partitions are disjoint: training
400000 + 1000 × seed, validation 410000-410119, test 201000-201049 and 430000-430199, website clips 650000 and up.

## Benchmark conventions

The dense benchmark is 12 initial vehicles, spawn probability 0.5, 22 s and `negotiating_traffic=False`;
left maps to `o1`, straight to `o2`. Every episode is one of success, collision or timeout; simulator or
worker crashes are not episodes. Report delay and creeping metrics next to safety, since a short crashed
episode has a low delay. Use explicit CPU settings and small budgets for smoke checks.
