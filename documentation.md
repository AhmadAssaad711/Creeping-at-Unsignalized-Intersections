---
layout: page
title: Documentation
permalink: /documentation.html
---

## Problem

The ego vehicle makes an unprotected left turn at an unsignalised four-way
intersection (HighwayEnv) in dense traffic. Vehicles on the cross roads have
priority. An episode ends when the ego arrives, collides, or reaches the time
limit. Collisions involving the ego count as the ego's fault.

Two failure modes are common: rushing (entering at speed) and freezing
(stopping at the line until the time limit). Creeping is a slow approach that
lets the ego see the cross traffic while it can still stop.

## Environment and policy

- **Action:** one continuous longitudinal acceleration at 5 Hz. Steering follows the planned route.
- **Observation:** the ego and the nearest vehicles as 13-feature tokens (relative position and velocity, heading, distance, speed, acceleration, path crossing, closing time), plus route features.
- **Policy:** PPO with an attention layer over the vehicle tokens (`NearVehicleAttentionExtractor`).
- **Training:** from scratch, 500k steps, 5 seeds per arm. The top 3 checkpoints by 20-episode validation are re-validated on 100 episodes, and the best is tested on 250 episodes.

## Reward

Base reward per decision step: progress, minus a time cost, an acceleration
and jerk cost, and a risk term on path time-to-conflict; terminal reward for
arrival, collision and timeout.

The creeping reward adds four terms inside the creep zone (within 22 m of the
intersection centre):

| Term | Definition |
|---|---|
| Band bonus | +0.05 when 0.8 ≤ v ≤ 4.8 m/s |
| Too-fast penalty | −0.10 × (v − 4.8) when v > 4.8 m/s |
| Needless-stop penalty | −0.10 × (0.8 − v) when v < 0.8 m/s and no vehicle is in conflict |
| Conflict term | when path time-to-conflict < 3.5 s: +0.05 if v ≤ 4.8 m/s, else −0.10 |

## Settings

- **MDP:** every vehicle within the perception range is observed.
- **POMDP:**
  - a building occupies the corner between the ego's approach and the road from the left;
  - vehicles are observed only with a clear line of sight from the ego's sensor;
  - two visibility features give the visible length and the visible fraction of that road;
  - occlusion is mutual: a hidden driver reacts to the ego 1.5 s after it gets a line of sight.

## Clip selection

Clips are selected by fixed rules on traffic seeds from 650000, which are not
used in training, selection or testing.

- **At the intersection:** the first seed on which C succeeds with its minimum speed in the last 12 m before the conflict zone inside the creep band, in each setting. B1 and B2 run on the same seed.
- **Every training seed:** all five seeds of each reward on the same seed as "At the intersection".
- **Hidden car:** the first six seeds on which B1 collides with a vehicle from the occluded road. C runs on the same seeds.
- **Building on and off:** the POMDP seed above, run without the building.
- **One creeping term removed:** seed 0 of each term ablation (K1–K4) on the POMDP seed above.

The attention frames and graphs come from POMDP traffic seeds 610018, 610075 and 610002.

## Reproducing

Code: [Creeping-at-Unsignalized-Intersections](https://github.com/AhmadAssaad711/Creeping-at-Unsignalized-Intersections).

| Step | Command (from the repository root) |
|---|---|
| MDP training | `bash experiments/continuous_ablations/scratch_terms.sh` |
| POMDP training | `cd experiments/pomdp_v2 && python run_training.py train --arms OCM_creep OCM_base --seeds 0 1 2 3 4` |
| Selection and test | `python run_training.py select --arms OCM_creep OCM_base --seeds 0 1 2 3 4` |
| Clips | `cd website/scripts && python make_videos.py` |
| Figures | `reports/publication_figures/scripts/academic_plots.py`, `academic_attention.py --chain`, `--react`, `--timelapse` |
