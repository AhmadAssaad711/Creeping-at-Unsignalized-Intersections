---
layout: default
title: Home
---

# creeping: learning to creep at occluded intersections

<p class="code-link"><a class="button" href="https://github.com/AhmadAssaad711/agv_Unstructured_Labs/tree/left-turn-sim-fixes/research/creeping">View the code on GitHub</a> <span>github.com/AhmadAssaad711/agv_Unstructured_Labs</span></p>

## Overview

A PPO agent makes an unprotected left turn at an unsignalised four-way
intersection in HighwayEnv, in dense traffic. The cars on the cross roads have
priority. The ego follows its route and the policy outputs one continuous
acceleration at 5 Hz. The policy reads the ego and nearby vehicles as tokens
through an attention layer.

The study compares two rewards in two settings:

- **Base reward:** progress, minus time, acceleration, risk, collision and timeout penalties.
- **Creeping reward:** the base reward plus four terms near the intersection: a bonus for speed within 0.8–4.8 m/s, a penalty above it, a penalty for stopping when nothing is in conflict, and a conflict term when path time-to-conflict is under 3.5 s.
- **MDP:** all nearby vehicles are observed.
- **POMDP:** a building on the corner hides the road from the left. The policy observes only visible vehicles plus two visibility features. Occlusion is mutual: hidden drivers react to the ego 1.5 s after it becomes visible to them.

## Policies compared

| Label | Reward | MDP policy | POMDP policy |
|---|---|---|---|
| C | Creeping reward | `C5_scratch_creepR` seed 0 | `OCM_creep` seed 0 |
| B1 | Base reward (seed that rushes) | `C4_scratch_baseR` seed 0 | `OCM_base` seed 3 |
| B2 | Base reward (seed that freezes) | `C4_scratch_baseR` seed 1 | `OCM_base` seed 0 |

All policies are trained from scratch for 500k steps. The POMDP base-reward
policies have no creeping terms.

## At the intersection

Each policy in the same traffic. The ego is the green car with the blue label.
The building is grey; cars the ego cannot see are outlined in red; green lines
show the policy's attention, with width proportional to the weight. A clip ends
at arrival, collision or the time limit.

<div class="clip-grid">
  <div></div><div class="head">MDP</div><div class="head">POMDP</div>
  <div class="arm">C</div>
  <video src="media/mdp_creeping.mp4" poster="media/mdp_creeping.jpg" autoplay muted loop playsinline></video>
  <video src="media/pomdp_creeping.mp4" poster="media/pomdp_creeping.jpg" autoplay muted loop playsinline></video>
  <div class="arm">B1</div>
  <video src="media/mdp_base_rush.mp4" poster="media/mdp_base_rush.jpg" autoplay muted loop playsinline></video>
  <video src="media/pomdp_base_rush.mp4" poster="media/pomdp_base_rush.jpg" autoplay muted loop playsinline></video>
  <div class="arm">B2</div>
  <video src="media/mdp_base_freeze.mp4" poster="media/mdp_base_freeze.jpg" autoplay muted loop playsinline></video>
  <video src="media/pomdp_base_freeze.mp4" poster="media/pomdp_base_freeze.jpg" autoplay muted loop playsinline></video>
</div>

## Scenarios

### Hidden car

Traffic in which B1 collides with a car from the occluded road (POMDP). The
same traffic is run with C.

<div class="clip-grid">
  <div></div><div class="head">B1</div><div class="head">C</div>
  <div class="arm">1</div>
  <video src="media/hidden1_rush.mp4" poster="media/hidden1_rush.jpg" autoplay muted loop playsinline></video>
  <video src="media/hidden1_creeping.mp4" poster="media/hidden1_creeping.jpg" autoplay muted loop playsinline></video>
  <div class="arm">2</div>
  <video src="media/hidden2_rush.mp4" poster="media/hidden2_rush.jpg" autoplay muted loop playsinline></video>
  <video src="media/hidden2_creeping.mp4" poster="media/hidden2_creeping.jpg" autoplay muted loop playsinline></video>
  <div class="arm">3</div>
  <video src="media/hidden3_rush.mp4" poster="media/hidden3_rush.jpg" autoplay muted loop playsinline></video>
  <video src="media/hidden3_creeping.mp4" poster="media/hidden3_creeping.jpg" autoplay muted loop playsinline></video>
</div>

In scene 1, C enters the intersection and is then held up by traffic until the
time limit.

### Building on and off

C in the same traffic with and without the building.

<div class="clip-grid">
  <div></div><div class="head">Building</div><div class="head">No building</div>
  <div class="arm">C</div>
  <video src="media/pomdp_creeping.mp4" poster="media/pomdp_creeping.jpg" autoplay muted loop playsinline></video>
  <video src="media/adapt_no_building.mp4" poster="media/adapt_no_building.jpg" autoplay muted loop playsinline></video>
</div>

## Speed profiles

Mean speed against position relative to the stop line for the five training
seeds of each MDP reward. The blue band is the creep band (0.8–4.8 m/s) and the
grey area the creep zone. Labels give each seed's mean speed in the creep zone.

<div class="figure-grid">
  <figure>
    <a href="figures/mdp_seeds_creeping_reward.png"><img src="figures/mdp_seeds_creeping_reward.png" alt="Speed against position, creeping reward, five seeds" loading="lazy" /></a>
    <figcaption>Creeping reward.</figcaption>
  </figure>
  <figure>
    <a href="figures/mdp_seeds_base_reward.png"><img src="figures/mdp_seeds_base_reward.png" alt="Speed against position, base reward, five seeds" loading="lazy" /></a>
    <figcaption>Base reward.</figcaption>
  </figure>
</div>

## Visibility and braking

One POMDP episode, C against B1. Braking due to occlusion is the commanded
acceleration with the visibility features set to their no-building values,
minus the actual commanded acceleration.

<div class="figure-grid">
  <figure>
    <a href="figures/chain_1_visible_road.png"><img src="figures/chain_1_visible_road.png" alt="Visible length of the occluded road against position" loading="lazy" /></a>
    <figcaption>Visible length of the occluded road. Triangles: the car comes into view. Circles: commitment.</figcaption>
  </figure>
  <figure>
    <a href="figures/chain_2_braking_hidden.png"><img src="figures/chain_2_braking_hidden.png" alt="Braking due to occlusion against position" loading="lazy" /></a>
    <figcaption>Braking due to occlusion.</figcaption>
  </figure>
</div>

## Attention

The same episode when the hidden car comes into view. Trails show recent motion
and the arrow the commanded acceleration (dark red is braking).

<div class="figure-grid three">
  <figure><img src="figures/timelapse_noncreeping_a.png" alt="B1, 1 s before the car is visible" loading="lazy" /><figcaption>B1, 1 s before the car is visible.</figcaption></figure>
  <figure><img src="figures/timelapse_noncreeping_b.png" alt="B1, car visible" loading="lazy" /><figcaption>B1, car visible. Already committed.</figcaption></figure>
  <figure><img src="figures/timelapse_noncreeping_c.png" alt="B1, impact" loading="lazy" /><figcaption>B1, impact.</figcaption></figure>
  <figure><img src="figures/timelapse_creeping_a.png" alt="C, 1 s before the car is visible" loading="lazy" /><figcaption>C, 1 s before the car is visible.</figcaption></figure>
  <figure><img src="figures/timelapse_creeping_b.png" alt="C, car visible" loading="lazy" /><figcaption>C, car visible. Not committed.</figcaption></figure>
  <figure><img src="figures/timelapse_creeping_c.png" alt="C, commitment" loading="lazy" /><figcaption>C, commitment after the car has passed.</figcaption></figure>
</div>

Time 0 is the moment the car becomes visible. The response to the car is the
commanded acceleration minus the commanded acceleration with that car's token
removed. The stopping margin is the distance to the conflict zone minus the
braking distance v²/12; below zero the ego cannot stop before the zone.

<div class="figure-grid">
  <figure><a href="figures/react_1_attention.png"><img src="figures/react_1_attention.png" alt="Attention on the car against time" loading="lazy" /></a><figcaption>Attention weight on the car.</figcaption></figure>
  <figure><a href="figures/react_2_response.png"><img src="figures/react_2_response.png" alt="Response to the car against time" loading="lazy" /></a><figcaption>Response to the car.</figcaption></figure>
  <figure><a href="figures/react_3_speed.png"><img src="figures/react_3_speed.png" alt="Speed against time" loading="lazy" /></a><figcaption>Speed.</figcaption></figure>
  <figure><a href="figures/react_4_stopping_margin.png"><img src="figures/react_4_stopping_margin.png" alt="Stopping margin against time" loading="lazy" /></a><figcaption>Stopping margin.</figcaption></figure>
</div>

## Documentation

A [short guide to the work and the code](documentation.html): the problem, the
reward, the two settings, how the clips were selected, and the commands that
reproduce them. The full documentation is in the
[repository](https://github.com/AhmadAssaad711/agv_Unstructured_Labs/tree/left-turn-sim-fixes/research/creeping).
