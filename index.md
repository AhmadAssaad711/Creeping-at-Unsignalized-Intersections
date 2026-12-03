---
layout: default
title: Home
---

# Learning to Creep at Unsignalized Intersections Under Occlusion via Reward Shaping

<p class="authors">Ahmad Assaad, Khaled Ammoura, Naseem Daher · American University of Beirut</p>

<p class="code-link"><a class="button" href="https://github.com/AhmadAssaad711/Creeping-at-Unsignalized-Intersections">View the code on GitHub</a> <span>github.com/AhmadAssaad711/Creeping-at-Unsignalized-Intersections</span></p>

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

## Overview

A PPO agent makes an unprotected left turn at an unsignalised four-way
intersection in HighwayEnv, in dense traffic. The cars on the cross roads have
priority. The ego follows its route and the policy outputs one continuous
acceleration at 5 Hz. The policy reads the ego and nearby vehicles as tokens
through an attention layer.

The study compares two rewards in two settings:

- **Base reward:** progress, minus time, acceleration, risk, collision and timeout penalties.
- **Creeping reward:** the base reward plus four terms near the intersection: a creep-band bonus for speed within 0.8–4.8 m/s, an overspeed penalty above it, a needless-stop penalty when nothing is in conflict, and a TTC conflict term when path time-to-collision is under 3.5 s.
- **MDP:** all nearby vehicles are observed.
- **POMDP:** a building on the corner hides the road from the left. The policy observes only visible vehicles plus two visibility features. Occlusion is mutual: hidden drivers react to the ego 1.5 s after it becomes visible to them.

<div class="figure-grid">
  <figure>
    <a href="figures/scenario_layout.png"><img src="figures/scenario_layout.png" alt="The intersection with the building, the roads, the creep zone and the ego's route" loading="lazy" /></a>
    <figcaption>The POMDP intersection. The creeping terms apply inside the creep zone.</figcaption>
  </figure>
  <figure>
    <a href="figures/reward_terms.png"><img src="figures/reward_terms.png" alt="Creeping reward per step against speed" loading="lazy" /></a>
    <figcaption>Creeping reward per step against speed, with and without a vehicle in conflict.</figcaption>
  </figure>
</div>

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

## Every training seed

All five training seeds of each reward in the same traffic.

<div class="clip-grid">
  <div></div><div class="head">MDP, creeping reward</div><div class="head">MDP, base reward</div>
  <div class="arm">s0</div>
  <video src="media/seeds_mdp_creep_s0.mp4" poster="media/seeds_mdp_creep_s0.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_mdp_base_s0.mp4" poster="media/seeds_mdp_base_s0.jpg" autoplay muted loop playsinline></video>
  <div class="arm">s1</div>
  <video src="media/seeds_mdp_creep_s1.mp4" poster="media/seeds_mdp_creep_s1.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_mdp_base_s1.mp4" poster="media/seeds_mdp_base_s1.jpg" autoplay muted loop playsinline></video>
  <div class="arm">s2</div>
  <video src="media/seeds_mdp_creep_s2.mp4" poster="media/seeds_mdp_creep_s2.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_mdp_base_s2.mp4" poster="media/seeds_mdp_base_s2.jpg" autoplay muted loop playsinline></video>
  <div class="arm">s3</div>
  <video src="media/seeds_mdp_creep_s3.mp4" poster="media/seeds_mdp_creep_s3.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_mdp_base_s3.mp4" poster="media/seeds_mdp_base_s3.jpg" autoplay muted loop playsinline></video>
  <div class="arm">s4</div>
  <video src="media/seeds_mdp_creep_s4.mp4" poster="media/seeds_mdp_creep_s4.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_mdp_base_s4.mp4" poster="media/seeds_mdp_base_s4.jpg" autoplay muted loop playsinline></video>
</div>

<div class="clip-grid">
  <div></div><div class="head">POMDP, creeping reward</div><div class="head">POMDP, no creeping terms</div>
  <div class="arm">s0</div>
  <video src="media/seeds_pomdp_creep_s0.mp4" poster="media/seeds_pomdp_creep_s0.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_pomdp_base_s0.mp4" poster="media/seeds_pomdp_base_s0.jpg" autoplay muted loop playsinline></video>
  <div class="arm">s1</div>
  <video src="media/seeds_pomdp_creep_s1.mp4" poster="media/seeds_pomdp_creep_s1.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_pomdp_base_s1.mp4" poster="media/seeds_pomdp_base_s1.jpg" autoplay muted loop playsinline></video>
  <div class="arm">s2</div>
  <video src="media/seeds_pomdp_creep_s2.mp4" poster="media/seeds_pomdp_creep_s2.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_pomdp_base_s2.mp4" poster="media/seeds_pomdp_base_s2.jpg" autoplay muted loop playsinline></video>
  <div class="arm">s3</div>
  <video src="media/seeds_pomdp_creep_s3.mp4" poster="media/seeds_pomdp_creep_s3.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_pomdp_base_s3.mp4" poster="media/seeds_pomdp_base_s3.jpg" autoplay muted loop playsinline></video>
  <div class="arm">s4</div>
  <video src="media/seeds_pomdp_creep_s4.mp4" poster="media/seeds_pomdp_creep_s4.jpg" autoplay muted loop playsinline></video>
  <video src="media/seeds_pomdp_base_s4.mp4" poster="media/seeds_pomdp_base_s4.jpg" autoplay muted loop playsinline></video>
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
  <div class="arm">4</div>
  <video src="media/hidden4_rush.mp4" poster="media/hidden4_rush.jpg" autoplay muted loop playsinline></video>
  <video src="media/hidden4_creeping.mp4" poster="media/hidden4_creeping.jpg" autoplay muted loop playsinline></video>
  <div class="arm">5</div>
  <video src="media/hidden5_rush.mp4" poster="media/hidden5_rush.jpg" autoplay muted loop playsinline></video>
  <video src="media/hidden5_creeping.mp4" poster="media/hidden5_creeping.jpg" autoplay muted loop playsinline></video>
  <div class="arm">6</div>
  <video src="media/hidden6_rush.mp4" poster="media/hidden6_rush.jpg" autoplay muted loop playsinline></video>
  <video src="media/hidden6_creeping.mp4" poster="media/hidden6_creeping.jpg" autoplay muted loop playsinline></video>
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

### One creeping term removed

POMDP policies trained with one of the four creeping terms removed (seed 0), in
the same traffic as above.

<div class="clip-grid">
  <div></div><div class="head">Creep-band bonus removed</div><div class="head">Overspeed penalty removed</div>
  <div class="arm">K1, K2</div>
  <video src="media/ablation_K1.mp4" poster="media/ablation_K1.jpg" autoplay muted loop playsinline></video>
  <video src="media/ablation_K2.mp4" poster="media/ablation_K2.jpg" autoplay muted loop playsinline></video>
  <div></div><div class="head">Needless-stop penalty removed</div><div class="head">TTC conflict term removed</div>
  <div class="arm">K3, K4</div>
  <video src="media/ablation_K3.mp4" poster="media/ablation_K3.jpg" autoplay muted loop playsinline></video>
  <video src="media/ablation_K4.mp4" poster="media/ablation_K4.jpg" autoplay muted loop playsinline></video>
</div>

## Documentation

A [short guide to the work and the code](documentation.html): the problem, the
reward, the two settings, how the clips were selected, and the commands that
reproduce them. The full documentation is in the
[repository](https://github.com/AhmadAssaad711/Creeping-at-Unsignalized-Intersections).
