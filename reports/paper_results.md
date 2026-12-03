# Paper results: all tables and figures (status 2026-11-28)

The paper's results in one place, in paper order. The analyses and their pre-registrations are in
`continuous_left_turn_methods_and_results.md` (MDP, section 10) and `pomdp_v2_information_structure.md` (POMDP,
sections 3.21–3.25). Figures are in `publication_figures/`; the README there lists each figure's data and scripts.
LaTeX versions of the tables are in `publication_tables/tables.tex`.

Conventions: S / C / T = success / collision / timeout in % of test episodes. *Creep-zone speed* = mean speed
inside the creep zone. *Commitment* = the first step at which the ego can no longer stop before the conflict zone
(v²/12 > distance to the zone), or is inside it. McNemar tests are exact, pooled over seeds on paired test
episodes; discordant counts are "only first : only second".

---

## Part 1. MDP (all vehicles observed): creeping as a behaviour-shaping term

### Table M1. Creeping reward vs base reward, PPO from scratch, 5 seeds

250 test episodes per seed. Mode (pre-registered): freeze if T ≥ 50 %, else rush if creep-zone speed > 6 m/s,
else creep.

| reward | seed | S / C / T % | creep-zone speed (m/s) | mode |
|---|---|---|---|---|
| base (no creeping terms) | 0 | 70.0 / 30.0 / 0.0 | 8.3 | rush |
| | 1 | 0.0 / 0.0 / 100.0 | 0.7 | freeze |
| | 2 | 88.4 / 11.6 / 0.0 | 5.6 | creep |
| | 3 | 90.0 / 6.0 / 4.0 | 5.6 | creep |
| | 4 | 76.4 / 23.6 / 0.0 | 9.0 | rush |
| | **mean** | **65.0 / 14.2 / 20.8** | 5.8 | 2 rush, 1 freeze, 2 creep |
| creeping | 0 | 95.6 / 4.4 / 0.0 | 4.9 | creep |
| | 1 | 76.4 / 23.6 / 0.0 | 9.0 | rush |
| | 2 | 94.4 / 2.8 / 2.8 | 4.0 | creep |
| | 3 | 83.2 / 16.8 / 0.0 | 6.0 | rush |
| | 4 | 89.2 / 5.6 / 5.2 | 4.9 | creep |
| | **mean** | **87.8 / 10.6 / 1.6** | 5.8 | 3 creep, 2 rush |

- **Success, base : creeping:** 67 : 352, p 9e-48. Collisions 162 : 117 (p 0.008), timeouts 260 : 20 (p 2e-54).
- **Modes:** non-creep seeds 3/5 vs 2/5, Fisher p 1. The creeping reward removes freezing; it does not stop
  every seed from rushing.
- Base s4 and creeping s1 give identical test episodes: both learned full throttle to the 9 m/s cap
  (distinct runs, checked).

### Figure M1. `fig_mdp_terms_speed_profiles.png`: speed against position, one line per seed

![](publication_figures/fig_mdp_terms_speed_profiles.png)

### Figure M2. `fig_mdp_speed_profiles_mean.png` and `fig_mdp_speed_profiles_episodes.png`: representative MDP policies

![](publication_figures/fig_mdp_speed_profiles_mean.png)

![](publication_figures/fig_mdp_speed_profiles_episodes.png)

### Table M2 (supporting / appendix). Starting from behaviour cloning

PPO started from a BC policy (creeping teacher or stop-or-go teacher). Arm means over seeds, 250 test episodes each.

| arm | start | reward | seeds | S / C / T % | creep-zone speed (m/s) |
|---|---|---|---|---|---|
| C1 | creeping BC | creeping | 2 | 89.2 / 4.4 / 6.4 | 3.73 |
| P | creeping BC | base | 3 | 88.8 / 3.5 / 7.7 | 4.80 |
| C3 | stop-or-go BC | creeping | 2 | 85.6 / 9.2 / 5.2 | – |
| C2 | stop-or-go BC | base | 2 | 88.6 / 11.2 / 0.2 | 7.13 |
| C6 | creeping BC | creeping without the TTC term | 2 | 84.2 / 11.2 / 4.6 | – |

With a BC start the reward matters much less than from scratch; two seeds per arm cannot rank these arms.

---

## Part 2. POMDP (occlusion): what creeping is for

### Table P0. The two formulations

| | MDP | POMDP (deployable) |
|---|---|---|
| vehicles in the observation | all, within 60 m | only those in line of sight (building at the corner), within 60 m |
| conflict feature | crossing from the planned route (privileged) | crossing from the possible routes |
| other vehicles' acceleration | controller value (privileged) | finite difference of observed speed |
| TTCs | all vehicles | detected vehicles |
| extra inputs | – | visible length of the occluded approach (o1) / 60, visible fraction |
| NPCs | react to the ego through the building | **mutual occlusion**: react only after line of sight + 1.5 s reaction time |
| memory / belief | none | none |

### Table P1. Policies trained fully observed, deployed under occlusion (3.21 / 3.22)

300 paired episodes per policy, with the building vs without (seeds 600000–600299).

| policy | group | S with / without building | C with / without | collisions, discordant (with : without) | p | creep-zone speed with building (m/s) | visible o1 at commitment (m) |
|---|---|---|---|---|---|---|---|
| C1 s1 | creeping | 84.3 / 87.3 | 5.7 / 1.3 | 16 : 3 | 0.004 | 3.1 | 47.3 |
| C5 s0 | creeping | 83.7 / 94.0 | 14.0 / 4.7 | 34 : 6 | 2e-6 | 4.1 | 44.6 |
| C2 s0 | non-creeping | 76.7 / 90.7 | 20.0 / 8.7 | 42 : 8 | 1e-6 | 7.4 | 27.3 |
| C2 s1 | non-creeping | 71.7 / 86.3 | 27.3 / 13.3 | 49 : 7 | 2e-9 | 8.2 | 20.2 |
| C4 s0 | non-creeping | 62.7 / 68.3 | 37.3 / 31.7 | 25 : 8 | 0.005 | 8.6 | 18.3 |

- **Occlusion cost in success (without − with), non-creeping minus creeping: +4.8 points [0.9, 8.7], p 0.014.**
- **The sign depends on the occlusion model.** When NPCs see the ego through the building (3.21), the same
  test gives −5.4 points (p 0.0002): occlusion then protects a blind driver, because hidden cars yield early.
  C4 s0's collisions with vs without the building: 18.5 / 25.5 % (NPCs see through) vs 31.0 / 25.5 % (mutual).

### Figure P1. `fig_occlusion_speed_profiles.png`: speed profiles with and without the building

![](publication_figures/fig_occlusion_speed_profiles.png)

### Table P2. Creeping reward × occlusion, trained from scratch (3.23, the main result)

5 seeds per arm, 250 test episodes per seed, each arm tested in the world it was trained in.

| arm | trained with | S / C / T % (mean) | seed modes | creep-zone speed (m/s) |
|---|---|---|---|---|
| OCM_creep | creeping reward, building | **88.8 / 4.6 / 6.6** | 5 creep | 4.1 |
| OCM_base | base reward, building | 13.1 / 7.2 / 79.7 | 4 freeze, 1 rush | 1.9 |
| NO_creep | creeping reward, no building | 91.4 / 4.8 / 3.8 | 5 creep | 4.7 |
| NO_base | base reward, no building | 45.6 / 14.4 / 40.0 | 3 rush, 2 freeze | 3.7 |

Per seed (S / C / T %):

| arm | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| OCM_creep | 89.2 / 6.4 / 4.4 | 88.0 / 5.2 / 6.8 | 90.8 / 1.6 / 7.6 | 85.2 / 6.0 / 8.8 | 90.8 / 4.0 / 5.2 |
| OCM_base | 0 / 0.8 / 99.2 | 0 / 1.2 / 98.8 | 0 / 0 / 100 | 65.6 / 33.6 / 0.8 | 0 / 0.4 / 99.6 |
| NO_creep | 90.4 / 5.6 / 4.0 | 92.0 / 5.6 / 2.4 | 93.2 / 2.8 / 4.0 | 90.0 / 7.6 / 2.4 | 91.6 / 2.4 / 6.0 |
| NO_base | 76.0 / 24.0 / 0 | 75.6 / 24.4 / 0 | 76.4 / 23.6 / 0 | 0 / 0 / 100 | 0 / 0 / 100 |

- **P1, OCM_creep vs OCM_base, success:** 971 : 25, p 1e-250 (Holm-significant).
- **P2, interaction** [S(OCM_creep) − S(OCM_base)] − [S(NO_creep) − S(NO_base)]: **+29.8 points [26.1, 33.6]**,
  p < 1e-4 (Holm-significant).
- Under occlusion, creeping vs base on collisions: 55 : 87 (p 0.009), in favour of creeping.
- The creeping reward pays for occlusion in timeouts (29 : 64, p 4e-4), not collisions (54 : 52, p 0.92).
- Caveat: most of the interaction is the base reward freezing under occlusion. No creeping emerges without the
  creeping terms.

### Table P3. Behaviour with and without the building (3.23, `creep_info --mutual`, 300 episodes per condition)

| arm | evaluated | S / C / T % | creep-zone speed (m/s) | dwell (s) | commitment (m before the zone) | visible o1 at commitment (m) |
|---|---|---|---|---|---|---|
| OCM_creep | building | 89.5 / 5.9 / 4.7 | 3.57 | 3.41 | 0.87 | 47.9 |
| OCM_creep | no building | 90.6 / 7.6 / 1.8 | 4.60 | 2.59 | 1.53 | 47.8 |
| NO_creep | building | 84.4 / 10.6 / 5.0 | 4.52 | 2.89 | 1.55 | 44.6 |
| NO_creep | no building | 92.3 / 4.2 / 3.5 | 4.09 | 3.06 | 1.30 | 47.9 |
| NO_base | building | 38.3 / 21.9 / 39.8 | 5.47 | 1.20 | 3.76 | 27.5 |
| NO_base | no building | 47.5 / 12.7 / 39.9 | 5.49 | 1.25 | 3.77 | 47.4 |
| OCM_base | building | 13.3 / 7.3 / 79.5 | 2.01 | 2.09 | 1.47 | 42.2 |
| OCM_base | no building | 16.3 / 4.5 / 79.3 | 2.07 | 2.37 | 1.70 | 47.8 |

Only the creeping policy trained under occlusion adapts to the building: slower, longer dwell, commitment closer
to the zone, and fewer collisions than the creeping policy trained without it (5.9 vs 10.6 %).

### Table P4. Creeping-term ablation under mutual occlusion (3.24): **training, results pending**

5 seeds per arm, test as in Table P2. ✓ = term present.

| arm | band bonus | too-fast penalty | needless-stop penalty | TTC conflict term | S / C / T % | seed modes | creep-zone speed (m/s) |
|---|---|---|---|---|---|---|---|
| full creeping reward (OCM_creep) | ✓ | ✓ | ✓ | ✓ | 88.8 / 4.6 / 6.6 | 5 creep | 4.1 |
| − band bonus (K1) | – | ✓ | ✓ | ✓ | pending | pending | pending |
| − too-fast penalty (K2) | ✓ | – | ✓ | ✓ | pending | pending | pending |
| − needless-stop penalty (K3) | ✓ | ✓ | – | ✓ | pending | pending | pending |
| − TTC conflict term (K4) | ✓ | ✓ | ✓ | – | pending | pending | pending |
| no creeping terms (OCM_base) | – | – | – | – | 13.1 / 7.2 / 79.7 | 4 freeze, 1 rush | 1.9 |

Pre-registered predictions: K3 brings back freezing (≥ 2/5 seeds); K1 freezes or rushes in ≥ 2/5; K2 no
direction; K4 creeps, with more collisions.

---

## Part 3. How creeping works under occlusion: inside the policy (3.25)

50 episodes per policy, seeds 610000–610049, under mutual occlusion.

### Table P5. Where the need for information lives

| measure | OCM_creep (trained with building) | NO_creep (trained without) | test |
|---|---|---|---|
| visibility-driven braking, last 10 m before the zone (m/s²) | −0.67 (seeds −0.51 to −0.82) | −0.28 (−0.11 to −0.52) | Mann–Whitney p 0.008 |
| peak visibility-driven braking (m/s²) | −1.68, 17 m before the zone | −0.66, 9 m before | – |
| value lost to not seeing (critic) | −4.4 | −1.3 | – |
| commitment speed, visibility clamped to "clear" (m/s) | 3.2–3.9 → 4.7–6.5 (5/5 seeds) | +0.5 to +1.3 (5/5 seeds) | sign test p 0.031 |
| collisions, visibility clamped (per seed) | 6–16 % → 16–30 % | – | descriptive |

Visibility-driven braking = action with the true observation minus action with the visibility inputs set to
their building-free values at the same pose (negative = brakes because it cannot see).

### Table P6. Attention share on the occluded approach (o1) at commitment, with an o1 car visible

| policy | o1 attention share | 95 % CI | episodes |
|---|---|---|---|
| OCM_creep | 0.27 | [0.23, 0.31] | 173 |
| NO_creep | 0.35 | [0.30, 0.39] | 158 |
| C5 (MDP creeper) | 0.30 | [0.20, 0.40] | 33 |
| C1 (MDP creeper) | 0.31 | [0.22, 0.40] | 39 |
| NO_base s0 (rusher) | 0.74 | [0.68, 0.80] | 11 |
| OCM_base s3 (rusher) | 0.75 | [0.59, 0.88] | 13 |

The pre-registered prediction (creepers attend more to o1) was wrong. Attention is a softmax over visible cars:
a rusher sees about 5 cars and 14–19 m of o1, so any o1 car it sees is close and takes the weight. The need for
information is in the visibility input, not in attention. What differs between policies is whether the
occluded car is revealed before the point of no return.

### Figure P2. `fig_pomdp_inside_policy_profiles.png`: attention on o1, visibility-driven braking and speed against position

![](publication_figures/fig_pomdp_inside_policy_profiles.png)

### Figure P3. `fig_pomdp_attention_sequence.png`: one creeping episode, before / at / after commitment

![](publication_figures/fig_pomdp_attention_sequence.png)

### Figure P4. `fig_pomdp_critical_reveal.png`: a car revealed close to the zone, creeping vs non-creeping (seed 610075)

![](publication_figures/fig_pomdp_critical_reveal.png)

### Figure P5. `fig_pomdp_occluded_attention.png`: a crash into a car that got no attention, against the creeping policy attending to it (seed 610018)

![](publication_figures/fig_pomdp_occluded_attention.png)

Attention on the car that is hit: 0 before the non-creeping policy commits (the car is hidden); 0.94 for the
creeping policy while it can still stop. It holds and commits after the car has passed.
