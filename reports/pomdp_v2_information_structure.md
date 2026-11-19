# POMDP v2: an information structure in which a belief can matter

Started 2026-11-19 after the v1 negative result (`pomdp_v1_corner_occlusion.md`, section 11). In v1:
- nothing seen is ever hidden again;
- the belief over hidden cells stays at the base rate;
- so a memoryless policy (D) already has everything the belief (E) adds.

v2 changes what the actor can observe, so that the observation history carries safety-relevant
information that the current observation lacks. Then it tests whether a belief helps.

Code: `src/creeping/route_continuous.py` and `src/creeping/pomdp.py`, options off by default;
`experiments/pomdp_v2/`. Tests: `tests/test_pomdp_occlusion.py` (15 pass).

## 1. Method (fixed before any v2 result)

The work proceeds in four steps; each step is entered only if the previous one passes.

1. **Information probe** (no training; `experiments/pomdp_v2/probe_information.py`).
   - **Driving.** The frozen MDP checkpoint C1 s1 drives under each variant's actor observation.
     Design seeds 450000+, 100 episodes per variant.
   - **Target event Y(t).** A vehicle on o1 within 40 m of the CZ is not detected by the actor at
     step t.
   - **Predictors of Y.** Two logistic regressions, cross-fitted over episodes:
     - *memoryless:* current-observation features only;
     - *history:* the same plus past features — vehicles seen before but not now (constant-speed
       extrapolation), and vehicles seen so far per second.
   - **Evaluation window:** the 3 s up to commitment.
   - **Pass criteria (pre-registered):**
     - **P1:** Y = 1 at the commitment step in at least 5 % of episodes;
     - **P2:** Brier skill of history over memoryless is at least 0.10, with the 95 %
       episode-bootstrap CI above 0.
2. **Belief filter** for passing variants. It must beat the memoryless predictor on the same event,
   with the same criterion as P2.
3. **Training.** Arms trained alike, at least 3 seeds:
   - D: memoryless;
   - Dm: D plus its last 4 observations of the visible-part features stacked, a memory baseline;
   - E: belief summaries.

   Success criteria:
   - **Usage:** E's actions depend on the belief in the correct direction. The one-step
     dose-response slope is negative near the stop line, and its episode-bootstrap CI excludes 0.
   - **Benefit:** E beats D and Dm on paired test episodes, in collisions and/or time at equal
     safety, using exact McNemar per seed and pooled.
4. **Report** what passed and what failed at every step.

## 2. Variants

| name | option | layout | what changes |
|---|---|---|---|
| v1_L1, v1_L2 | none | L1 (60 m), L2 (35 m) | reference: the v1 information structure |
| A_L2 | `density_levels="4:0.15,12:0.5,20:0.85"` | L2 | traffic level (initial vehicles : spawn probability) drawn per episode, not observed |
| B20_L1 | `parked_van_d=20` | L1 | 8 m x 2.4 m van on o1's near shoulder, centred 20 m upstream |
| C_L1, C_L2 | `vehicle_occlusion=True` | L1, L2 | every other vehicle's footprint blocks line of sight |
| D_L1 | `p_detect=0.7` | L1 | each visible vehicle detected with probability 0.7 per step (independent draws) |

- **Simulator untouched.** B, C and D change only the actor observation. The test suite checks that
  rewards and trajectories are identical to v1 for B+C+D combined.
- **Variant A** changes the traffic itself. The level is drawn from a seed-derived stream, so the
  simulator's RNG is untouched and a seed always gives the same level.

## 3. Results

(Filled in as each step completes.)
