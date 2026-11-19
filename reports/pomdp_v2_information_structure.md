# POMDP v2: an information structure in which a belief can matter

Started 2026-11-19 after the v1 negative result (`pomdp_v1_corner_occlusion.md`, section 11). In v1:
- nothing seen is ever hidden again;
- the belief over hidden cells stays at the base rate;
- so a memoryless policy (D) already has everything the belief (E) adds.

v2 changes what the actor can observe, so that the observation history carries safety-relevant
information that the current observation lacks. Then it tests whether a belief helps.

Code: `src/creeping/route_continuous.py` and `src/creeping/pomdp.py`, options off by default;
`experiments/pomdp_v2/`. Tests: `tests/test_pomdp_occlusion.py` (17 pass).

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

### 3.1 Step 1: information probe (2026-11-19)

Setup:
- Frozen C1 s1 policy, deterministic actions.
- Seeds 450000–450099, the same 100 seeds for every variant.
- Outputs in `~/agv-artifacts/pomdp_v2/probe/`, scores in `probe_scores.csv`.
- Planned variants not run: A_L1 and B35_L1. A was run in L2, where the prior matters most. B35 was
  dropped after B20 failed P1.

| variant | S / C / T % | P1: Y at commit | Y at commit, car in view but missed | Brier memoryless | Brier history | skill [95 % CI] | pass |
|---|---|---|---|---|---|---|---|
| v1_L1 | 89 / 3 / 8 | 0.0 % | 0.0 % | 0.136 | 0.129 | 0.052 [−0.028, 0.126] | no (P1, P2) |
| v1_L2 | 83 / 3 / 14 | 29.2 % | 0.0 % | 0.219 | 0.214 | 0.026 [−0.023, 0.074] | no (P2) |
| A_L2 | 88 / 3 / 9 | 26.3 % | 0.0 % | 0.228 | 0.224 | 0.018 [−0.038, 0.070] | no (P2) |
| B20_L1 | 88 / 1 / 11 | 2.1 % | 0.0 % | 0.197 | 0.182 | 0.076 [−0.003, 0.153] | no (P1, P2) |
| C_L1 | 84 / 2 / 14 | 3.1 % | 0.0 % | 0.142 | 0.141 | 0.008 [−0.060, 0.069] | no (P1, P2) |
| C_L2 | 81 / 3 / 16 | 28.9 % | 0.0 % | 0.212 | 0.207 | 0.022 [−0.023, 0.070] | no (P2) |
| **D_L1** | 86 / 9 / 5 | **25.8 %** | 24.7 % | 0.220 | 0.155 | **0.296 [0.234, 0.357]** | **yes** |

Interpretation:
- **v1_L1** reproduces the v1 negative result.
- **L2 (35 m sensor).** Near cars are often undetected at commitment (29 %), but they come from
  beyond the sensor range and were never seen. History cannot predict them, only the prior can,
  and the memoryless predictor already uses it.
- **A, unobserved density.** The vehicles seen so far per second do not reveal the traffic level
  well enough to improve the prediction (skill 0.02). A full density-mixture filter could in
  principle extract more. The probe's history features are the plain version of that evidence,
  and they found none, so A stops here as pre-registered.
- **B, parked van 20 m upstream.** At commitment the sensor is almost at o1's lane, and the van
  hides a near car in only 2 % of episodes.
- **C, vehicle occlusion.** Rarely hides a near car at commitment in L1 (3 %). In L2 the hidden
  near cars are again the never-seen ones.
- **D, p_detect 0.7.** Passes clearly. Almost every Y at commitment is a car that is in view but
  missed this step, and was detected before (24.7 % of 25.8 %).
  - The frozen memoryless policy collides in 9/100 episodes under D, against 3/100 under v1_L1 on
    the same seeds. Discordant pairs are 8 vs 2; exact McNemar p = 0.11, so the difference is not
    significant.
  - Caveat: with independent misses, a short memory is enough. P(missed 4 steps in a row) =
    0.3⁴ ≈ 0.8 %, so the step-3 comparison of E against the memory baseline Dm is the decisive one.

### 3.2 Step 2: belief filter for D (pre-registered 2026-11-19, before running)

**Filter.** `belief_filter="bayes"`, in `pomdp.ApproachBelief`; `tests/test_pomdp_occlusion.py`
now has 17 tests. A vehicle in a cell with visible fraction f is detected with probability f·pd. A
cell without a detection is updated as
`P[c,k] ← P[c,k](1 − f·pd) / (1 − q_c·f·pd)`, where q_c is the cell's occupancy. A detection still
makes its cell certain. The default stays `"v1"`.

**Prediction of Y from a filter:** P(an undetected car with d < 40 m) = 1 − ∏(1 − q_c), taken over
cells with centre d < 40 m and no detection.

**Script:** `experiments/pomdp_v2/validate_filter.py`.
- Same policy and seeds as the probe. The replay must reproduce the probe's Y at every step,
  verified on a 2-episode smoke test.
- The filters run passively, so the policy never sees them:
  - `bayes_pd0.7`: true pd, the primary filter;
  - `bayes_pd0.5` and `bayes_pd0.9`: misspecified pd;
  - `v1`: negative control.

**Criterion F1.** On the probe's window, the raw (uncalibrated) `bayes_pd0.7` prediction must have
a Brier skill over the memoryless logistic of at least 0.10, with the 95 % episode-bootstrap CI
above 0. Reported regardless: every filter raw and recalibrated (logistic on memoryless features +
logit of the filter, cross-fitted), and the history logistic.

**Results (2026-11-19).**
- Output: `~/agv-artifacts/pomdp_v2/filter/D_L1_filter_scores.csv`.
- The replay reproduced the probe's Y at all 7161 steps (100 episodes).
- Window: 1552 steps in 97 episodes, Y rate 0.347.

| predictor | Brier | skill over memoryless [95 % CI] |
|---|---|---|
| memoryless logistic | 0.220 | — |
| history logistic (probe) | 0.155 | 0.296 [0.232, 0.354] |
| **bayes, pd 0.7, raw (primary)** | **0.177** | **0.195 [0.134, 0.248]** |
| bayes, pd 0.7, recalibrated | 0.173 | 0.214 [0.174, 0.254] |
| bayes, pd 0.5, raw | 0.177 | 0.195 [0.134, 0.249] |
| bayes, pd 0.9, raw | 0.200 | 0.088 [0.018, 0.149] |
| bayes, pd 0.9, recalibrated | 0.179 | 0.184 [0.149, 0.218] |
| v1 filter, raw (negative control) | 0.235 | −0.071 [−0.154, 0.011] |
| v1 filter, recalibrated | 0.220 | −0.001 [−0.004, 0.003] |

- **F1 passes:** skill 0.195, with the CI above 0.
- **The v1 filter carries no information about Y beyond the current observation.** This is
  expected: it treats a visible cell without a detection as empty.
- **Robustness to the assumed pd.** Underestimating pd (0.5) costs nothing. Overestimating it
  (0.9) halves the raw skill, because the filter then forgets a missed car too fast.
- **Limitation for step 3:** the filter stays below the history logistic. That predictor uses
  constant-speed extrapolation of each tracked car, and is sharper than the grid filter for two
  reasons:
  - the grid's transition matrix spreads a tracked car over cells and speed bins;
  - the cells are treated as independent.

  The belief is therefore a valid but not optimal summary of the history. The raw memory given to
  Dm contains the information for such a tracker.

### 3.3 Step 3: training D / Dm / E under D_L1 (pre-registered 2026-11-19, before training)

**Script:** `experiments/pomdp_v2/run_training.py`. Output in `~/agv-artifacts/pomdp_v2/study_D/`.

**Common setup.**
- All arms share the D_L1 environment: v1 L1 occlusion, 60 m sensor, `p_detect=0.7`, reward
  C1 (`w_creep=1`).
- Every arm is a fine-tune of C1 s1 final, with the v1 study's budget and protocol: 100k steps,
  6 envs, critic warm-up, selection, re-validation and the 250-episode test.
- Seeds 0, 1, 2.

**Arms** (they differ only in what is appended to the actor observation):
- **D:** visibility features.
- **Dm:** D plus the per-cell detections of the 4 previous steps (`memory_frames=4`, 84 values;
  0 = none, else 0.5 + 0.5·min(v, 10)/10). This operationalises "last 4 observations of the
  visible-part features". It is raw history with no motion model and no prior; it has the same
  size as the v1 belief grid and enters the network the same way.
- **E:** D plus the 3 summaries of the Bayes filter (`belief_filter="bayes"`,
  `belief_summary_in_obs=True`): commit risk, P(undetected car d < 40 m), and P(undetected car
  40–80 m).

**Control:** frozen C1 s1 under the same observation, on the test seeds.

**Criteria.**
- **Usage**, per E seed.
  - Measurement: the action is recomputed with P(undetected car d < 40 m) set to 0, 0.25, 0.5,
    0.75 and 1, everything else fixed. States are those of the 3 s before commitment on usage
    seeds 490000–490049, a new partition.
  - Pass: the mean slope is below 0, with the 95 % episode-bootstrap CI below 0.
- **Benefit.**
  - Tests: E vs D and E vs Dm on the paired test episodes, exact McNemar per seed and pooled over
    seeds.
  - Collisions are primary (two-sided, α = 0.05). Time to arrive is compared on jointly
    successful episodes.
  - E "beats" an arm if it has significantly fewer pooled collisions, or if it is shorter in time
    (CI excluding 0) with no more pooled collisions.
- **Reading of the outcomes, fixed in advance:**
  - E > D and E ≈ Dm: memory helps, and the explicit belief adds nothing over raw memory;
  - E > D and E > Dm: the belief helps beyond memory;
  - E ≈ D: the belief helps nothing; usage decides whether E ignores it or uses it without benefit.
