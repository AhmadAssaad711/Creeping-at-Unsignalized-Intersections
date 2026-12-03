# POMDP v2: an information structure in which a belief can matter

Started 2026-11-19 after the v1 negative result (`pomdp_v1_corner_occlusion.md`, section 11). In v1:
- nothing seen is ever hidden again;
- the belief over hidden cells stays at the base rate;
- so a memoryless policy (D) already has everything the belief (E) adds.

v2 changes what the actor can observe, so that the observation history carries safety-relevant
information that the current observation lacks. Then it tests whether a belief helps.

Code: `src/creeping/route_continuous.py` and `src/creeping/pomdp.py`, options off by default;
`experiments/pomdp_v2/`. Tests: `tests/test_pomdp_occlusion.py` (23 pass).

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


**Results (2026-11-21; 250 test episodes per seed, paired).**

| arm | collisions per seed (0 / 1 / 2) | mean | success (mean) | timeouts (mean) | time to arrive (s, per seed) |
|---|---|---|---|---|---|
| D | 4.8 / 3.2 / 7.6 % | 5.2 % | 87.3 % | 7.5 % | 14.2 / 13.9 / 13.8 |
| Dm | 7.2 / 9.2 / 5.6 % | 7.3 % | 87.7 % | 4.9 % | 14.8 / 13.2 / 15.0 |
| E | 5.6 / 6.0 / 6.8 % | 6.1 % | 87.5 % | 6.4 % | 14.2 / 15.1 / 15.5 |

- **Usage: pass on all three seeds.** The slope of the action against P(undetected car < 40 m) is
  −0.033, −0.048 and −0.043. Every 95 % CI is below 0.
  - The effect is small: going from P = 0 to P = 1 lowers the commanded acceleration by only
    0.15–0.22 m/s².
- **Benefit: null.**
  - Pooled collisions, D vs E: 33 : 40 (p 0.48). Dm vs E: 41 : 32 (p 0.35). No per-seed test is
    significant.
  - E is slower than D: +0.14, +1.15 and +1.79 s on jointly successful episodes (95 % CI ± 0.15–0.18
    s), with no fewer collisions. By the pre-registered rule, E does not beat D or Dm.
- **Reading (pre-registered branch "E ≈ D"):** the trained policy uses the belief, but the use is
  weak and buys nothing. The cost is time.
  - Raw memory (Dm) is not better than D either; descriptively it is the worst arm on collisions.
- **Frozen control C (C1 s1, same sensor, no visibility features; descriptive).** S 89.6 %,
  C 6.4 %, T 4.0 %.
  - The first run crashed: the frozen policy takes 203 inputs, and D adds two features. It was
    re-run without them, as in v1.
  - Each arm's three seeds, paired against C's single run on the same episodes:

    | arm | collisions (only C : only arm) | p | timeouts (only C : only arm) | p |
    |---|---|---|---|---|
    | D | 40 : 31 | 0.34 | 15 : 41 | 0.0007 |
    | Dm | 37 : 44 | 0.51 | 22 : 29 | 0.40 |
    | E | 37 : 35 | 0.91 | 15 : 33 | 0.013 |
    | F | 48 : 35 | 0.19 | 22 : 62 | < 0.001 |

  - C's episodes count once per seed, so these p-values are optimistic.
  - **No trained arm is safer than the frozen MDP policy.** What 100k steps of POMDP fine-tuning buys
    is caution: more timeouts, not fewer collisions. The null results of steps 3 and 4 therefore
    sit on a training procedure that does not improve safety at all under this observation model.
    Step 5 (section 3.13) tests whether that is a budget limit.

### 3.4 Architectural review and new lines of work (2026-11-19, before running)

The pipeline has three layers: what is hidden (information structure), how the history is
summarised (belief), and how the summary reaches the policy (interface).

**1. Information structure: static occluders cannot re-hide a car in this layout.**
- Geometry with the parked van on o1's near shoulder:
  - Van 8 m upstream: visible stretch of o1 at the stop-line pose 0–26 m; with the ego 2.6 m
    further back, 0–8 m.
  - Van 12 m upstream: 0–46 m at the stop line; 0–14 m with the ego 2.6 m back.
- The visible stretch always starts at the conflict zone and only grows as the ego advances.
  Approaching cars move toward the CZ, so they move into view, never out of it.
- Consequence: a static occluder produces never-seen cars, not re-hidden ones, so the history
  cannot help. This explains why v1, B and the L2 variants fail P2.
- **Prediction, to be tested:** B8_L1 (van 8 m upstream) fails P2.
- Hidden state that history can reveal must therefore come from:
  - the perception channel: missed detections, D;
  - moving occluders: C, rare at commitment here;
  - hidden intent: not tested yet.
- **New variant D2_L1:** bursty dropouts (`miss_persistence=0.9`). A per-vehicle two-state Markov
  chain with the same 30 % miss rate as D, and a mean dropout of 10 steps (2 s). Checked:
  simulated miss rate 0.300, mean burst 10.1 steps.
  - This is the realistic form of perception dropouts.
  - Independent misses (D) are almost fully covered by a 4-step memory, since 0.3⁴ < 1 %.
    Bursts are not.
- **Probe:** B8_L1 and D2_L1, with the step-1 criteria unchanged.

**2. Interface: the belief enters through a weak path.**
- In v1 E and v2 E, belief inputs join *after* the attention, through zero-initialised weights.
  A 100k-step fine-tune must create the dependence from nothing. v1 E never did.
- The policy already reacts to vehicle tokens. New option `track_tokens`, with ideal data
  association by vehicle identity:
  - a missed vehicle's track is coasted at constant velocity and shown as a vehicle token in a free
    slot;
  - `"hold"`: shown with presence 1 for K steps;
  - `"bayes"`: shown with presence equal to its existence probability.
    - Hazard 0.02 per step.
    - Missed-detection likelihood: independent for D. For D2 it uses the burst chain: the first
      miss is strong evidence, since P(burst starts) is 0.043; later misses are weak, since
      P(burst ends) is 0.1.
    - Tokens with presence ≤ 0.5 are masked by the attention.
- This needs no new weights, so the **frozen** C1 s1 can use it zero-shot.
- **Experiment:** `experiments/pomdp_v2/zero_shot_tokens.py`.
  - Frozen C1 s1, pilot seeds 470000–470199, 200 paired episodes per arm.
  - Under D: none / hold4 / hold15 / bayes. Under D2: the same four arms. Plus `full`
    (p_detect 1) as the upper reference.
  - **Primary test:** collisions, bayes vs none under D, exact McNemar, two-sided α = 0.05.
  - **Secondary tests:** the same comparison under D2; hold vs none; bayes vs hold4.

**3. Belief quality.** The grid filter is below a constant-speed tracker (step 2). The token belief
is a tracker. If tokens help, step 3 gains an E_tok arm (fine-tune with track tokens), compared with
Dm_tok (hold4).

**Probe results for the new variants (2026-11-19):** 100 episodes, seeds 450000–450099, same scoring as
section 3.1.

| variant | S / C / T % | P1: Y at commit | Y at commit, car seen before | skill [95 % CI] | pass |
|---|---|---|---|---|---|
| B8_L1 | 86 / 5 / 9 | 24.7 % | 0.0 % | 0.019 [−0.052, 0.085] | no (P2) |
| D2_L1 | 84 / 11 / 5 | 17.7 % | 16.7 % | 0.170 [0.074, 0.267] | **yes** |

- **B8 confirms the geometric prediction.** The van hides near cars at commitment often (25 %), but
  none had been seen before, so history cannot predict them.
- **D2 passes.**
  - The frozen memoryless policy collides in 11/100 episodes, against 3/100 under v1_L1 and 9/100
    under D, on the same seeds.
  - The probe's history features (constant-speed extrapolation of every car ever tracked) gain less
    than under D, 0.17 vs 0.30. Within a 2 s dropout, the extrapolation error grows.

**Zero-shot token results (pilot, 2026-11-19):** frozen C1 s1, seeds 470000–470199, 200 paired
episodes per arm. Discordant pairs are given as (only first arm collides : only second arm collides).

| arm | S / C / T % | time to arrive (s) | collisions with partner hidden at commit |
|---|---|---|---|
| none (D) | 86.5 / 7.5 / 6.0 | 14.30 | 6 |
| hold4 | 84.0 / 5.5 / 10.5 | 15.04 | 1 |
| hold15 | 84.0 / 5.0 / 11.0 | 15.03 | 1 |
| bayes | 87.0 / 4.0 / 9.0 | 14.85 | 3 |
| full (p_detect 1) | 87.5 / 3.5 / 9.0 | 14.92 | 0 |
| D2_none | 87.5 / 10.0 / 2.5 | 14.22 | 12 |
| D2_hold4 | 90.5 / 5.5 / 4.0 | 14.68 | 4 |
| D2_hold15 | 84.0 / 6.0 / 10.0 | 15.26 | 4 |
| D2_bayes | 86.5 / 7.5 / 6.0 | 14.50 | 7 |

| comparison | collisions, discordant | p (exact) | other |
|---|---|---|---|
| **none vs bayes (primary)** | 9 : 2 | 0.065 | time +0.59 ± 0.12 s |
| none vs full | 11 : 3 | 0.057 | time +0.70 ± 0.11 s |
| bayes vs full | 4 : 3 | 1.00 | time +0.10 ± 0.07 s |
| none vs hold4 | 8 : 4 | 0.39 | timeouts 6 : 15, p 0.078 |
| D2_none vs D2_hold4 | 12 : 3 | 0.035 | timeouts 3 : 6 |
| D2_none vs D2_bayes | 12 : 7 | 0.36 | |
| D2_none vs D2_hold15 | 14 : 6 | 0.12 | timeouts 3 : 18, p 0.0015 |
| D2_bayes vs full | 10 : 2 | 0.039 | |
| D2_none vs full | 16 : 3 | 0.004 | timeouts 2 : 15, p 0.002 |

- **The primary test fails at α = 0.05 (p = 0.065).** The direction favours bayes, 7.5 % → 4.0 %.
- **The test was underpowered.** Even perfect detection is not significantly safer than none under D
  at N = 200 (p = 0.057). The information loss from D costs this policy only about 4 points.
- **Under D, bayes tokens reproduce perfect detection.** The match holds for collisions (4.0 vs 3.5 %,
  4 : 3 discordant), timeouts (9.0 vs 9.0 %) and time (+0.10 s), with no training and no new weights.
  The slower arrival is the same in `full`: the policy yields to cars it now sees. It is not added
  caution.
- **Under D2, the information loss is significant** (none vs full, p = 0.004). Here hold4 is the best
  arm (p = 0.035, a secondary test, uncorrected), and bayes is not, staying worse than full (p = 0.039).
  - Post-hoc explanation, not tested: with the D2 likelihood, existence falls to 0.68 after the first
    miss and then by about 6 % per miss. It crosses the 0.5 mask after 6 misses (1.2 s), while the
    mean burst lasts 2 s. The track disappears mid-burst.
  - hold15 keeps stale tracks too long: timeouts rise 2.5 → 10 % (p = 0.0015).
- These are pilot results. They decide nothing on their own, so a confirmatory run follows.

**Confirmatory run (pre-registered 2026-11-19, after the pilot and before running):**
- Fresh seeds 500000–500599 (new partition), 600 paired episodes, frozen C1 s1.
- Arms: none, bayes, full, D2_none, D2_hold4, D2_bayes.
- Tests, both on collisions with exact McNemar, two-sided, Holm-corrected over the two, α = 0.05:
  - (1) bayes vs none under D;
  - (2) D2_hold4 vs D2_none.
- Expected power from the pilot discordance: test 1 about 33 discordant pairs; test 2 about 45.
- Nothing is tuned on the pilot. In particular the bayes hazard and the 0.5 mask stay unchanged under D2.
  Any fix for D2 is a new pre-registered arm on new seeds.
- Also reported: timeouts, success, time to arrive and D2_bayes.
- Output: `~/agv-artifacts/pomdp_v2/zero_shot_tokens_confirm/`.

**Confirmatory results (2026-11-20):** 600 paired episodes per arm, seeds 500000–500599.

| arm | S / C / T % | time to arrive (s) | collisions with partner hidden at commit |
|---|---|---|---|
| none (D) | 84.8 / 9.0 / 6.2 | 14.20 | 16 |
| bayes | 87.0 / 3.8 / 9.2 | 14.85 | 5 |
| full (p_detect 1) | 88.0 / 2.2 / 9.8 | 14.98 | 1 |
| D2_none | 85.0 / 11.0 / 4.0 | 14.38 | 28 |
| D2_hold4 | 86.8 / 7.5 / 5.7 | 14.71 | 23 |
| D2_bayes | 85.0 / 9.0 / 6.0 | 14.52 | 26 |

| comparison | collisions, discordant | p (exact) | timeouts, discordant | time (s) |
|---|---|---|---|---|
| **(1) none vs bayes** | 39 : 8 | 5.5 × 10⁻⁶ (Holm 1.1 × 10⁻⁵) | 16 : 34, p 0.015 | +0.59 ± 0.07 |
| **(2) D2_none vs D2_hold4** | 38 : 17 | 0.0065 (Holm 0.0065) | 12 : 22, p 0.12 | +0.33 ± 0.10 |
| bayes vs full | 15 : 5 | 0.041 | 15 : 19 | +0.08 ± 0.06 |
| none vs full | 45 : 4 | < 10⁻⁶ | 19 : 41, p 0.006 | +0.70 ± 0.09 |
| D2_none vs D2_bayes | 33 : 21 | 0.13 | 10 : 22, p 0.050 | +0.16 ± 0.09 |
| D2_hold4 vs D2_bayes | 10 : 19 | 0.14 | 14 : 16 | −0.16 ± 0.06 |
| D2_none vs full | 60 : 7 | < 10⁻⁶ | 9 : 44, p < 10⁻⁴ | +0.58 ± 0.11 |
| D2_bayes vs full | 47 : 6 | < 10⁻⁶ | 11 : 34, p 0.0008 | +0.41 ± 0.09 |

- **Both pre-registered tests pass.** This is the first positive result of the POMDP line: a belief
  over missed vehicles, given to the policy as vehicle tokens, makes the frozen MDP policy safer
  without any training.
  - Under D, collisions fall 9.0 → 3.8 % (−58 %).
  - Under D2, hold4 tokens cut collisions 11.0 → 7.5 % (−32 %).
- **The cost is time.**
  - Under D, arrival is 0.59 s later and timeouts rise 6.2 → 9.2 %.
  - Perfect detection costs the same (+0.70 s, timeouts 9.8 %). So this is the price of seeing the
    traffic, not extra caution from the tokens.
- **The gap to perfect detection is smaller but not closed.**
  - Under D: bayes 3.8 % vs 2.2 %, p = 0.041.
  - Under D2 it is large: best arm 7.5 % vs 2.2 %. Bayes tokens under D2 are not significantly
    better than none.
- **Next step.** Bursty dropouts (D2) are the open problem; section 3.6 tests why tokens recover less
  there.

### 3.5 Step 3b: fine-tuned token arms under D_L1 (pre-registered 2026-11-19, before training)

**Why.** Section 3.4 showed that the frozen policy already reads coasted tracks given as vehicle
tokens. The step-3 arm E instead adds new zero-initialised inputs. The token arms test the same
belief delivered through the interface the policy already has.

**Arms.** Same protocol, budget, seeds 0–2, selection and test seeds as step 3 (`run_training.py`).
- `E_tok`: D + track tokens with Bayesian existence (`track_tokens="bayes"`, hazard 0.02,
  p_detect 0.7).
- `Dm_tok`: D + track tokens held for 4 steps (`track_tokens="hold"`); this is memory in token form.

**Criteria.** All collision tests below use pooled exact McNemar, two-sided, α = 0.05.
- **Usage.** Re-test each selected checkpoint on the same 250 test seeds with the tokens removed
  (`run_training.py ablate`).
  - Usage means more collisions without tokens than with them.
  - Dose-response on a single input is not used: token presence also feeds the aux TTC features.
- **Benefit.**
  - Primary: E_tok vs D on collisions.
  - Secondary: Dm_tok vs D, E_tok vs Dm_tok, E_tok vs E.
  - Also reported: time to arrive on jointly successful episodes, timeouts, and the frozen control.
- **Prediction from the pilot.** E_tok ≈ Dm_tok, both safer than D. Under independent misses a
  4-step hold already covers 99 % of dropouts, so the Bayesian weighting has little to add under D.
  A Bayes-vs-hold difference, if any, belongs to D2.


**Results (2026-11-22; 250 paired test episodes per seed).**

| arm | collisions per seed (0 / 1 / 2) | mean | timeouts (mean) | without tokens: collisions per seed |
|---|---|---|---|---|
| E_tok | 4.0 / 5.2 / 5.6 % | 4.9 % | 8.0 % | 7.6 / 8.8 / 12.4 % |
| Dm_tok | 4.4 / 4.4 / 4.0 % | 4.3 % | 7.5 % | 6.8 / 7.2 / 10.8 % |
| D (ref.) | 4.8 / 3.2 / 7.6 % | 5.2 % | 7.5 % | — |

- **Usage: strong in both arms.** Removing the tokens raises collisions sharply. E_tok without
  tokens against E_tok: 50 : 15 (p < 0.0001). Dm_tok: 45 : 15 (p 0.0001). Timeouts fall without
  them (11 : 36 and 4 : 34).
- **Benefit: null on every pre-registered comparison** (pooled collisions, only first : only second):
  - D vs E_tok (primary): 29 : 27, p 0.89;
  - D vs Dm_tok: 34 : 27, p 0.44;
  - Dm_tok vs E_tok: 24 : 29, p 0.58;
  - E vs E_tok: 41 : 32, p 0.35.
  - Secondary for step 4: E_tok vs F, 33 : 31, p 0.90.
- **The same pattern as F (section 3.10).** Each token arm learns to rely on its tokens: take them
  away and it is worse than D. Yet with the tokens it is no safer than D, which never had them. The
  memory is used, but it substitutes for what D learns without it, rather than adding to it.
- With the four trained arms (E, E_tok, Dm_tok, F) and the frozen control, the conclusion is
  consistent: **no observation of the hidden traffic lowers collisions below D's, or below the
  frozen MDP policy's, at this budget.** That matches the 3.8 diagnosis: about 90 % of the remaining
  collisions are gap acceptances against traffic the ego could already see.

### 3.6 Why tokens recover less under bursty dropouts (pre-registered 2026-11-20, before running)

Under D2, the best token arm (hold4, 7.5 %) stays far from perfect detection (2.2 %). Three hypotheses,
each isolated by one change. All arms use the frozen C1 s1 under D2_L1, with no training.

| hypothesis | mechanism | test (control → change) |
|---|---|---|
| H1 duration | hold4 (0.8 s) and bayes (masked after about 1.2 s) drop the track before a 2 s burst ends | D2_hold4 → D2_hold10 (2 s) |
| H2 presence magnitude | bayes tokens under D2 carry presence 0.5–0.68, and the policy, trained on presence 1, discounts them | D2_bayes → D2_bayes_bin (presence 1 while existence > 0.5) |
| H3 prediction error | over a long burst, constant-velocity coasting drifts from the car's real position (IDM braking or accelerating); stale tracks mislead | D2_hold10 → D2_hold10_oracle (track at the car's true state; diagnostic only) |

- **Design.** Fresh seeds 510000–510599, 600 paired episodes.
  - Arms: D2_none, D2_hold4, D2_hold10, D2_bayes, D2_bayes_bin, D2_hold10_oracle, and full as the
    reference.
- **Tests.** Collisions, exact McNemar, Holm over H1–H3, two-sided α = 0.05. Timeouts and time are
  reported with every test: the pilot's hold15 raised timeouts.
- **Interpretation, fixed before the data.**
  - H3 positive and H1 null: the gap is a prediction problem. The next step is a better motion model
    for tracks (lane-following IDM-aware prediction), not a better existence model.
  - H1 positive: memory length matters. The step-3b E_tok/Dm_tok question then belongs to D2.
  - H2 positive: the belief must be encoded as presence 1 plus a separate uncertainty channel, not as
    a soft presence.
  - Remaining gap D2_hold10_oracle vs full: tracks of cars that were never detected. Memory cannot
    remove this part.
- **Code.** New options `track_presence` ("soft" | "binary") and `track_oracle_state`, both off by
  default; 19 tests.
- Output: `~/agv-artifacts/pomdp_v2/zero_shot_tokens_d2diag/`.

**Results (2026-11-20):** 600 paired episodes per arm, seeds 510000–510599.

| arm | S / C / T % | time to arrive (s) |
|---|---|---|
| D2_none | 86.8 / 9.2 / 4.0 | 14.25 |
| D2_hold4 | 89.5 / 6.0 / 4.5 | 14.70 |
| D2_hold10 | 87.5 / 5.7 / 6.8 | 15.00 |
| D2_bayes | 87.3 / 8.0 / 4.7 | 14.51 |
| D2_bayes_bin | 88.3 / 7.2 / 4.5 | 14.70 |
| D2_hold10_oracle | 90.0 / 5.0 / 5.0 | 14.86 |
| full (p_detect 1) | 88.3 / 3.0 / 8.7 | 14.97 |

| test | collisions, discordant | p (exact) | timeouts, discordant | time (s) |
|---|---|---|---|---|
| H1: D2_hold4 vs D2_hold10 | 18 : 16 | 0.86 | 11 : 25, p 0.029 | +0.33 ± 0.07 |
| H2: D2_bayes vs D2_bayes_bin | 22 : 17 | 0.52 | 13 : 12 | +0.20 ± 0.05 |
| H3: D2_hold10 vs D2_hold10_oracle | 11 : 7 | 0.48 | 18 : 7, p 0.043 | −0.18 ± 0.05 |
| D2_none vs D2_hold4 (replication of 3.4) | 35 : 16 | 0.011 | 15 : 18 | +0.42 ± 0.09 |
| D2_hold10_oracle vs full | 21 : 9 | 0.043 | 7 : 29, p 0.0003 | +0.16 ± 0.05 |

- **All three hypotheses fail on collisions** (Holm: none significant).
  - Longer memory, binary presence and even perfect track prediction leave collisions at 5–7 %.
  - This is a clean negative result. Within the frozen policy, the token memory already delivers
    what perfect tracking of previously-seen cars can deliver.
- **Secondary effects, on time only:**
  - Longer holds raise timeouts (H1, p = 0.029).
  - Perfect prediction lowers them (H3, p = 0.043, −0.18 s). Coasting error makes phantom cars that
    block the ego; it does not cause crashes.
- **The hold4 effect replicates** on a third seed set (9.2 → 6.0 %, p = 0.011).
- **Bayes vs hold4 under D2:** bayes is worse in all three seed sets (point estimates 7.5/5.5,
  9.0/7.5, 8.0/6.0 %). Neither duration nor binarisation explains it. It stays an open,
  unexplained difference.
- **What remains.** The remaining gap (oracle tracks 5.0 % vs full 3.0 %, p = 0.043) is, by the
  pre-registered reading, cars the actor never detected. A collision-attribution replay follows
  (`attribute_collisions.py`, post hoc).

**Collision attribution (post hoc, 2026-11-20; `attribute_collisions.py`).** The collision episodes of
each arm were replayed; all 221 + 91 collisions were reproduced. The partner's status is classified at
the commitment step.

| arm | collisions | detected | tracked, shown | tracked, masked | track dropped | never detected, in view | before commitment (ir lanes) |
|---|---|---|---|---|---|---|---|
| D2_none | 55 | 20 | – | – | 24 | 4 | 7 |
| D2_hold4 | 36 | 13 | 2 | – | 16 | 1 | 4 |
| D2_hold10 | 34 | 16 | 6 | – | 5 | 3 | 4 |
| D2_hold10_oracle | 30 | 14 | 4 | – | 5 | 3 | 4 |
| D2_bayes | 48 | 18 | 5 | 18 | 0 | 2 | 5 |
| D2_bayes_bin | 43 | 19 | 6 | 11 | 0 | 1 | 5 + 1 out of view |
| full | 18 | 18 | – | – | – | – | 0 |

The median missed-run length at commitment is 9–19 steps (1.8–3.8 s) for dropped and masked tracks,
against 2–6 steps for shown tracks.

- **The pre-registered reading of the remaining gap was wrong.** Cars never detected explain only 1–4
  collisions per arm. The gap has three other components:
  1. **Policy floor.** 13–20 collisions per arm have the partner *detected* at commitment, the same
     as full (18). This is the MDP policy's own error rate, not an information problem.
  2. **Long bursts.** These are tracks dropped (hold) or masked (bayes) during a burst longer than
     the memory. Under bayes, 18 of 48 collisions are tracks the filter kept but masked at existence
     ≤ 0.5, with a median of 9 missed steps. This confirms descriptively the explanation in section
     3.4, so bayes fails under D2 on duration. hold10 still drops 5, at a median of 19 steps.
  3. **Pre-commitment collisions** with vehicles already inside the intersection (internal lanes ir0
     and ir3, mostly turning traffic), while the ego creeps. There are 4–7 per D2 arm and none under
     full: in-view cars that are missed while the ego creeps near their path.
- **Why H1 failed.** hold10 cuts dropped tracks 16 → 5 and adds shown-but-collided (2 → 6) and detected
  (13 → 16) cases. With N = 600, the net change is zero.
- These counts are descriptive and post hoc; the experiment in section 3.7 tests them.

### 3.7 Memory ceiling under D2 (pre-registered 2026-11-20, before running)

**Question.** Does memory without a time limit close the gap to full, apart from the policy floor and
the pre-commitment collisions?

**Arms.** Frozen C1 s1 under D2_L1, fresh seeds **520000–520599**, 600 paired episodes.
- D2_none, D2_hold4 and D2_hold10_oracle.
- `D2_holdinf`: tracks kept until the vehicle is beyond sensor range + 20 m, constant-velocity coasting.
- `D2_holdinf_oracle`: the same, at the true state.
- full, as the reference.

**Tests.** Collisions, exact McNemar, Holm over two tests, two-sided α = 0.05.
- **H4, memory length at perfect prediction:** D2_hold10_oracle vs D2_holdinf_oracle.
- **H5, prediction at long horizons:** D2_holdinf vs D2_holdinf_oracle, on collisions. Timeouts are
  reported with it: phantom cars from coasting are expected to raise timeouts, as hold15 did.

**Interpretation, fixed before the data.**
- H4 positive: long bursts are a real part of the gap, so the deployable target is long memory plus
  good prediction.
- If H4 is positive, H5 says how much prediction quality matters. H5 positive or timeouts much
  higher means a motion model is needed (lane-following / IDM-aware track prediction).
- H4 null: the memory ceiling is reached at 2 s. The rest of the D2 gap is pre-commitment interior
  traffic and policy error, and the next lever is the policy (training), not the belief.

Output: `~/agv-artifacts/pomdp_v2/zero_shot_tokens_memceil/`.

**Results (2026-11-20; 600 paired episodes per arm).**

| arm | success | collisions | timeouts | time to arrive (s) |
|---|---|---|---|---|
| full | 86.5 % | 1.3 % | 12.2 % | 15.06 |
| D2_none | 85.3 % | 9.8 % | 4.8 % | 14.41 |
| D2_hold4 | 85.0 % | 7.8 % | 7.2 % | 14.80 |
| D2_hold10_oracle | 86.5 % | 4.3 % | 9.2 % | 14.99 |
| D2_holdinf | 82.8 % | 4.3 % | 12.8 % | 15.36 |
| D2_holdinf_oracle | 85.3 % | 1.7 % | 13.0 % | 15.03 |

- **H4 positive.** D2_hold10_oracle vs D2_holdinf_oracle: 19 : 3 discordant, p = 0.0009 (Holm 0.0009).
- **H5 positive.** D2_holdinf vs D2_holdinf_oracle: 18 : 2, p = 0.0004 (Holm 0.0008). Timeouts are equal
  (23 : 24, p = 1.0), so constant-velocity coasting does not add waiting here, unlike hold15 earlier.
- Descriptive: D2_holdinf_oracle vs full, 5 : 3 (p = 0.73). **Unlimited memory at the true state
  closes the whole D2 gap.** D2_hold4 vs D2_holdinf: 38 : 17 (p = 0.0065), with timeouts 16 : 50.
- **Reading, as fixed above.** Long bursts are a real part of the gap, and prediction quality
  matters. The deployable target is long memory plus a better motion model than constant velocity.
  Half of what unlimited memory recovers is lost to prediction error (9.8 → 4.3 % with
  constant-velocity coasting, 1.7 % at the true state).
- Timeouts track memory: about 5 % without memory and about 13 % with full or unlimited memory.
  Part of the timeout rate is the policy waiting for traffic it knows about, not a coasting artefact.
- In this seed partition full has 1.3 % collisions and 12.2 % timeouts; in the confirm partition
  2.2 %, and in the commit-and-clear partition 3.0 % / 10.3 %. Comparisons are only made within a
  partition.

### 3.8 Formulation diagnosis: what the remaining collisions are (2026-11-20)

The user's question was how creeping overcomes occlusion, and whether the POMDP formulation or the
observation, not the reward, is now the limit. Four measurements, all descriptive and post hoc.

**1. Sight distance is a function of the ego's position only** (static geometry). Medians from the
belief-vs-creeping logs:

| distance to conflict zone | 15–30 m | 10–15 m | 8–10 m | 6–8 m | 5–6 m | 4–5 m | 0–4 m |
|---|---|---|---|---|---|---|---|
| L1 visible stretch of o1 | 0 m | 1 m | 4 m | 8 m | 15 m | 27 m | **47–48 m** |
| L2 visible stretch of o1 | 0 m | 1 m | 4 m | 8 m | 15 m | 22 m | **22–23 m** |

- In L1, the corner is "opened" in the last 4–5 m before the zone. Creeping there, at a speed low
  enough that commitment (braking distance v²/12) falls inside those metres, reveals 48 m before
  committing.
- In L2, the cap is the 35 m sensor range, not the building. Creeping past 5 m reveals nothing more,
  so L2 is a range-limited sensor, not an occlusion. No policy and no belief over history can see the
  25–45 m where a car that matters can be. Only the prior is informative there.

**2. Belief timelines** (`belief_timeline.py`, figures in `~/agv-artifacts/pomdp_v2/belief_timeline/`).
These are space-time maps of the grid belief over o1, with the visible boundary and the true cars.
- Hidden cells stay near the prior (0.1–0.3 per 5 m cell). A car exists for the belief only from the
  step it enters the visible stretch.
- The grid ends at the conflict zone. An o1 car that has entered the intersection leaves the belief,
  although it can still hit the ego. In L2 C2 s1 seed 480013, the collision partner was exactly
  such a car: detected at commitment, already crossing.
- The belief's commit risk falls to about 0 at commitment even with a hidden car 25–45 m away. The
  reason is that `commit_now_window` assumes the ego clears the zone at full acceleration (3 m/s² to
  9 m/s), while the policies cross at 1–5 m/s. The risk model is inconsistent with the behaviour it
  is meant to judge.

**3. Who the partners are.** Frozen C1 s1, L1, perfect detection, 1200 episodes over the confirm and
d2diag seeds.
- 31 collisions; at most 1 has the partner undetected at commitment.
- About half the partners are o1 cars already inside the intersection (lane ir1). The rest come from
  other streams (ir0, ir2, ir3), which the occlusion formulation does not model at all.
- Belief-vs-creeping L2: across all 7 policies, 0–1 collisions per policy have the partner
  undetected at commitment. The higher collision rate when a hidden car is present at commitment
  reflects busy traffic, not a hidden partner.

**4. Collision anatomy** (`collision_anatomy.py`, C1 s1, perfect detection, confirm seeds; 13 of 13
replayed).
- **In 13 of 13 collisions the ego is nearly stopped (0–1.9 m/s) when it is hit.**
  - 11 are hit 1.0–2.4 m inside the conflict zone; 2 at the stop line by turning interior traffic.
  - The ego committed at 1.6–6.5 m/s and then slowed. It braked actively in 6 of 13.
- The partner was visible, 4–13 m away at commitment, at 2–9 m/s.
- The failure is a stall in the path of visible traffic: the policy keeps "yielding" after it is
  already inside the zone.
- **Second seed set** (d2diag `full`, 18 of 18 replayed). All 31 collisions together:
  - 27 have the ego at ≤ 2 m/s when hit;
  - 29 happen inside the conflict zone;
  - 16 braked after commitment.
  - Partners: 15 interior, 8 o1 approach, 6 from the ego's own approach (o0 → ir0, which rear-end
    an ego stopped in the intersection 3–10 s after commitment), 2 at the stop line.

**Diagnosis.** In L1, creeping has solved the static occlusion. The formulation now aims the
POMDP machinery at a hidden variable (cars beyond the corner) that is no longer what causes
collisions. What it misses:
- (a) The observation has nothing relative to the conflict zone. There are distance to the
  intersection entry and an "inside the intersection" flag, but nothing says "committed",
  "inside the conflict zone" or "time to clear it", so yielding is still chosen inside the zone.
- (b) The risk model's clearing profile is not the policy's.
- (c) Conflicts with interior and other-stream traffic are outside the belief.
- (d) L2's limit is sensor range, which neither creeping nor memory can address.

**Pre-registered causal test (2026-11-20, before running): commit-and-clear.**
- Diagnostic option `commit_clear_accel = 1.0`: between commitment and conflict-zone exit, the
  commanded acceleration is at least +1 m/s². No braking once the ego cannot stop anyway.
- Zero-shot with frozen C1 s1, fresh seeds 530000–530599, 600 paired episodes.
- Arms: full, full_clear, bayes (D, bayes tokens), bayes_clear.
- **Tests.** Collisions, exact McNemar, Holm over two, two-sided α = 0.05:
  - (1) full vs full_clear;
  - (2) bayes vs bayes_clear.
- Timeouts, time and the rate of rear-ending a car ahead are reported.
- **Reading.**
  - A large drop in collisions confirms that the stall after commitment is the dominant failure.
    The deployable fix is then in the observation (conflict-zone-relative ego state:
    signed distance to entry/exit, committed flag, time to clear) plus training under the POMDP,
    not in the belief.
  - A null or a rise means the stall is a symptom: braking was avoiding something worse.

**Correction, same day: the belief timelines of C1 s1 in L1 change the reading above.**
- Seeds 500338 and 500025 are collisions counted as "partner detected at commitment".
- In both, the ego slows to about 6 m/s, then *accelerates* to 8+ m/s through the blind stretch,
  where 0–8 m of o1 is visible.
- The partner appears 2.5 m from the zone only 0.4–0.6 s before commitment. The ego brakes too
  late and stalls inside the zone.
- In the success seed 500001, the ego instead crawls at 3.5 m/s through the opening and commits with
  48 m visible.
- So "detected at commitment" hides late reveals. The stall is mostly the *consequence* of a late
  reveal, not a separate failure.
- The underlying formulation flaw: the policy was trained as an MDP with no occlusion, so to it an
  empty view means a clear road. Its creeping is not driven by what it cannot see. The anatomy is
  being re-run with the partner's first-detection time and whether the ego could still stop then.

**First-detection timing, all 31 perfect-detection collisions** (re-run anatomy; "late reveal" = partner first
detected < 1 s before commitment or when the ego could no longer stop):
- **Only 3 of 31 are late reveals**: 500025, 500338 and 500379. The first two are exactly the seeds
  plotted above, so the correction generalised from the two most occlusion-like cases.
- In the other 28 the ego could still stop when it first detected the partner.
  - Overall lead times before commitment were 1.2–8.8 s.
  - o1-approach partners were seen 1.4–2.6 s before commitment, with the ego at 2.8–5.7 m/s.
  - Interior partners were seen 1.2–7.2 s before.
- **The balanced reading.**
  - Occlusion late reveals: about 10 % of collisions.
  - Decisions against traffic the policy had seen in time: about 90 %. These are accepting a gap in
    front of a visible car, then stalling inside the zone.
  - The phantom targets the first group directly. It may help the second only by slowing the
    approach.
  - The commit-and-clear test targets the stall in the second group.
  - Neither result was used to change the pre-registered tests.

**Commit-and-clear results (2026-11-20; seeds 530000–530599, 600 paired episodes).**

| arm | success | collisions | timeouts | time to arrive (s) |
|---|---|---|---|---|
| full | 86.7 % | 3.0 % | 10.3 % | 14.99 |
| full_clear | 90.3 % | 6.3 % | 3.3 % | 14.43 |
| bayes | 86.3 % | 4.2 % | 9.5 % | 14.86 |
| bayes_clear | 89.8 % | 6.7 % | 3.5 % | 14.29 |

- **Both tests: collisions rise.** full vs full_clear 3 : 23, p = 0.0001; bayes vs bayes_clear 2 : 17,
  p = 0.0007 (Holm 0.0002 and 0.0007). Timeouts fall (42 : 0 and 36 : 0) and episodes are 0.56 s
  shorter.
- By the reading fixed above, **the stall after commitment is a symptom: braking was avoiding
  something worse.**
- Of the 23 seeds that collide only with clearing, 16 were timeouts without it. The ego waited behind
  the car it later hit.
- Anatomy of the collisions (`collision_anatomy_{arm}.csv`):

  | arm | collisions | partner on the o1 approach | interior | rear-ended from o0 | partner < 1 m/s at the crash |
  |---|---|---|---|---|---|
  | full | 18 | 6 | 5 | 5 | 4 |
  | full_clear | 38 | 17 | 19 | 0 | 10 |
  | bayes_clear | 40 | 19 | 20 | 0 | 10 |

  Clearing removes the stall rear-ends but adds about 25 collisions with cars on the o1 approach and in
  the interior, which the policy had committed in front of. 36 of 38 partners were detected when the
  ego could still stop.
- **Reading.** C1 s1 accepts gaps against *visible* traffic and resolves them afterwards by braking,
  relying on NPCs that yield (`yield_before_path`, `occupancy_yield`), or by waiting until the
  timeout. Under perfect detection, that gap-acceptance habit is the floor (1–3 % collisions,
  10–12 % timeouts across partitions). The floor is a policy and interaction problem, not an
  occlusion one, so no belief or observation of the hidden road lowers it. The conflict-zone
  features of arm F (section 3.10, pre-registered before this result) may help only by teaching the
  policy not to enter rather than to stall. This result lowers that expectation.

### 3.9 Observation fix: a phantom vehicle at the end of the visible stretch (pre-registered 2026-11-20, before running)

**What it is.** Option `phantom_vehicle`: a virtual car token at the far end of o1's contiguous
visible stretch.
- Its centre is half a car length beyond the visible end. It drives toward the conflict zone at
  `phantom_speed` = 9 m/s, with presence 1.
- It also enters the path-obstacle and centre-TTC aux features.
- It is absent once the visible stretch reaches `phantom_max_d` = 45 m.
- It encodes "a car could be here" in the token form the pretrained attention already reads. That is
  the standard worst-case-agent treatment of occlusion.
- It needs no new weights. In L1 it disappears once the corner is fully open (48 m).

**Smoke check (not evidence).** On seeds 500338 and 500025, both collisions without the phantom,
frozen C1 s1 with the phantom slows to 2.4 m/s at the corner, lets the hidden car pass, and commits
with 48 m visible. Both seeds succeed.

**Test.** Frozen C1 s1, fresh seeds 540000–540599, 600 paired episodes.
- Arms: full, full_phantom; bayes, bayes_phantom (D, p_detect 0.7); and L2_full, L2_full_phantom
  (sensor range 35 m).
- Primary: collisions, full vs full_phantom, exact McNemar, two-sided α = 0.05.
- Secondary: bayes vs bayes_phantom on collisions.
- L2: descriptive. With the range cap at 23 m the phantom never leaves, so timeouts are expected to
  rise. That would show that L2 needs a risk-calibrated phantom (speed or presence from the prior),
  not a worst-case one.
- Reported for all arms: timeouts, time to arrive, creep-zone speed, visibility at commitment.
- **Reading.**
  - Fewer collisions at a moderate time cost: the observation, not the reward, was the missing
    piece. The next step is training under the POMDP with the phantom (and tokens), so the policy
    can also learn when the phantom is not worth waiting for.
  - A null, or many timeouts: a worst-case phantom is too conservative for this policy. Then test
    risk-calibrated phantoms.


**Results (2026-11-21; seeds 540000–540599, 600 paired episodes, frozen C1 s1).**

| arm | success | collisions | timeouts | time to arrive (s) | creep-zone speed (m/s) | visible at commit (m) |
|---|---|---|---|---|---|---|
| full | 86.7 % | 2.7 % | 10.7 % | 15.01 | 3.45 | 47.6 |
| full_phantom | 86.0 % | 2.5 % | 11.5 % | 15.64 | 3.20 | 48.0 |
| bayes | 85.8 % | 3.7 % | 10.5 % | 14.91 | 3.46 | 47.6 |
| bayes_phantom | 86.0 % | 3.5 % | 10.5 % | 15.56 | 3.23 | 47.9 |
| L2_full | 82.8 % | 2.5 % | 14.7 % | 14.16 | 3.53 | 22.6 |
| L2_full_phantom | 85.0 % | 2.7 % | 12.3 % | 15.90 | 3.07 | 23.0 |

- **Primary, full vs full_phantom: null.** Collisions 8 : 7 discordant, p = 1.0. Timeouts 20 : 25,
  p = 0.55. Jointly successful episodes take 0.66 s longer with the phantom.
- **Secondary, bayes vs bayes_phantom: null.** 13 : 12, p = 1.0; timeouts 22 : 22; +0.66 s.
- **L2 (descriptive).** Collisions 15 : 16. Timeouts did *not* rise as predicted (55 : 41, p = 0.18),
  but the phantom costs 1.7 s, because the ego creeps more slowly (3.07 vs 3.53 m/s) behind a phantom
  that never leaves.
- The phantom does what it was built for: slower creeping and the corner fully open at commitment.
  That changes nothing on collisions.

**Reading (as pre-registered: null).** This matches the collision anatomy (section 3.8). With
perfect detection in L1, only 3 of 31 collisions of frozen C1 s1 are late reveals. The rest involve
cars the ego had seen while it could still stop. A worst-case placeholder for hidden cars has almost
nothing to fix there. The pre-registered next step for a null is a risk-calibrated phantom. It is
**not run**: the anatomy and the commit-and-clear result locate the remaining error in the
interaction with visible traffic, not in the hidden road. Arm F (section 3.10) keeps the phantom as
pre-registered, and its `test_nophantom` ablation will show whether a policy trained with it uses it.

### 3.10 Step 4: training with the full observation architecture (pre-registered 2026-11-20, before training)

**Why.** Sections 3.4–3.9 locate three gaps in what the actor observes, each addressed by a
deployable observation component:

| gap | evidence | component |
|---|---|---|
| Missed vehicles are forgotten | tokens 9.0 → 3.8 % collisions zero-shot under D | Bayesian track tokens |
| An empty view reads as an empty road | 3 of 31 collisions are late reveals | phantom vehicle at the visible end of o1 |
| No state relative to the conflict zone; the policy yields inside it | 28 of 31 collisions are against traffic seen in time, with a stall inside the zone | `cz_features`: signed distance to entry and exit, committed flag, time to clear |

The conflict-zone features are new inputs (zero-initialised), so they can only be used after
training. The policy must also learn when a phantom is not worth waiting for. The test is therefore a
training arm, not a zero-shot one.

**Arm F.** Variant D_L1 (p_detect 0.7).
- Observation: D + `cz_features` + `phantom_vehicle` (9 m/s, absent beyond 45 m) +
  `track_tokens="bayes"`.
- Protocol is identical to steps 3 and 3b: fine-tune of C1 s1 final, 100k steps, seeds 0–2, the same
  selection and the same 250 test seeds (`run_training.py`, arm F).

**Criteria.** All collision tests use pooled exact McNemar over seeds, two-sided, α = 0.05.
- **Benefit (primary):** F vs D on collisions.
- **Secondary:** F vs E_tok on collisions, isolating phantom + conflict-zone features on top of the
  tokens. Time to arrive, timeouts and success are reported for every comparison.
- **Usage:** each selected F checkpoint re-tested on the test seeds without the phantom (and,
  separately, without tokens). Usage means more collisions without the component.
- The frozen control C (C1 s1 under D_L1) is reported descriptively.
- **Failure readings, fixed now:**
  - F no safer than D: the remaining errors are not fixed by observation alone at this training
    budget. The next lever is budget or training from scratch under the POMDP; C5-style scratch
    training was the best MDP ablation.
  - F safer but with many more timeouts: the worst-case phantom is too conservative, and a
    prior-calibrated phantom is the next step.


**Results, primary (2026-11-21).** The usage ablations and the E_tok comparison are still running.

| arm | collisions per seed (0 / 1 / 2) | mean | timeouts (mean) | time to arrive (s, per seed) | jerk (per seed) |
|---|---|---|---|---|---|
| D | 4.8 / 3.2 / 7.6 % | 5.2 % | 7.5 % | 14.2 / 13.9 / 13.8 | 1.14 / 1.13 / 1.30 |
| F | 4.8 / 5.2 / 4.0 % | 4.7 % | 9.3 % | 16.6 / 13.7 / 16.3 | 0.57 / 0.63 / 0.62 |

- **Benefit (primary): null.** Pooled F vs D collisions are 36 : 32 (p 0.72). Per seed: 12 : 12,
  5 : 10 and 19 : 10 (p 0.14).
- **The cost is time.** F is slower on seeds 0 and 2: +2.36 and +2.54 s (95 % CI ± 0.23 s). Seed
  1 is −0.10 s. Pooled timeouts are 32 : 46 (p 0.14).
- **Descriptive.** F roughly halves jerk (0.57–0.63 against 1.13–1.30). It creeps slower in the zone
  (3.0 m/s against 3.9 m/s on seeds 0 and 2). F drives more smoothly and more cautiously, but no
  more safely.
- **Reading (pre-registered branch "F no safer than D"):** at this training budget, observation
  alone does not fix the remaining errors. The next lever is budget, or training from scratch under
  the POMDP.

**Usage ablations (2026-11-21).** Each selected F checkpoint was re-tested on the same 250 seeds
with one component removed. Pooled exact McNemar over seeds:

| removed | collisions per seed (0 / 1 / 2) | collisions (only without : only F) | p | timeouts (only without : only F) | p |
|---|---|---|---|---|---|
| tokens | 5.2 / 10.0 / 6.8 % | 30 : 10 | **0.002** | 15 : 30 | 0.036 |
| phantom | 4.0 / 6.0 / 2.4 % | 22 : 26 | 0.67 | 48 : 29 | 0.040 |

- **F uses its tokens.** Without them, collisions triple on seed 1 (16 : 4) and rise pooled 30 : 10.
  The same checkpoint is no safer than D *with* them, so training made F dependent on the tokens.
  It did not make F better than a policy that never had them: D learned an equivalent without the
  tokens.
- **The phantom is not used for safety.** Removing it leaves collisions unchanged (22 : 26) and raises
  timeouts (48 : 29). The phantom keeps F from waiting, rather than making it wait.
- **Secondary, E_tok vs F:** 33 : 31 (p 0.90). Phantom plus conflict-zone features add nothing on
  top of the tokens.

### 3.11 Motion model for coasted tracks (pre-registered 2026-11-20, before running)

**Why.** H5 (section 3.7) showed that constant-velocity (CV) coasting loses about half of what
unlimited memory recovers under D2. Mechanism, measured on seeds 520000–520099
(`track_error.py`, coasted tracks within 40 m of the ego), split by the true vehicle's lane:
- **Approach:** the error is purely along-track and positive: the track runs ahead of the real car.
  Median 1.1 m at 11–20 missed steps and 7.6 m at 21–40. 50–73 % of these cars braked by more than
  1 m/s since their last detection. CV tells the policy that a yielding car has already gone by.
- **Interior:** the median along-track error is about 0, but the tail goes both ways (p90 18–29 m).
  Constant velocity on a curved lane drifts off it. After 2 s of misses, 20 % of these cars are more
  than 3 m behind the track (braked) and 31 % more than 3 m ahead (pulled away from a stop).
- Of 26 collision partners, 9 were coasted at commitment. In 3 the track was 7.6–10.5 m ahead of a
  car that had slowed to 0–2 m/s.
- **No point prediction fits.** On the same sample, constant deceleration of 0.5–3 m/s² trades ahead
  errors for behind errors. The future of a car that may yield or go is bimodal.

**Models** (option `track_motion`, deployable: the lane is the map-matched lane at the last detection):
- `lane`: constant speed along that lane, straight on past its end. On calibration seeds it cuts the
  interior error at 6–10 missed steps from a median of 1.4 m to 0.5 m (p90 8.5 → 4.5 m); the approach
  is unchanged.
- `bracket`: two lane-following tokens per coasted track:
  - fast: +1 m/s², capped at 10 m/s;
  - slow: −2 m/s², down to a stop.
  The two accelerations were chosen on seeds 520000–520099 as the smallest pair covering ≥ 95 % of
  approach and ≥ 80 % of interior true positions (±3 m) after 2 s of misses; CV covers 58 % and 49 %.
  This is set-based prediction in the token form the attention already reads.

**Test.** Frozen C1 s1 under D2_L1, unlimited hold (`track_hold_steps` 10⁶), fresh seeds
**550000–550599**, 600 paired episodes.
- Arms: D2_holdinf (CV), D2_holdinf_lane, D2_holdinf_bracket, D2_holdinf_oracle, full.
- Collisions, exact McNemar, Holm over two, two-sided α = 0.05:
  - **H6 (primary):** D2_holdinf vs D2_holdinf_bracket;
  - **H7:** D2_holdinf vs D2_holdinf_lane.
- Timeouts, time to arrive and success are reported for every arm. The bracket is expected to raise
  timeouts, since the slow hypothesis keeps a stopped car on the road until the real car is
  re-detected.

**Reading, fixed now.**
- H6 positive with timeouts within +3 points of CV: representing the yield-or-go uncertainty is the
  deployable motion model, and the bracket joins the observation stack. Arm F has already been
  pre-registered without it; any training arm with it is pre-registered separately.
- H6 positive with a large timeout rise: the bracket's slow hypothesis is too conservative. Next is a
  probability-weighted pair (presence split between the hypotheses).
- H6 null: the remaining prediction loss is not along-lane timing. It is association or other effects
  that zero-shot tokens cannot express.
- H7 alone positive: curved-lane geometry was the loss.

Output: `~/agv-artifacts/pomdp_v2/zero_shot_tokens_motion/`.

**Results (2026-11-21; seeds 550000–550599, 600 paired episodes, frozen C1 s1, D2_L1, unlimited hold).**
The run was interrupted after the three tested arms. The descriptive arms D2_holdinf_oracle and full
were re-run on 2026-11-21 on the same seeds.

| arm | success | collisions | timeouts | time to arrive (s) |
|---|---|---|---|---|
| full | 86.5 % | 1.5 % | 12.0 % | 15.10 |
| D2_holdinf_oracle | 86.3 % | 2.2 % | 11.5 % | 15.07 |
| D2_holdinf (CV) | 83.7 % | 2.8 % | 13.5 % | 15.31 |
| D2_holdinf_lane | 83.8 % | 2.8 % | 13.3 % | 15.28 |
| D2_holdinf_bracket | 82.7 % | 5.2 % | 12.2 % | 15.67 |

- **H6 (primary), CV vs bracket: null after Holm, in the wrong direction.** Collisions 11 : 25
  discordant (CV only : bracket only), exact p = 0.029, Holm p = 0.058. Timeouts 32 : 24, p = 0.35.
  The bracket does not reduce collisions. If anything it raises them, by 2.4 points.
- **H7, CV vs lane: null.** Collisions 3 : 3, p = 1.0. Timeouts 9 : 8.
- CV coasting with unlimited hold gave 2.8 % here and 4.3 % on the memory-ceiling seeds
  (520000+). The difference between seed sets is as large as some of the effects tested, which is
  why every comparison is paired within one seed set.
- **Little headroom on these seeds.** CV vs the true-state oracle is 14 : 10 (p = 0.54) here, while on
  the memory-ceiling seeds it was 18 : 2. So H6 and H7 could at best recover about 0.6 points. A
  null for the lane model is therefore weak evidence. The bracket's *rise* is not limited by
  headroom: bracket vs oracle is 26 : 8 (p = 0.003) and bracket vs full 28 : 6 (p = 0.0002).

**Reading.** None of the pre-registered readings covers a rise. "H6 null" applies formally, but it
reads the null as "no gain from better along-lane timing". A rise points instead to how the frozen
policy *reads* the two tokens. C1 s1 was trained on fully observed traffic, where every token is a
real car. A braking copy near the stop line looks like a yielding car the ego may go in front of. An
accelerating copy looks like a car that has already gone by. The bracket is right about *where* a
lost car may be (96 % / 80 % coverage), but zero-shot the policy cannot read a token as "one of two
possibilities". Which part causes the rise is tested in section 3.12. Lane geometry (H7) is not
where the coasting loss is.


**Post-hoc mechanism check (2026-11-21, on the section 3.11 seeds; written before the 3.12 test ran).**
`ghost_tokens.py` replays frozen C1 s1 under D2_holdinf_lane and D2_holdinf_bracket. The sample is seeds
550000–550059 plus every collision seed of each arm. At each step the script rebuilds the coasted
tokens the observation shows.

| arm | outcome | coasted tokens at commit | of which within 40 m | stopped, within 40 m | despawned ("ghost") |
|---|---|---|---|---|---|
| lane | no collision | 2.00 | 0.98 | 0.05 | 0.00 |
| lane | collision | 2.15 | 1.54 | 0.00 | 0.08 |
| bracket | no collision | 4.11 | 2.13 | 0.20 | 0.00 |
| bracket | collision | 6.22 | 4.22 | **1.44** | 0.30 |

- Over all steps, 31.7 % of bracket steps show at least one stopped token within 40 m. For lane it
  is 13.1 %.
- The collision attribution (`collision_attribution_motion.csv`) shows the extra bracket collisions
  are with partners that were **detected** at commitment: 18 against 6 for CV. Tracked partners went
  from 5 to 7.
- Together: the bracket's collisions coincide with braking copies of *other* cars, stopped near the
  ego, while the ego commits in front of a car it can see. Copies of cars that have left the road are
  rare, so the cause is not the unlimited hold keeping ghosts.
- This is correlational and on the same seeds as H6. It favours T2 (the braking copy), but the
  causal test is the pre-registered decomposition on fresh seeds.

### 3.12 Bracket decomposition (pre-registered 2026-11-21, before running)

**Question.** Section 3.11 found that the zero-shot bracket raises collisions (11 : 25). Which of its
three changes does it? Each coasted track becomes **two** tokens instead of one; one copy
**accelerates**; one copy **brakes**.

**Arms.** Frozen C1 s1 under D2_L1, unlimited hold, lane-following for every token, fresh seeds
**560000–560599**, 600 paired episodes. A 2 × 2 over the two copies' accelerations, plus the
one-token reference:

| arm | tokens per coasted track | fast copy | slow copy |
|---|---|---|---|
| D2_holdinf_lane | 1 | — | — |
| D2_bracket_dup | 2 | CV | CV |
| D2_bracket_fast | 2 | +1 m/s² (cap 10 m/s) | CV |
| D2_bracket_slow | 2 | CV | −2 m/s² to a stop |
| D2_holdinf_bracket | 2 | +1 m/s² | −2 m/s² |

The one-token reference is lane-following, not CV, because H7 showed the two equal (3 : 3). Every
two-token cell therefore differs from it only in the property being tested.

**Tests** (collisions, exact McNemar, Holm over three, two-sided α = 0.05):
- **T1, duplication:** D2_holdinf_lane vs D2_bracket_dup.
- **T2, the braking copy:** D2_bracket_dup vs D2_bracket_slow.
- **T3, the accelerating copy:** D2_bracket_dup vs D2_bracket_fast.
- D2_bracket_dup vs D2_holdinf_bracket and all timeouts / times are descriptive.

**Reading, fixed now.**
- **T1 positive (dup worse):** the attention treats two tokens at one place as more than one car,
  or the extra token changes the pooled features. Any multi-hypothesis belief must then be trained in,
  not added zero-shot.
- **T2 positive:** the braking copy is read as a yielding car; the policy goes in front of it. That
  is a semantic mismatch: in the MDP training data, a stopped car at the line *was* yielding.
- **T3 positive:** the accelerating copy is read as a car that has gone by, so the gap looks open.
- **All null:** the 3.11 rise was seed noise at nominal p = 0.029. The bracket simply does not help
  zero-shot.
- In each case the conclusion for the architecture is the same direction: uncertainty about a lost
  car needs a representation the policy is *trained* to read (presence-weighted tokens or explicit
  uncertainty features, learned under the POMDP). The test says which of the three effects that
  training has to undo.

Output: `~/agv-artifacts/pomdp_v2/zero_shot_tokens_bracket_decomp/`.

**Results (2026-11-21, seeds 560000–560599, 600 paired episodes per arm).**

| arm | success | collision | timeout | time to arrive (s) |
|---|---|---|---|---|
| D2_holdinf_lane (1 token) | 84.7 % | 5.2 % | 10.2 % | 15.27 |
| D2_bracket_dup (2 × CV) | 85.3 % | 4.8 % | 9.8 % | 15.34 |
| D2_bracket_fast | 82.8 % | 5.3 % | 11.8 % | 15.51 |
| D2_bracket_slow | 83.2 % | 5.7 % | 11.2 % | 15.48 |
| D2_holdinf_bracket (full) | 83.5 % | 5.0 % | 11.5 % | 15.69 |

| test | discordant collisions (first : second) | exact p | Holm p |
|---|---|---|---|
| T1 lane vs dup | 12 : 10 | 0.83 | 1.0 |
| T2 dup vs slow | 16 : 21 | 0.51 | 1.0 |
| T3 dup vs fast | 10 : 13 | 0.68 | 1.0 |
| (descr.) lane vs full bracket | 16 : 15 | 1.0 | — |
| (descr.) dup vs full bracket | 15 : 16 | 1.0 | — |

- **All three pre-registered tests are null.** Neither duplication nor either copy's acceleration
  changes collisions.
- **The 3.11 rise does not replicate.** On fresh seeds, the full bracket against the one-token
  lane reference is 16 : 15. In 3.11, CV against bracket was 11 : 25, at nominal p = 0.029,
  which did not survive Holm. The pre-registered "all null" reading applies: that rise
  was seed noise.
- The post-hoc ghost check above therefore described the 3.11 collision seeds, not a cause.
  Collisions with a stopped copy nearby were what the bracket's extra tokens make more frequent;
  they do not show the copies cause collisions. It does **not** support T2.
- **What the bracket does do (descriptive):** it makes the ego slightly more cautious. The full
  bracket adds +0.35 s to time to arrive (paired, both-succeeded episodes, 95 % CI ± 0.10 s), and timeouts go 29 : 37 against lane. The
  accelerating copy alone gives timeouts 11 : 23 (p 0.058) against dup.
- **Conclusion.** Coasting a lost car as a pair of motion hypotheses neither hurts nor helps the
  frozen MDP policy. Zero-shot token engineering of belief is exhausted at this scale: hold, Bayes,
  CV, lane, phantom and bracket do not separate from one another on fresh seeds. Further gains
  need a policy *trained* under the POMDP, as tested in steps 3 and F.

### 3.13 Step 5: training budget (pre-registered 2026-11-21, before training)

**Why.** Steps 3 and 4 are null. No added observation (belief summary, raw memory, or the full F
architecture) makes the trained policy safer than D at 100k fine-tuning steps. The pre-registered
failure reading for F names budget as the next lever.
- The updates are not the reason. PPO moves the policy: approx. KL is about 0.01 and the clip
  fraction 5–12 % throughout.
- But 100k steps is about 1,300 episodes, or about 65 collision episodes. That is little signal for
  learning to use a component the policy did not have in the MDP.
- The 20-episode validations are flat within noise (one collision is 5 %). The curves do not say
  whether more steps would help.

**Arms.** D300 and F300 have the same observations as D and F, and the same init (C1 s1 final),
envs, reward, selection and 250 test seeds. Only the budget changes: **300k steps** instead of 100k.
- The linear learning-rate schedule (1e-4 → 3e-5) stretches over the longer run. The validations
  stay every 25k steps.
- Seeds 0–2.

**Tests** (pooled exact McNemar over seeds, collisions, two-sided, α = 0.05):
- **Primary:** D300 vs F300. Does the full observation help once it has been trained 3× longer?
- **Secondary (Holm over two):** D vs D300 and F vs F300, the budget effect within each observation.
- Time to arrive, timeouts and jerk are descriptive.

**Reading, fixed now.**
- **F300 safer than D300:** the observation helps, but needs more training to be learned. The F
  architecture is then the one to keep, and 100k was too short.
- **F300 ≈ D300, and both ≈ their 100k versions:** budget is not the lever within fine-tuning from
  the MDP policy. The next step is training from scratch under the POMDP.
- **D300 and F300 both safer than at 100k, with no difference between them:** training under the
  POMDP helps, but the observations do not. The safety gain comes from experience, not information.


**Results (2026-11-22).** Test seeds are the same 250 for every run. Discordant pairs are given as
"first arm only : second arm only", pooled over seeds 0–2, with exact McNemar p.

| run | success | collisions | timeouts |
|---|---|---|---|
| C frozen (MDP policy) | 89.6 % | 6.4 % | 4.0 % |
| D300 seeds 0 / 1 / 2 | 88.8 / 88.8 / 87.6 | 6.8 / 4.0 / 7.2 | 4.4 / 7.2 / 5.2 |
| F300 seeds 0 / 1 / 2 | 91.2 / 88.4 / 86.8 | 2.8 / 1.2 / 4.8 | 6.0 / 10.4 / 8.4 |
| D300 mean | 88.4 % | 6.0 % | 5.6 % |
| F300 mean | 88.8 % | 2.9 % | 8.3 % |

| pair | collisions | timeouts | success |
|---|---|---|---|
| **Primary: D300 vs F300** | 39:16, **p 0.0027** | 23:43, p 0.019 | 46:49, p 0.84 |
| D vs D300 | 31:37, p 0.54 | 36:22, p 0.087 | 42:50, p 0.47 |
| F vs F300 | 34:21, p 0.10 | 52:44, p 0.48 | 59:80, p 0.09 |
| C frozen vs F300 (descriptive) | 45:19, p 0.0016 | 23:55, p 0.0004 | 62:56, p 0.65 |
| C frozen vs D300 (descriptive) | 41:38, p 0.82 | 20:32, p 0.13 | 59:50, p 0.44 |

Holm over the two secondary tests: D vs D300 p 0.54, F vs F300 p 0.21.

- **The primary test is positive: F300 is safer than D300.** The pre-registered reading applies: the
  F observation helps once trained 3× longer, and F is the architecture to keep.
- **The within-arm budget effects are not significant.** F300's mean collision rate (2.9 %) is lower
  than F's (4.7 %), but 34:21 is p 0.10. D300 is not different from D.
- **F300 is the first trained arm safer than the frozen MDP policy** (45:19). That comparison was not
  pre-registered.
- **The gain is a trade, not a success gain.**
  - F300's extra timeouts (+43 −23 against D300) roughly equal the collisions it removes (−39 +16).
  - Success is unchanged against D300 and against the frozen policy.
  - F300 halves jerk (0.56 against 1.24 m/s³ for D300).
  - F300 is more cautious. Whether it is better informed is the follow-up below.

**Follow-up (registered 2026-11-22 before running): F300 usage ablations.** These are the same
ablations as F's: each selected F300 checkpoint is re-tested on the 250 test seeds with one
component removed.
- `notok`: no track tokens.
- `nophantom`: no phantom vehicle.
- Pooled McNemar on collisions and timeouts against F300.

Readings:
- **notok raises collisions:** the tokens carry the safety gain. That is information.
- **nophantom lowers timeouts and raises collisions:** the phantom carries it. That is caution
  bought by assuming a hidden car.
- **Neither changes collisions:** the gain is in the weights, from training under the POMDP with
  these inputs, not in the inputs at test time.


**Follow-up results (F300 usage ablations, 250 test seeds × 3).** Pairs are "ablated only : F300
only", pooled.

| variant | collisions (seeds 0 / 1 / 2) | mean timeouts | collisions vs F300 | timeouts vs F300 | success vs F300 |
|---|---|---|---|---|---|
| F300 | 2.8 / 1.2 / 4.8 % | 8.3 % | | | |
| no tokens | 10.0 / 8.8 / 10.8 % | 4.3 % | 59:7, **p 2e-11** | 5:35, p 1e-6 | 22:44, p 0.009 |
| no phantom | 6.4 / 4.8 / 5.6 % | 7.1 % | 38:18, **p 0.011** | 32:41, p 0.35 | 49:60, p 0.34 |

- **The tokens carry most of the gain.** This is the first pre-registered reading.
  - Without them, collisions triple and the extra timeouts disappear.
  - Success also falls. The tokens buy safe arrivals as well as caution.
- **The phantom also contributes** (38:18), without a significant timeout change. It does not match
  the second reading's "caution only" pattern.
- **Caveat: removing an input the policy was trained with is also a distribution shift.**
  - No-token F300 (9.9 %) is worse than D300 (6.0 %), which never had tokens. So part of the 59:7 is
    the shift, not lost information.
  - The defensible statement: F300's policy relies on the tokens, and with them it is safer than an
    equally trained policy without them (the primary test, 39:16).
- **Comparison with F at 100k:** F's notok split was 30:10. At 3× the budget it is 59:7. The longer
  training made the policy lean on the tokens much more. This fits the step-5 premise that 100k was
  too short to learn to use them.

Output: `~/agv-artifacts/pomdp_v2/study_D/runs/{D300,F300}_seed*`.

### 3.14 Gap-acceptance gate (pre-registered 2026-11-22, before running)

**Why.** Steps 3–4 show that no observation of hidden traffic makes a trained policy safer than D or
than the frozen MDP policy. Section 3.8 found that about 90 % of the remaining collisions are gap
acceptances against traffic the ego could already see. The test here targets that decision directly,
zero-shot, with the frozen C1 s1 policy. It is a diagnostic upper bound, not a deployable design: the
gate reads each vehicle's planned route (intent oracle), and it is a hard shield.

**Gate** (`commit_gate`, `route_continuous.py`).
- It acts on the step on which the policy's action would commit the ego (it can no longer stop before
  the conflict zone braking at 6 m/s²).
- It sweeps the plan "commit now, then clear at +1 m/s²" until the ego's tail leaves the zone, at
  most 8 s. The sweep is against every vehicle's footprint, moving at constant speed along its own
  route; both footprints are inflated by 1 m.
- If the sweeps overlap, the ego instead brakes to stop before the zone.
- Mode `all` uses every vehicle within 80 m. Mode `detected` uses only the vehicles detected this
  step.
- `+ clear`: after a commitment the gate allowed, the commanded acceleration is at least +1 m/s² until
  the zone exit (section 3.8's `commit_clear_accel`). The ego then executes the plan the gate checked.

**Calibration (on used seeds, not confirmatory).** The 18 collision seeds of section 3.8's `full`
arm, plus 40 of its non-collision seeds:

| arm | collisions, 18 collision seeds | timeouts, 18 collision seeds | collisions, 40 others | timeouts, 40 others |
|---|---|---|---|---|
| full | 18 | 0 | 0 | 2 |
| gate | 9 | 5 | 0 | 5 |
| gate, other vehicles may also accelerate (+1.5 m/s²) | 9 | 6 | 0 | 10 |
| gate + clear | 11 | 2 | 1 | 2 |
| clear only | 15 | 0 | 1 | 0 |

- The acceleration hypothesis was dropped: it buys no collisions and doubles the timeouts.
- In 4 of the 9 collisions the gate left in place, it never fired. The ego committed fast (4–7.7 m/s)
  into a gap the clearing plan would have used, then braked inside the zone. That motivated "gate +
  clear".
- Collision seeds selected this way regress: even "clear only", which raises collisions on fresh
  seeds (section 3.8), drops from 18 to 15 here. Only the fresh-seed test counts.

**Test.** Frozen C1 s1, fresh seeds **570000–570599**, 600 paired episodes.
- Arms:
  - `full` (perfect detection);
  - `full_gate` (gate, mode `all`);
  - `full_gate_clear` (gate `all` + clear);
  - `none` (p_detect 0.7, no tokens);
  - `none_gate_clear` (gate `detected` + clear).
- Collisions, exact McNemar, Holm over three, two-sided α = 0.05:
  - **G1** full vs full_gate;
  - **G2** full vs full_gate_clear;
  - **G3** none vs none_gate_clear.
- Timeouts (McNemar), success and time to arrive are reported with each test.
- full_gate vs full_gate_clear and none_gate_clear vs full are descriptive.

**Reading, fixed now.**
- **G1/G2 positive with a timeout rise of at most the collisions removed:** gap acceptance is the
  lever, and the remaining collision floor is a decision problem, not an information one.
  - The deployable path is to make the policy *learn* the gate. Options: a commit-time conflict
    feature with a matching reward term, or the gate as a training-time shield, then removed.
  - The intent oracle must be replaced by a route-agnostic prediction (every lane a vehicle could
    take).
- **G1 positive but G2 null, or the reverse:** says whether the stall after commitment is part of
  the failure.
- **G3 positive:** the gate works from what the ego detects, with p_detect 0.7; the information is
  there, the decision is the problem.
- **G3 null while G2 positive:** missed detections defeat a one-step gate; memory of the
  detections (tokens) would then have to feed the gate.
- **All null:** the collisions come from behaviour the constant-speed sweep cannot predict
  (vehicles that start, turn or yield late). Better prediction, not a better decision rule, is then
  the lever.

Output: `~/agv-artifacts/pomdp_v2/zero_shot_tokens_gate/`.

**Results (seeds 570000–570599).** Cells are discordant pairs, in the
form "first arm only : second arm only", with exact McNemar p.

| arm | success | collisions | timeouts | time, both succeed (s) |
|---|---|---|---|---|
| full | 84.5 % | 3.7 % | 11.8 % | 15.0 |
| full_gate | 71.0 % | 3.7 % | 25.3 % | 15.7 |
| full_gate_clear | 81.5 % | 10.3 % | 8.2 % | 15.5 |
| none (p_detect 0.7) | 84.2 % | 9.7 % | 6.2 % | |
| none_gate_clear | 84.2 % | 14.8 % | 1.0 % | |

| pair | collisions | timeouts | success |
|---|---|---|---|
| **G1** full vs full_gate | 12:12, p 1.0 | 12:93, p 1e-16 | 99:18, p 1e-14 |
| **G2** full vs full_gate_clear | 9:49, **p 9e-8** (harm) | 47:25, p 0.013 | 53:35, p 0.07 |
| **G3** none vs none_gate_clear | 5:36, **p 8e-7** (harm) | 33:2, p 4e-8 | 21:21, p 1.0 |
| full_gate vs full_gate_clear (descriptive) | 2:42 | 103:0 | 11:74 |
| none_gate_clear vs full (descriptive) | 79:12 | | |

Holm over three: G1 1.0, G2 3e-7, G3 2e-6.

- **G1 is null, and the gate costs a lot.** It removes 12 collisions and adds 12. Of the 12 it
  removes, 3 become timeouts. The added timeouts are 93.
- **G2 is significant in the wrong direction.** Gate + clear more than doubles collisions. No
  pre-registered reading covered harm.
- **G3 repeats G2 with detections only.** Of the 36 collisions it adds, 28 have an `ir1` partner,
  and 10 partners were not detected at commitment. The gate cannot see those vehicles, and the floor
  then forbids braking once they appear.
- **The calibration did not transfer.** On the 40 non-collision calibration seeds, gate + clear
  added 1 collision; on fresh seeds it adds 49 in 600. Forty seeds were too few to see an 8 % rate.

**Mechanism (step traces of 570046 and 570095, `experiments/pomdp_v2/gate_trace.py`).**
- **Every collision the gate adds is a crawl-in.** All 12 commit at 0.04–0.25 m/s; 8 of the 12
  partners come from `ir1`.
  - The gate brakes the ego to a stop at the zone edge.
  - It then allows the commitment from near standstill.
  - The crossing that follows is long, and the constant-speed sweep is weakest over a long crossing.
- **The clear floor turns mutual-yield deadlocks into crashes.**
  - In both traces, a vehicle turning out of `ir1` brakes and stops in the ego's path, yielding to
    the ego.
  - The policy itself then brakes (−0.4 to −0.6). The +1 m/s² floor overrides it and drives the ego
    into the stopped vehicle.
  - Without the floor, the same episode is a timeout: both vehicles wait. This is consistent with
    3.8, where clear-only raised collisions on fresh seeds.
- **Many timeouts in `full` are such deadlocks.** 47 of them turn into crashes or arrivals once the
  floor forbids the policy to wait.

**Reading.** No arm removes collisions: G1 is null, and G2 and G3 are harms. That is the pre-registered
"all null" reading. In addition, forcing the commitment through is worse than waiting. The remaining collisions
are interactions: other vehicles slow down or yield in reaction to the ego, which a constant-speed,
own-route sweep cannot represent. A better one-step decision rule on the current prediction is not
the lever. The candidate levers, not yet tested:
- prediction that models the reaction of other vehicles (yielding, IDM-style response to the ego);
- or a policy that keeps the right to brake after committing, with a way to break deadlocks other
  than forcing through.

### 3.15 Collision anatomy on the gate-test seeds (descriptive, after 3.14)

Every collision of `full` (22) and `none` (58) on seeds 570000–570599 was replayed.

**Method.**
- Script: `experiments/pomdp_v2/partner_kin.py`; per-collision rows go to
  `zero_shot_tokens_gate/partner_kin_<arm>.csv`.
- The partner is the crashed vehicle nearest the ego.
- Speeds are compared 2 s before impact and on the step before impact. "Braking" means a drop of more
  than 1 m/s (partner) or more than 0.5 m/s (ego); "stopped" means below 0.5 m/s.
- `partner_origin` in the eval summaries is the first node of the partner's *remaining* route, so it
  names where the partner is, not where it started. The census below uses it with that meaning.

**`full` (22 collisions), partner kinematics × ego kinematics:**

| partner \ ego | braking | moving | stopped | total |
|---|---|---|---|---|
| braking | 6 | 1 | 1 | 8 |
| moving | 5 | 1 | 3 | 9 |
| stopped | 0 | 1 | 4 | 5 |
| total | 11 | 3 | 8 | 22 |

**`none` (58):** the ego is braking or stopped in 31 of them. The partner is braking or stopped in 36.

**Groups in `full`:**
- **5 rear-ends.** A follower on `o0→ir0` hits the ego while it brakes or stands near the zone
  entry (ego position from s_entry −2.2 to +1.7 m). In `none` there are 13, and 14 hits by vehicles on `il0→o0`.
- **6 hits by vehicles on `il0→o0`.** Each is cruising at 6–10 m/s, leaving the intersection into
  the ego's own road. The ego is 1.1–1.5 m into the zone and braking: it has nosed in, then
  hesitated.
- **About 7 contacts with stopped or turning vehicles.** Both cars are slow, usually inside the zone.
- **Only about 4 conflicts with moving cross traffic,** the case the gate was designed for.
- **The ego is inside the zone's s-range at impact in 17 of 22** (`none`: 45 of 58).

**Census over every pomdp_v2 evaluation (2 322 collisions):**
- 50 % of partners are on lanes leaving road 1, the stream that the belief, the approach model and
  the occlusion cells describe;
- 23 % `ir2`, 17 % `ir3`, 7 % `ir0` (road 0, the ego's own road), 3 % `il1`.

**Reading.**
- **Most collisions are hesitation inside or at the zone, not fast gap acceptance.** In 19 of 22,
  the ego is braking or stopped. Half the partners are themselves braking or stopped. This is the
  interaction pattern of 3.14: both agents react to each other.
- **The information layer covers only half the partners.** The other half come from streams that
  layer does not model, and those streams are already visible to the ego.
- Information about road 1 alone therefore cannot remove more than about half the collisions, which
  fits the nulls of steps 3–4.
- **What a fix would have to change:** the commitment behaviour itself (no braking after nosing
  in, and no stopping where a follower or exiting traffic will hit the ego), with prediction of
  agents that react to the ego.

### 3.16 Budget dose for F: F600 (pre-registered 2026-11-22, before training)

**Why.** Two results point the same way:
- F's mean collision rate falls from 4.7 % at 100k to 2.9 % at 300k (34:21, p 0.10, not
  significant).
- Its reliance on the tokens grows: the no-token split is 30:10 at 100k and 59:7 at 300k.

If the policy is still learning to use the tokens at 300k, a longer run should be safer again.

**Arm.** F600 has the same observation, init (C1 s1 final), envs, reward, selection and 250 test
seeds as F300. Only the budget differs: **600k steps**.
- The learning-rate schedule (1e-4 → 3e-5) stretches over the run, and validations stay every 25k.
- Seeds 0–2.

**Tests** (pooled exact McNemar, collisions, two-sided, α 0.05):
- **Primary:** F300 vs F600.
- **Secondary (descriptive):** F vs F600; F600 against the frozen control.
- Timeouts and success are reported with each test. A collision gain that is all converted into
  timeouts (success unchanged) is reported as caution, not as improvement.

**Reading, fixed now.**
- **F600 safer than F300 with success not lower:** the trend continues. Budget is a lever for F,
  and the next run should go longer or train from scratch under the POMDP.
- **F600 ≈ F300:** the gain saturates between 100k and 300k fine-tuning. The remaining collisions
  (the hesitation and interaction groups of 3.15) need a change of formulation, not more training.
- **F600 less safe than F300:** overtraining or instability. In that case, check the validation
  curves and selection before reading anything else.

Output: `~/agv-artifacts/pomdp_v2/study_D/runs/F600_seed*`.

**Stopped 2026-11-22 22:00, before any result.** F600 training was stopped after about 45 min. No
checkpoint past step 0 exists and no validation was run past step 0. The 3.16 question stays open;
re-launching `train --arms F600` starts it from scratch. It was stopped so that 3.17 and 3.18 could
run first: they ask whether the creeping reward is better under the POMDP, and whether creeping is
information gathering.

### 3.17 Reward under the POMDP: base vs creeping reward (pre-registered 2026-11-22, before training)

**Why.** In the MDP the creeping reward decides the outcome from scratch, and barely matters from a
creeping-BC start. Under the POMDP it has never been tested: every POMDP run so far used
`w_creep = 1` and was initialised from C1 s1, which was itself trained with the creeping reward. So
"the creeping reward is better under occlusion" is not yet supported by any result.

**Arms.** All have the F observation (visibility and conflict-zone features, phantom vehicle, track
tokens), `p_detect` 0.7, occlusion, the same envs, selection and 250 test seeds as step 5, and seeds
0–2.

| arm | init | reward | budget |
|---|---|---|---|
| FBC_creep | creeping BC (`continuous/bc/bc_policy.zip`), critic warm-up 15,360 | base + creeping (w_creep 1) | 300k, lr 1e-4 → 3e-5 |
| FBC_base | creeping BC, critic warm-up | base only (w_creep 0) | 300k |
| FS_creep | scratch | base + creeping | 500k, lr 3e-4 → 3e-5, no warm-up (as C4/C5) |
| FS_base | scratch | base only | 500k |

**Tests** (pooled exact McNemar over seeds, two-sided α 0.05, Holm over the two primaries):
- **R1:** FBC_base vs FBC_creep, on success.
- **R2:** FS_base vs FS_creep, on success.
- Collisions and timeouts are reported with each test.

Success is the endpoint because the base reward can fail by never crossing (C4 seed 1: 100 %
timeouts). A collision-only test would score that as safe.

Descriptive: FBC_creep vs FS_creep (does the teacher matter under occlusion?). The behaviour metrics
of 3.18 (dwell, creep-zone speed) are reported for each arm.

**Reading, fixed now.**
- **R1 and/or R2 favour creep:** the creeping reward is better under the POMDP for that start. Its
  advantage over the base reward under occlusion is then a result, not an assumption.
- **R2 favours creep but R1 is null:** the reward matters only without a teacher, as in the MDP.
- **Both null:** under the POMDP, the reward does not decide the outcome with either start.
- **Base better:** the creeping term costs performance under occlusion. Report it as such.

**Emergence check (descriptive, registered now).** In the MDP, PPO from scratch with the creeping
reward drove the creep zone fast (about 9 m/s) and did not creep.
- If FS_creep or FS_base drive the creep zone at under 5 m/s, PPO discovered slow approach under
  occlusion without a teacher.
- 3.18 then tests whether that slowing depends on occlusion.

Output: `~/agv-artifacts/pomdp_v2/study_D/runs/{FBC,FS}_{creep,base}_seed*`.

### 3.18 Is creeping information gathering? (pre-registered 2026-11-22, before running)

**Why.** The geometry makes creeping informative: a unit test shows that a creeping ego detects a
car that a waiting ego misses. That does not mean the *policy* creeps *for* information. C1 creeps
because its teacher did. The test: if creeping serves to see, it must depend on whether there is
anything hidden to see, and the commitment must depend on what creeping reveals.

**Design.** Each policy is run twice on the same fresh seeds 580000–580299: occlusion on (as
trained) and occlusion off (corner building removed). Everything else is unchanged, including
p_detect 0.7 and the sensor range.
- **Policies:** C1 s1 frozen (MDP-trained, the teacher's creeping) and F300 seeds 0–2 (trained
  under occlusion).
- The 3.17 arms are added when trained, with the same seeds and analysis.
- **Per episode:**
  - **dwell:** time from s − s_entry = −12 m to commitment;
  - **creep-zone speed:** mean speed over [−12, 0) m;
  - commitment time and position;
  - outcome.
- **Reveal analysis (occlusion on only):**
  - the first step at which contiguous visibility along road 1 reaches 40 m;
  - whether a road-1 vehicle is detected at that step;
  - the time from that step to commitment.
- Script: `experiments/pomdp_v2/creep_info.py`. Output: `~/agv-artifacts/pomdp_v2/creep_info/`.

**Tests.**
- **I1 (primary):** for each F300 seed, occlusion on vs off on dwell, Wilcoxon signed-rank paired by
  episode seed. The prediction is longer dwell with occlusion; the test is two-sided.
- **I2 (primary):** the interaction. Each F300 seed's (on − off) dwell difference against C1's, paired
  by episode seed (Wilcoxon). Is the occlusion dependence learned under the POMDP, beyond what the
  teacher-derived policy already shows?
- **I3 (primary):** reveal contingency. With occlusion on, is time from reveal to commitment shorter
  when the revealed approach is empty than when a car is detected? One-sided Mann–Whitney, per
  policy.
- Holm within each of I1, I2 and I3 over the three F300 seeds. C1's I1 and I3 are reported as the
  reference.

**Reading, fixed now.**
- **I1 and I2 positive:** the POMDP-trained policy creeps longer when the approach is hidden, more
  than C1 does. Creeping has become partly information gathering through training under occlusion.
- **I1 positive for F300 and for C1, I2 null:** the occlusion dependence is already in the
  teacher-derived policy. Its creeping reacts to visibility, but training did not add to it.
- **I1 null:** dwell does not depend on whether anything is hidden. Creeping is a fixed habit of
  approach, not information gathering, whatever the geometry allows.
- **I3 positive:** commitment follows what creeping reveals (go when empty, wait when occupied). That
  is the second half of information gathering. **I3 null:** the policy does not condition its commit
  on the revealed approach at the moment of reveal.
- Information gathering is claimed only if I1 and I3 are both positive.

#### 3.18 Results (2026-11-23)

There were 300 episodes per policy and condition, on seeds 580000–580299. Outcomes are the same with occlusion on and off: within each policy, success differs by at most 1 point and collisions by at most 0.6 points.

| policy | dwell on / off (s) | Δ dwell | p (I1) | zone speed on / off (m/s) | reveal→commit, empty / occupied (s) | p (I3) |
|---|---|---|---|---|---|---|
| C1 (reference) | 3.53 / 3.82 | −0.26 | 5e-11 | 3.32 / 3.00 | 1.12 / 1.25 (n 165 / 128) | 4e-4 |
| F300 s0 | 3.27 / 3.09 | +0.20 | 9e-13 | 3.43 / 3.71 | 1.12 / 1.11 (n 160 / 129) | 0.10 |
| F300 s1 | 3.06 / 2.89 | +0.17 | 9e-9 | 3.67 / 3.95 | 1.14 / 1.13 (n 159 / 130) | 0.27 |
| F300 s2 | 3.43 / 3.28 | +0.14 | 6e-5 | 3.29 / 3.47 | 1.23 / 1.12 (n 172 / 123) | 0.90 |

The I2 interaction (F300 seed minus C1, on − off dwell): s0 +0.44 s, s1 +0.42 s, s2 +0.37 s. All have p < 1e-4 (Wilcoxon, n 279–284).

Holm over the three F300 seeds:
- **I1:** all three positive (largest adjusted p 6e-5).
- **I2:** all three positive.
- **I3:** all three null (smallest adjusted p 0.30).

**Reading (as pre-registered).**
- **I1 and I2 are positive.** The POMDP-trained policy creeps longer and slower when the approach is hidden. C1 does the opposite: it is faster and commits sooner with occlusion on. So training under occlusion learned a dependence on occlusion that the teacher-derived policy lacks; the sign of the dependence is reversed relative to C1.
- **The effect is small:** +0.14 to +0.20 s of dwell (about 5 %) and −0.2 to −0.3 m/s of zone speed.
- **I3 is null for F300.** After the reveal, the time to commit does not depend on whether the revealed approach holds a car. C1 shows a weak contingency (+0.13 s when occupied); in F300 it is gone.
- **Information gathering is not claimed.** The rule requires both I1 and I3. F300 does slow down more when it cannot see, but its commitment does not follow what the creep reveals at the moment of reveal.

**Caveats.**
- The occlusion-off condition does more than remove the hidden region: the policy also sees traffic earlier. Part of the dwell difference could therefore be a reaction to traffic seen earlier, rather than to the hidden region as such.
- The reveal is defined as the first step with ≥ 40 m of contiguous visibility. Commitment follows about 1.1 s later whether the approach is empty or occupied. That suggests the commit is mostly scheduled by position, with the reveal as a weak cue. Any reaction to an occupied approach may happen before the 40 m point, which this test does not measure.
- A test of reaction to cars detected during the creep, at any visibility, would need a per-step hazard model; it is not run here.

### 3.19 Does commitment react to detections during the creep? (pre-registered 2026-11-23, before analysis)

**Why.** 3.18's I3 tests only one moment, the first step with 40 m of visibility. A policy may react to a car seen earlier or later in the creep. This test uses every step of the creep. It reuses the 3.18 per-step traces (occlusion on, seeds 580000–580299), so no new simulation is needed.

**Model.** A discrete-time hazard of commitment, fitted per policy.
- **Rows:** every step k in the creep zone (s_rel in [−12, 0) m) at which the ego has not yet committed. Steps after commitment are excluded.
- **Event:** the ego commits at step k + 1.
- **Logistic regression:** event ~ det_k + s-bin + vis-bin + speed.
  - det_k = 1 if at least one approach vehicle is detected at step k.
  - s-bin: 2 m bins of s_rel.
  - vis-bin: 10 m bins of contiguous visibility, with 40 m and above as one bin.
  - speed: v_k, linear.
- **Standard errors:** clustered by episode.

**Tests.**
- **H1 (primary):** for each F300 seed, the det_k coefficient is < 0. A detected car lowers the chance of committing at the next step. One-sided Wald, Holm over the three seeds.
- **H2 (descriptive):** the same for C1, as the reference.
- **H3 (descriptive):** speed response, an OLS of v_{k+1} − v_k on the same covariates.

**Reading, fixed now.**
- **H1 positive:** the commit does condition on what the creep reveals, at any point of the creep. Together with I1 (3.18), information gathering is then supported in the hazard form. The 3.18 I3 null is then a limit of the single-moment test.
- **H1 null:** the policy does not delay commitment when it sees a car during the creep. The commit is scheduled by position and visibility, not by detections. That confirms the 3.18 conclusion.

**Caveat.** n_det counts every detected approach vehicle, including far or slow ones that pose no conflict, so H1 is conservative. The traces do not hold the detection distances; refining by gap would need a rerun.

Script: `experiments/pomdp_v2/creep_hazard.py`. Output: `~/agv-artifacts/pomdp_v2/creep_info/hazard.csv`.

#### 3.19 Results (2026-11-23)

**Deviation.** The pre-registered logit does not converge for any policy, because of separation. Of 1,162 commits only 13 lie outside s_rel ∈ [−4, 0) m with ≥ 40 m of visibility (C1 7, F300 2 / 4 / 0). So the other position and visibility bins contain almost no events. Two consequences:
- **This is a result in itself.** Commitment is gated by position (the last 4 m before the zone) and by the reveal (≥ 40 m visible).
- **A second fit.** The same model was refitted on that support (`--support`), where the visibility term drops out. Both fits are reported; they agree to two decimals on the det coefficient.

| policy | P(commit next step), car detected / none | det odds ratio (support fit) | p, one-sided (Holm) | speed change when a car is detected (m/s per step) |
|---|---|---|---|---|
| C1 (reference) | 0.13 / 0.16 | 0.84 | 0.12 | −0.10 (p < 1e-4) |
| F300 s0 | 0.11 / 0.15 | 1.13 | 0.79 (1.0) | +0.02 (0.26) |
| F300 s1 | 0.10 / 0.14 | 0.91 | 0.23 (0.69) | +0.01 (0.45) |
| F300 s2 | 0.16 / 0.13 | 1.51 | 1.0 (1.0) | +0.03 (0.07) |

The raw rates are on the support. The pre-registered fit gives OR 0.83 / 1.13 / 0.92 / 1.51.

**Reading (as pre-registered).**
- **H1 is null for all three F300 seeds.** A detected approach vehicle does not delay commitment once position and speed are controlled for.
- **The detection response has weakened through POMDP fine-tuning.** C1 does not delay its commit either (OR 0.84, not significant), but it does brake when a car is detected. F300 does neither.
- **This confirms 3.18.** F300's creep depends on whether the approach is occluded (I1), but its commitment does not depend on what the creep reveals. Information gathering is not supported.

**But F300 is safer than C1** (collisions 2.9 % vs 6.4 %, 3.13). With detections not mattering, its safety must come from somewhere else. The ablations of 3.13 point to the track tokens: without them collisions rise to 9.9 %. The tokens carry each track's distance and speed, so a likely reading is that F300 responds to the gap of a vehicle rather than to the mere presence of a detection. A far car and a close car are the same "detected" here, so this binary test cannot see a gap-dependent response. That is the caveat stated in the pre-registration, and it now carries the interpretation. 3.20 tests it.

### 3.20 Creeping reward × occlusion, from scratch (pre-registered 2026-11-23, before training): the main question

**Why.** The project's question is whether the creeping reward changes behaviour and outcome *in occluded environments*. 3.17 asks it on the engineered POMDP (missed detections and the F observation). Here it is asked in the plainest form of occlusion:
- **Occlusion:** a corner building with perfect detection. A vehicle that comes into view stays in view.
- **Control:** the same environment without the building. This shows whether any effect of the reward comes from occlusion.
- **Start:** from scratch, where the MDP showed the reward matters. There is no C1 or BC start, so no creeping is inherited from a teacher.

**Arms.** A 2 × 2 design:

| | occlusion on (corner building) | occlusion off (control) |
|---|---|---|
| base + creeping reward (w_creep 1) | OC_creep | NO_creep |
| base reward only (w_creep 0) | OC_base | NO_base |

- **Same in all four arms:**
  - observation: vehicles in view plus the visibility features (how far along the approach the ego can see);
  - p_detect 1;
  - envs, traffic and selection as in step 5.
- **Training:** 500k steps, lr 3e-4 → 3e-5, no critic warm-up (as C4/C5 and the FS arms of 3.17), seeds 0–2.
- **Test:** the 250 test seeds, each arm in its own condition.
- Output: `~/agv-artifacts/pomdp_v2/study_D/runs/{OC,NO}_{creep,base}_seed*`.

**Tests.** The code is in `experiments/pomdp_v2/reward_occlusion.py`, written now and checked on existing arms; it reproduces 3.13's 39:16, p 0.0027.
- **P1 (primary):** OC_creep vs OC_base on success. Pooled exact McNemar over the three seeds (750 paired episodes), two-sided.
- **P2 (primary):** the interaction, [S(OC_creep) − S(OC_base)] − [S(NO_creep) − S(NO_base)], pooled over seeds.
  - Uncertainty: 95 % bootstrap over test episodes, with the same resampled episodes for all four arms; 10,000 resamples; two-sided.
  - A positive interaction means the reward helps more when the view is blocked.
- Holm over P1 and P2, α 0.05.
- **Secondary:**
  - the cost of occlusion for each reward: NO_base vs OC_base and NO_creep vs OC_creep;
  - collisions and timeouts for every pair.
- **Behaviour (descriptive, the comparison the study is for):**
  - `creep_info.py` runs every selected policy with occlusion on and off, on seeds 580000–580299;
  - metrics: creep-zone speed, dwell, commitment position, visible distance at commitment, and the reveal analysis;
  - videos: one policy and one episode per video, on the same seeds for every arm.

**Reading, fixed now.**
- **P1 favours creep and P2 positive:** under occlusion, the creeping reward gives a better policy, and the gain exists because of occlusion. That is the claim the project is after.
- **P1 favours creep, P2 null:** the reward helps, but as much without occlusion; it is not an occlusion effect.
- **P1 null:** with plain occlusion, the reward does not change success. Behaviour differences are reported as behaviour only.
- **Base better:** the creeping term costs performance under occlusion. Report it as such.
- **Emergence:** if OC_base approaches the creep zone below 5 m/s, slow approach under occlusion emerged without the creeping term.

**Caveats, fixed now.**
- In the MDP, the scratch base reward was bimodal: one seed crashed 30 % of the time, the other timed out 100 %. With three seeds, the per-seed results are always shown. If seeds disagree in direction, that is stated, whatever the pooled test says.
- The pooled McNemar treats the three training seeds as fixed. It is a statement about these policies, not about the training procedure.

### 3.21 Zero-shot: fully observed policies with and without creeping, dropped into the occluded intersection (pre-registered 2026-11-23, before running)

**Why.** This is a quick first answer to the main question, while 3.20 trains. The policies of the continuous MDP study were all trained with full observability. Some of them creep and some do not. The test: put each one into the same intersection with the corner building, and measure how much it loses.
- If creeping is what makes a left turn safe when the view is blocked, the policies that do not creep should lose more.
- This does not replace 3.20, where policies are *trained* under occlusion. It measures the cost of deploying a non-creeping policy where the view is blocked.

**Policies** (`continuous/ablations`, final checkpoints):

| group | policy | teacher | reward |
|---|---|---|---|
| creeping | C1 s1 | creeping BC | creeping |
| creeping | C5 s0 | scratch | creeping |
| non-creeping | C2 s0 | stop-go BC | base |
| non-creeping | C2 s1 | stop-go BC | base |
| non-creeping | C4 s0 | scratch | base |

C4 s1 is excluded because it times out on 100 % of episodes when fully observed, so it has nothing to lose.

**Design.**
- **Runs:** each policy with occlusion on and off, on the same 200 fresh seeds (590000–590199).
- **Held fixed:** perfect detection and the plain MDP observation, so hidden vehicles are simply absent. That is the natural formulation of occlusion.
- **Metrics:** as 3.18 (`creep_info`).
- Script: `experiments/pomdp_v2/mdp_zero_shot.py`.

**Tests.**
- **Q1 (primary):** the occlusion cost in success (on − off, paired by episode), averaged over the non-creeping group minus averaged over the creeping group. 95 % bootstrap over episodes (10,000), two-sided. Positive means non-creeping policies lose more when the view is blocked.
- **Per policy (descriptive):** exact McNemar on vs off for success, collisions and timeouts; creep-zone speed, dwell and visible distance at commitment, on and off.

**Reading, fixed now.**
- **Q1 positive:** policies that do not creep are hurt more by occlusion. That is the motivation for creeping, shown directly, and 3.20 then tests whether the creeping reward produces it.
- **Q1 null:** with this occlusion, a non-creeping policy loses no more than a creeping one. The occlusion is not severe enough to separate them, which is a limit of the formulation and is reported as such.
- **Negative:** the creeping policies are hurt more. Report it.

**Caveat.** The groups differ in teacher as well as in reward. Q1 is a statement about creeping *behaviour*, not about the reward alone; 3.20 isolates the reward.

#### 3.21 Results (2026-11-23)

| policy | group | success on / off | collisions on / off | discordant (success) | p | creep-zone speed on (m/s) | visible at commit, on (m) |
|---|---|---|---|---|---|---|---|
| C1 s1 | creeping | 87.5 / 89.0 | 4.0 / 2.5 | 4:7 | 0.55 | 3.2 | 47.4 |
| C5 s0 | creeping | 96.0 / 96.0 | 3.5 / 3.5 | 4:4 | 1.0 | 4.0 | 45.8 |
| C2 s0 | non-creeping | 91.0 / 90.5 | 9.0 / 9.0 | 3:2 | 1.0 | 7.3 | 28.7 |
| C2 s1 | non-creeping | 87.0 / 84.5 | 12.0 / 14.5 | 5:0 | 0.06 | 8.2 | 21.2 |
| C4 s0 | non-creeping | 76.5 / 65.5 | 23.5 / 34.5 | 28:6 | 3e-5 | 8.5 | 19.0 |

**Q1:** success (occlusion on − off), non-creeping minus creeping: **+0.054 [+0.026, +0.083], p 0.0002**.

**Sign note.** The pre-registration defined the cost as (on − off) but described a positive Q1 as "non-creeping policies lose more". With (on − off), a positive value means the reverse. The numbers leave no doubt about the direction:
- The non-creeping policies do **not** lose under occlusion; C4 s0 even does better (collisions 34.5 → 23.5 %).
- The creeping policies are unchanged.
- **Under the pre-registered readings this is the "negative" case.** Occlusion as formulated hurts the policies that do not creep no more than those that do.

**What the behaviour shows.**
- **The non-creeping policies commit nearly blind.** They cross at 7–8.5 m/s, with only 19–29 m of the approach visible at commitment (47 m without the building). They do this without more collisions.
- **So committing blind is not punished in this scenario.** A vehicle hidden at the moment of commitment does not reach the conflict zone before the ego has cleared it.
- **The fewer collisions of C4 s0 under occlusion** are consistent with the collision anatomy of 3.15: crashes come from hesitating in the zone. A policy that sees fewer cars hesitates less.
- **This is a property of the scenario, not of the policies.** Creeping can only pay off where blind commitment is dangerous, and with the current geometry, traffic speed and NPC behaviour, it is not.

**Consequence for 3.20.** 3.20 uses the same occlusion. Its occlusion-off control will show the same thing for policies trained from scratch. A positive P2 is unlikely in this scenario, whatever the reward does.

**Next (to be pre-registered separately).** The main question needs a scenario in which occlusion is a real hazard. The design step:
- **Manipulation check:** a non-creeping policy must collide more with occlusion than without.
- **Choosing the scenario:** the geometry and traffic speed are set from a sight-distance criterion: the visible distance at the stop line is less than the distance an approaching car covers while the ego crosses. They are not tuned on the outcome of the creep-vs-base comparison.

#### 3.21b Why blind commitment is safe here: NPCs see through the building (exploratory, 2026-11-24)

**Diagnostic.** C4 s0 (no creeping, commits nearly blind) was run on seeds 599000–599199, kept apart from every test set (`experiments/pomdp_v2/hidden_threat.py`).
- **Hidden threats at commitment are rare.** A car hidden from the ego that would reach the conflict zone before the ego clears it is present in only 2.5–3 % of episodes. The nearest hidden car is about 53 m away at 7.6 m/s, about 7 s out, while the ego needs about 2 s to clear.
- **The simulator's regulation ignores line of sight.** The "fixes8" options (`occupancy_yield`, `crossing_brake`, `defensive_yield`, 4 s horizon at 5 Hz, braking up to 6 m/s²) let every NPC react to the ego through the building, about 0.2 s after a conflict is predicted. A car on the occluded road therefore starts yielding to the ego before either can see the other.

**Fix.** Two simulator options, off by default; all 23 occlusion tests pass unchanged:
- **`mutual_occlusion`:** an NPC takes part in a regulation conflict with the ego (yield or brake) only once the line of sight between them is clear. It uses the same segment test as the ego's sensor, so both become aware of each other at the same moment. NPC-NPC conflicts are unchanged.
- **`npc_reaction_time`:** an NPC reacts to the ego only this long after first seeing it. Set to **1.5 s**, the perception-reaction time to a surprise event in the driver-response literature (Green 2000). It is fixed from that source and was not tuned.
- Without the building, both options are inert: the ego is in view long before any conflict, and the seeds give identical outcomes.

**Effect on C4 s0** (same 200 seeds, paired against no building):

| occlusion model | collisions, building / no building | discordant (worse with building : worse without) | p |
|---|---|---|---|
| as before (NPCs see through the building) | 18.5 % / 25.5 % | 2 : 16 | 0.0013 |
| mutual occlusion + 1.5 s reaction | 31.0 % / 25.5 % | 14 : 3 | 0.013 |

**Reading.**
- **As formulated so far, occlusion *protects* a blind driver.** The cars it hides yield early, so creeping can have no safety value in this scenario. That explains 3.21.
- **With mutual occlusion and a human reaction time, occlusion costs the blind driver,** as it does on real roads.
- **This is exploratory:** one policy and one seed set, used to find the flaw. The confirmatory test is 3.22, on fresh seeds.
- **Consequences for other sections.** 3.17 and 3.20 were launched with the old regulation; their results answer the question only for a scenario where occlusion is harmless. All earlier POMDP results (3.1–3.19) also use it: they remain correct for that simulator, but they do not involve hazardous occlusion.

### 3.22 Creeping vs non-creeping policies under realistic occlusion (pre-registered 2026-11-24, before running)

**Why.** This is the confirmatory version of 3.21 in the corrected scenario of 3.21b. The occlusion is mutual: an NPC reacts to the ego only once they see each other, and then only after a 1.5 s perception-reaction time. Is the policy that does not creep hurt more by occlusion than the policy that does?

**Design.** As 3.21, with two changes:
- **Occlusion on:** `occlusion`, `mutual_occlusion`, `npc_reaction_time=1.5`. **Occlusion off:** no building.
- **Seeds:** fresh, 600000–600299 (300 per policy and condition).

The policies are the same: creeping C1 s1 and C5 s0; non-creeping C2 s0, C2 s1 and C4 s0. So are the observation (plain MDP; hidden vehicles absent) and the metrics (`creep_info`). Script: `mdp_zero_shot.py --scenario 322`.

**Tests.**
- **Q1 (primary):** the occlusion cost in success, defined as **success(off) − success(on)**, paired by episode. Mean over the non-creeping group minus mean over the creeping group.
  - **Positive = non-creeping policies lose more under occlusion.**
  - 95 % bootstrap over episodes (10,000), two-sided, α 0.05.
- **Manipulation check:** pooled over the non-creeping group, collisions with occlusion on vs off (exact McNemar). This must be positive for the scenario to count as hazardous.
- **Descriptive:** per-policy McNemar on vs off; creep-zone speed, dwell and visible distance at commitment.

**Reading, fixed now.**
- **Q1 positive and manipulation check positive:** where occlusion is realistic, creeping is what protects a left-turning car. This motivates the training test that follows (3.20 repeated in this scenario).
- **Manipulation check positive, Q1 null:** occlusion is hazardous, but creeping policies are hurt as much as the others.
- **Manipulation check null:** the corrected scenario is still not hazardous on fresh seeds, and the 3.21b result was seed noise. Report it.

**Caveat.** As in 3.21, the groups differ in teacher and reward, so Q1 concerns creeping behaviour. The training test isolates the reward.

#### 3.22 Results (2026-11-24)

There were 300 paired episodes per policy (seeds 600000–600299), with realistic occlusion (mutual line of sight, 1.5 s NPC reaction) against no building.

| policy | group | success on / off | collisions on / off | discordant collisions (on : off) | p | creep-zone speed on (m/s) | visible at commit, on (m) |
|---|---|---|---|---|---|---|---|
| C1 s1 | creeping | 84.3 / 87.3 | 5.7 / 1.3 | 16 : 3 | 0.004 | 3.1 | 47.3 |
| C5 s0 | creeping | 83.7 / 94.0 | 14.0 / 4.7 | 34 : 6 | 2e-6 | 4.1 | 44.6 |
| C2 s0 | non-creeping | 76.7 / 90.7 | 20.0 / 8.7 | 42 : 8 | 1e-6 | 7.4 | 27.3 |
| C2 s1 | non-creeping | 71.7 / 86.3 | 27.3 / 13.3 | 49 : 7 | 2e-9 | 8.2 | 20.2 |
| C4 s0 | non-creeping | 62.7 / 68.3 | 37.3 / 31.7 | 25 : 8 | 0.005 | 8.6 | 18.3 |

**Manipulation check: passed.** Pooled over the non-creeping group, collisions on : off are 116 : 23 (p 4e-16). On fresh seeds, the corrected occlusion is hazardous.

**Q1 (primary):** occlusion cost in success (off − on), non-creeping minus creeping: **+0.048 [+0.009, +0.087], p 0.014.** Positive means the non-creeping policies lose more under occlusion.

**Reading (as pre-registered).**
- **Q1 and the manipulation check are both positive.** Where occlusion is realistic, the policies that do not creep lose more than those that do.
  - Success lost: non-creeping 14.0, 14.6 and 5.6 points; creeping 3.0 and 10.3 points.
  - Collisions with occlusion on: creeping policies 5.7 % and 14.0 %; non-creeping policies 20.0–37.3 %.
- **Effect size.** The group difference in lost success is moderate (4.8 points, CI 0.9–8.7). The groups are not homogeneous:
  - C4 s0 loses only 5.6 points, because it already fails 32 % of episodes without the building.
  - C5 s0, which creeps faster (4.1 m/s in the zone), loses 10.3 points.
  - C1 s1, the slowest creeper, loses least: 3.0 points, p 0.19 on success.
  - Within these five policies, the occlusion cost tracks creep-zone speed and visible distance at commitment more closely than group membership.
- **The behaviour difference is what the hypothesis predicts.**
  - The creeping policies commit with 45–47 m of the approach visible.
  - The non-creeping policies commit at 18–27 m, at 7–9 m/s.
- **Comparison with 3.21.** 3.21 used the old occlusion, in which NPCs see through the building. There, Q1 was −0.054: occlusion helped the blind policies. The sign of the main effect depends on whether occlusion is mutual, so the formulation was decisive.

**Caveat.** These are policies trained fully observed, deployed under occlusion; the groups differ in teacher and reward. The question of whether the *creeping reward* produces this protection when training under occlusion goes to 3.23 (3.20 repeated with realistic occlusion).

**3.20 stopped, 2026-11-24, before any result.** Its occluded arms (OC_*) used the old regulation, in which NPCs see the ego through the building (3.21b). The user decided to stop it in favour of 3.23; 3.17 runs on to completion as the record of the old scenario. Partial checkpoints: OC_creep s0, OC_base s0 and NO_creep s0 (225k). The NO arms are reused in 3.23, because both new options are inert without the building.

### 3.23 Creeping reward × realistic occlusion, from scratch (pre-registered 2026-11-24, before training): the main question

**Why.** 3.22 showed that with realistic occlusion, policies that do not creep lose more. The question for the paper is whether **the creeping reward** produces that protection when a policy is *trained* under occlusion.

**Design.** 3.20 unchanged, except that the occluded arms use realistic occlusion:

| | realistic occlusion (building + `mutual_occlusion` + `npc_reaction_time=1.5`) | no building (control) |
|---|---|---|
| base + creeping reward (w_creep 1) | OCM_creep | NO_creep |
| base reward only (w_creep 0) | OCM_base | NO_base |

Everything else follows 3.20: observation (vehicles in view + visibility features), p_detect 1, scratch, 500k steps, lr 3e-4 → 3e-5, seeds 0–2, selection, and the 250 test seeds (each arm in its own condition).

**Tests.** `reward_occlusion.py --occ OCM`, the same code as 3.20, checked before training:
- **P1 (primary):** OCM_creep vs OCM_base on success, pooled exact McNemar, two-sided.
- **P2 (primary):** the interaction [S(OCM_creep) − S(OCM_base)] − [S(NO_creep) − S(NO_base)], with a 95 % episode bootstrap. Positive means the reward helps more under occlusion.
- Holm over P1 and P2, α 0.05.
- **Secondary:** occlusion cost per reward (NO vs OCM), and collisions and timeouts for every pair.
- **Behaviour:** `creep_info.py --mutual`, on seeds 580000–580299, with occlusion on (realistic) and off; and videos on the same seeds for each arm.

**Reading:** as fixed for 3.20.
- **P1 favours creep and P2 positive:** under realistic occlusion, the creeping reward trains a better policy, and the gain exists because of occlusion.
- **P1 favours creep, P2 null:** the reward helps, but not specifically because of occlusion.
- **P1 null:** the reward does not change success under occlusion.
- **Base better:** report it.
- **Emergence:** if OCM_base approaches the creep zone below 5 m/s, slow approach emerged without the creeping term.
- **Seeds:** per-seed results are always shown. If the scratch base reward is bimodal across seeds (as in the MDP), that is stated whatever the pooled test says.

**3.23 amendment (2026-11-24, before any 3.23 result; only step-0 validations exist).** By the user's decision, the training seeds go from 0–2 to **0–4** in all four arms.
- **Why:** the scratch base reward is unstable across seeds. In the MDP, one seed crashed 30 % of the time and the other timed out 100 %. Three seeds cannot separate a reward effect from seed luck.
- **Confirmatory analysis:** P1, P2 and Holm are computed on seeds 0–4 only. Any summary printed after seeds 0–2 finish is labelled interim and descriptive by the script, and is not used for the conclusion.
- **Unchanged:** everything else, including the tests, readings, budget and test seeds.
- **Queue:** seeds 3–4 start when seeds 0–2 finish training (`pomdp_v2_queue_323b.sh`).

#### 3.23 Results (2026-11-28, seeds 0–4, confirmatory)

**Test outcomes.** Each arm is tested in its own training condition: 250 test episodes per seed, success / collision / timeout in %.

| arm | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean | creep-zone speed (m/s) |
|---|---|---|---|---|---|---|---|
| OCM_creep | 89.2 / 6.4 / 4.4 | 88.0 / 5.2 / 6.8 | 90.8 / 1.6 / 7.6 | 85.2 / 6.0 / 8.8 | 90.8 / 4.0 / 5.2 | **88.8 / 4.6 / 6.6** | 4.1 |
| OCM_base | 0 / 0.8 / 99.2 | 0 / 1.2 / 98.8 | 0 / 0 / 100 | 65.6 / 33.6 / 0.8 | 0 / 0.4 / 99.6 | 13.1 / 7.2 / 79.7 | 1.9 |
| NO_creep | 90.4 / 5.6 / 4.0 | 92.0 / 5.6 / 2.4 | 93.2 / 2.8 / 4.0 | 90.0 / 7.6 / 2.4 | 91.6 / 2.4 / 6.0 | 91.4 / 4.8 / 3.8 | 4.7 |
| NO_base | 76.0 / 24.0 / 0 | 75.6 / 24.4 / 0 | 76.4 / 23.6 / 0 | 0 / 0 / 100 | 0 / 0 / 100 | 45.6 / 14.4 / 40.0 | 3.7 |

**Primary tests** (pooled exact McNemar; discordant counts are only-first : only-second; Holm over P1 and P2):
- **P1, OCM_creep vs OCM_base, success:** 971 : 25, p 1e-250. Holm-significant.
- **P2, interaction** [S(OCM_creep) − S(OCM_base)] − [S(NO_creep) − S(NO_base)]: **+29.8 points [26.1, 33.6]** (episode bootstrap), p < 1e-4. Holm-significant.

**Secondary tests** (pooled McNemar):
- **Cost of occlusion, base reward:** NO_base vs OCM_base, success 570 : 164 (p 2e-53).
- **Cost of occlusion, creeping reward:** NO_creep vs OCM_creep.
  - Success 108 : 75 (p 0.018).
  - Collisions 54 : 52 (p 0.92).
  - Timeouts 29 : 64 (p 4e-4).
  - The creeping arm pays for occlusion only in timeouts, not in collisions.
- **Under occlusion, creep vs base on collisions:** OCM_creep vs OCM_base 55 : 87 (p 0.009), in favour of creep.

**Reading (as pre-registered).**
- **P1 favours creep and P2 is positive.** Under realistic (mutual) occlusion, the creeping reward trains the better policy, and its advantage is about 30 points larger than without the building.
- **Seeds (pre-registered caveat).** The base reward is bimodal across seeds in both conditions:
  - without the building, 3 seeds rush (76 / 24 / 0) and 2 freeze;
  - under occlusion, 4 seeds freeze and 1 rushes (65.6 / 33.6 / 0.8).
- **Most of the interaction is freezing.** Occlusion pushes the base reward from rushing to never crossing. The creeping reward crosses in all 5 seeds in both conditions.
- **Emergence: no.** OCM_base's low creep-zone speed (1.9 m/s) comes from freezing (79.7 % timeouts), not from creeping. Its one seed that crosses does so at 8.3 m/s.

**Behaviour.** `creep_info.py --mutual`, seeds 580000–580299, mean over 5 training seeds, each policy with the building (mutual occlusion) and without.

| arm | evaluated in | S / C / T % | creep-zone speed | dwell s | commitment position (m before the CZ) | visible o1 at commitment (m) |
|---|---|---|---|---|---|---|
| OCM_creep | building | 89.5 / 5.9 / 4.7 | 3.57 | 3.41 | 0.87 | 47.9 |
| OCM_creep | no building | 90.6 / 7.6 / 1.8 | 4.60 | 2.59 | 1.53 | 47.8 |
| NO_creep | building | 84.4 / 10.6 / 5.0 | 4.52 | 2.89 | 1.55 | 44.6 |
| NO_creep | no building | 92.3 / 4.2 / 3.5 | 4.09 | 3.06 | 1.30 | 47.9 |
| NO_base | building | 38.3 / 21.9 / 39.8 | 5.47 | 1.20 | 3.76 | 27.5 |
| NO_base | no building | 47.5 / 12.7 / 39.9 | 5.49 | 1.25 | 3.77 | 47.4 |
| OCM_base | building | 13.3 / 7.3 / 79.5 | 2.01 | 2.09 | 1.47 | 42.2 |
| OCM_base | no building | 16.3 / 4.5 / 79.3 | 2.07 | 2.37 | 1.70 | 47.8 |

- **Only the creeping policy trained under occlusion adapts to the building.** With the building it is slower in the zone (3.6 vs 4.6 m/s), dwells longer (3.4 vs 2.6 s) and commits closer to the zone (0.9 vs 1.5 m). With the building it also collides less than the creeping policy trained without it (5.9 vs 10.6 %).
- **NO_base commits with 27.5 m of o1 visible** with the building, against 47.4 m without, and its collisions rise from 12.7 to 21.9 %.
- **Section 3.25 locates the adaptation inside the policy:** visibility-driven braking.

#### 3.17 Results (2026-11-26)

**Scenario.** This is the old occlusion: NPCs see the ego through the building (3.21b). The other settings are p_detect 0.7 and the F observation. Test results are on the 250 test seeds; the creep-zone speed is in m/s.

| arm | seed 0 S / C / T | seed 1 | seed 2 | mean S / C / T | creep-zone speed |
|---|---|---|---|---|---|
| FBC_creep | 82.8 / 7.2 / 10.0 | 88.8 / 2.8 / 8.4 | 88.0 / 4.8 / 7.2 | 86.5 / 4.9 / 8.5 | 3.5 |
| FBC_base | 78.4 / 5.6 / 16.0 | 85.6 / 3.2 / 11.2 | 85.2 / 1.6 / 13.2 | 83.1 / 3.5 / 13.5 | 3.6 |
| FS_creep | 92.0 / 4.0 / 4.0 | 92.4 / 2.8 / 4.8 | 92.0 / 6.0 / 2.0 | **92.1 / 4.3 / 3.6** | 4.2 |
| FS_base | 76.4 / 23.6 / 0.0 | 0.0 / 0.0 / 100 | 76.4 / 23.6 / 0.0 | 50.9 / 15.7 / 33.3 | 9.0 (s0, s2) |

**Tests** (pooled exact McNemar on success; discordant counts are base : creep; Holm over R1 and R2):
- **R1, FBC_base vs FBC_creep:** 32 : 58, p 0.008 (Holm 0.008).
  - Per seed: 12 : 23, 9 : 17 and 11 : 18. All three favour creep; none is significant alone.
  - Timeouts 61 : 24 (p 7e-5); collisions 21 : 32 (p 0.17).
- **R2, FS_base vs FS_creep:** 31 : 340, p 7e-67.
  - Per seed: 15 : 54, 0 : 231 and 16 : 55. All three favour creep, each with p < 1e-6.
  - Collisions 112 : 26 (p 7e-14); timeouts 238 : 15.
- **Descriptive, FBC_creep vs FS_creep:** success 39 : 81 (p 0.0002), in favour of the scratch start.

**Reading (as pre-registered: "R1 and/or R2 favour creep").**
- **Under this POMDP, the creeping reward trains the better policy from either start.**
- **From scratch the gap is large.** Without the creeping term, PPO either drives through the creep zone at 9 m/s and collides in 24 % of episodes (seeds 0 and 2), or never crosses (seed 1, 100 % timeouts). That is the same bimodal failure as the MDP base reward.
- **From the creeping BC start the gap is smaller.** It works mainly through timeouts: the base reward hesitates more.
- **Emergence check.** FS_creep approaches at 4.0–4.4 m/s (< 5 m/s), so slow approach is learned from scratch with the creeping term. FS_base never learns it (9 m/s, or not moving). Slow approach did not emerge without the creeping term.

**Limits.**
- **The scenario's occlusion is not hazardous** (3.21, 3.21b), and 3.17 has no no-occlusion control. So it shows that the creeping reward is better under *this* POMDP, not that it is better *because of* occlusion. The scratch base-reward failures look like the MDP ones, which points to a general effect.
- **3.23 answers the occlusion-specific question** with realistic occlusion and a control.

**Behaviour (3.18 metrics on the 3.17 arms, occlusion on vs off, seeds 580000–580299).**
- **FBC arms:** dwell is 0.27–0.51 s longer with occlusion (all p < 1e-4), more than F300 (+0.14–0.20 s).
- **FS_creep:** dwell is unchanged or slightly shorter (−0.08 to −0.15 s, p 0.05–0.31), and it commits 0.7 s *earlier* with occlusion.
- **FS_base:** no occlusion dependence at all.
- **Reveal contingency (I3):** commit later when the revealed approach is occupied. This holds for FS_creep in all three seeds (p 0.0001–0.004), and for FBC_base s0/s1 and FBC_creep s0. It does not hold for F300.

#### Measurement correction: route-position glitch (2026-11-26, before any 3.23 behaviour result)

**The flaw.** `pomdp.ego_route_s` returns the ego's distance along its route. It looks the ego up by the simulator's closest-lane match. Near the stop line, at low speed, that match sometimes picks the straight-through lane (`ir0→il2`), which overlaps the left-turn lane. The function then fell through and returned the full route length (about 116 m past the conflict-zone entry) for that step. Any commitment test read that step as "inside the zone".

**Where it entered.**
- **Measurements:** the commitment and dwell metrics of `creep_info.py` (3.18, 3.17 behaviour, 3.22 descriptives), the renderer, and the diagnostics of 3.8–3.15.
- **Observation:** the conflict-zone features of the F, F300, FBC and FS arms (`cz_features`). On a glitch step those policies were told they were inside the zone.
- **Not affected:** every outcome (success, collision, timeout) and every primary test on outcomes, including 3.21, 3.22 Q1 and 3.17 R1/R2. The 3.20/3.23 arms do not use `cz_features`.

**How often.** Steps with the glitch value, in the stored 3.18/3.17 step logs (seeds 580000–580299):
- C1: 0 of 300 episodes;
- F300: 0–6;
- FBC: 0–2;
- FS_base: 3–7;
- FS_creep: 2–18.

In the 3.22 logs: C5 s0 has 7–11 of 300 episodes; the other policies 0–2.

**Fix.**
- `ego_route_s(env, robust=True)` projects the ego onto the nearest lane of its own route.
- The observation keeps the plain version, so trained policies see the environment they were trained in.
- `creep_info.py` and `render_pomdp.py` now use the robust version. The 3.23 behaviour analysis (`creep_info.py --mutual`, not yet run) therefore uses it. This is a measurement fix, made before any 3.23 behaviour data exist.

**Re-analysis of the stored logs** (glitch steps dropped, commitment recomputed as the first step with s ≥ 0 or v²/12 > −s):

| policy | I3 p (one-sided), as reported → corrected | reveal→commit median, empty / occupied (corrected) | I1 Δ dwell, as reported → corrected |
|---|---|---|---|
| C1 | 4e-4 → 4e-4 | 1.0 / 1.2 s | −0.26 → −0.26 s |
| F300 s0 / s1 / s2 | 0.10 / 0.27 / 0.89 → 0.12 / 0.30 / 0.89 | 1.0 / 1.0 s | +0.20 / +0.17 / +0.14 → +0.20 / +0.20 / +0.13 s |
| FBC_creep s0 | 5e-7 → 5e-7 | 0.8 / 1.0 s | +0.50 → +0.50 s |
| FBC_base s0 | 2e-4 → 1e-4 | 1.0 / 1.2 s | +0.51 → +0.50 s |
| FS_creep s0 / s1 / s2 | 1e-5 / 1e-3 / 4e-3 → 4e-6 / 3e-4 / 9e-3 | 0.8 / 1.4, 1.2 / 1.6, 0.8 / 1.0 s | −0.14 / −0.08 / −0.15 → −0.20 / −0.08 / −0.18 s |

No reading changes. 3.18 stands as reported (I1 and I2 positive, I3 null for F300). FS_creep's reveal contingency holds in all three seeds after the correction.

### 3.24 Creeping-term ablation under mutual occlusion (pre-registered 2026-11-28, before training)

**Why here and not in the MDP.** The paper now presents creeping as a behaviour for the partially observed problem, so the term ablation belongs in that world. The MDP term ablation (continuous report, section 10, arms K1–K4) is withdrawn before any K run was tested. The MDP C4/C5 five-seed comparison of section 10 is kept as supporting material. The partial MDP K run directories are moved to `continuous/ablations/stopped_partial/` and are not analysed: orphaned processes from the first launch had been training K1–K3 seed 0 into the same directories, so those runs are unusable anyway.

**Arms.** Each is OCM_creep (from scratch, 500k steps, lr 3e-4 → 3e-5, mutual occlusion with 1.5 s NPC reaction, perfect detection, visibility features), with one term removed:

| arm | removed | config |
|---|---|---|
| OCM_K1 | band bonus | `creep_band_bonus=0` |
| OCM_K2 | too-fast penalty | `creep_fast_penalty=0` |
| OCM_K3 | needless-stop penalty | `creep_idle_penalty=0` |
| OCM_K4 | TTC conflict term | `creep_conflict_bonus=0`, `creep_conflict_penalty=0` |

- **Seeds:** 0–4. Selection and the 250-episode test are exactly as in 3.23 (`run_training.py select`).
- **References:** OCM_creep (full reward) and OCM_base (no creeping terms) from 3.23, unchanged.
- **Simulator:** runs use `HIGHWAY_ENV_FAST=1`, which was verified bit-identical before use.

**Tests.**
- **T1 (primary):** each K arm vs OCM_creep on success. Exact McNemar, pooled over seeds 0–4 on the shared test episodes, Holm over the four K arms, α = 0.05.
- **T2 (secondary, no correction):**
  - the same McNemar test on collision and on timeout;
  - seed modes (freeze if timeouts ≥ 50 %, else rush if creep-zone speed > 6 m/s, else creep), number of non-creep seeds vs OCM_creep, Fisher exact.
- **Behaviour (descriptive).** `creep_info.py --mutual`, 300 episodes with the building and 300 without, per policy:
  - speed at commitment, commitment point, visible road at commitment;
  - adaptation to the building, defined as speed at commitment with the building minus without (OCM_creep: −0.9 m/s);
  - for collisions, whether the partner was hidden or visible at commitment.

**Predictions** (written before training; reported whether right or wrong):
- **K3 (no needless-stop penalty):** freezing returns, ≥ 2 of 5 seeds freeze, as for OCM_base (4 of 5).
- **K1 (no band bonus):** creeping speeds no longer pay. Expect freeze or rush in ≥ 2 of 5 seeds.
- **K2 (no too-fast penalty):** no prediction on direction. Under occlusion, rushing is punished by collisions, so K2 may still creep.
- **K4 (no TTC conflict term):** creeps in most seeds, with more collisions than OCM_creep.

#### 3.24 results (2026-12-01)

All 20 K runs were trained, selected and tested (250 episodes), and run through `creep_info.py --mutual`. Analysis: `term_ablation.py --set K`; table: `summary/term_ablation_K.csv`. Values are means over 5 seeds with 95 % seed-bootstrap CIs.

| arm | S % | C % | T % | seed modes | creep-zone speed | dwell (s) | commits before zone (m) |
|---|---|---|---|---|---|---|---|
| full creeping | 88.8 [86.9, 90.5] | 4.6 [3.0, 6.0] | 6.6 [5.2, 7.9] | 5 creep | 3.57 [3.35, 3.82] | 3.41 [3.21, 3.60] | 0.87 [0.76, 1.00] |
| − band bonus (K1) | 88.3 [83.2, 92.2] | 7.4 [3.3, 12.9] | 4.2 [1.5, 7.4] | 5 creep | 3.44 [3.10, 3.76] | 3.64 [3.21, 4.07] | 0.81 [0.67, 0.95] |
| − too-fast penalty (K2) | 83.3 [79.0, 86.5] | 7.2 [3.0, 12.2] | 9.5 [7.4, 11.4] | 5 creep | 4.77 [3.88, 5.66] | 2.65 [1.99, 3.32] | 1.64 [0.98, 2.30] |
| − needless-stop penalty (K3) | 69.8 [34.4, 90.0] | 6.0 [2.3, 10.2] | 24.2 [4.9, 62.1] | 4 creep, 1 freeze | 2.64 [1.50, 3.42] | 3.87 [3.47, 4.26] | 0.70 [0.45, 0.95] |
| − TTC term (K4) | 88.9 [86.9, 90.9] | 4.6 [2.8, 6.2] | 6.6 [5.4, 7.4] | 5 creep | 3.72 [3.42, 4.02] | 3.51 [3.16, 3.86] | 1.03 [0.92, 1.15] |
| no creeping terms | 13.1 [0.0, 39.4] | 7.2 [0.3, 20.4] | 79.7 [40.2, 99.7] | 4 freeze, 1 rush | 2.01 [0.28, 5.26] | 2.09 [1.33, 2.60] | 1.47 [0.39, 3.43] |

**T1** (success vs full creeping, exact McNemar pooled over seeds, Holm):

| arm | Holm p | result |
|---|---|---|
| K1 | 1 | no difference |
| K2 | 3e-5 | worse by 5.5 points |
| K3 | 1e-38 | worse, driven entirely by seed 4, which freezes (0 % success); the other four seeds reach 81–91 % |
| K4 | 1 | no difference |

**T2** (no correction):
- **Collisions:** K1 more (p 0.002); K2 more (p 0.006).
- **Timeouts:**
  - K1 fewer (p 0.002);
  - K2 more (p 0.002);
  - K3 more (p 1e-40, from the frozen seed).
- **Non-creep seeds:** no arm differs from full creeping (Fisher p 1; K3 1/5).

**Predictions:**
- **K3 (≥ 2/5 freeze): not met.** Only 1 of 5 seeds froze, but the direction matches: it is the only arm with a freezing seed.
- **K1 (≥ 2/5 freeze or rush): not met.** 5 of 5 seeds creep.
- **K2 (no direction):** creeps faster (4.8 vs 3.6 m/s) with shorter dwell, and commits further out. Success is lower.
- **K4 (more collisions): not met.** Same as the full reward on every measure.

**Reading.**
- No single term is necessary for creeping: every arm creeps in at least 4 of 5 seeds, whereas removing all four terms collapses the policy.
- The needless-stop penalty is the only term whose removal lets a seed freeze.
- The too-fast penalty is the only one whose removal costs success in every seed: it holds creep speed down.
- This motivates 3.26 (keep one term).

### 3.25 Inside the policy: attention and the need for information, MDP vs POMDP (pre-registered 2026-11-28, before running)

**Question.** How does a policy trained under mutual occlusion represent the need for information, and how does that differ from a policy trained without occlusion?

**Network.**
- The ego's query attends over the visible vehicle tokens only (distance-biased softmax). Hidden cars are absent.
- The two visibility features (contiguous visible length of o1, visible fraction) do not pass through attention. They join the head directly, next to the attention context and the ego/route values.
- So the need for information can show up in two places: (i) where attention goes, among the cars that are visible; (ii) how much the action and value depend on the visibility input.

**Policies.**
- OCM_creep s0–4: trained under mutual occlusion.
- NO_creep s0–4: same network, observation and reward, trained without the building. This is the matched control.
- C5 s0 and C1 s1: MDP-trained creepers. Attention only; they have no visibility input.
- NO_base s0 and OCM_base s3: non-creeping policies that cross (rushers).

**Rollouts.**
- 50 episodes per policy (seeds 610000–610049), with the building (mutual occlusion, 1.5 s reaction) and without it.
- Position measured relative to the conflict-zone entry with the robust route position.
- Commitment: first step with v²/12 > distance to the zone, or inside the zone.

**Measures (per step).**
- **Attention:** the weight on each visible car, with cars labelled by road. o1 is the occluded conflicting approach.
  - Attention share on o1 cars.
  - Share at commitment, for episodes with an o1 car visible at commitment.
- **Visibility attribution:**
  - Δa_vis = a(observation) − a(same observation with the visibility features replaced by the building-free values at the same ego pose).
  - Same for the critic value: ΔV_vis.
  - Negative Δa_vis means the policy brakes because it cannot see.
- **Traffic attribution:**
  - Δa_cars = a(observation) − a(vehicle tokens removed, observed TTCs set to "none").
  - The two-factor Shapley split of the total is reported alongside.
- **Closed-loop clamp:** OCM_creep and NO_creep under mutual occlusion, with the visibility features replaced by the building-free values at every step. Same 50 seeds.

**Hypotheses and tests** (5 seeds per arm, so seed-level tests are weak and reported as such):
- **H1 (the need for information lives in the visibility input).** Under mutual occlusion, OCM_creep's mean Δa_vis in the last 10 m before the zone is negative, and more negative than NO_creep's.
  - Test: one-sided Mann–Whitney on the 5 vs 5 seed means; the minimum attainable p is 0.004.
  - Without the building, both are about 0 by construction, which serves as a check.
- **H2 (the clamp removes creeping).** Clamped OCM_creep commits faster than unclamped OCM_creep.
  - Test: Wilcoxon on paired episodes per seed, then a sign test over seeds.
  - Prediction: the clamped commit speed moves at least halfway towards OCM_creep's commit speed without the building.
- **H3 (attention at commitment).** With an o1 car visible at commitment, creeping policies put a larger attention share on o1 cars at commitment than the rushers do.
  - Descriptive, with per-policy means and bootstrap CIs.
- **MDP vs POMDP (descriptive).** Profiles of attention share on o1 and of Δa_vis against position, OCM_creep vs NO_creep vs C5/C1.

#### 3.25 results (2026-11-28)

**Data.** All 38 jobs completed (`inside_policy/`), 50 episodes each. The token-to-car mapping was exact on every step (map_ok 1.000). Analysis: `inside_analysis.py`. Figure: `publication_figures/fig_pomdp_inside_policy_profiles.png`.

**H1: supported.** In the last 10 m before the zone, under mutual occlusion, OCM_creep's acceleration is lower than it would be with building-free visibility by 0.67 m/s² on average. The per-seed values are −0.51, −0.82, −0.60, −0.61 and −0.80. For NO_creep the figure is 0.28 m/s² (−0.32, −0.26, −0.52, −0.21, −0.11). One-sided Mann–Whitney p = 0.008 (5 vs 5). Without the building both are exactly 0, as they must be. Descriptively, over the whole approach:
- OCM_creep's visibility-driven braking peaks at −1.68 m/s², 17 m before the zone, and averages −1.08 m/s² over the last 40 m. NO_creep peaks at −0.66 m/s² (9 m before) and averages −0.39 m/s².
- The braking vanishes about 3 m before the zone, where the view opens.
- The critic shows the same split. With the true observation, the value is lower than with building-free visibility by 4.4 for OCM_creep and by 1.3 for NO_creep: the POMDP-trained critic prices the missing view about 3× higher.

**H2: supported.** Clamping the visibility input to building-free values makes OCM_creep commit faster in all 5 seeds (per-seed Wilcoxon p from 1e-8 to 0.013; sign test p = 0.031).
- Speed at commitment rises from 3.2–3.9 m/s to 4.7–6.5 m/s. That overshoots OCM_creep's own speed without the building (4.1–4.7 m/s): the pre-registered "at least halfway" is met, at 2.3–3.2 times the distance.
- Collisions rise from 6–16 % to 16–30 % per seed (50 episodes each, descriptive).
- NO_creep also commits faster when clamped (5/5 seeds, +0.5 to +1.3 m/s), by less.
- Reading: the visibility input causes the slow approach. Telling the policy it can see removes the creep and costs safety.

**H3: not supported (prediction wrong).** At commitment with an o1 car visible, the attention share on o1 cars is:

| policy | o1 attention share | 95 % CI | episodes |
|---|---|---|---|
| OCM_creep | 0.27 | [0.23, 0.31] | 173 |
| NO_creep | 0.35 | [0.30, 0.39] | 158 |
| C5 | 0.30 | [0.20, 0.40] | 33 |
| C1 | 0.31 | [0.22, 0.40] | 39 |
| NO_base s0 (rusher) | 0.74 | [0.68, 0.80] | 11 |
| OCM_base s3 (rusher) | 0.75 | [0.59, 0.88] | 13 |

The rushers concentrate more attention on o1, not less. Descriptively:
- When a rusher commits, it sees about 5 cars and only 14–19 m of o1. Any o1 car it sees is close, and it is the threat.
- Creepers commit seeing 7–8 cars and 46–48 m of o1, and spread their attention across them.
- Attention is a softmax over the visible cars, so its share mostly reflects how many cars are visible and how close they are, not a search for information.

**What this says about where the need for information lives.**
- It is not in attention. The network cannot attend to a car it does not see, and the attention profiles of all creeping policies (POMDP- or MDP-trained) are alike: attention on o1 rises from 0 to 0.2–0.3 as the view opens, about 10–4 m before the zone.
- It lives in the visibility input to the head. The policy trained under occlusion has learned to brake on "I cannot see the road" well before any car appears, and to release exactly as the view opens. The matched policy trained without the building does so 2.5–3 times more weakly.
- The clamp shows this input is causal.

### 3.26 Keep-one-term ablation under mutual occlusion (pre-registered 2026-11-29, before training)

**Why.** In the 3.24 interim validation, removing any single term changes nothing:
- 11 finished runs (K1–K3 seeds 0–2, K4 seeds 0–1) all reach 80–95 % validation success;
- none freezes;
- removing all four terms (OCM_base) collapses to 4/5 freezing seeds.

This suggests the terms are redundant. 3.24 continues unchanged to 5 seeds and its test. This section asks the complementary question: is any one term enough on its own?

**Arms.** Each is OCM_creep (same observation, scratch start, budget, settings) with only one creeping term kept:

| arm | kept | removed |
|---|---|---|
| OCM_L1 | band bonus | too-fast, needless-stop, TTC |
| OCM_L2 | too-fast penalty | band, needless-stop, TTC |
| OCM_L3 | needless-stop penalty | band, too-fast, TTC |
| OCM_L4 | TTC conflict term | band, too-fast, needless-stop |

- **Seeds and procedure:** seeds 0–4; selection, 250-episode test and `creep_info.py --mutual` exactly as in 3.24.
- **Launch:** `pomdp_v2_queue_326.sh`, which starts after 3.24 finishes.
- **References:** OCM_creep (all four terms) and OCM_base (none), from 3.23.

**Tests.**
- **U1 (primary):** each L arm vs OCM_base on success. Exact McNemar, pooled over seeds 0–4 on the shared test episodes, Holm over the four arms, α = 0.05.
  - A term is *sufficient to rescue* if its arm beats OCM_base.
- **U2 (secondary):** each L arm vs OCM_creep on success, same test.
  - A term is *fully sufficient* if U1 is significant and U2 is not, and the success difference to OCM_creep is under 10 points.
- **U3 (secondary, no correction):**
  - seed modes (freeze / rush / creep, as in 3.24) vs OCM_base, Fisher exact;
  - collisions and timeouts, McNemar.
- **Behaviour (descriptive):** as in 3.24 (creep-zone speed, dwell, commitment point, visible road at commitment).

**Predictions** (written before training; reported whether right or wrong):
- **L1 (band only):** rescues; mostly creeps. The band bonus alone pays for slow progress.
- **L3 (needless-stop only):** rescues from freezing, but rush seeds and collisions rise.
- **L2 (too-fast only):** does not rescue; freezes like OCM_base (≥ 3/5 seeds), since it only adds a penalty.
- **L4 (TTC only):** no predicted direction.

**Joint reading with 3.24.** If no single removal hurts (3.24) and at least two terms each rescue alone (3.26), the creeping reward is redundant by design. Any one of the progress-shaping terms prevents the freezing collapse.
