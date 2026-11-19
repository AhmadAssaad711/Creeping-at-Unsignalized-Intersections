# POMDP v1: corner occlusion and explicit-belief PPO (implementation record)

Question: does maintaining an explicit belief about traffic hidden behind a corner improve the
decision to creep, wait or commit? Main comparison: **two PPO policies initialised from the same
MDP checkpoint (C1 seed 1, final) and fine-tuned under the same occlusion; only one (E) receives
the belief.** Code: `src/creeping/pomdp.py`, `src/creeping/pomdp_policy.py`, hooks in
`route_continuous.py`, `runners/fit_approach_prior.py`, `runners/run_pomdp_eval.py`,
`tests/test_pomdp_occlusion.py`. Everything is off by default; `obs_mode="mdp"` is the original
observation bit for bit.

## 1. Controls kept fixed

Simulator fixes, traffic, action mapping (one value -> [-6, 3] m/s2 at 5 Hz, steering on the route),
22 s limit, reward (base + creeping, `w_creep=1`) and termination are unchanged. The reward,
termination and teacher read the simulator through `ContinuousRouteEnv._observe`'s `extra`
(reward path TTC and centre TTC computed exactly as before); the actor observation is a separate
code path (`pomdp.deployable_observation`). Verified: identical rewards, termination flags, path/centre
TTC and ego trajectories for the same seed and actions in MDP and occluded+belief modes (test).

Reference checkpoint: `agv-artifacts/continuous/ablations/C1_creepBC_creepR_seed1/final.zip`
(creeping BC start, PPO 300k steps + 15,360 critic warm-up, `w_creep=1`, training seed 1).
Recorded: 91.2% arrival, 2.8% collision, 6.0% timeout on test seeds 201000-201049 + 430000-430199
(`ablations/C1_creepBC_creepR_seed1/selection/test_final_summary.json`). Run A re-evaluates it.

## 2. Geometry

| item | choice | evidence |
|---|---|---|
| Occluded approach | `o1`: from x = -111 along y = +2, moving +x, priority 3 (the ego yields); the first lane the ego crosses | C1 seed 1 on design seeds 450000-450199: 10 collisions, partner from o1 in 4, o2 in 3, others 3 |
| Building | opaque rectangle x in [-110, -(4+s)], y in [4+s, 110], **s = 3 m** | its corner lies inside o1's right-turn inner kerb (radius 7 m around (-11, 11)) for s > 2.05 m: never on drivable road |
| Sensor | centre of the ego front bumper; range 60 m measured from the ego centre (as in the MDP, so the clear-view control has the same candidates); 360 degrees, rear kept | test: rear vehicle visible |
| Detection | vehicle centre in range and the sensor -> centre segment does not pass through the building's open interior (touching/grazing the boundary = visible) | test: edge convention |
| Conflict zone (CZ) | o1 through lane y in [0, 4] where the ego footprint on its left-turn route overlaps it: x in [-10.3, 3.0]; ego route s in [104.5, 117.0] m (o0 is 100 m) | computed from the route and footprint |
| Commitment | first step at which the ego cannot stop before its footprint enters the CZ braking at 6 m/s2 (|accel_min|); first CZ entry logged separately | `pomdp.committed` |

Setback choice (`agv-artifacts/pomdp/occlusion_geometry.png`, `setback_visibility.csv`): with
s = 3 m, 8 m of o1 is visible from the waiting pose (front bumper at the stop line) and 48 m (the
range limit) once the ego has crept to just outside the CZ, so creeping reveals the approach while the
ego can still stop with its whole footprint outside the CZ (stopping distance 0.75 m from 3 m/s).
Larger setbacks (5-8 m) leave little to reveal; 2.5 m reveals only in the last 3 m.

## 3. Actor observation audit (203 values, layout unchanged)

| feature | MDP source | deployable mode |
|---|---|---|
| slots 1-14 | nearest 14 of all vehicles within 60 m | nearest 14 of **detected** vehicles (filter, then sort, then truncate); padding unchanged |
| token 1-8, 12 (relative pose/velocity, heading, distance, speed, closing time) | simulator kinematics | same values (observable) |
| token 9 acceleration | NPC controller command (privileged) | finite difference of the tracked vehicle's observed speed over one step; 0 at first detection or re-detection |
| token 10-11 route crossing | NPC planned route (privileged intent) | any route possible from the map-matched lane (closest lane given pose): approach lane -> all three movements; connector/exit lane -> that movement; nearest crossing. Early in a turn a vehicle may still match the straight connector |
| aux path TTC | vehicles within 60 m | detected vehicles only |
| aux centre TTC | all vehicles within 70 m (beyond sensor range) | detected vehicles within 60 m |
| aux ego speed/accel, distances, time, inside flag | ego state | unchanged |

Verified on a clear view: deployable features equal MDP features for tokens 0-8, 12 and the
ego/route aux values (test). B measures the effect of the privileged-feature removal alone.

Extra inputs (appended after the 203): **visibility** (2: contiguous visible distance along o1 from
the CZ edge / 60 m, visible fraction of d in [0, 60] m) for D and E; **belief** (84) for E only.

## 4. Belief (`pomdp.ApproachBelief`)

- Coordinates: d = metres upstream of the CZ along o1; 21 cells of 5 m (0-105 m; o1 spawns at
  d ~ 101 m) x 4 speed bins (0 / 3 / 6 / 9 m/s centres, edges 1.5 / 4.5 / 7.5).
- **Dense traffic needs a multi-vehicle representation**: on training seeds the approach holds
  0 / 1 / 2 / 3+ vehicles in 2 / 13 / 28 / 58% of steps (mean 2.8). Main experiment: **occupancy grid**
  P[c, k] = probability (= expected count, at most one vehicle per 5 m cell given car-following
  spacing) that cell c holds a vehicle in bin k; cells are not normalised against each other. The
  **single-car** categorical over {empty} U cells x bins is kept for controlled scenes.
- Predict: linear propagation through the fitted transition matrix plus the fitted entry rate
  (exact for expected counts with independent vehicles and Poisson entries; cell totals clipped at 1).
- Update (ideal sensing): a detection sets its cell to certainty in its speed bin; a cell with
  visible fraction f (5 sub-samples on the lane centre line, same range/line-of-sight test as the
  observation) and no detection keeps (1 - f) of its probability; hidden cells keep the prediction.
- Inputs are detections of visible vehicles (map-matched to o1) and visible fractions only; the
  simulator ground truth is a separate function used for scoring.
- Motion model and priors fitted on training seeds 400000-400199 with C1 seed 1 driving
  (`runners/fit_approach_prior.py`; `agv-artifacts/pomdp/prior/approach_model.npz`): 41,068
  transitions, 0.055 entries per step, 65% of o1 vehicles cross the ego path (do not turn right).
- Diagnostic (logged, not rewarded): **commit-now conflict probability**: the ego commits now with
  +3 m/s2 to 9 m/s; its CZ window [t_in, t_out] follows from the route; a vehicle at cell centre d with
  speed v occupies the CZ for [(d - 2.5)/v, (d + w + 2.5)/v] (w = 13.3 m); P = 1 - prod over
  overlapping states (1 - q P[c, k]) with q = 0.65 (independence across states; stopped vehicles do
  not arrive; NPC yielding to the ego is ignored, so this is occupancy, not collision).

## 5. Checkpoint transfer (`pomdp_policy`)

`ExtendedAttentionExtractor` keeps the original attention encoder and token layout and feeds the new
inputs into the head after aggregation ([ego embedding, context, aux, extra]). The MDP checkpoint is
copied exactly (actor, critic, log-std); head columns for new inputs start at zero. No observation
normalisation exists in this pipeline. Critics use the same inputs as their actors (no privileged
hidden traffic). Verified on 300 occluded observations: action mean, std and value equal the
reference to 0.0; changing the belief at initialisation changes nothing; the new columns receive
non-zero gradients and move during PPO (test).

## 6. Validation (all pass: `tests/test_pomdp_occlusion.py`, 10 tests at the time; 15 after section 11)

| test | result |
|---|---|
| building off road, edge convention | pass |
| rear visibility (vehicle 20 m behind, occlusion on) | pass |
| hidden vs empty (car at d = 40 m behind the building): identical observation and belief, also over the next steps | pass |
| matched wait vs creep (car at d = 45 m, 8 m/s): creeping detects it while the waiting ego does not, without entering the CZ | pass |
| empty-road update: newly visible cells -> 0, hidden cells keep probability, commit risk falls below 0.05 | pass |
| occupied-road update: posterior localises the car (cell and bin); commit risk 0 while the car would arrive after the ego clears, then ~q once its window overlaps | pass |
| multiple vehicles: grid keeps the far hidden vehicle possible after detecting the near one; single-car model does not (expected) | pass |
| reward equivalence across observation modes | pass |
| clear-view parity with the MDP observation (non-privileged features) | pass |
| checkpoint transfer exact; new weights learn | pass |

## 7. Runs

| run | policy and observation | what it measures |
|---|---|---|
| A | frozen C1 s1, MDP observation | reproduction (test seeds) and reference (pilot seeds) |
| B | frozen C1 s1, clear view, deployable features | removing privileged features |
| C | frozen C1 s1, deployable features, occlusion | immediate effect of the corner |
| D | fine-tune C1 s1 under occlusion with visibility features | recovery through adaptation |
| E | as D plus the belief grid | incremental value of the belief |

Seed partitions (new ones marked *): training 400000+1000 x seed; validation 410000-410019;
re-validation 410020-410119; BC 420000-420299; MDP test 201000-201049 + 430000-430199;
*design probes 450000-450199; *pilot evaluation 470000-470199. Belief priors use training seeds only.

Pilot (`agv-artifacts/pomdp/pilot/launch_pilot.sh`): D and E, training seed 0, 100k PPO steps after
15,360 critic warm-up steps (actor and shared features frozen, as in the MDP runs), PPO settings of
the MDP runs, checkpoints every 25k steps validated on 20 episodes with the run's own observation.

Commands:

```bash
python research/creeping/runners/fit_approach_prior.py --out <dir>/prior
python research/creeping/runners/run_continuous_ppo.py --init <C1s1 final.zip> --out <dir>/D --seed 0 \
  --timesteps 100000 --n-envs 6 --n-steps 512 --eval-every 25000 --eval-episodes 20 --critic-warmup-steps 15360 \
  --cfg w_creep=1 --cfg obs_mode=deployable --cfg occlusion=true --cfg visibility_features=true \
  --cfg belief=grid --cfg approach_model=<dir>/prior/approach_model.npz        # E: add --cfg belief_in_obs=true
python research/creeping/runners/run_pomdp_eval.py --name C --out <dir>/eval --model <C1s1 final.zip> \
  --seed-start 470000 --episodes 200 --cfg obs_mode=deployable --cfg occlusion=true --cfg belief=grid \
  --cfg approach_model=<dir>/prior/approach_model.npz
python -m pytest research/creeping/tests/test_pomdp_occlusion.py -q
```

## 8. Pilot results: frozen-policy controls A, B, C

Outputs: `agv-artifacts/pomdp/eval/` (`run_ABC.sh`, `reproduce_A.py`; per-episode CSVs, summaries,
calibration tables, traces for seeds 470000-470009).

Reproduction: A on the 250 MDP test seeds gives 91.2 / 2.8 / 6.0% (success / collision / timeout),
identical to the recorded selection result.

Pilot seeds 470000-470199 (200 episodes, same seeds for every run; Wilson 95% intervals):

| run | success % | collision % | timeout % | time to arrive (s) | commitment rate | median commit time (s) | speed at commitment (m/s) | visible o1 at commitment (m) |
|---|---|---|---|---|---|---|---|---|
| A MDP observation | 91.5 [86.8, 94.6] | 1.0 [0.3, 3.6] | 7.5 [4.6, 12.0] | 14.83 | 0.970 | 8.6 | 3.22 | (no occlusion) |
| B clear view, deployable features | 90.0 [85.1, 93.4] | 2.5 [1.1, 5.7] | 7.5 [4.6, 12.0] | 15.35 | 0.965 | 8.8 | 3.13 | 48.0 |
| C occluded, deployable features | 87.5 [82.2, 91.4] | 3.5 [1.7, 7.0] | 9.0 [5.8, 13.8] | 14.92 | 0.960 | 8.4 | 3.20 | 47.0 |

- Paired A vs C (same seeds): 6 episodes collide only in C, 1 only in A (exact McNemar p = 0.125).
  All intervals overlap; the pilot cannot separate A, B and C.
- Collision partners (lane at the crash; `ir1` = inside the junction coming from o1): A: ir1 1, ir2 1;
  B: ir1 2, ir3 2, ir2 1; C: **ir1 5**, ir3 1, ir2 1. The corner makes o1 the dominant partner in C.
- **Every o1 partner in C was detected at commitment** (6 of 6 with a commitment step; the seventh
  collision timed out at the end of the episode without commitment). The frozen policy keeps creeping until o1 is
  revealed: in the 10 traced episodes the full 48 m becomes visible at route position s = 102.0 m
  (2.5 m before the CZ), 0.4-1.0 s before commitment (once 0.2 s after). Its remaining collisions are
  failures to react to a vehicle it can see, not decisions taken blind.
- Belief quality (grid, prior fitted on training seeds), occluded cells in C (in range, partly or
  fully hidden; 58,000 cell-steps): Brier 0.0746 against 0.0833 for the constant base rate
  (skill 0.10). Calibrated: predictions in [0, 0.1) average 0.073 vs observed 0.074, in [0.1, 0.2)
  0.110 vs 0.104. Visible cells: Brier 6e-5 (detection is exact). Out-of-range cells: 0.114 vs
  0.120.

Implication for D vs E: with this geometry and sensor, the information the belief summarises is
mostly available by commitment for a policy that creeps. The belief can still change *when* and *how
fast* the ego creeps and commits (efficiency, timeouts). It is less likely to change collisions,
unless fine-tuning without the belief learns to commit earlier.

## 9. Pilot results: D vs E (one training seed)

D and E: training seed 0, 100k PPO steps after 15,360 critic warm-up steps (`pilot/launch_pilot.sh`).
Evaluated on the same pilot seeds 470000-470199 with their own observations (`eval/run_DE.sh`).
**final** = end of the budget (pre-specified comparison); **best** = highest 20-episode validation
(both at 25k steps; 20 episodes cannot separate the checkpoints, so this is noisy).

| run | success % | collision % | timeout % | time to arrive (s) | median commit time (s) | speed at commitment (m/s) | creep-zone speed (m/s) | stopped time (s) |
|---|---|---|---|---|---|---|---|---|
| C frozen | 87.5 [82.2, 91.4] | 3.5 [1.7, 7.0] | 9.0 [5.8, 13.8] | 14.92 | 8.4 | 3.20 | 3.55 | 1.12 |
| D final | 92.5 [88.0, 95.4] | 3.5 [1.7, 7.0] | 4.0 [2.0, 7.7] | 14.26 | 8.3 | 3.43 | 3.92 | 0.50 |
| E final | 89.5 [84.5, 93.0] | 1.5 [0.5, 4.3] | 9.0 [5.8, 13.8] | 14.49 | 8.4 | 3.28 | 3.66 | 1.05 |
| D best (25k) | 90.0 [85.1, 93.4] | 3.0 [1.4, 6.4] | 7.0 [4.2, 11.4] | 14.20 | 7.6 | 3.22 | 3.78 | 0.94 |
| E best (25k) | 92.0 [87.4, 95.0] | 2.0 [0.8, 5.0] | 6.0 [3.5, 10.2] | 16.56 | 9.7 | 2.79 | 3.13 | 0.71 |

Paired tests on the same seeds (exact McNemar on discordant episodes):

- D final vs E final: collisions only in D 5, only in E 1 (p = 0.22); timeouts only in E 13, only in D 3
  (**p = 0.021**); successes p = 0.21. Time to arrive when both succeed: E +0.24 s (95% CI +-0.09, n = 174).
- D best vs E best: no difference (collisions p = 0.69, timeouts p = 0.82, successes p = 0.52).
- C vs D final: fine-tuning under occlusion converts timeouts into arrivals (timeouts 15 only in C,
  5 only in D, p = 0.041); collisions unchanged (5 vs 5).
- Collision partners: D final ir1 4, ir2 2, il1 1; E final ir2 1, ir1 1, il1 1. Partner detected at
  commitment in every case except one (E best: 1 hidden).
- Belief quality does not depend on the policy: Brier in occluded cells 0.0745 (C), 0.0745 (D),
  0.0744 (E) against 0.083 for the base rate. Calibrated below 0.2 (most cell-steps); the few
  cell-steps predicted 0.2-0.4 (n = 158) were all empty (`eval/belief_calibration.png`).

Matched controlled scenes (`eval/mech_plots.py`, `eval/mechanism_scenes_stopline.png`,
`mechanism_scenes_approach.png`; final checkpoints, deterministic):

| scene | C frozen | D final | E final |
|---|---|---|---|
| stop line, o1 empty: commitment / arrival | 2.8 s / 7.8 s | 3.2 s / 8.4 s | 5.6 s / 11.0 s |
| stop line, car at 40 m, 8 m/s: detection / commitment / arrival | 2.0 / 3.6 / 12.6 s | 2.4 / 4.0 / 10.0 s | 3.8 / 4.8 / 12.4 s |
| who goes first | ego; the o1 car stops at the CZ edge for ~4 s | ego; o1 car stops ~3 s | o1 car passes, then ego |
| approaching at 5 m/s from s = 80 m | commits before the reveal in both scenes (all three) | | |

E waits ~2.5 s at the stop line before creeping (also on the empty road, where waiting reveals
nothing), then lets the priority car pass; C and D commit while the car is ~10 m out and rely on it
yielding.

**Pilot reading.** With one training seed, the belief gives a more conservative policy (fewer
collisions, not significant; more timeouts, p = 0.02) at the final checkpoint and no difference at the
early checkpoint. The two checkpoints disagree, so seed and checkpoint variance are at least as
large as any belief effect. In this geometry collisions happen with vehicles that were visible
at commitment, which limits what a belief over hidden traffic can fix.

Before the full study:

1. Use at least 3 training seeds per arm and the standard selection (top 3 by validation ->
   100-episode re-validation -> 250-episode test), as for the MDP.
2. Decide the geometry: keep it (the belief question is about creeping efficiency), or make the
   hidden region matter at commitment (shorter sensor range, a building closer to the road, or a
   parked-vehicle occluder; the last was deferred in v1).
3. Optionally check whether E's longer wait at the stop line comes from the belief inputs (zero them at
   test time) or from seed variance.

## 10. Full study: two layouts, 3 seeds (decided 2026-11-19)

Both options are run: the pilot layout (L1) and a layout where o1 is still partly hidden at
commitment (L2). Each has D and E with training seeds 0, 1, 2 and the MDP selection protocol.
Package: `research/creeping/experiments/pomdp_v1/` (`run_study.py`, inputs, README with commands).

Layout sweep (`experiments/pomdp_v1/layout_sweep.py`, `layout_sweep.csv`): o1 visible from the CZ
edge at the stop-line pose and at the commitment pose (front of the CZ minus the stopping distance from
3 m/s):

| setback | range 60 | range 45 | range 40 | range 35 | range 30 |
|---|---|---|---|---|---|
| 0 m (building on the road) | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 4 | 0 / 4 |
| 1-3 m | 0-8 / **48** | 0-8 / 33 | 0-8 / 28 | 0-8 / **23** | 0-8 / 18 |

(stop line / commitment, metres.)

- At the commitment pose the sensor is at (0.75, 4.91), at the edge of o1's lane (y = 4). So a
  building hides o1 at commitment only if it stands on the road; every off-road setback gives the
  same 48 m.
- The binding limit is the sensor range.
- The frozen occluded policy needs a median 3.4 s from commitment to leaving the CZ (2.4-4.0 s,
  pilot traces), so a car at 8-9 m/s covers 27-31 m meanwhile.

| layout | building | actor sensor range | o1 visible at commitment |
|---|---|---|---|
| L1 | setback 3 m | 60 m | 48 m (more than the 27-31 m needed) |
| L2 | setback 3 m | 35 m | 23 m (less than needed) |

Implementation: new config field `sensor_range` (default `None` = `perception_distance`). It is read
only by the actor observation: detections, the belief update, and observed path and centre TTCs. The
reward, termination and simulator still use `perception_distance = 60 m`. Tests (11, all pass):
- rewards and trajectories are identical for the MDP, the occluded observation and the occluded
  observation with a 35 m sensor;
- a car 40 m away is detected at 60 m range and not at 35 m.

The belief prior is unchanged: it is fitted on simulator truth, independent of the sensor. Cells
beyond the sensor range keep the predicted occupancy. In L2 the belief's value is in what it carries
about traffic beyond the visible part of o1, which can reach the CZ while the ego crosses.

## 11. Negative result: in this formulation the belief carries no usable information (2026-11-19)

The full study was stopped at 13:06 on 2026-11-19, after the first L1 batch.
- **Completed:** L1 D and E, training seeds 0 and 1, 100k steps each. Kept in
  `agv-artifacts/pomdp_study/runs/`.
- **Not run:** L1 seed 2 and all of L2. Three trainings started at 13:00-13:06 were stopped within
  minutes and moved to `stopped_partial/`.

The reason is a design flaw found while analysing the pilot, not the training results.

### 11.1 Validation during training (20 episodes per checkpoint; noisy)

| run | 0 | 25k | 50k | 75k | 100k |
|---|---|---|---|---|---|
| L1 D s0 | 70 / 10 / 20 | 80 / 5 / 15 | 75 / 5 / 20 | 65 / 0 / 35 | 75 / 0 / 25 |
| L1 D s1 | 70 / 10 / 20 | 85 / 0 / 15 | 80 / 5 / 15 | 75 / 5 / 20 | 90 / 0 / 10 |
| L1 E s0 | 70 / 10 / 20 | 90 / 5 / 5 | 75 / 10 / 15 | 85 / 0 / 15 | 75 / 0 / 25 |
| L1 E s1 | 70 / 10 / 20 | 80 / 0 / 20 | 80 / 5 / 15 | 90 / 5 / 5 | 90 / 0 / 10 |

(success / collision / timeout %.) No separation between D and E at any checkpoint.

### 11.2 What the policy does with the belief (pilot E, L1, seeds 480000-480099)

Analysis: `experiments/pomdp_v1/belief_actions.py`.
- **Method.** Along E's own trajectories, the policy is re-queried at every step with only the
  84 belief inputs edited; everything else in its input is left identical.
- **Scale.** The acceleration E commands has a standard deviation of 1.2 m/s².

Mean change in the commanded acceleration [m/s²]:

| ego position | steps | hidden part set to empty | car at 9 m/s in nearest hidden cell | belief = prior | belief = 0 |
|---|---|---|---|---|---|
| s < 92 m | 2210 | +0.00 | +0.13 | +0.00 | -0.00 |
| 92-100 m | 1427 | +0.01 | +0.07 | -0.01 | -0.01 |
| 100 m to CZ | 916 | +0.03 | +0.01 | -0.02 | -0.02 |

- Scaling the belief mass in hidden cells from 0 to 4x leaves the mean action flat in every
  position band. Near the stop line it moves slightly the wrong way: +0.12 m/s² from 0x to 4x.
- E ignores the belief. Any difference between D and E in the pilot (section 9) is not caused by E
  acting on it.

Closed loop: E is driven with its belief input replaced for the whole episode. Seeds
480000–480199, 200 episodes each.

| policy | belief input | S / C / T % | time [s] | creep-zone speed [m/s] | visible at commitment [m] |
|---|---|---|---|---|---|
| D | — | 90.5 / 2.0 / 7.5 | 14.39 | 3.76 | 47.5 |
| E | true belief | 88.5 / 3.0 / 8.5 | 14.64 | 3.60 | 47.9 |
| E | prior, fixed | 88.5 / 2.0 / 9.5 | 14.66 | 3.58 | 47.9 |
| E | all zeros | 88.5 / 2.0 / 9.5 | 14.69 | 3.56 | 47.9 |

- Replacing the belief with the prior or with zeros leaves success unchanged (88.5 %) and moves
  time by at most 0.05 s. This confirms that E does not act on the belief.

### 11.3 Why: the belief is a function of the current observation

Computed on the same 4,553 pre-CZ steps:
- **Nothing is ever hidden again.** The occluder is static, vehicles do not block the view,
  detection is perfect and the ego only moves forward. In 0.00 % of steps did any cell's visible
  fraction decrease.
- **The belief over hidden cells stays at the base rate.** For hidden cells 10-40 m from the CZ the
  belief is 0.08-0.10 with an across-step SD of 0.03-0.04. The true occupancy there is 0.08-0.09.
  The belief has no episode-specific content about the hidden part.
- **Hidden traffic is irrelevant at commitment in L1.** In 0 of 100 episodes was a car within 40 m
  of the CZ hidden at the commitment step; 48 m was visible.
- **L2 does not remove the problem.** It makes the hidden part relevant at commitment, but the
  belief there is still the constant base rate. The memoryless policy D, with its two visibility
  features, already knows how much is hidden.

Conclusion: with this information structure, D and E have the same information by construction. A
null D vs E result is expected and E ignoring the belief is the correct solution. The v1 setup
cannot answer "does an explicit belief help?".

### 11.4 What a usable formulation needs (POMDP v2)

At decision time there must be hidden traffic that matters for safety and can be inferred only
from the observation history. Candidate variants, implemented as config options that are off by
default (v1 behaviour unchanged; tests in `tests/test_pomdp_occlusion.py`, 15 pass):

| variant | option | mechanism |
|---|---|---|
| A | `density_levels` | traffic level drawn per episode and hidden from the actor, so the history says how busy the hidden part is |
| B | `parked_van_d` | parked van on o1's near shoulder: a second static occluder that creates a hidden window part-way down o1 |
| C | `vehicle_occlusion` | other vehicles block line of sight, so cars disappear behind cars |
| D | `p_detect` | each visible vehicle is detected with probability p per step |

Also added: `belief_summary_in_obs`, which gives the actor 3 compact belief summaries instead of
the 84-value grid. These are commit risk, P(a car in hidden cells < 40 m) and P(a car in hidden
cells 40-80 m).

Work continues in `experiments/pomdp_v2/` and `reports/pomdp_v2_information_structure.md`:
1. **Probe.** Before any training, an information probe checks each variant against
   pre-registered criteria.
2. **Belief filters.** Only the variants that pass get belief filters.
3. **Training.** Then training of D, D with memory (stacked observations) and E.

## 12. Assumptions and open points

- Range is measured from the ego centre (MDP convention) while line of sight starts at the front
  bumper; a sensor-centred range would change B's candidate set slightly.
- Detections are by vehicle centre; a car whose nose is visible but centre hidden is not detected.
- Belief cells are 5 m; the commit-risk diagnostic is therefore step-like in d.
- The motion model is fitted with C1 seed 1 driving; NPCs react to the ego, so the prior is
  conditional on that behaviour. Turn intention is not modelled per vehicle (q = 0.65 for all).
- Critic warm-up freezes the shared feature extractor, so during warm-up the critic cannot use the
  new inputs; the same for D and E.
- Only o1 is occluded; o2 (opposite) and o3 traffic remain visible. Dynamic occlusion, noise,
  recurrence and an asymmetric critic are deferred.
