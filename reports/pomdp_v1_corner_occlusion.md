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

## 6. Validation (all pass: `tests/test_pomdp_occlusion.py`, 10 tests)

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

## 9. Assumptions and open points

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
