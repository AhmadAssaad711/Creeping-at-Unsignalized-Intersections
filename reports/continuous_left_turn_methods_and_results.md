# Continuous-acceleration left turn with creeping: methodology and results (status 2026-11-18)

Working record of the fully observed (MDP) stage, before the POMDP formulation. It fixes the
methodology every later result must follow and lists every policy tested so far, with its
provenance. Artifacts live outside the repository in `C:\Users\aha173\agv-artifacts\continuous\`
(paths below are relative to it).

Code: branch `left-turn-sim-fixes`, commits `3e8f57e`, `3d0ce86`, `d1f186c` (simulator fixes),
`bfcf092` (continuous formulation), `dd0365e` (creeping reward, stop-or-go teacher), `a58baae`
(BC/PPO runners with config overrides and critic warm-up).

## 1. Research question

Can an RL policy that controls longitudinal acceleration through an unsignalised intersection
learn to *creep* (approach slowly and commit when a gap appears) and, by doing so, turn left in
dense traffic more safely than (a) scripted and (b) discrete-action RL policies, without a
hand-written safety shield? The present stage is fully observed; the POMDP stage (occlusion /
perception limits) follows.

## 2. Scenario and simulator

| item | setting |
|---|---|
| Simulator | local HighwayEnv 1.11 (`simulation/highway-env`), route-intersection environment |
| Manoeuvre | left turn (`o1`) |
| Traffic (dense benchmark) | 12 initial vehicles, spawn probability 0.5, episode limit 22 s, `negotiating_traffic=False` |
| Frequencies | simulation 15 Hz, policy 5 Hz |
| Simulator fixes ("fixes8", all on for every policy) | `clear_crashed_vehicles`, `occupancy_yield`, `npc_no_reverse`, `regulation_frequency=5`, `regulation_horizon=4 s`, `crossing_brake`, `defensive_yield`, `yield_hold=0.6 s`, `regulation_time_step=0.1`, `yield_before_path`, `conflict_full_width` |

The fixes remove simulator-caused crashes (NPCs reversing, NPCs ignoring an ego already in the
intersection, crashed vehicles left on the road). With all fixes on, NPC-fault ego crashes were
0 in the audit and NPC-NPC crashes fell from 88 to 9 per 100 episodes.

**Outcome definitions.** Every episode ends in exactly one of: *success* (ego reaches the arrival
point without collision), *collision* (any ego collision; under the project rule, "everything
where the ego hits is the ego's fault", all are counted against the policy, including an NPC
running into a stopped ego), *timeout* (22 s elapsed). Simulator or worker crashes are not
counted as episodes (none occurred in the tests below).

## 3. Policies and formulations

### 3.1 Discrete baselines (earlier formulation, `route_attention.py`)

Fixed, previously trained models, evaluated as benchmarked before (same fixes8 simulator):

| name | what it is |
|---|---|
| discrete fast | scripted non-creeping driver (`RouteFastPolicy`) |
| discrete creeping (orig) | PPO + attention, BC-initialised from a creeping teacher (`*_ppo_attention_bc_creeping_calibrated_v2`), trained on the native simulator |
| discrete creeping (ft) | the same, fine-tuned 100k steps on the fixed simulator with the path conflict cue and rear observation |
| discrete safety (ft) | PPO safety policy with its hand-written shield (footprint + braking prediction), fine-tuned 100k steps on the fixed simulator |

These differ from the continuous policies in action space, observation and (for safety) a shield,
so they are context baselines, not controlled comparisons.

### 3.2 Continuous MDP (`src/creeping/route_continuous.py`)

- **Action:** one value in [-1, 1] → longitudinal acceleration in [-6, 3] m/s²; steering follows
  the route; speed limited to [0, 9] m/s, no reversing. No safety shield.
- **Observation (fully observed within 60 m):** 15 vehicle tokens × 13 features (ego first, then
  nearest by Euclidean distance including behind; relative position/velocity, heading, distance,
  speed, acceleration, path-crossing flag and location, closing time) + 8 route features (ego speed,
  ego acceleration, distance to intersection entry and to arrival, path-aware conflict time,
  centre conflict time, time remaining, inside-intersection flag). No target speed is observed.
- **Network:** attention feature extractor (128-d) → separate actor/critic MLPs [128, 64];
  Gaussian policy.
- **Base reward per step:** 0.1 × progress (m) − 0.1 − 0.05 (a/3)² − 0.02 (Δa/6)²;
  terminal +20 arrival, −50 collision, −10 timeout. Progress and time cancel at 5 m/s.
  The time limit is a true terminal (time remaining is observed).
- **Creeping reward (`w_creep=1`), only within 22 m of the intersection centre and before the exit
  lane:** +0.05 for speed in the band [0.8, 4.8] m/s; −0.10 × (v − 4.8) above it; −0.10 × (0.8 − v)
  below it when no conflict; and, when the path time-to-collision is < 3.5 s, +0.05 if v ≤ 4.8,
  otherwise −0.10. Effect: the in-zone break-even speed moves from 5 to 2.5 m/s. The *path TTC*
  is the time to reach the first vehicle whose footprint is on the ego route ahead (40 m), and is
  finite only when that vehicle is slower than the ego + 1 m/s; fast crossing traffic does not
  trigger the conflict term (definitions in `formulation_mdp_and_pomdp_plan.md`).
- **Optional risk term (ablation only):** −0.3 × max(0, 1 − path TTC / 3 s).

### 3.3 Training pipeline

1. **Teacher** (privileged, scripted; BC only). *Creeping teacher:* target speed by zone and
   conflict time (8.5 m/s far; 3.8/6.4 at 22–36 m; 0/2.5/4.8 inside 22 m for TTC < 1.5 / < 3.5 /
   otherwise), capped to stop behind a slower vehicle. *Stop-or-go teacher* (control): inside 22 m,
   stop if TTC < 3.5 s, otherwise 8.5 m/s.
2. **Behaviour cloning** (`runners/run_continuous_bc.py`): 300 teacher episodes (seeds
   420000–420299), half with Ornstein–Uhlenbeck noise on the executed action (labels stay clean) so
   the data cover recovery states; 40 epochs, actor MSE + critic fitted to discounted returns,
   log-std fixed at −1. Creeping BC: 20,755 samples, validation action MSE 0.050. Stop-or-go BC:
   19,216 samples, MSE 0.095.
3. **Critic warm-up** (only when the PPO reward differs from the reward the BC critic was fitted
   on): 15,360 steps of value-only training with the actor and shared features frozen; not counted
   in the budget.
4. **PPO** (`runners/run_continuous_ppo.py`, SB3): 6 envs × 512 steps, batch 512, 5 epochs,
   γ 0.99, λ 0.95, clip 0.2, target KL 0.02, learning rate 1e-4 → 3e-5 linear (3e-4 from scratch),
   entropy 0.001. Checkpoint + 20-episode validation every 50k steps.

## 4. Evaluation protocol

**Seed partitions (disjoint):**

| use | seeds |
|---|---|
| PPO training environments | 400000 + 1000 × training seed (+ env index) |
| validation during training | 410000–410019 (20 episodes per checkpoint) |
| re-validation | 410020–410119 (100 episodes) |
| BC data collection | 420000–420299 |
| **test** | 201000–201049 (old benchmark set) + 430000–430199 (fresh) = 250 episodes |

**Model selection (no test data involved):** the 3 best checkpoints of a run by 20-episode
validation (success, then fewer collisions, then earlier) are re-validated on 100 episodes; the
best (success, then collisions) is the run's model and is tested once on the 250 test episodes.
Teacher, BC and discrete baselines have no selection step.

**Metrics** (per episode, averaged over the 250 test episodes): success / collision / timeout
rates with Wilson 95% intervals; time to arrive (successful episodes only); mean speed in the
creeping zone (≤ 22 m from centre, before the exit lane); stopped time (speed ≤ 0.5 m/s);
RMS jerk; delay imposed on other traffic (Σ over NPCs of max(0, 8 − v)/8 per second); minimum
path TTC; social (NPC-NPC) crashes. Delay and creeping metrics are always reported next to safety:
a short crashed episode has a low delay.

The old (201000–) and fresh (430000–) test subsets give consistent results for every continuous
policy (e.g. PPO seed 2: 90.0/4.0 vs 92.5/2.5 success/collision %), so there is no sign of
over-fitting to the old benchmark seeds.

## 5. Results: every policy tested (250 test episodes each)

| # | policy | start | reward | budget | checkpoint | success % | collision % (95% CI) | timeout % | time to arrive s | zone speed m/s | stopped s | jerk | NPC delay s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | discrete fast (scripted) | – | – | – | – | 76.4 | 23.6 (19–29) | 0.0 | 8.9 | 8.99 | 0.00 | – | – |
| D2 | discrete creeping (orig) | BC | discrete | – | – | 83.2 | 16.8 (13–22) | 0.0 | 16.9 | 4.01 | 0.00 | – | – |
| D3 | discrete creeping (ft) | D2 | discrete | +100k | – | 72.4 | 27.6 (22–33) | 0.0 | 9.9 | 7.76 | 0.00 | – | – |
| D4 | discrete safety (ft) + shield | – | discrete | +100k | – | 65.6 | 4.8 (3–8) | 29.6 | 17.7 | 3.13 | 2.86 | – | – |
| T1 | continuous creeping teacher | – | – | – | – | 78.4 | 15.6 (12–21) | 6.0 | 14.5 | 3.83 | 0.81 | 1.72 | 40.2 |
| B1 | continuous BC (creeping teacher) | – | – | – | – | 81.6 | 14.0 (10–19) | 4.4 | 14.5 | 3.96 | 0.53 | 0.49 | 39.6 |
| P0 | PPO, seed 0 | B1 | base | 500k | 250k | 86.4 | 2.4 (1–5) | 11.2 | 14.0 | 3.89 | 1.51 | 0.61 | 45.6 |
| P1 | PPO, seed 1 | B1 | base | 500k | final | 88.0 | 5.2 (3–9) | 6.8 | 11.8 | 5.04 | 1.06 | 0.66 | 31.5 |
| P2 | PPO, seed 2 | B1 | base | 500k | 450k | 92.0 | 2.8 (1–6) | 5.2 | 11.2 | 5.46 | 0.92 | 0.79 | 29.1 |
| R0 | PPO + risk term, seed 0 | B1 | base + risk 0.3 | 500k | 450k | 88.8 | 2.8 (1–6) | 8.4 | 14.6 | 3.70 | 0.92 | 0.61 | 44.5 |
| N0 | PPO, no acceleration in obs, seed 0 | B1* | base | 500k | 500k | 92.8 | 0.8 (0–3) | 6.4 | 13.1 | 4.27 | 0.96 | 0.60 | 37.3 |
| C1-0 | **PPO + creeping reward, seed 0** | B1 | base + creep | 300k + warm-up | 250k | 87.2 | 6.0 (4–10) | 6.8 | 13.5 | 3.90 | 0.95 | 0.63 | 40.2 |
| C1-1 | **PPO + creeping reward, seed 1** | B1 | base + creep | 300k + warm-up | final | 91.2 | 2.8 (1–6) | 6.0 | 15.0 | 3.55 | 0.80 | 0.62 | 44.8 |
| C3-0 | PPO + creeping reward, stop-or-go start, seed 0 | stop-or-go BC | base + creep | 300k + warm-up | 250k | 86.8 | 6.0 (4–10) | 7.2 | 11.7 | 4.97 | 1.12 | 0.99 | 33.8 |

\* N0 starts from the same BC weights (trained with acceleration observed); the ego and vehicle
acceleration features are set to 0 during PPO and at test.

**Per-arm means over seeds (the unit of comparison):**

| arm | seeds | success % | collision % | timeout % | time to arrive s | zone speed m/s | stopped s | jerk |
|---|---|---|---|---|---|---|---|---|
| PPO, base reward (P) | 3 | 88.8 (86.4–92.0) | 3.5 (2.4–5.2) | 7.7 | 12.3 | 4.80 | 1.16 | 0.69 |
| PPO, creeping reward (C1) | 2 | 89.2 (87.2–91.2) | 4.4 (2.8–6.0) | 6.4 | 14.3 | 3.73 | 0.88 | 0.63 |

Validation and re-validation tables: `final/reval/`, `ablations/<run>/selection/`; test episode
CSVs: `final/test/`, `ablations/<run>/selection/`.

## 6. Ablations (queue `ablations/launch2.sh`, 2 seeds each)

| id | start | reward | warm-up | budget | test, seed 0 / seed 1 (S / C / T %, 250 episodes; 2026-11-22) |
|---|---|---|---|---|---|
| C1 | creeping BC | base + creep | yes | 300k | 87.2 / 6.0 / 6.8; 91.2 / 2.8 / 6.0 |
| C3 | stop-or-go BC | base + creep | yes | 300k | 86.8 / 6.0 / 7.2; 84.4 / 12.4 / 3.2 |
| C5 | scratch | base + creep | – | 500k | 95.6 / 4.4 / 0.0; seed 1 stopped (see below) |
| C1_noWarm | creeping BC | base + creep | no | 300k | 83.6 / 12.0 / 4.4; 85.6 / 3.2 / 11.2 |
| C3_noWarm | stop-or-go BC | base + creep | no | 300k | 88.4 / 11.2 / 0.4; 87.2 / 8.8 / 4.0 |
| C2 | stop-or-go BC | base | – | 300k | 91.2 / 8.8 / 0.0; 86.0 / 13.6 / 0.4 |
| C4 | scratch | base | – | 500k | 70.0 / 30.0 / 0.0; 0.0 / 0.0 / 100.0 |
| C6 | creeping BC | creep without the TTC conflict term | yes | 300k | 82.4 / 16.8 / 0.8; 86.0 / 5.6 / 8.4 |
| A1–A4 | creeping BC | creep minus progress / time / comfort; terminal-only | yes | 300k | A1 s0 trained, untested; A1 s1 at 50k; A2–A4 stopped (see below) |
| B1–B2 | creeping BC | creep with collision penalty 25 / 100 | yes | 300k | stopped (see below) |

- From scratch, the creeping reward is decisive: C5 has 4.4 % collisions, C4 (base reward) 30.0 %.
  C4's second seed never learns to cross: its selected checkpoint times out on every test episode.
  With a BC start, the reward matters much less (C1 vs P, C3 vs C2).
- Seed spread is large (e.g. C3 6.0 vs 12.4 %, C1_noWarm 12.0 vs 3.2 %). Two seeds cannot rank
  the BC-start arms.
- **Queue stopped 2026-11-22 22:00**, so the CPU could go to POMDP sections 3.17 and 3.18:
  - A1 s0 has finished training (300k, `final.zip`), but its test was interrupted.
  - A1 s1 was at 50k steps.
  - C5 s1, A2–A4 and B1–B2 had only the partial checkpoints left by the 11-20 shutdown.
  - `resume_queue.sh` resumes every run from its last checkpoint and skips runs already tested.

Together with P (creeping BC, base reward) these give a 2 × 3 design over start (creeping BC /
stop-or-go BC / scratch) × reward (base / creep), plus single-factor reward ablations.

## 7. What the evidence supports so far

1. **Continuous PPO beats every discrete baseline and the teacher on safety at comparable or better
   success.** Every continuous PPO policy has 0.8–6.0% collisions against 14–28% for BC, teacher
   and the unshielded discrete policies; the shielded discrete policy reaches 4.8% only by timing
   out 29.6% of the time.
2. **PPO fine-tuning roughly halves to quarters BC's collisions** (14.0% → 2.4–6.0%).
3. **The creeping reward changes behaviour, not safety, in the fully observed setting.** C1 and P
   are within seed noise on success and collisions; C1 drives the creeping zone slower
   (3.7 vs 4.8 m/s), stops less (0.88 vs 1.16 s) and arrives about 2 s later.
4. **The creeping start, not the creeping reward, produces creeping.** From the stop-or-go start
   the creeping reward still yields a fast (5.0 m/s), jerky (0.99) policy (C3-0); full support
   needs C3 seed 1 and C2.
5. **Collisions concentrate 2–9 m past the intersection entry at low speed for every policy**,
   often with the ego stopped in the crossing lane.

## 8. Threats to validity and what must be fixed before the paper

| issue | consequence | fix |
|---|---|---|
| Few seeds (P: 3, C1: 2, other arms 1–2) | arm differences of a few points are within seed variance | ≥ 3 training seeds per arm for every claim; report per-arm mean and range (or bootstrap over seeds), not the best seed |
| Unequal budgets (P: 500k; C1/C3: 300k + 15k warm-up) | P vs C1 is not budget-matched | rerun C1 to 500k or compare P at its ≤ 300k checkpoints |
| Selection on 20-episode validation | noisy ranking; best-of-3 adds optimism | keep the protocol fixed and also report each run's final checkpoint |
| Single-axis risk / no-acceleration ablations (1 seed) | N0's 0.8% collisions may be seed luck | add seeds before claiming |
| Wilson intervals pool episodes only | they ignore training-seed variance | use them for per-policy tables only; compare arms over seeds |
| Discrete baselines differ in action, observation and shield | not a controlled comparison | present as context baselines |
| Collision definition counts NPC-into-stopped-ego | policy-attributed by project rule | state the rule; also report the in-box stop pattern |
| In-box stops dominate collisions | the creeping reward's conflict term is *not* the cause: it uses the path TTC, which fast crossing traffic does not trigger, and a stopped ego with no slow vehicle ahead pays the needless-stop penalty | C6 (no conflict term) still measures the term's effect; analyse why the policy stops in the box (yielding on centre TTC) |
| Fully observed state | creeping has no information value here | the POMDP stage is where creeping should pay off; keep this protocol so results are comparable |

## 9. Reproduction

```bash
# BC (creeping teacher; add --cfg teacher_mode=stopgo for the control)
python research/creeping/runners/run_continuous_bc.py --out <dir> --workers 14
# PPO with the creeping reward from the creeping BC
python research/creeping/runners/run_continuous_ppo.py --init <bc>/bc_policy.zip --out <dir> --seed 0 \
  --timesteps 300000 --n-envs 6 --n-steps 512 --eval-every 50000 --eval-episodes 20 \
  --cfg w_creep=1 --critic-warmup-steps 15360
# selection (100-episode re-validation of the top 3) and 250-episode test
python <artifacts>/ablations/select_and_test.py <run_dir_name>
```

## 10. Creeping reward from scratch: 5 seeds and term ablations (pre-registered 2026-11-26, before training)

**Why.** From scratch, the base reward failed in both seeds (C4 s0 rushes: 70 / 30 / 0; C4 s1 never crosses:
0 / 0 / 100), and the creeping reward gave the best policy so far (C5 s0: 95.6 / 4.4 / 0). That is one C5 seed
and two C4 seeds. This study makes the comparison confirmatory and asks which creeping term does the work.

**Arms.** All from scratch, w_creep = 1 unless stated. Everything else as C4/C5: 500k steps, 6 envs × 512,
lr 3e-4 → 3e-5, entropy 0.001, log-std −0.5, no critic warm-up, validation every 50k on 20 episodes,
training env seeds 400000 + 1000 × seed.

| arm | reward | seeds | new runs |
|---|---|---|---|
| C4 | base only (w_creep = 0) | 0–4 | 2, 3, 4 |
| C5 | base + all creeping terms | 0–4 | 1, 2, 3, 4 (the earlier s1 never trained past step 0) |
| K1 | C5 without the band bonus (creep_band_bonus = 0) | 0–4 | all |
| K2 | C5 without the too-fast penalty (creep_fast_penalty = 0) | 0–4 | all |
| K3 | C5 without the stopping penalty (creep_idle_penalty = 0) | 0–4 | all |
| K4 | C5 without the conflict term (creep_conflict_bonus = creep_conflict_penalty = 0) | 0–4 | all |

**Simulator speed-up, behaviour-preserving.** New runs set `HIGHWAY_ENV_FAST=1`. It enables three rewrites in
the simulator: the rectangle-overlap test builds its rotation once per rectangle and stops at the first hit;
the regulation's path check prefilters boxes with a vectorised squared distance, then applies the original
test; the closest-lane search evaluates lanes in order of a bounding-box lower bound and stops early. Each
keeps the original arithmetic on every value that decides an outcome. Before launch, the new code must
reproduce the original trajectories bit for bit (20 episodes, all vehicles, every step). **If it does not,
the existing C4 s0/s1 and C5 s0 are retrained with the new code instead of being pooled.**

**Selection and test.** As every MDP run: top 3 checkpoints by 20-episode validation → 100-episode
re-validation (410020–410119) → best → 250 test episodes (201000–201049 + 430000–430199).

**Tests.**
- **T1 (primary): C5 vs C4** on success, pooled exact McNemar over 5 seeds × 250 paired episodes, two-sided,
  α 0.05. Per-seed results are always shown.
- **Failure modes (primary).** Each selected policy is classified on its test episodes: *freeze* if
  timeouts ≥ 50 %; else *rush* if the mean creep-zone speed is > 6 m/s; else *creep*. Count of non-creep
  policies, C4 vs C5: Fisher exact, two-sided.
- **T2 (secondary): each K arm vs C5** on success, pooled McNemar, Holm over the four. A significant drop means
  the term is needed to learn from scratch. Failure modes are reported per arm.
- Collisions and timeouts for every comparison; creep-zone speed and stopped time per arm.

**Predictions, fixed now from the reward analysis (no new result seen):**
- K2 (no too-fast penalty) brings back rushing; K3 (no stopping penalty) brings back freezing.
- K1: the band bonus is the positive signal that pulls the policy into the band; without it some seeds may
  freeze or rush. No direction is predicted for K4.

**Reading.**
- **T1 favours C5 and C4 has more non-creep policies:** the creeping reward is what makes the task learnable
  from scratch. That is the MDP headline.
- **T1 null:** C4 s0/s1 were unlucky seeds; report it.
- **T2:** a term whose removal lowers success, or brings back a failure mode, is necessary. A term whose
  removal changes nothing is not necessary in this setting.

**Compute.** 27 new runs, 13.5 M steps. The queue (`agv-artifacts/continuous/ablations/scratch_terms.sh`) runs
3 trainings at a time at idle CPU priority, so 3.23 keeps the machine until it finishes.

### 10.1 Results, C4 vs C5 (2026-11-28, seeds 0–4, confirmatory; K1–K4 withdrawn, see pomdp_v2 report 3.24)

250 test episodes per policy: success / collision / timeout in %, creep-zone mean speed (m/s), pre-registered mode.

| arm | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean |
|---|---|---|---|---|---|---|
| C4 (base reward) | 70.0 / 30.0 / 0, 8.3, rush | 0 / 0 / 100, 0.7, freeze | 88.4 / 11.6 / 0, 5.6, creep | 90.0 / 6.0 / 4.0, 5.6, creep | 76.4 / 23.6 / 0, 9.0, rush | **65.0 / 14.2 / 20.8**, 5.8 |
| C5 (creeping reward) | 95.6 / 4.4 / 0, 4.9, creep | 76.4 / 23.6 / 0, 9.0, rush | 94.4 / 2.8 / 2.8, 4.0, creep | 83.2 / 16.8 / 0, 6.0, rush | 89.2 / 5.6 / 5.2, 4.9, creep | **87.8 / 10.6 / 1.6**, 5.8 |

- **T1 (primary), success, only C4 : only C5:** 67 : 352, p 9e-48. C5 is better in 4 of 5 seeds; seed 3 favours C4 (33 : 16, p 0.02).
- **Failure modes (primary):** non-creep policies C4 3/5 (2 rush, 1 freeze), C5 2/5 (2 rush); Fisher p 1.
- **Collisions:** 162 : 117 (p 0.008), fewer for C5. **Timeouts:** 260 : 20 (p 2e-54), fewer for C5.
- Stopped time per episode: C4 2.18 s, C5 0.27 s. Time to arrive (successes): C4 10.3 s, C5 12.0 s.
- C4 s4 and C5 s1 give identical test episodes. They are distinct runs (seed, reward and checkpoint differ in meta.json); both learned full throttle to the 9 m/s cap, and the test is deterministic, so the trajectories coincide.

**Reading (as pre-registered).**
- **T1 favours C5.** From scratch, the creeping reward gives the better policy by 22.8 points of success, mostly by removing freezing (timeouts 20.8 → 1.6 %), and with fewer collisions.
- **The failure-mode half of the headline is not supported.** The creeping reward does not reliably produce creeping from scratch: 2 of 5 C5 seeds rush (one at 6.0 m/s, just over the threshold), and 2 of 5 C4 seeds creep by the rule (5.6 m/s in the zone). "The creeping reward is what makes the task learnable from scratch" holds for success, not for the behaviour.

## 11. Implicit negotiation: does creeping take the right of way without forcing it? (pre-registered 2026-11-28, before running)

**Question.** The ego's approach has lower priority (1) than the crossing approaches o1/o3 (3), so by the rules it gives way. The regulation also has an occupancy rule: a vehicle already inside the intersection keeps the right of way, and the one outside yields. A creeping ego can therefore *negotiate*: it edges into the intersection, and a priority car that can still stop comfortably yields to it. A rushing ego can instead *force*: it cannot stop any more, and the priority car must brake for it (crossing brake or defensive yield). Does the creeping reward produce negotiation rather than forcing?

**Instrumentation (behaviour unchanged).** The regulation's decisions are logged by wrapping three methods without changing what they return. For every regulation pass and every conflict involving the ego, the log records the NPC, the step, and why it yields:
- `respect_occupancy` returns the NPC: **occupancy yield**. The ego is inside, the NPC is outside.
- `respect_priorities`: **priority decision**. It records who yields; if the ego yields, it "gives way".
- `brake_for_conflict(npc, ego)`: **forced brake**. The ego is too late to stop or already committed.

NPC speeds are logged every step.

**Definitions.**
- *Priority NPC:* an NPC on the o1/o3 approach, or on their inner lanes, at its first conflict with the ego.
- Per episode, among episodes with at least one priority NPC in conflict with the ego:
  - **negotiated:** at least one priority NPC yields to the ego by occupancy, and no priority NPC is forced to brake for it;
  - **forced:** at least one priority NPC is forced to brake for the ego;
  - **gave way:** neither.
- *NPC braking:* peak deceleration of that NPC over the 3 s after its first yield or brake for the ego (finite difference at 0.2 s).

**Policies and seeds.**
- MDP world (no building). The 10 selected policies of section 10.1: base reward (C4) s0–4 and creeping reward (C5) s0–4.
- Fresh seeds 620000–620199, 200 episodes per policy.

**Tests.**
- **N1 (primary):** share of *negotiated* episodes, creeping reward vs base reward, pooled over seeds. Fisher exact, two-sided, α 0.05. Per-seed shares are shown, and a seed-level Mann–Whitney (5 vs 5) is reported as a robustness check.
- **N2 (secondary):** share of *forced* episodes, same test.
- **N3 (descriptive):**
  - NPC peak braking in negotiated vs forced events;
  - ego speed when the NPC starts to yield;
  - the same analysis by seed mode (creep / rush / freeze), and excluding freezing seeds.

**Predictions.** The creeping reward gives more negotiated and fewer forced episodes. NPCs brake more gently when negotiated than when forced.

**Reading.**
- **N1 positive:** the creeping reward produces implicit negotiation. The ego obtains the right of way from priority traffic by its motion, not by forcing.
- **N1 null:** creeping does not change how the right of way is obtained in this simulator. Report it.

**Caveat.** Negotiation here is the simulator's occupancy rule; how real drivers respond to a creeping car is not modelled.

**Figure (selection rule fixed now).** Take the first seed from 620000 where:
- the creeping policy (C5 s0) has a negotiated event with a priority NPC and succeeds;
- on the same seed, the rushing base-reward policy (C4 s0) has a forced brake by, or a collision with, a priority NPC;
- the NPC is the same in both runs, matched by position within 1.5 m at the first conflict (initial traffic is identical).

Images, one per file:
- frames of both runs at conflict onset, yield or brake onset, and the ego clearing;
- speed against time of the ego and of that NPC in both runs.

Script: `experiments/continuous_ablations/negotiation.py`.

### 11.1 Results: implicit negotiation

200 episodes per policy, seeds 620000–620199. Episodes with a priority-NPC conflict: creeping 840, base 835.

| | creeping reward | base reward | Fisher p | seed-level MW p |
|---|---|---|---|---|
| N1 negotiated share (primary) | 28.7 % | 27.8 % | 0.7 | 0.92 |
| N2 forced share | 58.2 % | 64.0 % | 0.016 | 0.42 |

- **N1 is null.** The creeping reward does not raise the share of episodes where priority traffic gives way. Implicit negotiation is not supported in this simulator.
- **N2:** the creeping reward gives fewer forced brakes in the pooled test, but not at seed level (p 0.42). This is weak.
- **N3:**
  - NPC peak braking is 6.0 m/s² (the cap) in both categories, so it does not separate them;
  - ego speed at onset: 3.5 m/s negotiated vs 4.3 m/s forced.
- **Excluding freezing seeds** (descriptive):
  - negotiated: 28.7 vs 24.0 % (p 0.044);
  - forced: 58.2 vs 67.3 % (p 0.0004);
  - exploratory only: the base-reward freezing seed has the highest negotiated share (40.7 %).
- **Outcome in negotiated episodes:**
  - creeping: 92.9 % success, 7.1 % collision;
  - base: 59.5 % success, 6.5 % collision, 34.1 % timeout.
- **The pre-registered figure example (seed 620025) is degenerate.**
  - The "negotiated" event fires after the conflict has cleared: the NPC is 49 m past its stop line and not braking; the ego is 19 m into the intersection at 9 m/s.
  - It does not show negotiation and is not used.

**Fix during analysis.** The logger kept a reference to `v.position`, which highway-env updates in place, so s past the stop line was always 0.
- s is now rebuilt from the logged x, y (`load_steps`).
- This affects only N3 positions and the figures; N1 and N2 do not use s.
