# Unprotected left turn with creeping: problem formulation (MDP) and the POMDP extension

Status 2026-11-18. Companion to `continuous_left_turn_methods_and_results.md` (protocol and
numbers). This file states the problem and the formulation precisely, as implemented in
`src/creeping/route_continuous.py`, and lays out where the POMDP stage is going.

---

## Part I. The problem

An automated vehicle (the *ego*) must turn left at an unsignalised four-way intersection in dense
traffic. Other vehicles (NPCs) arrive on all approaches, go straight or turn, and follow
car-following and right-of-way rules; they do not negotiate with the ego explicitly. The ego has a
fixed route (approach `o1`, left turn, exit lane); the decision is **when and how fast to move
along it**: approach, slow down, creep forward, wait, commit through a gap, clear the
intersection.

What makes it hard:

- **Dense, continuous conflict.** At 12 initial vehicles and spawn probability 0.5 there are on
  average about 11 NPCs on the map and a crossing stream from several directions; good gaps are
  short and must be taken decisively.
- **Committing is irreversible.** Once inside the crossing lanes the ego cannot back out; stopping
  there blocks traffic and is where most collisions happen (2–9 m past the entry, at low speed).
- **Safety vs progress.** Waiting forever is safe but times out (22 s limit); going early is fast
  but collides. The interesting behaviour lies in between: **creeping**, i.e. approaching slowly
  into a position from which a gap can be taken quickly.

Research questions:

1. Can a policy controlling acceleration learn this negotiation without a hand-written safety
   shield, and beat scripted and discrete-action baselines?
2. Does creeping emerge from reward, from imitation, or only from both?
3. (POMDP) When the ego cannot see everything, does creeping become *necessary* (to reveal hidden
   traffic), and does a policy that creeps then outperform one that does not?

### Simulator

Local HighwayEnv 1.11 `intersection-v0`, 15 Hz simulation, 5 Hz decisions. Dense benchmark:
12 initial vehicles, spawn probability 0.5, 22 s limit, `negotiating_traffic=False`.

The stock simulator produced crashes that were not the ego's fault (NPCs reversing, NPCs ignoring
a vehicle already in the intersection, wrecks left on the road, late or missing yields). We added
optional fixes and turned all of them on for every experiment ("fixes8"): clearing crashed
vehicles, occupancy-aware yielding, no NPC reversing, regulation at 5 Hz over a 4 s horizon with a
0.1 s step, NPC braking for a crossing ego (judged at 3 m/s²), defensive yielding with a 0.6 s
hold, yielding before the conflict path (stop-line behaviour), and full-width conflict checks.
After the fixes, NPC-caused ego crashes were 0 in the audit and NPC–NPC crashes fell from 88 to 9
per 100 episodes. From then on, **every ego collision is counted as the policy's fault**.

---

## Part II. The MDP formulation (current)

The ego observes, with no noise, every vehicle within 60 m (up to 14 nearest), including vehicles
behind it, and some quantities derived from NPC plans (see *privileged information* below). The
problem is therefore treated as fully observed.

### II.1 State, action, transition

- **State** *s*: positions, velocities, headings, accelerations, routes and controller states of
  the ego and all NPCs, plus elapsed time.
- **Action** *a* ∈ [-1, 1] (one value), mapped linearly to a longitudinal acceleration in
  [-6, 3] m/s² (a = -6 + 4.5 (u + 1)). Steering follows the route automatically. Speed is limited
  to [0, 9] m/s; no reversing. Decisions at 5 Hz (0.2 s), held for 3 simulation steps.
- **Transition**: the simulator (NPC IDM car-following + lane-change and right-of-way logic with
  the fixes), stochastic through spawning and initial placement (episode seed).
- **Termination**: arrival (25 m into the exit lane), ego collision, or 22 s. The time limit is a
  true terminal state (time remaining is in the observation), so PPO does not bootstrap through it.

### II.2 Observation (203 values)

**15 vehicle tokens × 13 features.** Token 0 is the ego; then up to 14 NPCs within 60 m, nearest
first by Euclidean distance (behind included). In the ego frame:

| # | feature |
|---|---|
| 0 | presence (1) |
| 1–2 | relative position x, y (/50 m) |
| 3–4 | relative velocity x, y (/10 m/s) |
| 5–6 | cos, sin of relative heading |
| 7 | distance (/50 m; used as the attention distance bias) |
| 8 | speed (/10) |
| 9 | acceleration (/6) — *from the NPC controller's action* |
| 10 | does this NPC's planned route cross the ego's route within 40 m — *from the NPC's route* |
| 11 | where along the ego route it crosses (/40 m) |
| 12 | closing time (distance / closing speed, capped at 10 s) |

**8 route features:** ego speed, ego acceleration, distance to the intersection entry, distance to
arrival, *path TTC*, *centre TTC*, time remaining, inside-intersection flag.

- **Path TTC**: the first vehicle whose current footprint lies on the ego's route ahead (40 m),
  time to reach it = distance / max(ego speed − its speed, 1 m/s); finite only if that vehicle's
  speed is below the ego's speed + 1 m/s (otherwise it is pulling away or crossing faster, and the
  value is infinite). It measures "something slow or standing is in my path".
- **Centre TTC** (`route_min_conflict_ttc`): ego and each NPC within 70 m get a time to the
  intersection centre; any NPC whose arrival is within 4 s of the ego's (or both already within
  20 m of the centre) gives max(both times); the minimum over NPCs. It measures "someone is
  competing for the centre at about the same time". Stopped vehicles read as infinite.

No target speed or hand-designed action hint is observed.

**Network.** Attention feature extractor over the tokens (distance-biased) → 128-d → separate actor
and critic MLPs [128, 64]; Gaussian policy with a state-independent log-std.

### II.3 Reward

Per decision step:

r = 0.1 · progress[m] − 0.1 − 0.05 (a/3)² − 0.02 (Δa/6)² (+ creeping terms)

terminal: +20 arrival, −50 collision, −10 timeout.

Progress and the time cost cancel at 5 m/s, so faster is rewarded only above 5 m/s and waiting
costs 0.1 per step.

**Creeping reward** (`w_creep = 1`; the version the work continues with). Active only within 22 m
of the intersection centre and before the exit lane:

| condition | reward per step |
|---|---|
| speed in the creep band 0.8–4.8 m/s | +0.05 |
| speed above 4.8 m/s | −0.10 × (v − 4.8) |
| speed below 0.8 m/s and no path conflict | −0.10 × (0.8 − v) (needless stopping) |
| path conflict (path TTC < 3.5 s) and v ≤ 4.8 | +0.05 |
| path conflict and v > 4.8 | −0.10 |

Inside the zone this moves the break-even speed from 5 to 2.5 m/s and penalises standing still
unless a slow or stopped vehicle is on the ego's path within 3.5 s.

*Correction to an earlier statement:* the conflict term uses the **path** TTC, which is finite only
when a vehicle slower than the ego sits on its route ahead. A fast crossing NPC does not trigger
it, and a stopped ego only triggers it with a stopped or slow vehicle within about 3.5 m ahead. So
the reward does **not** pay the ego for standing in the box while crossing traffic approaches; in
that situation it pays the needless-stop penalty (−0.08 per step at v = 0). The in-box stops seen
in the test collisions are therefore not caused by this term. (The ablation C6, creeping reward
without the conflict term, still measures its effect.)

**Optional risk term** (ablation only): −0.3 · max(0, 1 − path TTC / 3 s).

### II.4 Teachers and training

- **Creeping teacher** (scripted, privileged: reads the simulator directly). Target speed by
  distance to the centre d and the smaller of the two TTCs:
  d > 36 m: 8.5 m/s; 22–36 m: 3.8 (TTC < 3.5 s) else 6.4; d ≤ 22 m: 0 (TTC < 1.5), 2.5 (< 3.5),
  else 4.8; after the intersection: 9. Capped so it can stop 2.5 m behind a slower vehicle on its
  path at 3 m/s²; acceleration = 1.5 · (target − speed).
- **Stop-or-go teacher** (control): inside 22 m, stop if TTC < 3.5 s, otherwise 8.5 m/s.
- **Behaviour cloning:** 300 teacher episodes; half with temporally correlated (OU) noise on the
  executed action while the label stays clean (recovery data); actor fitted by MSE, critic fitted
  to discounted returns; log-std −1.
- **Critic warm-up:** when the PPO reward differs from the reward the BC critic was fitted on,
  15,360 value-only steps first (actor frozen). Ablated (no-warm-up runs).
- **PPO:** 6 environments × 512 steps, 5 epochs, γ 0.99, λ 0.95, clip 0.2, target KL 0.02,
  learning rate 1e-4 → 3e-5, entropy 0.001; 300k–500k steps.

### II.5 What the MDP stage has shown

- RL fine-tuning cuts collisions from 14–16% (teacher, BC) to 2–6% at 86–92% success, without a
  shield; every discrete baseline is worse (17–28% collisions, or 30% timeouts with a shield).
- The creeping reward changes *how* the ego drives (3.7 vs 4.8 m/s in the creep zone, less
  stopping, about 2 s slower), not *how safely*: with full information, creeping buys little.
- Creeping comes from the creeping teacher, not the reward: from a stop-or-go start or from
  scratch, PPO with the creeping reward drives the zone fast (5 m/s and 9 m/s).
- Reference MDP policy: **C1 seed 1** (creeping BC + creeping reward, final checkpoint):
  91.2% success, 2.8% collisions, 6.0% timeouts on 250 test episodes.

### II.6 Why this is not yet the real problem

1. **Everything is visible.** Real left turns are dominated by what the driver *cannot* see:
   buildings and parked cars at the corners, the opposing left-turner hiding oncoming traffic,
   limited sensor range. In our MDP, creeping has no information value, which is exactly why it
   does not improve safety.
2. **The observation leaks NPC intent.** Features 10–11 use each NPC's *planned route*, and
   feature 9 its *commanded acceleration*. A real vehicle must infer both from motion (and turn
   signals).
3. **Perception is perfect.** No noise, no missed detections, no latency.

---

## Part III. Where we are heading: the POMDP

### III.1 Formal model

POMDP ⟨S, A, T, R, Ω, O, γ⟩ with **S, A, T, R, γ unchanged** from Part II, so results stay
comparable, and a new observation model:

- **Ω, O(o | s):** the ego observes only what its sensors can see from its current pose:
  1. **Static occlusion:** occluder polygons at the intersection corners (buildings, walls,
     parked vehicles); an NPC is visible only if a line of sight from the ego's sensor reaches part
     of its footprint.
  2. **Dynamic occlusion:** other vehicles block lines of sight (the opposing left-turner case).
  3. **Range and field of view:** a sensor range (e.g. 60 m) and possibly a limited field of view.
  4. **No intent leakage:** NPC route and commanded acceleration removed; the crossing flag and
     location (features 10–11) are replaced by geometry-only estimates (does its current lane
     and heading lead across the ego route).
  5. **Optional perception noise:** position and velocity noise, missed detections.
- **Belief:** the policy acts on the observation history, through either frame stacking
  (about 1 s) or a recurrent policy (attention per frame + GRU/LSTM, e.g. RecurrentPPO).
- **Visibility features** added to the route vector: how far the ego can currently see along each
  conflicting approach lane, and whether the conflict zone is fully visible. These let the policy
  reason about *unknown* space, not just visible vehicles.

The key property: **the ego's own motion changes what it can observe.** Moving forward past the
corner occluders lengthens the visible stretch of the crossing lanes. Creeping becomes an
information-gathering action, not just a cautious speed.

### III.2 Teacher and training under partial observability

- **Imitation gap.** The current teacher sees everything; a student that cannot see a hidden car
  cannot imitate "go, because I know nobody is behind the wall". Cloning it directly would teach
  overconfidence.
- **Visibility-aware creeping teacher (proposed).** The teacher uses only what the ego could see,
  plus **phantom vehicles**: a worst-case vehicle at the edge of visibility on each conflicting
  lane, moving at the speed limit. It creeps until the visible distance is enough to clear the
  conflict zone before a phantom could arrive, then commits. This is the standard conservative
  driver model for occlusions, and it creeps *for information* by construction.
- **Asymmetric actor–critic.** The actor sees the partial observation (history); the critic may
  see the full state during training only. This keeps the value estimate accurate without giving
  the policy information it will not have at test.
- **Same pipeline:** teacher → BC (noisy rollouts) → critic warm-up if needed → PPO, with the
  base + creeping reward.

### III.3 Experimental design (planned)

Occlusion as the experimental factor: none (the MDP), moderate, heavy; same traffic (12/0.5/22 s)
and the same seed partitions and selection protocol, 250-episode tests.

Policies to compare:

| policy | purpose |
|---|---|
| MDP reference (C1 seed 1), run under occlusion as-is | how much a fully-observed policy degrades when it cannot see |
| scripted fast / creeping teacher / visibility-aware teacher | scripted baselines |
| BC of the visibility-aware teacher | imitation alone |
| POMDP PPO: creeping start + creeping reward (main) | the proposed method |
| POMDP PPO: stop-or-go start / scratch; base reward | does creeping still need the teacher, or does occlusion make PPO discover it? |
| frame stack vs recurrent; with vs without visibility features; with vs without the asymmetric critic | design ablations |

Additional metrics for the POMDP: visible distance along the crossing lanes at the moment of
commitment, time from first full visibility to commitment, *surprise* events (a vehicle first seen
less than a few seconds before the conflict), and collisions split into "visible at commit" vs
"hidden at commit".

Hypotheses:

- **H1** The MDP policy's collision rate rises sharply under occlusion; the fast policy's most.
- **H2** A POMDP policy trained from the creeping start creeps to gain visibility, and recovers
  most of the MDP safety at a moderate time cost.
- **H3** Creeping (from imitation and/or reward) is worth more under occlusion than in the MDP:
  the safety gap between creeping and non-creeping policies widens with occlusion.
- **H4** Memory (stack or recurrence) and visibility features are needed; without them, a policy
  either stalls (timeouts) or commits blind.

### III.4 Implementation steps

1. Occlusion model in the simulator wrapper: corner occluder polygons, line-of-sight test against
   vehicle footprints (static first, then dynamic), visible-distance per conflicting lane.
   Off by default; the MDP remains a setting (occlusion off).
2. Partial observation: mask invisible vehicles, remove intent features, add visibility
   features; optional noise.
3. Visibility-aware teacher with phantom vehicles; check it is collision-free against phantoms
   and reasonable in time.
4. BC under occlusion, then PPO (frame stack first, recurrent second), asymmetric critic option.
5. Same selection and test protocol; occlusion levels as the experiment axis.

Open choices for the user: occluder geometry (symmetric buildings vs a single blocked corner),
whether the opposing left-turner occlusion is in scope for the first paper, frame stacking vs
recurrence as the main architecture, and whether perception noise is included or left for later.
