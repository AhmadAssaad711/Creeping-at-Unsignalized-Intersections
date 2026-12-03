# POMDP results so far, simplified (status 2026-11-26)

A plain-language digest of `pomdp_v1_corner_occlusion.md` and `pomdp_v2_information_structure.md`
(sections 3.1-3.22). Numbers are quoted from those reports; the reports remain the record. 3.23 (the
main training test under realistic occlusion) is still running.

## 0. Two definitions used throughout

- **Commitment.** The policy outputs only an acceleration, so "commit" is not an action. It is the
  first step at which the ego can no longer stop before the conflict zone when braking at 6 m/s²:
  v² / 12 > distance to the zone (or it is already inside). A car at 9 m/s commits 6.75 m before the
  zone, at 4.8 m/s 1.9 m before, at 2 m/s 0.3 m before. **Approaching slowly moves the point of no
  return towards the zone, which is where the view of the conflicting road opens.**
- **Visible approach.** How many metres of the conflicting road (o1) the ego can see past the corner
  building, contiguously from the conflict zone. Without the building it is 47-48 m (sensor range).

## 1. The three ways we hid information, and which one mattered

| what is hidden | how | does the past help to predict a hidden near car? (3.1) | danger to the ego |
|---|---|---|---|
| the conflicting road behind a corner building | static occluder; cars outside line of sight are absent from the observation | no: nothing seen is ever hidden again, so there is nothing to remember (v1) | **none in the old model** (3.21b); **real in the corrected model** (3.22) |
| cars in view but not detected | each car detected with probability 0.7 per step | **yes**: skill 0.30 [0.23, 0.36]; 25 % of commitments happen with a near car missed | moderate |
| other variants (shorter sensor, unknown density, parked van, cars occluding cars) | | no | – |

Two consequences:

1. **Sections 3.2-3.19 are about missed detections, not about occlusion.** The building was present,
   but in the old simulator it was harmless (point 2).
2. **The old simulator's occlusion was one-sided.** The ego could not see the hidden cars, but the
   hidden cars "saw" the ego through the building: their right-of-way logic ignored line of sight and
   they started yielding about 0.2 s after a conflict was predicted. Hiding a car therefore made it
   yield earlier. With mutual line of sight and a 1.5 s human reaction time (3.21b), occlusion
   becomes dangerous, as on real roads. **Only 3.22 and 3.23 use this corrected occlusion.**

## 2. Findings

### F1. Memory and beliefs do not make a trained policy safer (3.2-3.16)

**What was tried.** Starting from the MDP policy (creeping BC + creeping reward), 100k-300k steps of
PPO under missed detections, with:
- D: memoryless (current detections + two visibility numbers);
- Dm: + stacked past observations;
- E: + an explicit Bayesian belief over the hidden road;
- token arms: + one token per tracked car (coasted when missed);
- F: tokens + a phantom car at the edge of view + conflict-zone features (distance to entry/exit,
  committed flag).

**What it shows.**
- None of D, Dm, E, the token arms or F beat the memoryless D on collisions at 100k (all pooled
  McNemar p ≥ 0.35).
- Policies *use* these inputs (E's action responds to the belief, slope −0.03 to −0.05; removing
  tokens triples collisions), but the use substitutes for what D learns without them.
- **Exception, with budget:** F trained 3× longer (F300) is safer than D300 (collisions 2.9 % vs
  6.0 %, 39 : 16, p 0.003) and than the frozen MDP policy (45 : 19). It pays for it in timeouts
  (8.3 % vs 5.6 %); success is unchanged. The per-car tokens carry most of the gain.

**Why.** The collision anatomy (3.8, 3.15) explains it: about 90 % of the remaining collisions are
gap acceptances against cars the ego **had already seen in time**, followed by a stall in the
conflict zone or a deadlock with a yielding car. Only about 10 % are late reveals from occlusion.
No information about hidden cars can fix a failure that involves visible cars. Forcing the ego
through after commitment (3.8) or gating the commitment on a constant-speed prediction (3.14) made
collisions worse: the remaining risk is interactive (other cars react to the ego).

**For the paper.** Supporting material (appendix): in this traffic, the information bottleneck is
not memory; it is the decision against visible traffic.

### F2. Creeping buys information mechanically (all studies)

| policy type | visible approach at commitment |
|---|---|
| creeping policies (C1, C5, F300, FS_creep) | 45-48 m |
| non-creeping (C2, C4) | 18-27 m |
| FS_base (scratch, base reward) | 13 m: it commits before the view opens |

This follows from the commitment definition: a slow car reaches its point of no return close to the
zone, where the view is open. It holds for every policy and both occlusion models. It does not
require the policy to *intend* to look.

### F3. Trained policies mostly do not act on what the creep reveals (3.18-3.19)

Two tests on F300 (POMDP-trained, missed detections, old occlusion):
- **Does it creep longer when the road is hidden?** Yes, slightly: +0.14 to +0.20 s of dwell with the
  building (all seeds, p ≤ 6e-5). The MDP policy does the opposite (−0.26 s): it commits earlier
  when it sees fewer cars.
- **Does commitment follow what is revealed?** No.
  - After the reveal (first step with ≥ 40 m visible), F300 commits about 1.1 s later whether the
    road is empty or occupied (all seeds null).
  - Step by step, a detected car does not lower the chance of committing at the next step
    (hazard odds ratios 0.91-1.51, all null).
  - Commitment is gated by **position** and **visibility**, not by detections: 1,149 of 1,162
    commitments (99 %) happen in the last 4 m before the zone with ≥ 40 m of the road visible.

So the creep of these policies is a fixed approach routine timed by geometry, not an active search.

### F4. The one policy that waits on what it sees: FS_creep (3.17)

FS_creep = trained from scratch under the POMDP with the creeping reward. Reveal → commitment:

| | empty road | occupied road | p (one-sided) |
|---|---|---|---|
| FS_creep s0 (median) | 0.8 s | 1.4 s | 4e-6 |
| FS_creep s1 | 1.2 s | 1.6 s | 3e-4 |
| FS_creep s2 | 0.8 s | 1.0 s | 0.009 |
| F300 s0-s2 | 1.0 s | 1.0 s | 0.12-0.89 |

(Corrected for the route-position glitch, pomdp_v2 report, "Measurement correction" after 3.17.)
| FS_base | commits before the reveal | | – |

- All three seeds go faster when the revealed road is empty and hold 0.2-0.4 s longer when it is not.
  That is both halves of information gathering: approach so as to see, then decide on what is seen.
- C1 and the FBC s0 policies show a weaker version; FS_creep is the only arm where it is clear in all
  seeds, and the only one that learned it without imitation.
- The base reward from scratch cannot show it: it commits blind at 9 m/s.
- **Limits:** a small effect, measured at one moment; "occupied" means any detected car, not a
  dangerous gap; old (harmless) occlusion.

### F5. Does it matter for safety? Only when occlusion is realistic (3.21, 3.21b, 3.22)

Same MDP policies, dropped unchanged into the occluded intersection, building vs no building:

| occlusion model | what happens to non-creeping policies | Q1: extra success lost by non-creeping vs creeping |
|---|---|---|
| old (hidden cars yield through the building) | nothing, or better: C4 s0 collisions 34.5 → 23.5 % | −5.4 points: occlusion *helps* blind drivers |
| **realistic** (mutual line of sight + 1.5 s reaction) | collisions roughly double (pooled 116 : 23, p 4e-16) | **+4.8 points [0.9, 8.7], p 0.014** |

Per policy under realistic occlusion: creeping C1 loses 3.0 points of success, C5 10.3; non-creeping
C2 14.0 and 14.6, C4 5.6 (it already fails 32 % without the building). The loss tracks approach speed
and visible distance at commitment.

**For the paper.** The sign of the creeping effect depends on how hidden traffic is modelled. If the
model lets hidden cars react to the ego, creeping has no safety value; with mutual occlusion it does.
That is a methodological finding in its own right.

### F6. The creeping reward under the POMDP (3.17; 3.23 pending)

Old occlusion, missed detections, F observation, 3 seeds per arm:

| start | creeping reward | base reward | McNemar on success (base : creep) |
|---|---|---|---|
| scratch | 92.1 / 4.3 / 3.6 % (S/C/T) | 50.9 / 15.7 / 33.3 % | 31 : 340, p 7e-67 |
| creeping BC | 86.5 / 4.9 / 8.5 % | 83.1 / 3.5 / 13.5 % | 32 : 58, p 0.008 |

From scratch, the base reward fails as it does in the MDP: two seeds rush at 9 m/s (24 % collisions),
one never crosses. There is no no-building control, and the occlusion was harmless, so this is not an
occlusion-specific result. **3.23** answers that question: creeping vs base reward × realistic
occlusion vs no building, from scratch, 5 seeds.

## 3. What the POMDP results say, in one paragraph

Creeping gives the ego information for a mechanical reason: a slow approach places the point of no
return where the hidden road is visible (F2). Whether that information matters depends on the world:
in our first simulator hidden cars yielded through the building and creeping had no safety value;
with mutual occlusion and a human reaction time it does, and non-creeping policies lose
significantly more (F5). Trained policies mostly do not use the extra information actively; they
commit by position and visibility (F3), and memory or beliefs do not change that (F1). The exception
is the policy trained from scratch with the creeping reward, which waits when the revealed road is
occupied (F4). 3.23 tests whether the creeping reward produces the safety benefit when the policy is
trained under realistic occlusion.

## 4. Open points

- 3.23 result and its behaviour analysis (does F4's contingency survive realistic occlusion?).
- Gap-resolved version of the F4 test (does FS_creep wait for close cars and go for far ones?), from
  the existing step logs.
- Speed profiles under occlusion vs none, MDP vs POMDP policies (running).
- Everything in F1-F4 used the old occlusion; F3/F4 should be re-measured under realistic occlusion
  for the paper.
