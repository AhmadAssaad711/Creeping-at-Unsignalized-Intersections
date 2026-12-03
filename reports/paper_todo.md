# Paper TODO (results section, MDP part first)

Status 2026-11-26. Open work items for the paper, in priority order. Nothing here has been run yet.

## 1. MDP from scratch: base vs creeping reward, statistically significant (highest priority)

The most important MDP result. From scratch, the base reward fails in one of two ways: C4 s0 rushes
(70 % success, 30 % collisions, 8.3 m/s in the creep zone) and C4 s1 never crosses (100 % timeouts).
The creeping reward gives 95.6 % success with 4.4 % collisions (C5 s0). C5 has only one seed (C5 s1
was stopped at step 0), and C4 has two.

- Train C4 and C5 to 5 seeds each with the same budget (500k), scratch, lr 3e-4 -> 3e-5.
- Pre-register before training:
  - the test (pooled exact McNemar on success, two-sided, plus per-seed results);
  - the failure-mode counts (rush / freeze / creep per seed, using fixed thresholds on zone speed and
    the timeout rate);
  - the 250 test seeds (201000-201049 + 430000-430199).
- Report every seed. The base reward's bimodality is part of the result.
- Starts after 3.23 finishes (CPU is saturated until about Nov 27 midday).

## 2. MDP with imitation: creeping BC as a way to transfer a known behaviour

Creeping BC + PPO gives a safe creeping policy with or without the creeping reward (P vs C1). The
stop-or-go BC start gives fast policies (5.0-7.7 m/s) and more collisions (6-14 %). Framing: a
behaviour we already know can be injected by imitation, and PPO then refines it.

- Budget-match the BC cells (P was trained for 500k, C1/C2/C3 for 300k).
- 5 seeds per cell: P, C1, C2, C3.

## 3. Creeping reward design (in progress: see the reward analysis in the session notes)

- Per-term decomposition of the creeping reward on test episodes (band / fast / idle / conflict).
- Note for the write-up: about 20 of the zone's 32 m lie inside the intersection, after the stop
  line, so the reward also caps clearing speed at 4.8 m/s after commitment.
