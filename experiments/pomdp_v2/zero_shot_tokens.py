"""POMDP v2, architectural test: give the belief to the policy as vehicle tokens, without any training.

Why: in v1 E and v2 E the belief enters through new, zero-initialised inputs after the attention, so
a short fine-tune must first grow weights before the policy can react to it. The pretrained
attention policy already reacts to vehicle tokens. Coasted tracks of missed vehicles in token form
(pomdp.update_tracks) can therefore be used by the frozen MDP policy C1 s1 directly.

Arms (frozen C1 s1, variant D_L1 = p_detect 0.7, L1; pilot seeds 470000-470199):
  none   : no tracks (memoryless, = control C under D_L1)
  hold4  : missed tracks shown for 4 steps (0.8 s), presence 1   (memory in token form, as Dm's window)
  hold15 : missed tracks shown for 15 steps (3 s), presence 1
  bayes  : Bayesian existence probability as presence (pd 0.7, hazard 0.02), masked at <= 0.5
  full   : p_detect 1 (perfect detection, reference upper bound; v1_L1)
  D2_*   : the same four arms under D2_L1 (miss_persistence 0.9: bursty dropouts, mean 10 steps)

PRE-REGISTERED (2026-11-19, before running): primary = collisions, bayes vs none, exact McNemar on the
paired episodes (two-sided, alpha 0.05). Secondary: hold4 / hold15 vs none and bayes vs hold4; success,
timeouts and time to arrive reported for every arm.

CONFIRMATORY (pre-registered 2026-11-19 after the pilot, before running): fresh seeds 500000-500599,
arms none / bayes / full / D2_none / D2_hold4 / D2_bayes. Tests: (1) bayes vs none, (2) D2_hold4 vs D2_none,
collisions, exact McNemar, Holm-corrected over the two, two-sided alpha 0.05.

  python zero_shot_tokens.py run [--arms none hold4 hold15 bayes full] [--workers 2] [--parallel 5]
  python zero_shot_tokens.py run --seed-start 500000 --episodes 600 --out .../zero_shot_tokens_confirm
      --arms none bayes full D2_none D2_hold4 D2_bayes
D2 DIAGNOSIS (pre-registered 2026-11-20, before running; report section 3.6): fresh seeds 510000-510599,
arms D2_none / D2_hold4 / D2_hold10 / D2_bayes / D2_bayes_bin / D2_hold10_oracle / full. Tests (collisions,
exact McNemar, Holm over three, two-sided alpha 0.05): H1 duration D2_hold4 vs D2_hold10; H2 presence
magnitude D2_bayes vs D2_bayes_bin; H3 prediction error D2_hold10 vs D2_hold10_oracle.

MEMORY CEILING (pre-registered 2026-11-20, before running; report section 3.7): fresh seeds 520000-520599,
arms D2_none / D2_hold4 / D2_hold10_oracle / D2_holdinf / D2_holdinf_oracle / full. Tests (collisions, exact
McNemar, Holm over two): H4 D2_hold10_oracle vs D2_holdinf_oracle; H5 D2_holdinf vs D2_holdinf_oracle.

MOTION MODEL (pre-registered 2026-11-20, before running; report section 3.11): fresh seeds 550000-550599,
arms D2_holdinf / D2_holdinf_lane / D2_holdinf_bracket / D2_holdinf_oracle / full. Bracket accelerations
(+1 / -2 m/s2) chosen on the track errors of seeds 520000-520099. Tests (collisions, exact McNemar, Holm over
two): H6 D2_holdinf vs D2_holdinf_bracket (primary); H7 D2_holdinf vs D2_holdinf_lane.
BRACKET DECOMPOSITION (pre-registered 2026-11-21, before running; report section 3.12): fresh seeds
560000-560599, every arm lane-following with unlimited hold under D2: D2_holdinf_lane (one token),
D2_bracket_dup (two identical tokens: a_fast = a_slow = 0), D2_bracket_fast (+1 / 0), D2_bracket_slow (0 / -2),
D2_holdinf_bracket (+1 / -2). Tests (collisions, exact McNemar, Holm over three): T1 lane vs dup (duplication);
T2 dup vs slow (the braking copy); T3 dup vs fast (the accelerating copy).
GAP-ACCEPTANCE GATE (pre-registered 2026-11-22, before running; report section 3.14): fresh seeds 570000-570599,
arms full / full_gate / full_gate_clear (perfect detection, gate over every vehicle within 80 m) and none /
none_gate_clear (p_detect 0.7, gate over the vehicles detected this step). Gate settings fixed on the used
seeds of section 3.8 (commit_gate_accel 1, margin 1 m, horizon 8 s, constant speed; clearing floor +1 m/s2).
Tests (collisions, exact McNemar, Holm over three): G1 full vs full_gate; G2 full vs full_gate_clear;
G3 none vs none_gate_clear. Timeouts are reported with every test.

  python zero_shot_tokens.py summarize [--out ...]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_information as PI  # noqa: E402  (paths, env, BASE, INIT)

DEFAULT_OUT = PI.DEFAULT_OUT.parent / "zero_shot_tokens"
SEEDS = list(range(470000, 470200))
D = dict(PI.BASE, p_detect=0.7)            # frozen MDP policy: 203 inputs, no visibility features
ARMS = {
    "none": dict(D),
    "hold4": dict(D, track_tokens="hold", track_hold_steps=4),
    "hold15": dict(D, track_tokens="hold", track_hold_steps=15),
    "bayes": dict(D, track_tokens="bayes"),
    "full": dict(D, p_detect=1.0),
}
D2 = dict(D, miss_persistence=0.9)                 # bursty dropouts (mean 2 s), same 30 % miss rate
ARMS.update({f"D2_{k}": dict(v, miss_persistence=0.9) for k, v in ARMS.items() if k != "full"})
# D2 diagnosis (report section 3.6): duration, presence magnitude, prediction error
ARMS.update({
    "D2_hold10": dict(D2, track_tokens="hold", track_hold_steps=10),
    "D2_bayes_bin": dict(D2, track_tokens="bayes", track_presence="binary"),
    "D2_hold10_oracle": dict(D2, track_tokens="hold", track_hold_steps=10, track_oracle_state=True),
})
# commit-and-clear diagnostic (report section 3.8): no braking below +1 m/s2 between commitment and zone exit
FULL = dict(D, p_detect=1.0)
ARMS.update({
    "full_clear": dict(FULL, commit_clear_accel=1.0),
    "bayes_clear": dict(D, track_tokens="bayes", commit_clear_accel=1.0),
})
# phantom vehicle at the visible end of o1 (report section 3.9)
ARMS.update({
    "full_phantom": dict(FULL, phantom_vehicle=True),
    "bayes_phantom": dict(D, track_tokens="bayes", phantom_vehicle=True),
    "L2_full": dict(FULL, sensor_range=35.0),
    "L2_full_phantom": dict(FULL, sensor_range=35.0, phantom_vehicle=True),
})
# memory ceiling (report section 3.7): tracks kept until the vehicle leaves sensor range + 20 m
ARMS.update({
    "D2_holdinf": dict(D2, track_tokens="hold", track_hold_steps=10**6),
    "D2_holdinf_oracle": dict(D2, track_tokens="hold", track_hold_steps=10**6, track_oracle_state=True),
})
# motion model (report section 3.11): lane-following coasting, and a fast / slow two-token bracket
ARMS.update({
    "D2_holdinf_lane": dict(ARMS["D2_holdinf"], track_motion="lane"),
    "D2_holdinf_bracket": dict(ARMS["D2_holdinf"], track_motion="bracket"),
})
# bracket decomposition (report section 3.12): which part of the two-token bracket raises collisions
ARMS.update({
    "D2_bracket_dup": dict(ARMS["D2_holdinf_bracket"], track_a_fast=0.0, track_a_slow=0.0),
    "D2_bracket_fast": dict(ARMS["D2_holdinf_bracket"], track_a_fast=1.0, track_a_slow=0.0),
    "D2_bracket_slow": dict(ARMS["D2_holdinf_bracket"], track_a_fast=0.0, track_a_slow=2.0),
})
# gap-acceptance gate (report section 3.14): refuse a commitment whose commit-and-clear sweep meets a vehicle
ARMS.update({
    "full_gate": dict(FULL, commit_gate="all"),
    "full_gate_clear": dict(FULL, commit_gate="all", commit_clear_accel=1.0),
    "none_gate_clear": dict(D, commit_gate="detected", commit_clear_accel=1.0),
})


def _one(args):
    name, out, workers, seeds = args
    import run_pomdp_eval as E

    if (out / f"{name}_summary.json").exists():
        return name, "skip"
    _, s = E.run(name, out, seeds, PI.INIT, ARMS[name], workers)
    return name, f"S {s['success_rate']:.3f} C {s['collided_rate']:.3f} T {s['timeout_rate']:.3f}"


def run(out: Path, arms, workers: int, parallel: int, episodes: int, seed_start: int):
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed_start, seed_start + episodes))
    with ThreadPoolExecutor(parallel) as ex:
        for name, msg in ex.map(_one, [(a, out, workers, seeds) for a in arms]):
            print(name, msg, flush=True)


def summarize(out: Path):
    import pandas as pd
    from scipy.stats import binomtest

    eps, rows = {}, []
    for name in ARMS:
        f = out / f"{name}_episodes.csv"
        if not f.exists():
            continue
        ep = pd.read_csv(f).sort_values("seed").reset_index(drop=True)
        eps[name] = ep
        s = json.loads((out / f"{name}_summary.json").read_text())
        rows.append(dict(arm=name, episodes=len(ep), success=ep.success.mean() if "success" in ep else s["success_rate"],
                         collision=ep.collided.mean(), timeout=ep.timeout.mean(), time_to_arrive=s["mean_time_to_arrive_s"],
                         creep_zone_speed=s["mean_creep_zone_mean_speed"], commit_vis_m=s["mean_commit_vis_m"],
                         partner_hidden_at_commit=s["collisions_partner_hidden_at_commit"]))
    t = pd.DataFrame(rows)
    tests = []
    pairs = [("none", "bayes"), ("none", "hold4"), ("none", "hold15"), ("hold4", "bayes"), ("bayes", "full"), ("none", "full")]
    pairs += [(f"D2_{a}", f"D2_{b}") for a, b in pairs[:4]] + [("D2_bayes", "full"), ("D2_none", "full")]
    pairs += [("D2_hold4", "D2_hold10"), ("D2_bayes", "D2_bayes_bin"), ("D2_hold10", "D2_hold10_oracle"),
              ("D2_none", "D2_hold10"), ("D2_hold10_oracle", "full"),
              ("D2_hold10_oracle", "D2_holdinf_oracle"), ("D2_holdinf", "D2_holdinf_oracle"), ("D2_holdinf_oracle", "full"),
              ("D2_hold4", "D2_holdinf"), ("full", "full_clear"), ("bayes", "bayes_clear"), ("none", "bayes_clear"),
              ("full", "full_phantom"), ("bayes", "bayes_phantom"), ("none", "bayes_phantom"), ("L2_full", "L2_full_phantom"),
              ("D2_holdinf", "D2_holdinf_bracket"), ("D2_holdinf", "D2_holdinf_lane"), ("D2_holdinf_lane", "D2_holdinf_bracket"),
              ("D2_holdinf_bracket", "D2_holdinf_oracle"), ("D2_holdinf_bracket", "full"),
              ("D2_holdinf_lane", "D2_bracket_dup"), ("D2_bracket_dup", "D2_bracket_slow"), ("D2_bracket_dup", "D2_bracket_fast"),
              ("D2_bracket_dup", "D2_holdinf_bracket"),
              ("full", "full_gate"), ("full", "full_gate_clear"), ("none", "none_gate_clear"), ("full_gate", "full_gate_clear"),
              ("none_gate_clear", "full")]
    for a, b in pairs:
        if a not in eps or b not in eps:
            continue
        x, y = eps[a], eps[b]
        assert (x.seed.values == y.seed.values).all()
        for col in ("collided", "timeout"):
            u, v = x[col].astype(bool), y[col].astype(bool)
            n10, n01 = int((u & ~v).sum()), int((~u & v).sum())
            p = binomtest(min(n10, n01), n10 + n01).pvalue if n10 + n01 else 1.0
            tests.append(dict(pair=f"{a} vs {b}", outcome=col, only_first=n10, only_second=n01, p_exact=round(p, 4)))
        both = ~x.collided.astype(bool) & ~x.timeout.astype(bool) & ~y.collided.astype(bool) & ~y.timeout.astype(bool)
        d = (y.time_s - x.time_s)[both]
        tests.append(dict(pair=f"{a} vs {b}", outcome="time_second_minus_first_s", only_first=round(float(d.mean()), 3),
                          only_second=round(float(1.96 * d.std() / math.sqrt(max(both.sum(), 1))), 3), p_exact=math.nan))
    tt = pd.DataFrame(tests)
    t.to_csv(out / "arms.csv", index=False)
    tt.to_csv(out / "paired.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(t.round(3).to_string(index=False))
        print(tt.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["run", "summarize"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=len(SEEDS))
    ap.add_argument("--seed-start", type=int, default=SEEDS[0])
    args = ap.parse_args()
    if args.step == "run":
        run(args.out, args.arms, args.workers, args.parallel, args.episodes, args.seed_start)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
