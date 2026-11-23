"""Scenario diagnostic: does occlusion create a real hazard for a policy that commits blind?

At the ego's commitment step, every vehicle on approach o1 (the occluded road) is listed with its distance to
the conflict zone, speed, and whether the ego can see it. A hidden vehicle is a *threat* if at its current speed
it reaches the conflict-zone entry before the ego clears the zone exit at the ego's current speed (min 1 m/s).
Outcome and the crash partner's approach are recorded per episode.

  python hidden_threat.py POLICY_ZIP OUT_CSV --cond KEY=VALUE ... [--seeds 599000 599200] [--workers 6]
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _work(job):
    seeds, ckpt, cfg_over = job
    import numpy as np

    from creeping import pomdp as P
    from creeping.recurrent_policy import load_policy, reset_policy
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **cfg_over)
    env = make_continuous_env(cfg)
    policy = load_policy(ckpt)
    rows = []
    for seed in seeds:
        reset_policy(policy)
        obs, _ = env.reset(seed=int(seed))
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        rects = P.static_occluders(cfg)
        done, info, at_commit = False, {}, None
        while not done:
            a, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            ego = u.vehicle
            s_now = P.ego_route_s(env)
            v = float(ego.speed)
            if at_commit is None and (s_now >= cz.s_entry or P.committed(s_now, v, cz)):
                vis = P.Visibility(ego, 1e9, rects)
                t_clear = (cz.s_exit - s_now) / max(v, 1.0)
                o1 = []
                for o in u.road.vehicles:
                    if o is ego:
                        continue
                    d = P.approach_coordinate(cz, o.position, o.lane_index)
                    if d is None or d < 0:
                        continue
                    t_arr = d / max(float(o.speed), 0.1)
                    o1.append((d, float(o.speed), bool(vis.visible(o.position)), t_arr < t_clear))
                at_commit = dict(commit_s_rel=s_now - cz.s_entry, commit_v=v, t_clear=t_clear,
                                 n_o1=len(o1), n_hidden=sum(not x[2] for x in o1),
                                 n_threat=sum(x[3] for x in o1), n_hidden_threat=sum((not x[2]) and x[3] for x in o1),
                                 nearest_hidden_d=min([x[0] for x in o1 if not x[2]], default=math.nan),
                                 nearest_hidden_v=min([(x[0], x[1]) for x in o1 if not x[2]], default=(math.nan, math.nan))[1])
        partner_o1 = math.nan
        if info.get("crashed"):
            ego = u.vehicle
            near = [o for o in u.road.vehicles if o is not ego and np.linalg.norm(o.position - ego.position) < 8.0]
            if near:
                o = min(near, key=lambda o: np.linalg.norm(o.position - ego.position))
                partner_o1 = float(P.approach_coordinate(cz, o.position, o.lane_index) is not None
                                   or str(o.lane_index[0]).startswith("o1") or str(o.lane_index[0]).startswith("ir1"))
        rows.append(dict(seed=int(seed), success=bool(info.get("arrived") and not info.get("crashed")),
                         collided=bool(info.get("crashed")), timeout=bool(info.get("timeout")), partner_o1=partner_o1,
                         **(at_commit or {})))
    env.close()
    return rows


def main():
    import pandas as pd

    from creeping.route_continuous import parse_overrides

    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("out")
    ap.add_argument("--cond", action="append", default=[])
    ap.add_argument("--base", default="mdp", help="mdp: plain MDP observation (as 3.21)")
    ap.add_argument("--seeds", nargs=2, type=int, default=[599000, 599200])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    import mdp_zero_shot as Z

    cfg = dict(Z.CFG, **parse_overrides(a.cond))
    seeds = list(range(*a.seeds))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        parts = pool.map(_work, [(seeds[i::a.workers], a.policy, cfg) for i in range(a.workers)])
    df = pd.DataFrame([r for p in parts for r in p]).sort_values("seed")
    df.to_csv(a.out, index=False)
    print(f"S {df.success.mean():.3f} C {df.collided.mean():.3f} T {df.timeout.mean():.3f} | "
          f"hidden threat at commit in {(df.n_hidden_threat > 0).mean():.1%} of episodes; "
          f"collision rate with hidden threat {df[df.n_hidden_threat > 0].collided.mean():.3f}, "
          f"without {df[df.n_hidden_threat == 0].collided.mean():.3f}; crashes with o1 partner {df.partner_o1.sum():.0f}/{df.collided.sum()}")


if __name__ == "__main__":
    main()
