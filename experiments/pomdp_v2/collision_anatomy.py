"""POMDP: anatomy of the collisions that remain with perfect detection (frozen C1 s1, zero-shot arm "full").

Replays collision episodes and records, from commitment to the crash, what the ego and its collision partner
did. For each collision:
- partner lane at commitment (o1 approach / intersection interior / other approach) and at the crash;
- ego speed at commitment, minimum and mean speed between commitment and crash, and whether it braked;
- partner speed at commitment and at the crash; partner deceleration events (a yielding car that then goes);
- time from commitment to crash and the ego's route position at the crash relative to conflict-zone entry;
- first detection of the partner: time before commitment, the ego's speed, distance to the zone and the
  visible stretch at that step, and whether the ego could still stop before the zone then (v^2/12 < gap):
  "late reveal" = the partner was first seen when the ego could no longer stop, or less than 1 s before
  commitment.
The replay must reproduce the logged collision.

  python collision_anatomy.py --src ~/agv-artifacts/pomdp_v2/zero_shot_tokens_confirm --arm full [--workers 4]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_information as PI  # noqa: E402
import zero_shot_tokens as Z  # noqa: E402


def _work(job):
    arm, seeds = job
    import numpy as np
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **Z.ARMS[arm])
    env = make_continuous_env(cfg)
    policy = PPO.load(str(PI.INIT), device="cpu")
    w = env
    while not hasattr(w, "_pomdp"):
        w = w.env
    st = w._pomdp
    out = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        hist, done, info, step, commit = [], False, {}, 0, None
        while not done:
            ego = u.vehicle
            near = sorted(((float(np.linalg.norm(v.position - ego.position)), v) for v in u.road.vehicles if v is not ego),
                          key=lambda x: x[0])[:4]
            a, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            step += 1
            s_now = P.ego_route_s(env)
            hist.append(dict(step=step, s=s_now, v=float(u.vehicle.speed), a=float(a[0]), near=[v for _, v in near],
                             det=set(st.last.get("detected_ids", set())), vis_m=float(st.last.get("vis_contiguous_m", np.nan)),
                             others={id(v): (np.asarray(v.position, float).copy(), float(v.speed), str(v.lane_index[0]) + ">" + str(v.lane_index[1]))
                                     for v in u.road.vehicles if v is not u.vehicle}))
            if commit is None and ((P.committed(s_now, float(u.vehicle.speed), cz) and s_now < cz.s_entry) or s_now >= cz.s_entry):
                commit = step
        if not info.get("crashed"):
            out.append(dict(arm=arm, seed=int(seed), replay_collided=False))
            continue
        alive = {id(v) for v in u.road.vehicles}
        snap = hist[-1]["near"]
        gone = [v for v in snap if id(v) not in alive or v.crashed] or snap
        pid = id(gone[0])
        k = (commit or step) - 1
        first = next((h for h in hist if pid in h["det"]), None)
        gap_first = (cz.s_entry - first["s"]) if first else np.nan
        could_stop = bool(first and first["v"] ** 2 / 12.0 < gap_first)
        lead = ((commit or step) - first["step"]) / cfg.policy_frequency if first else np.nan
        h_c, h_x = hist[k], hist[-1]
        pre = [h for h in hist if pid in h["others"]]
        pc = h_c["others"].get(pid)
        px = (pre[-1]["others"][pid] if pre else None)
        pv = np.array([h["others"][pid][1] for h in hist[k:] if pid in h["others"]])
        ev = np.array([h["v"] for h in hist[k:]])
        lane_c = pc[2] if pc else "absent"
        kind = ("o1 approach" if lane_c.startswith("o1") else "interior" if lane_c.startswith("ir") or lane_c.startswith("il")
                else "other approach" if lane_c.startswith("o") else lane_c)
        out.append(dict(arm=arm, seed=int(seed), replay_collided=True, commit_step=commit, crash_step=step,
                        t_commit_to_crash=(step - (commit or step)) / cfg.policy_frequency,
                        partner_lane_at_commit=lane_c, partner_kind=kind, partner_lane_at_crash=(px[2] if px else ""),
                        crash_s_minus_entry=h_x["s"] - cz.s_entry, ego_v_commit=h_c["v"], ego_v_min_after=float(ev.min()),
                        ego_v_crash=h_x["v"], ego_braked_after_commit=bool((np.array([h["a"] for h in hist[k:]]) < -0.2).any()),
                        partner_v_commit=(pc[1] if pc else np.nan), partner_v_crash=(px[1] if px else np.nan),
                        partner_v_min_after=(float(pv.min()) if len(pv) else np.nan),
                        first_seen_lead_s=lead, ego_v_first_seen=(first["v"] if first else np.nan),
                        gap_first_seen=gap_first, vis_first_seen=(first["vis_m"] if first else np.nan),
                        could_stop_when_seen=could_stop, late_reveal=bool(not could_stop or (lead == lead and lead < 1.0)),
                        partner_dist_commit=(float(np.linalg.norm(pc[0] - u.vehicle.position)) if pc else np.nan)))
    env.close()
    return out


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--arm", default="full")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    ep = pd.read_csv(args.src / f"{args.arm}_episodes.csv")
    seeds = sorted(ep.seed[ep.collided.astype(bool)].tolist())
    jobs = [(args.arm, seeds[i::args.workers]) for i in range(args.workers) if seeds[i::args.workers]]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        t = pd.DataFrame([r for p in pool.map(_work, jobs) for r in p]).sort_values("seed")
    t.to_csv(args.src / f"collision_anatomy_{args.arm}.csv", index=False)
    c0 = t[t.replay_collided]
    print("late reveal:", int(c0.late_reveal.sum()), "of", len(c0), "| could stop when first seen:", int(c0.could_stop_when_seen.sum()))
    print("replay reproduced:", int(t.replay_collided.sum()), "of", len(t))
    c = t[t.replay_collided]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(c.drop(columns=["arm", "replay_collided"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
