"""Fit the approach-o1 motion model and priors for creeping.pomdp.ApproachBelief from training scenarios.

Drives the reference MDP policy (default: C1 seed 1) on training-partition seeds (default
400000-400199, the PPO training-environment range; never validation, re-validation, BC or test
seeds) and records the simulator ground truth of every vehicle on approach o1 at each decision
step (5 Hz), in the belief's cell x speed-bin coordinates. Estimates, with add-k smoothing:

- ``trans[i, j]``: P(state j at t+1 | state i at t); the missing row mass is the exit probability
  (vehicle passed into the conflict zone or left the approach);
- ``entry[j]``: expected number of vehicles appearing in state j per step (spawns upstream);
- ``init[j]``: P(state j occupied) at the first decision step;
- ``p_conflict_route``: fraction of o1 vehicles not turning right (their route crosses the ego's).

Also reports how often the approach holds 0 / 1 / 2 / 3+ vehicles (single-car vs multi-car filter).
Usage: python fit_approach_prior.py --out <dir> [--model ZIP] [--seed-start 400000 --episodes 200]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "C:/Users/aha173/agv-artifacts/continuous/ablations/C1_creepBC_creepR_seed1/final.zip"


def _collect(job):
    seeds, model_path = job
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env

    env = make_continuous_env(ContinuousRouteConfig())
    policy = PPO.load(model_path, device="cpu")
    n = P.BELIEF_SIZE
    trans = np.zeros((n, n))
    leave = np.zeros(n)
    entry = np.zeros(n)
    init = np.zeros(n)
    counts, routes, steps, episodes = [], [], 0, 0
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        cz = P.compute_conflict_zone(env)
        u = env.unwrapped

        def snapshot():
            out = {}
            for v in u.road.vehicles:
                if v is u.vehicle:
                    continue
                d = P.approach_coordinate(cz, v.position, v.lane_index)
                if d is not None:
                    out[id(v)] = P.cell_of(d) * P.N_SPEED + P.speed_bin(v.speed)
                    if id(v) not in seen:
                        seen.add(id(v))
                        dest = str(v.route[-1][1]) if getattr(v, "route", None) else ""
                        routes.append(dest != "o0")
            return out

        seen: set = set()
        prev = snapshot()
        for j in prev.values():
            init[j] += 1
        episodes += 1
        done = False
        while not done:
            obs, _, done, _, _ = env.step(policy.predict(obs, deterministic=True)[0])
            cur = snapshot()
            for vid, i in prev.items():
                if vid in cur:
                    trans[i, cur[vid]] += 1
                else:
                    leave[i] += 1
            for vid, j in cur.items():
                if vid not in prev:
                    entry[j] += 1
            counts.append(len(cur))
            steps += 1
            prev = cur
    env.close()
    return trans, leave, entry, init, counts, routes, steps, episodes


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--seed-start", type=int, default=400000)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoothing", type=float, default=0.5, help="add-k pseudo-count toward the kinematic model")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from creeping import pomdp as P

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    jobs = [(seeds[i::args.workers], args.model) for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        parts = pool.map(_collect, jobs)
    trans = sum(p[0] for p in parts)
    leave = sum(p[1] for p in parts)
    entry = sum(p[2] for p in parts)
    init = sum(p[3] for p in parts)
    counts = np.concatenate([p[4] for p in parts])
    routes = [r for p in parts for r in p[5]]
    steps = sum(p[6] for p in parts)
    episodes = sum(p[7] for p in parts)

    # transitions: empirical counts + k pseudo-counts distributed like the kinematic model
    kin = P.ApproachModel.kinematic().trans
    kin_leave = 1.0 - kin.sum(axis=1)
    k = args.smoothing
    num = trans + k * kin
    den = trans.sum(axis=1) + leave + k * (kin.sum(axis=1) + kin_leave)
    T = num / den[:, None]
    model = dict(trans=T, entry=entry / steps, init=init / episodes, p_conflict_route=np.float64(np.mean(routes)))
    np.savez(args.out / "approach_model.npz", **model)
    hist = {f"n={i}": float(np.mean(counts == i)) for i in range(3)}
    hist["n>=3"] = float(np.mean(counts >= 3))
    report = dict(seeds=f"{seeds[0]}-{seeds[-1]}", model=args.model, episodes=episodes, steps=int(steps),
                  transitions=int(trans.sum()), exits=int(leave.sum()), entries_per_step=float(entry.sum() / steps),
                  p_conflict_route=float(np.mean(routes)), vehicles_seen=len(routes), occupancy_histogram=hist,
                  mean_vehicles_on_approach=float(counts.mean()))
    (args.out / "approach_model.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
