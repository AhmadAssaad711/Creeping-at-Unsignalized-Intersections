"""POMDP v2: what do the coasted tokens show the policy? (post-hoc mechanism analysis for sections 3.11-3.12)

Drives frozen C1 s1 under a coasting arm and, at every step, rebuilds the coasted tokens the observation
shows (one per track for CV / lane, two for a bracket, from the same pomdp helpers) and counts:
  tokens      : coasted tokens shown;
  ghost       : tokens of a vehicle that is no longer on the road (despawned): with unlimited hold nothing
                removes them except leaving sensor range + 20 m;
  stopped     : tokens with speed < 0.5 m/s (the slow copy ends stopped);
  near        : tokens within 40 m of the ego; near_stopped / near_ghost likewise.
It also records the counts at commitment (same rule as run_pomdp_eval) per episode, so collision
episodes can be compared with the rest.

  python ghost_tokens.py --src ~/agv-artifacts/pomdp_v2/zero_shot_tokens_motion \
      --arms D2_holdinf_lane D2_holdinf_bracket --seeds 550000 550060 [--workers 3]
Outputs ghost_tokens_steps.csv (per arm/seed/step) and ghost_tokens_commit.csv (per arm/seed).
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


def _tokens(P, st, cfg):
    """(position, speed, vid) of every coasted token, mirroring pomdp.update_tracks' output."""
    import numpy as np

    out = []
    for vid, tr in st.tracks.items():
        if tr["miss"] == 0:
            continue
        if getattr(cfg, "track_motion", "cv") == "bracket":
            for d, v in P._bracket(tr["speed"], tr["t"], cfg):
                pos, _ = P._along_lane(tr, d)
                out.append((np.asarray(pos, float), float(v), vid))
        else:
            out.append((np.asarray(tr["pos"], float), float(tr["speed"]), vid))
    return out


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
    steps, commits = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        done, info, step, at_commit = False, {}, 0, None
        while not done:
            a, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            step += 1
            alive = {id(v) for v in u.road.vehicles}
            ego = np.asarray(u.vehicle.position, float)
            toks = _tokens(P, st, cfg)
            near = [t for t in toks if np.linalg.norm(t[0] - ego) < 40.0]
            rec = dict(arm=arm, seed=int(seed), step=step, tokens=len(toks),
                       ghost=sum(t[2] not in alive for t in toks), stopped=sum(t[1] < 0.5 for t in toks),
                       near=len(near), near_stopped=sum(t[1] < 0.5 for t in near),
                       near_ghost=sum(t[2] not in alive for t in near),
                       detected=len(st.last.get("detected_ids", ())))
            steps.append(rec)
            s_now = P.ego_route_s(env)
            if at_commit is None and ((P.committed(s_now, float(u.vehicle.speed), cz) and s_now < cz.s_entry) or s_now >= cz.s_entry):
                at_commit = rec
        commits.append(dict({f"c_{k}": v for k, v in (at_commit or {}).items() if k not in ("arm", "seed")},
                            arm=arm, seed=int(seed), collided=bool(info.get("crashed")), steps=step))
    env.close()
    return steps, commits


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, required=True, help="seed range [a, b)")
    ap.add_argument("--extra-collisions", action="store_true", help="also replay every collision seed of each arm")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    jobs = []
    for arm in args.arms:
        seeds = set(range(*args.seeds))
        if args.extra_collisions:
            ep = pd.read_csv(args.src / f"{arm}_episodes.csv")
            seeds |= set(ep.seed[ep.collided.astype(bool)].tolist())
        seeds = sorted(seeds)
        jobs += [(arm, seeds[i::args.workers]) for i in range(args.workers) if seeds[i::args.workers]]
    with mp.get_context("spawn").Pool(min(len(jobs), args.workers)) as pool:
        res = pool.map(_work, jobs)
    s = pd.DataFrame([r for a, _ in res for r in a])
    c = pd.DataFrame([r for _, b in res for r in b]).sort_values(["arm", "seed"])
    s.to_csv(args.src / "ghost_tokens_steps.csv", index=False)
    c.to_csv(args.src / "ghost_tokens_commit.csv", index=False)
    cols = ["tokens", "ghost", "stopped", "near", "near_stopped", "near_ghost", "detected"]
    print("per step (mean):")
    print(s.groupby("arm")[cols].mean().round(2).to_string())
    print("\nfraction of steps with >= 1 near stopped token:")
    print(s.assign(any_ns=s.near_stopped > 0).groupby("arm").any_ns.mean().round(3).to_string())
    print("\nat commitment (mean), by outcome:")
    print(c.groupby(["arm", "collided"])[[f"c_{k}" for k in cols]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
