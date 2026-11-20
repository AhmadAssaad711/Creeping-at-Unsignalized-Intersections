"""POMDP v2: what did the actor know about its collision partner at commitment? (post-hoc mechanism analysis)

Replays the collision episodes of zero-shot arms (frozen C1 s1) and classifies the partner's status at the
commitment step (the same commitment rule as run_pomdp_eval):
  detected              : detected at commitment
  tracked               : missed at commitment, coasted track shown (presence > 0.5)
  tracked_masked        : missed at commitment, track kept but masked (bayes existence <= 0.5)
  dropped               : in view, missed, detected earlier, track already dropped
  never_detected_inview : in view, never detected so far (memory cannot help)
  not_in_view_seen      : out of view, detected earlier
  not_in_view_unseen    : out of view, never detected
plus the partner's consecutive missed steps at commitment and since when it was in view. The replay must
reproduce the logged outcome (checked per episode).

  python attribute_collisions.py --src ~/agv-artifacts/pomdp_v2/zero_shot_tokens_d2diag --arms D2_none D2_hold4 ...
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
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        done, info, step, commit = False, {}, 0, None
        ever, first_view, miss_run, snap = set(), {}, {}, []
        while not done:
            ego = u.vehicle
            snap = [v for _, v in sorted(((float(np.linalg.norm(v.position - ego.position)), v) for v in u.road.vehicles
                                           if v is not ego), key=lambda x: x[0])[:4]]
            a, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            step += 1
            last = st.last
            det, view = last.get("detected_ids", set()), last.get("in_view_ids", set())
            for vid in view:
                first_view.setdefault(vid, step)
                miss_run[vid] = 0 if vid in det else miss_run.get(vid, 0) + 1
            s_now = P.ego_route_s(env)
            if commit is None and ((P.committed(s_now, float(u.vehicle.speed), cz) and s_now < cz.s_entry) or s_now >= cz.s_entry):
                commit = dict(step=step, det=set(det), view=set(view), ever=set(ever), tracks={k: tr["r"] for k, tr in st.tracks.items()},
                              miss=dict(miss_run), first=dict(first_view))
            ever |= det
        if not info.get("crashed"):
            rows.append(dict(arm=arm, seed=int(seed), replay_collided=False))
            continue
        alive = {id(v) for v in u.road.vehicles}
        gone = [v for v in snap if id(v) not in alive or v.crashed] or snap
        pid = id(gone[0])
        c = commit
        if c is None:
            status = "no_commit"
        elif pid in c["det"]:
            status = "detected"
        elif pid in c["view"]:
            status = ("tracked" if c["tracks"][pid] > 0.5 else "tracked_masked") if pid in c["tracks"] else ("dropped" if pid in c["ever"] else "never_detected_inview")
        else:
            status = "not_in_view_seen" if pid in c["ever"] else "not_in_view_unseen"
        rows.append(dict(arm=arm, seed=int(seed), replay_collided=True, status=status,
                         miss_run_at_commit=(c["miss"].get(pid, -1) if c else -1),
                         in_view_steps_at_commit=((c["step"] - c["first"][pid] + 1) if c and pid in c["first"] else 0)))
    env.close()
    return rows


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    jobs = []
    for arm in args.arms:
        ep = pd.read_csv(args.src / f"{arm}_episodes.csv")
        seeds = sorted(ep.seed[ep.collided.astype(bool)].tolist())
        jobs += [(arm, seeds[i::args.workers]) for i in range(args.workers) if seeds[i::args.workers]]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        t = pd.DataFrame([r for part in pool.map(_work, jobs) for r in part])
    t.to_csv(args.src / f"collision_attribution{args.tag}.csv", index=False)
    print("replay reproduced collisions:", int(t.replay_collided.sum()), "of", len(t))
    c = t[t.replay_collided]
    print(pd.crosstab(c.arm, c.status, margins=True).to_string())
    print(c.groupby(["arm", "status"]).agg(n=("seed", "size"), miss_run=("miss_run_at_commit", "median"),
                                           in_view_steps=("in_view_steps_at_commit", "median")).to_string())


if __name__ == "__main__":
    main()
