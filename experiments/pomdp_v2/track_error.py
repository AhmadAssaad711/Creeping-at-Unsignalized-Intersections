"""POMDP v2: how wrong is constant-velocity coasting? (post-hoc mechanism analysis for memory-ceiling H5)

Drives frozen C1 s1 under a coasting arm (default D2_holdinf) and, at every step, compares each coasted
track (a missed vehicle shown at its predicted state) with the true vehicle it stands for:
- error vector track - truth, split into along-track (signed, + = the track is ahead of the real car,
  i.e. it shows the car further on than it is) and cross-track, in the true vehicle's heading frame;
- the miss count, the true vehicle's lane kind (approach / interior), and its speed change since its last
  detection (a car that braked, e.g. yielding to the ego, or accelerated away from a stop).
For the collision partner of each collision episode it also records the same at commitment.

  python track_error.py --src ~/agv-artifacts/pomdp_v2/zero_shot_tokens_memceil --arm D2_holdinf \
      --sample 520000 520100 [--workers 3]
Outputs track_error_{arm}_steps.csv (all coasted-track samples) and track_error_{arm}_partners.csv.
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


def _kind(v) -> str:
    a = str(v.lane_index[0])
    return "approach" if a.startswith("o") else "interior" if a.startswith(("ir", "il")) else a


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
    steps, partners = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        done, info, step, commit_snap, last_v, near = False, {}, 0, None, {}, []
        while not done:
            ego = u.vehicle
            near = [v for _, v in sorted(((float(np.linalg.norm(v.position - ego.position)), v) for v in u.road.vehicles
                                          if v is not ego), key=lambda x: x[0])[:4]]
            a, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            step += 1
            alive = {id(v) for v in u.road.vehicles}
            snap = {}
            for vid, tr in st.tracks.items():
                v = tr["veh"]
                if tr["miss"] == 0:
                    last_v[vid] = float(v.speed)
                    continue
                if vid not in alive:
                    continue
                h = np.array([np.cos(v.heading), np.sin(v.heading)])
                e = np.asarray(tr["pos"], float) - np.asarray(v.position, float)
                rec = dict(seed=int(seed), step=step, miss=int(tr["miss"]), kind=_kind(v), err=float(np.linalg.norm(e)),
                           along=float(e @ h), cross=float(e @ np.array([-h[1], h[0]])),
                           dv_since_det=float(v.speed) - last_v.get(vid, float(v.speed)), v_true=float(v.speed),
                           dist_ego=float(np.linalg.norm(np.asarray(v.position) - ego.position)))
                snap[vid] = rec
                steps.append(rec)
            s_now = P.ego_route_s(env)
            if commit_snap is None and ((P.committed(s_now, float(u.vehicle.speed), cz) and s_now < cz.s_entry) or s_now >= cz.s_entry):
                commit_snap = dict(step=step, tracks=snap, det=set(st.last.get("detected_ids", set())))
        if not info.get("crashed"):
            continue
        alive = {id(v) for v in u.road.vehicles}
        gone = [v for v in near if id(v) not in alive or v.crashed] or near
        pid = id(gone[0])
        c = commit_snap or dict(step=None, tracks={}, det=set())
        r = c["tracks"].get(pid)
        partners.append(dict(seed=int(seed), commit_step=c["step"], crash_step=step, partner_kind_crash=_kind(gone[0]),
                             partner_status=("detected" if pid in c["det"] else "coasted" if r else "absent"),
                             **({f"c_{k}": r[k] for k in ("miss", "kind", "err", "along", "cross", "dv_since_det", "v_true")} if r else {})))
    env.close()
    return steps, partners


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--arm", default="D2_holdinf")
    ap.add_argument("--sample", type=int, nargs=2, default=None, help="extra seed range [a, b) for the step statistics")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    ep = pd.read_csv(args.src / f"{args.arm}_episodes.csv")
    seeds = set(ep.seed[ep.collided.astype(bool)].tolist())
    if args.sample:
        seeds |= set(range(*args.sample))
    seeds = sorted(seeds)
    jobs = [(args.arm, seeds[i::args.workers]) for i in range(args.workers) if seeds[i::args.workers]]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.map(_work, jobs)
    s = pd.DataFrame([r for a, _ in res for r in a])
    p = pd.DataFrame([r for _, b in res for r in b]).sort_values("seed")
    s.to_csv(args.src / f"track_error_{args.arm}_steps.csv", index=False)
    p.to_csv(args.src / f"track_error_{args.arm}_partners.csv", index=False)
    s["miss_bin"] = pd.cut(s.miss, [0, 5, 10, 20, 40, 10**7], labels=["1-5", "6-10", "11-20", "21-40", ">40"])
    s["near"] = s.dist_ego < 40
    print("coasted-track samples:", len(s), "| near ego (<40 m):", int(s.near.sum()))
    g = s[s.near].groupby(["kind", "miss_bin"], observed=True)
    print(g.agg(n=("err", "size"), err_med=("err", "median"), err_p90=("err", lambda x: x.quantile(0.9)),
                along_med=("along", "median"), cross_med=("cross", "median"), dv_med=("dv_since_det", "median"),
                braked=("dv_since_det", lambda x: (x < -1).mean())).round(2).to_string())
    print("\ncollision partners:", len(p))
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(p.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
