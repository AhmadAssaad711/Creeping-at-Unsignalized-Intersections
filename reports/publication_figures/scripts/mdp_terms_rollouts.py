"""Speed profiles for the creeping-term table (section 10 arms: C4, C5, K1-K4, every tested seed), on the first 50
test seeds (201000-201049). One CSV per run in agv-artifacts/continuous/profiles_terms/, so arms can be added as
they finish; runs already rolled out are skipped. Also logs the path TTC (the conflict term's input).

  python mdp_terms_rollouts.py [--workers 3]
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

A = Path("C:/Users/aha173/agv-artifacts/continuous/ablations")
OUT = Path("C:/Users/aha173/agv-artifacts/continuous/profiles_terms")
ARMS = ["C4_scratch_baseR", "C5_scratch_creepR", "K1_scratch_creepR_noBand", "K2_scratch_creepR_noFast",
        "K3_scratch_creepR_noIdle", "K4_scratch_creepR_noConflict"]
SEEDS = list(range(201000, 201050))


def job(run):
    import numpy as np
    import pandas as pd
    from stable_baselines3 import PPO
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env
    ck = json.loads((A / run / "selection" / "selected.json").read_text())["ckpt"]
    pol = PPO.load(ck, device="cpu")
    env = make_continuous_env(ContinuousRouteConfig())   # the reward does not affect behaviour at test
    rows = []
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        u = env.unwrapped
        done, s_cum, prev, s_entry, t, ep = False, 0.0, np.array(u.vehicle.position, dtype=float), None, 0.0, []
        while not done:
            a, _ = pol.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            v = u.vehicle
            p = np.array(v.position, dtype=float)   # copy: vehicle.position is updated in place
            s_cum += float(np.linalg.norm(p - prev)); prev = p
            t += 0.2
            li = v.lane_index
            if li[0].startswith("o"):   # approach lane: signed distance to the stop line
                lane = u.road.network.get_lane(li)
                s_rel = float(lane.local_coordinates(p)[0] - lane.length)
            else:
                if s_entry is None:
                    s_entry = s_cum
                s_rel = s_cum - s_entry
            ep.append(dict(run=run, seed=seed, t=round(t, 2), s=s_rel, v=float(v.speed),
                           a=float(np.asarray(a).reshape(-1)[0]), ttc=float(info.get("path_ttc", np.inf))))
        oc = "collision" if info.get("crashed") else ("success" if info.get("arrived") else "timeout")
        rows += [dict(r, outcome=oc) for r in ep]
    env.close()
    pd.DataFrame(rows).to_csv(OUT / f"{run}.csv", index=False)
    return run


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    todo = [f"{a}_seed{s}" for a in ARMS for s in range(5)
            if (A / f"{a}_seed{s}" / "selection" / "selected.json").exists() and not (OUT / f"{a}_seed{s}.csv").exists()]
    print("rolling out:", todo, flush=True)
    with mp.get_context("spawn").Pool(min(w, max(len(todo), 1))) as pool:
        for r in pool.imap_unordered(job, todo):
            print("done", r, flush=True)
    print("DONE")
