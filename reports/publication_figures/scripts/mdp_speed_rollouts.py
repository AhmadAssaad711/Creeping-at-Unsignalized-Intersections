"""Speed profiles of MDP policies along the route, on the first 50 test seeds (201000-201049)."""
import json
import multiprocessing as mp
import sys
from pathlib import Path

A = Path("C:/Users/aha173/agv-artifacts/continuous/ablations")
OUT = Path("C:/Users/aha173/agv-artifacts/continuous/profiles_mdp")
RUNS = ["C5_scratch_creepR_seed0", "C4_scratch_baseR_seed0", "C4_scratch_baseR_seed1",
        "C1_creepBC_creepR_seed1", "C2_stopgoBC_baseR_seed0"]
SEEDS = list(range(201000, 201050))


def job(args):
    import numpy as np
    from stable_baselines3 import PPO
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env
    run, seeds = args
    ck = json.loads((A / run / "selection" / "selected.json").read_text())["ckpt"]
    pol = PPO.load(ck, device="cpu")
    env = make_continuous_env(ContinuousRouteConfig())
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        u = env.unwrapped
        done, s_cum, prev, s_entry, t = False, 0.0, np.array(u.vehicle.position, dtype=float), None, 0.0
        while not done:
            a, _ = pol.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            v = u.vehicle
            p = np.array(v.position, dtype=float)   # copy: vehicle.position is updated in place
            s_cum += float(np.linalg.norm(p - prev)); prev = p
            t += 0.2
            li = v.lane_index
            if li[0].startswith("o"):   # approach lane: signed distance to its end (the stop line)
                lane = u.road.network.get_lane(li)
                s_rel = float(lane.local_coordinates(p)[0] - lane.length)
            else:
                if s_entry is None:
                    s_entry = s_cum
                s_rel = s_cum - s_entry
            if li[0].startswith("il"):
                s_rel = s_cum - s_entry
            rows.append(dict(run=run, seed=seed, t=round(t, 2), s=s_rel, v=float(v.speed)))
        oc = "collision" if info.get("crashed") else ("success" if info.get("arrived") else "timeout")
        for r in rows:
            if r["seed"] == seed and "outcome" not in r:
                r["outcome"] = oc
    env.close()
    return rows


if __name__ == "__main__":
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(r, SEEDS[i::2]) for r in RUNS for i in range(2)]
    allrows = []
    with mp.get_context("spawn").Pool(5) as pool:
        for rows in pool.imap_unordered(job, jobs):
            allrows += rows
            print(rows[0]["run"], len(rows), flush=True)
    pd.DataFrame(allrows).to_csv(OUT / "profiles.csv", index=False)
    print("DONE")
