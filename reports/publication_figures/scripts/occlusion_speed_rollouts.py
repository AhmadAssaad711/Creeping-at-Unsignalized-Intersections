"""Speed + visible-approach profiles, occlusion off vs realistic occlusion, same seeds (behaviour seeds 580000-580049).
MDP-trained policies (3.22 set) vs POMDP-trained (3.17 FS arms). Output: agv-artifacts/pomdp_v2/info_profiles/profiles.csv"""
import multiprocessing as mp
import sys
from pathlib import Path

EXP = Path("C:/Users/aha173/OneDrive - American University of Beirut/VIP - AGV - ND - Ahmad Assaad 1/agv_Unstructured_Labs/research/creeping/experiments/pomdp_v2")
sys.path.insert(0, str(EXP))
OUT = Path("C:/Users/aha173/agv-artifacts/pomdp_v2/info_profiles")
POLS = ["C5_s0", "C1_s1", "C4_s0", "FS_creep_s0", "FS_creep_s1", "FS_base_s0"]
CONDS = {"noocc": dict(occlusion=False), "occm": dict(occlusion=True, mutual_occlusion=True, npc_reaction_time=1.5)}
SEEDS = list(range(580000, 580050))


def job(args):
    import os
    os.environ.pop("SDL_VIDEODRIVER", None)
    import numpy as np
    from stable_baselines3 import PPO
    import creep_info as CI
    import mdp_zero_shot as Z
    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace
    name, cond, seeds = args
    pol = {**Z.policies(), **CI.policies()}
    ckpt, cfg = pol[name]
    cfg = replace(ContinuousRouteConfig(), **dict(cfg, **CONDS[cond]))
    model = PPO.load(ckpt, device="cpu")
    env = make_continuous_env(cfg)
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        cz = P.compute_conflict_zone(env)
        done, k, committed, ep = False, 0, False, []
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            k += 1
            u = env.unwrapped
            s_rel = P.ego_route_s(env, robust=True) - cz.s_entry
            v = float(u.vehicle.speed)
            c_now = s_rel >= 0.0 or P.committed(s_rel + cz.s_entry, v, cz)
            # visible approach length: geometric line of sight along the conflicting approach (same test for both conds)
            vis = float(info.get("pomdp", {}).get("vis_contiguous_m", np.nan)) if cfg.occlusion else np.nan
            ep.append(dict(policy=name, cond=cond, seed=seed, t=0.2 * k, s=s_rel, v=v, vis=vis,
                           commit=int(c_now and not committed)))
            committed = committed or c_now
        oc = "collision" if info.get("crashed") else ("success" if info.get("arrived") else "timeout")
        for r in ep:
            r["outcome"] = oc
        rows += ep
    env.close()
    return rows


if __name__ == "__main__":
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(p, c, SEEDS) for p in POLS for c in CONDS]
    allrows = []
    with mp.get_context("spawn").Pool(4) as pool:
        for rows in pool.imap_unordered(job, jobs):
            allrows += rows
            print(rows[0]["policy"], rows[0]["cond"], len(rows), flush=True)
    pd.DataFrame(allrows).to_csv(OUT / "profiles.csv", index=False)
    print("DONE")
