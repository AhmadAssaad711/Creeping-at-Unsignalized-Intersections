"""Section 3.25: inside the policy. Attention over visible cars and the dependence of action / value on the visibility
input, MDP vs POMDP-trained creepers (pre-registered in the pomdp_v2 report).

Per step, before acting:
  att_*       attention weight of each visible car (token rows in observation order = visible cars by distance),
              labelled by the car's lane origin (o1 = the occluded conflicting approach)
  a, V        policy mean action (accel, m/s^2) and critic value
  a_fv, V_fv  same observation, visibility features replaced by the building-free values at the same ego pose
  a_nc, V_nc  vehicle tokens removed and observed TTCs set to "none"
  a_ncfv      both
Modes: plain (act on the true observation) and clamp (act on the building-free visibility features).

  python inside_policy.py run [--workers 4]
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path.home() / "agv-artifacts" / "pomdp_v2" / "inside_policy"
SEEDS = list(range(610000, 610050))
WORLDS = {"noocc": dict(occlusion=False), "occm": dict(occlusion=True, mutual_occlusion=True, npc_reaction_time=1.5)}
TOK, NTOK, AUX = 13, 15, 8


def policies():
    import creep_info as CI
    import mdp_zero_shot as Z
    pol = CI.policies()
    z = Z.policies()
    out = {k: pol[k] for k in pol if k.split("_s")[0] in ("OCM_creep", "NO_creep")}
    out.update({"NO_base_s0": pol["NO_base_s0"], "OCM_base_s3": pol["OCM_base_s3"],
                "C5_s0": z["C5_s0"], "C1_s1": z["C1_s1"]})
    return out


def jobs_all():
    J = []
    for name in policies():
        for w in WORLDS:
            J.append((name, w, "plain"))
        if name.split("_s")[0] in ("OCM_creep", "NO_creep"):
            J.append((name, "occm", "clamp"))
    return J


def run_job(job):
    import numpy as np
    import pandas as pd
    import torch
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    name, world, mode = job
    out = OUT / f"{name}_{world}_{mode}.csv"
    if out.exists():
        return f"skip {out.name}"
    ckpt, cfg_over = policies()[name]
    cfg = replace(ContinuousRouteConfig(), **dict(cfg_over, **WORLDS[world]))
    env = make_continuous_env(cfg)
    m = PPO.load(ckpt, device="cpu")
    pol = m.policy
    fe = getattr(pol, "features_extractor", None) or pol.pi_features_extractor
    a_lo, a_hi = cfg.accel_min, cfg.accel_max
    to_acc = lambda a: a_lo + (np.clip(a, -1, 1) + 1.0) * 0.5 * (a_hi - a_lo)
    rows, eps = [], []
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        rects = P.static_occluders(cfg)
        has_vis = obs.shape[0] > NTOK * TOK + AUX
        done, t, info = False, 0.0, {}
        while not done:
            ego = u.vehicle
            # building-free visibility features at this pose
            fv = P.visibility_features(P.Visibility(ego, P.sensor_range(cfg), None), cz) if has_vis else None
            o = np.asarray(obs, dtype=np.float32)
            var = [o.copy()]
            if has_vis:
                x = o.copy(); x[NTOK * TOK + AUX: NTOK * TOK + AUX + 2] = fv; var.append(x)
            nc = o.copy(); nc[TOK: NTOK * TOK] = 0.0; nc[NTOK * TOK + 4] = 1.0; nc[NTOK * TOK + 5] = 1.0; var.append(nc)
            if has_vis:
                x = nc.copy(); x[NTOK * TOK + AUX: NTOK * TOK + AUX + 2] = fv; var.append(x)
            X = torch.as_tensor(np.stack(var))
            with torch.no_grad():
                mu = pol.get_distribution(X).distribution.mean[:, 0].numpy()
                val = pol.predict_values(X)[:, 0].numpy()
                # attention of the true observation (same computation as the extractor's forward)
                tk = X[:1, : NTOK * TOK].reshape(1, NTOK, TOK)
                ot = tk[:, 1:, :]
                mask = ot[:, :, 0] > 0.5
                q = fe.query(fe.ego_encoder(tk[:, 0, :])).unsqueeze(1)
                k = fe.key(fe.vehicle_encoder(ot))
                sc = (q * k).sum(-1) / math.sqrt(k.shape[-1]) - fe.distance_bias * ot[:, :, 7].clamp(0, 2)
                w = torch.softmax(sc.masked_fill(~mask, -1e9), dim=1) * mask.float()
                w = (w / w.sum(1, keepdim=True).clamp_min(1e-6))[0].numpy()
            # token rows -> cars: visible cars sorted by distance (p_detect 1, no tracks / phantom in these arms)
            vis = P.Visibility(ego, P.sensor_range(cfg), rects)
            ep = np.asarray(ego.position, dtype=float)
            seen = [v for v in u.road.vehicles if v is not ego and vis.visible(v.position, exclude=id(v))]
            seen.sort(key=lambda v: float(np.linalg.norm(np.asarray(v.position) - ep)))
            labs = [str(v.lane_index[0]) for v in seen[: NTOK - 1]]
            # check the mapping on the first token: its relative distance must match
            map_ok = (not seen) or abs(float(np.linalg.norm(np.asarray(seen[0].position) - ep)) / 50.0 - float(o[TOK + 7])) < 1e-3
            s_rel = P.ego_route_s(env, robust=True) - cz.s_entry
            i = 0
            r = dict(policy=name, world=world, mode=mode, seed=seed, t=round(t, 2), s=s_rel, v=float(ego.speed),
                     vis_m=(float(o[NTOK * TOK + AUX]) * 60.0 if has_vis else float(P.visibility_features(vis, cz)[0] * 60.0)),
                     a=float(to_acc(mu[0])), V=float(val[0]), n_vis=len(labs), map_ok=map_ok,
                     att_labels="|".join(labs), att_w="|".join(f"{x:.4f}" for x in w[: len(labs)]))
            if has_vis:
                r.update(a_fv=float(to_acc(mu[1])), V_fv=float(val[1]), a_nc=float(to_acc(mu[2])), V_nc=float(val[2]),
                         a_ncfv=float(to_acc(mu[3])), V_ncfv=float(val[3]), fv_m=float(fv[0] * 60.0))
            else:
                r.update(a_nc=float(to_acc(mu[1])), V_nc=float(val[1]))
            rows.append(r)
            act_obs = var[1] if (mode == "clamp" and has_vis) else o
            a, _ = m.predict(act_obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            t += 0.2
        eps.append(dict(policy=name, world=world, mode=mode, seed=seed,
                        outcome="collision" if info.get("crashed") else ("success" if info.get("arrived") else "timeout")))
    env.close()
    df = pd.DataFrame(rows).merge(pd.DataFrame(eps), on=["policy", "world", "mode", "seed"])
    df.to_csv(out, index=False)
    return f"{out.name}: {len(df)} steps, map_ok {df.map_ok.mean():.3f}, outcomes {pd.DataFrame(eps).outcome.value_counts().to_dict()}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    J = jobs_all()
    if args.only:
        J = [j for j in J if j[0] in args.only]
    print(len(J), "jobs", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(run_job, J):
            print(r, flush=True)
    print("INSIDE DONE")
