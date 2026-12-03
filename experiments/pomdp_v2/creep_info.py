"""Section 3.18: is creeping information gathering? Each policy with occlusion on and off, same seeds.

Per episode (one row): outcome, dwell = time from s - s_entry = -DWELL_FROM_M to commitment, mean speed over
[-DWELL_FROM_M, 0) m, commitment time / position / visible distance, and the reveal analysis (occlusion on only):
the first step at which the contiguous visible distance along road 1 reaches REVEAL_M, whether a road-1 vehicle
is detected then, and the time from that step to commitment. Per-step traces go to <out>/<policy>_<cond>_steps.csv.

  python creep_info.py run [--policies C1 F300_s0 ...] [--episodes 300] [--workers 6]
  python creep_info.py analyse
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_information as PI  # noqa: E402  (paths, env)
import run_training as T  # noqa: E402

OUT = Path.home() / "agv-artifacts" / "pomdp_v2" / "creep_info"
SEED0 = 580000
DWELL_FROM_M = 12.0
REVEAL_M = 40.0
CONDS = {"occ": dict(occlusion=True), "noocc": dict(occlusion=False)}   # explicit: also for arms trained without occlusion


def policies():
    """name -> (checkpoint, cfg). C1: frozen MDP policy (203 inputs); F300_s*: selected step-5 checkpoints."""
    study = Path.home() / "agv-artifacts" / "pomdp_v2" / "study_D"
    pol = {"C1": (str(PI.INIT), dict(T.run_cfg("D"), visibility_features=False))}
    for arm in ("F300", "FBC_creep", "FBC_base", "FS_creep", "FS_base", "OC_creep", "OC_base", "NO_creep", "NO_base", "OCM_creep", "OCM_base",
                "OCM_K1", "OCM_K2", "OCM_K3", "OCM_K4", "OCM_L1", "OCM_L2", "OCM_L3", "OCM_L4"):
        if arm not in T.ARMS:
            continue
        for s in (0, 1, 2, 3, 4):
            sel = T.run_dir(study, arm, s) / "selection" / "selected.json"
            if sel.exists():
                pol[f"{arm}_s{s}"] = (json.loads(sel.read_text())["ckpt"], T.run_cfg(arm))
    return pol


def _work(job):
    seeds, ckpt, cfg_over = job
    import numpy as np
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **cfg_over)
    env = make_continuous_env(cfg)
    policy = PPO.load(ckpt, device="cpu")
    eps, steps_rows = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        done, info, k = False, {}, 0
        commit_k = reveal_k = None
        reveal_occ, reveal_s, ep_rows = math.nan, math.nan, []
        while not done:
            a, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            k += 1
            ego = u.vehicle
            s_rel = P.ego_route_s(env, robust=True) - cz.s_entry
            v = float(ego.speed)
            last = info.get("pomdp", {})
            vis = float(last.get("vis_contiguous_m", math.nan))
            n_det = len(last.get("detections", []))
            if commit_k is None and (s_rel >= 0.0 or P.committed(s_rel + cz.s_entry, v, cz)):
                commit_k = k
                commit_row = dict(commit_t=k / cfg.policy_frequency, commit_s=s_rel, commit_speed=v, commit_vis_m=vis)
            if reveal_k is None and vis >= REVEAL_M:
                reveal_k, reveal_occ, reveal_s = k, float(n_det > 0), s_rel
            ep_rows.append((int(seed), k, s_rel, v, vis, n_det, commit_k is not None))
        steps_rows += ep_rows
        tr = np.array([(r[2], r[3]) for r in ep_rows])
        zone = (tr[:, 0] >= -DWELL_FROM_M) & (tr[:, 0] < 0.0)
        first_zone = int(np.argmax(zone)) + 1 if zone.any() else None
        row = dict(seed=int(seed), success=bool(info.get("arrived") and not info.get("crashed")),
                   collided=bool(info.get("crashed")), timeout=bool(info.get("timeout")),
                   time_s=k / cfg.policy_frequency,
                   zone_speed=float(tr[zone, 1].mean()) if zone.any() else math.nan,
                   dwell_s=((commit_k - first_zone) / cfg.policy_frequency) if (commit_k and first_zone) else math.nan,
                   reveal_t=(reveal_k / cfg.policy_frequency) if reveal_k else math.nan,
                   reveal_s=reveal_s, reveal_occupied=reveal_occ,
                   reveal_to_commit_s=((commit_k - reveal_k) / cfg.policy_frequency) if (commit_k and reveal_k) else math.nan)
        row.update(commit_row if commit_k else dict(commit_t=math.nan, commit_s=math.nan, commit_speed=math.nan,
                                                    commit_vis_m=math.nan))
        eps.append(row)
    env.close()
    return eps, steps_rows


def run(names, episodes: int, workers: int):
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    pol = policies()
    seeds = list(range(SEED0, SEED0 + episodes))
    for name in names:
        ckpt, cfg = pol[name]
        for cond, over in CONDS.items():
            f = OUT / f"{name}_{cond}_episodes.csv"
            if f.exists():
                print("skip", f.name)
                continue
            chunks = [seeds[i::workers] for i in range(workers)]
            with mp.get_context("spawn").Pool(workers) as pool:
                parts = pool.map(_work, [(c, ckpt, dict(cfg, **over)) for c in chunks])
            ep = pd.DataFrame([r for p in parts for r in p[0]]).sort_values("seed")
            st = pd.DataFrame([r for p in parts for r in p[1]], columns=["seed", "step", "s_rel", "v", "vis_m", "n_det", "committed"])
            st.to_csv(OUT / f"{name}_{cond}_steps.csv", index=False)
            ep.to_csv(f, index=False)
            print(f"{name} {cond}: S {ep.success.mean():.3f} C {ep.collided.mean():.3f} T {ep.timeout.mean():.3f} "
                  f"zone_v {ep.zone_speed.mean():.2f} dwell {ep.dwell_s.mean():.2f}", flush=True)


def analyse():
    import numpy as np
    import pandas as pd
    from scipy.stats import mannwhitneyu, wilcoxon

    rows, per = [], {}
    for f in sorted(OUT.glob("*_occ_episodes.csv")):
        name = f.name[: -len("_occ_episodes.csv")]
        g = OUT / f"{name}_noocc_episodes.csv"
        if not g.exists():
            continue
        a, b = pd.read_csv(f).set_index("seed"), pd.read_csv(g).set_index("seed")
        j = a.join(b, lsuffix="_on", rsuffix="_off", how="inner")
        per[name] = j
        r = dict(policy=name, n=len(j))
        for m in ("dwell_s", "zone_speed", "commit_t", "time_s"):
            d = (j[f"{m}_on"] - j[f"{m}_off"]).dropna()
            r[f"{m}_on"], r[f"{m}_off"] = j[f"{m}_on"].mean(), j[f"{m}_off"].mean()
            r[f"{m}_diff"] = d.mean()
            r[f"{m}_p"] = wilcoxon(d).pvalue if (d != 0).sum() > 10 else math.nan
        for m in ("collided", "timeout", "success"):
            r[f"{m}_on"], r[f"{m}_off"] = j[f"{m}_on"].mean(), j[f"{m}_off"].mean()
        e = a.dropna(subset=["reveal_to_commit_s", "reveal_occupied"])
        emp, occ = e[e.reveal_occupied == 0].reveal_to_commit_s, e[e.reveal_occupied == 1].reveal_to_commit_s
        r.update(reveal_n_empty=len(emp), reveal_n_occ=len(occ), reveal_empty_s=emp.mean(), reveal_occ_s=occ.mean(),
                 reveal_p=mannwhitneyu(emp, occ, alternative="less").pvalue if len(emp) > 5 and len(occ) > 5 else math.nan)
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "analysis.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).T.to_string())
    # B1 interaction: (on - off) dwell of each POMDP-trained policy against C1's, paired by episode seed
    if "C1" in per:
        c = (per["C1"].dwell_s_on - per["C1"].dwell_s_off)
        for name, j in per.items():
            if name == "C1":
                continue
            d = ((j.dwell_s_on - j.dwell_s_off) - c).dropna()
            print(f"DiD dwell {name} - C1: {d.mean():+.3f} s, Wilcoxon p {wilcoxon(d).pvalue:.4f}, n {len(d)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "analyse"])
    ap.add_argument("--policies", nargs="*", default=None)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mutual", action="store_true", help="occlusion on = realistic occlusion (3.23); output creep_info_mutual")
    a = ap.parse_args()
    if a.mutual:
        CONDS["occ"] = dict(occlusion=True, mutual_occlusion=True, npc_reaction_time=1.5)
        OUT = OUT.parent / "creep_info_mutual"
    OUT = a.out or OUT
    if a.step == "run":
        run(a.policies or list(policies()), a.episodes, a.workers)
    else:
        analyse()
