"""Evaluate a continuous policy in any observation mode with POMDP diagnostics (creeping.pomdp).

Per episode, on top of the standard outcome metrics (route_continuous.run_episode):
- **commitment**: first decision step at which the ego can no longer stop before its footprint enters
  the conflict zone (CZ) braking at |accel_min| = 6 m/s2 (``pomdp.committed``); time, route position,
  ego speed and (occluded modes) the contiguous visible distance along o1 at that step;
- **first CZ entry**: first step with the ego footprint in the CZ (logged separately);
- **collision partner**: the NPC the ego collided with (nearest NPC removed or crashed at the crash
  step), its origin approach, and (occluded modes) whether it was detected at commitment.

Belief quality (modes with ``belief != "none"``): per step and approach cell, predicted occupancy
(sum over speed bins) vs simulator truth, split into *occluded* cells (centre within sensor range but
visible fraction < 1), *visible* cells and *out-of-range* cells; Brier scores and a 10-bin
calibration table per region. Truth is read only here, for scoring.

Writes <out>/<name>_episodes.csv, <name>_summary.json, <name>_calibration.csv and, for --trace-seeds,
<name>_trace_<seed>.csv (per-step position, speed, visibility, commit risk, belief and truth by cell).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd


def _episode(env, seed, policy, cfg, trace: bool):
    from creeping import pomdp as P

    obs, _ = env.reset(seed=int(seed))
    u = env.unwrapped
    cz = P.compute_conflict_zone(env)
    done, info, steps, ret = False, {}, 0, 0.0
    commit = entry = None
    commit_detected = set()
    snap = []
    cal = []
    rows = []
    while not done:
        ego = u.vehicle
        near = sorted(((float(np.linalg.norm(v.position - ego.position)), v) for v in u.road.vehicles if v is not ego),
                      key=lambda x: x[0])[:4]
        snap = [v for _, v in near]
        a, _ = policy.predict(obs, deterministic=True)
        obs, r, done, _, info = env.step(a)
        ret += r
        steps += 1
        ego = u.vehicle
        s_now = P.ego_route_s(env)
        last = info.get("pomdp", {})
        if commit is None and P.committed(s_now, float(ego.speed), cz) and s_now < cz.s_entry:
            commit = dict(commit_step=steps, commit_t=steps / cfg.policy_frequency, commit_s=s_now,
                          commit_speed=float(ego.speed), commit_vis_m=last.get("vis_contiguous_m", math.nan),
                          commit_risk=last.get("commit_risk", math.nan))
            commit_detected = set(last.get("detected_ids", set()))
        if entry is None and s_now >= cz.s_entry:
            entry = dict(entry_step=steps, entry_t=steps / cfg.policy_frequency, entry_speed=float(ego.speed),
                         entry_vis_m=last.get("vis_contiguous_m", math.nan))
            if commit is None:   # entered without a committed step before (crawled in): commitment = entry
                commit = dict(commit_step=steps, commit_t=steps / cfg.policy_frequency, commit_s=s_now,
                              commit_speed=float(ego.speed), commit_vis_m=last.get("vis_contiguous_m", math.nan),
                              commit_risk=last.get("commit_risk", math.nan))
                commit_detected = set(last.get("detected_ids", set()))
        if "belief" in last:
            occ = last["belief"].sum(axis=1)
            truth = P.ground_truth_grid(env, cz).sum(axis=1)
            frac = last["cell_visible"]
            centre = np.array([(cz.x0 - (c + 0.5) * P.CELL_M, P.APPROACH_Y) for c in range(P.N_CELLS)])
            in_range = np.linalg.norm(centre - np.asarray(ego.position), axis=1) <= cfg.perception_distance
            region = np.where(~in_range, 2, np.where(frac < 1.0, 0, 1))      # 0 occluded, 1 visible, 2 out of range
            cal.append(np.stack([occ, np.minimum(truth, 1.0), region], axis=1))
            if trace:
                rows.append(dict(step=steps, t=steps / cfg.policy_frequency, s=s_now, v=float(ego.speed),
                                 vis_m=last["vis_contiguous_m"], risk=last.get("commit_risk", math.nan),
                                 committed=bool(commit is not None), in_cz=bool(s_now >= cz.s_entry),
                                 n_det=len(last["detections"]),
                                 **{f"b{c}": float(occ[c]) for c in range(P.N_CELLS)},
                                 **{f"g{c}": float(truth[c]) for c in range(P.N_CELLS)},
                                 **{f"f{c}": float(frac[c]) for c in range(P.N_CELLS)}))
        elif trace:
            rows.append(dict(step=steps, t=steps / cfg.policy_frequency, s=s_now, v=float(ego.speed)))
    partner = dict(partner_origin="", partner_detected_at_commit=math.nan)
    if info.get("crashed"):
        alive = {id(v) for v in u.road.vehicles}
        gone = [v for v in snap if id(v) not in alive or v.crashed] or snap
        if gone:
            v = gone[0]
            route = getattr(v, "route", None)
            partner = dict(partner_origin=str(route[0][0]) if route else str(v.lane_index[0]),
                           partner_detected_at_commit=(float(id(v) in commit_detected) if (commit and cfg.obs_mode != "mdp") else math.nan))
    out = dict(seed=int(seed), return_=ret, steps=steps, success=bool(info["arrived"] and not info["crashed"]),
               collided=bool(info["crashed"]), timeout=bool(info["timeout"]), time_s=info["episode_time_s"],
               rms_jerk=info["rms_jerk"], creep_zone_mean_speed=info["creep_zone_mean_speed"],
               ego_stopped_time_s=info["ego_stopped_time_s"], traffic_delay_s=info["traffic_delay_s"])
    out.update(commit or dict(commit_step=math.nan, commit_t=math.nan, commit_s=math.nan, commit_speed=math.nan,
                              commit_vis_m=math.nan, commit_risk=math.nan))
    out.update(entry or dict(entry_step=math.nan, entry_t=math.nan, entry_speed=math.nan, entry_vis_m=math.nan))
    out.update(partner)
    return out, (np.concatenate(cal) if cal else np.zeros((0, 3))), pd.DataFrame(rows)


def _work(job):
    seeds, model_path, overrides, trace_seeds = job
    from stable_baselines3 import PPO

    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **overrides)
    env = make_continuous_env(cfg)
    policy = PPO.load(model_path, device="cpu")
    eps, cals, traces = [], [], {}
    for s in seeds:
        row, cal, tr = _episode(env, s, policy, cfg, s in trace_seeds)
        eps.append(row)
        cals.append(cal)
        if s in trace_seeds:
            traces[s] = tr
    env.close()
    return pd.DataFrame(eps), np.concatenate(cals) if cals else np.zeros((0, 3)), traces


def brier_table(cal: np.ndarray) -> tuple[dict, pd.DataFrame]:
    names = {0: "occluded", 1: "visible", 2: "out_of_range"}
    summary, rows = {}, []
    for k, name in names.items():
        m = cal[:, 2] == k
        if not m.any():
            continue
        p, y = cal[m, 0], cal[m, 1]
        summary[f"brier_{name}"] = float(np.mean((p - y) ** 2))
        summary[f"base_rate_{name}"] = float(y.mean())
        summary[f"brier_{name}_climatology"] = float(np.mean((y.mean() - y) ** 2))
        summary[f"n_cells_{name}"] = int(m.sum())
        bins = np.clip((p * 10).astype(int), 0, 9)
        for b in range(10):
            mb = bins == b
            if mb.any():
                rows.append(dict(region=name, bin=b, mean_pred=float(p[mb].mean()), freq=float(y[mb].mean()), n=int(mb.sum())))
    return summary, pd.DataFrame(rows)


def run(name, out: Path, seeds, model, overrides=None, workers=4, trace_seeds=()):
    from creeping.route_continuous import ContinuousRouteConfig, config_dict, replace, summarize

    seeds = list(seeds)
    overrides = overrides or {}
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    with mp.get_context("spawn").Pool(len(chunks)) as pool:
        parts = pool.map(_work, [(c, str(model), overrides, set(trace_seeds)) for c in chunks])
    df = pd.concat([p[0] for p in parts], ignore_index=True).sort_values("seed").reset_index(drop=True)
    cal = np.concatenate([p[1] for p in parts])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}_episodes.csv", index=False)
    for p in parts:
        for s, tr in p[2].items():
            tr.to_csv(out / f"{name}_trace_{s}.csv", index=False)
    full = df.assign(rms_accel=np.nan, social_crashes=np.nan)
    summary = summarize(full)
    committed = df[df.commit_step.notna()]
    summary.update(
        name=name, model=str(model), seeds=f"{seeds[0]}-{seeds[-1]}", overrides=overrides,
        commit_rate=float(len(committed) / max(len(df), 1)), mean_commit_t=float(committed.commit_t.mean()),
        mean_commit_speed=float(committed.commit_speed.mean()), mean_commit_vis_m=float(committed.commit_vis_m.mean()),
        mean_entry_speed=float(df.entry_speed.mean()),
        collision_partner_origins=df[df.collided].partner_origin.value_counts().to_dict(),
        collisions_partner_hidden_at_commit=int((df[df.collided].partner_detected_at_commit == 0).sum()),
        collisions_partner_seen_at_commit=int((df[df.collided].partner_detected_at_commit == 1).sum()),
        config=config_dict(replace(ContinuousRouteConfig(), **overrides)))
    if len(cal):
        b, table = brier_table(cal)
        summary.update(b)
        table.to_csv(out / f"{name}_calibration.csv", index=False)
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return df, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--trace-seeds", type=int, nargs="*", default=[])
    args = ap.parse_args()
    from creeping.route_continuous import parse_overrides

    _, s = run(args.name, args.out, range(args.seed_start, args.seed_start + args.episodes), args.model,
               parse_overrides(args.cfg), args.workers, args.trace_seeds)
    print(json.dumps({k: v for k, v in s.items() if k != "config"}, indent=2, default=str))


if __name__ == "__main__":
    main()
