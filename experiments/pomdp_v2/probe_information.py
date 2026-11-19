"""POMDP v2, step 1: does an information-structure variant make the observation HISTORY matter?

Background (v1 negative result, report section 12): with a static corner building, perfect detection and
stationary traffic, nothing seen is ever hidden again and the belief over hidden cells stays at the
base rate, so a belief adds nothing to the current observation. This probe measures, before any training,
whether variants A-D change that. No policy is trained; the frozen MDP checkpoint C1 s1 drives under
each variant's actor observation (like control C), so all variants see the same kind of driving.

Variants (config options in route_continuous / pomdp, all observation-side except A):
  v1   : building only (reference)
  A    : traffic level drawn per episode, hidden from the actor (density_levels)
  B    : parked van on o1's near shoulder (parked_van_d)
  C    : other vehicles block line of sight (vehicle_occlusion)
  D    : each visible vehicle detected with probability p_detect per step

Target event Y(t): some vehicle on approach o1 within 40 m of the CZ (it can reach the CZ while the ego
crosses) is NOT detected by the actor at step t.

Two predictors of Y, logistic regression, cross-fitted over episodes (even / odd seeds):
  memoryless: current observation only: visible length, number of o1 detections, nearest detected o1
              distance, number of vehicles detected anywhere (a density cue), ego position and speed;
  history   : the same + features of the past: count and nearest predicted distance of o1 vehicles
              detected earlier but not now (constant-speed extrapolation from their last detection), and
              distinct vehicles seen so far per second (density estimate).
Evaluated on the steps in the 3 s before (and including) commitment.

PRE-REGISTERED PASS CRITERIA (fixed 2026-11-19 before running):
  P1 relevance : at the commitment step, Y = 1 in >= 5 % of episodes;
  P2 memory    : Brier skill of history over memoryless, 1 - B_hist / B_memless, >= 0.10 with the 95 %
                 episode-bootstrap CI above 0.
  A variant passes if P1 and P2 hold. Reported regardless: P(Y at commitment and the car was detected
  earlier) ("hidden-known"), collisions and whether their partner was detected at commitment.

  python probe_information.py run  [--variants v1_L1 A_L2 ...] [--episodes 150] [--workers 4]
  python probe_information.py score
Seeds: design partition 450000+. Outputs: <out>/probe/ (default ~/agv-artifacts/pomdp_v2/probe).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CREEP = HERE.parents[1]
V1 = CREEP / "experiments" / "pomdp_v1"
for p in (str(CREEP / "src"), str(CREEP / "runners")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["PYTHONPATH"] = os.pathsep.join([str(CREEP / "src"), str(CREEP / "runners"), os.environ.get("PYTHONPATH", "")])
os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1", MPLBACKEND="Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

INIT = V1 / "inputs" / "c1_seed1_final.zip"
PRIOR = V1 / "inputs" / "approach_model.npz"
BASE = dict(w_creep=1.0, obs_mode="deployable", occlusion=True, belief="grid", approach_model=str(PRIOR))
L2 = dict(sensor_range=35.0)
DENSITY = "4:0.15,12:0.5,20:0.85"
VARIANTS = {
    "v1_L1": dict(),
    "v1_L2": dict(L2),
    "A_L1": dict(density_levels=DENSITY),
    "A_L2": dict(L2, density_levels=DENSITY),
    "B20_L1": dict(parked_van_d=20.0),
    "B35_L1": dict(parked_van_d=35.0),
    "B8_L1": dict(parked_van_d=8.0),       # added 2026-11-19 after B20 failed P1: van close to the corner
    "B12_L1": dict(parked_van_d=12.0),
    "C_L1": dict(vehicle_occlusion=True),
    "C_L2": dict(L2, vehicle_occlusion=True),
    "D_L1": dict(p_detect=0.7),
    "D2_L1": dict(p_detect=0.7, miss_persistence=0.9),   # added 2026-11-19: bursty dropouts, mean burst 10 steps (2 s)
}
SEED0 = 450000
NEAR = 40.0
WINDOW_S = 3.0
DEFAULT_OUT = Path.home() / "agv-artifacts" / "pomdp_v2" / "probe"


def _work(job):
    seeds, overrides = job
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **overrides)
    env = make_continuous_env(cfg)
    policy = PPO.load(str(INIT), device="cpu")
    w = env
    while not hasattr(w, "_pomdp"):
        w = w.env
    st = w._pomdp
    rows, eps = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        seen_all: set = set()
        track: dict = {}          # o1 vehicle id -> (t_last, d_last, v_last)
        done, step, commit_step, commit_det = False, 0, None, set()
        snap = []
        while not done:
            last = st.last
            t = step / cfg.policy_frequency
            ego = u.vehicle
            det = last.get("detected_ids", set())
            seen_all |= det
            truth = []
            for v in u.road.vehicles:
                if v is ego:
                    continue
                d = P.approach_coordinate(cz, v.position, v.lane_index)
                if d is not None:
                    truth.append((id(v), d, float(v.speed)))
            dets_o1 = last.get("detections", [])
            # history: o1 vehicles detected before but not now, extrapolated at constant speed
            for vid, d, sp in truth:
                if vid in det:
                    track[vid] = (t, d, sp)
            pred = [tr[1] - tr[2] * (t - tr[0]) for vid, tr in track.items() if vid not in det]
            pred = [p for p in pred if p > -5.0]
            y_cars = [(vid, d) for vid, d, _ in truth if d < NEAR and vid not in det]
            s_now = last.get("s_route", math.nan)
            committed = bool(last.get("committed", False))
            if commit_step is None and (committed or last.get("in_cz", False)):
                commit_step = step
                commit_det = set(det)
            rows.append(dict(
                seed=int(seed), step=step, t=t, s=s_now, v=float(ego.speed), in_cz=bool(last.get("in_cz", False)),
                level=st.density_level if st.density_level is not None else -1,
                y=int(bool(y_cars)), y_known=int(any(vid in track for vid, _ in y_cars)),
                y_in_view=int(any(vid in last.get("in_view_ids", set()) for vid, _ in y_cars)),
                vis_m=last.get("vis_contiguous_m", math.nan), n_det_o1=len(dets_o1),
                near_det=min([d for d, _ in dets_o1], default=105.0), n_det_all=len(det),
                h_n_pred_near=sum(1 for p in pred if p < NEAR), h_min_pred=min(pred + [105.0]),
                h_seen_rate=len(seen_all) / max(t, 1.0), h_seen_all=len(seen_all)))
            near = sorted(((float(np.linalg.norm(v.position - ego.position)), v) for v in u.road.vehicles if v is not ego),
                          key=lambda x: x[0])[:4]
            snap = [v for _, v in near]
            a, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            step += 1
        partner_det = math.nan
        if info.get("crashed"):
            alive = {id(v) for v in u.road.vehicles}
            gone = [v for v in snap if id(v) not in alive or v.crashed] or snap
            if gone:
                partner_det = float(id(gone[0]) in commit_det) if commit_step is not None else math.nan
        eps.append(dict(seed=int(seed), commit_step=commit_step if commit_step is not None else -1,
                        level=st.density_level if st.density_level is not None else -1,
                        success=bool(info["arrived"] and not info["crashed"]), collided=bool(info["crashed"]),
                        timeout=bool(info["timeout"]), partner_detected_at_commit=partner_det))
    env.close()
    return pd.DataFrame(rows), pd.DataFrame(eps)


def run(out: Path, variants, episodes: int, workers: int):
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(SEED0, SEED0 + episodes))
    for name in variants:
        if (out / f"{name}_episodes.csv").exists():
            print("skip", name, flush=True)
            continue
        cfg = dict(BASE, **VARIANTS[name])
        chunks = [seeds[i::workers] for i in range(workers)]
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_work, [(c, cfg) for c in chunks])
        st = pd.concat([p[0] for p in parts]).sort_values(["seed", "step"])
        ep = pd.concat([p[1] for p in parts]).sort_values("seed")
        st.to_csv(out / f"{name}_steps.csv.gz", index=False, compression="gzip")
        ep.to_csv(out / f"{name}_episodes.csv", index=False)
        (out / f"{name}_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"{name}: {len(ep)} episodes, S {ep.success.mean():.3f} C {ep.collided.mean():.3f} T {ep.timeout.mean():.3f}", flush=True)


# ----------------------------------------------------------------------------- scoring

MEMLESS = ["vis_m", "n_det_o1", "near_det", "n_det_all", "s", "v"]
HISTORY = MEMLESS + ["h_n_pred_near", "h_min_pred", "h_seen_rate", "h_seen_all"]


def _fit_logistic(X, y, l2=1e-2):
    from scipy.optimize import minimize

    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]

    def f(w):
        z = Z @ w
        ll = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum(w[1:] ** 2)
        g = Z.T @ (1 / (1 + np.exp(-z)) - y) + l2 * np.r_[0, w[1:]]
        return ll, g

    w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda Xn: 1 / (1 + np.exp(-(np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w)))


def window(st: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    c = ep.set_index("seed").commit_step
    st = st[st.seed.isin(c[c >= 0].index)].copy()
    st["k"] = st.seed.map(c)
    return st[(st.step <= st.k) & (st.step >= st.k - int(WINDOW_S * 5))]


def skill(d: pd.DataFrame, n_boot: int = 1000, rng=np.random.default_rng(0)):
    d = d.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = d.y.to_numpy().astype(float)
    if y.min() == y.max():
        return dict(brier_memless=np.nan, brier_hist=np.nan, skill=np.nan, ci_lo=np.nan, ci_hi=np.nan)
    p_m, p_h = np.zeros(len(d)), np.zeros(len(d))
    fold = (d.seed.to_numpy() % 2).astype(int)
    for k in (0, 1):
        tr, te = fold != k, fold == k
        if y[tr].min() == y[tr].max():
            p_m[te] = p_h[te] = y[tr].mean()
            continue
        p_m[te] = _fit_logistic(d.loc[tr, MEMLESS].to_numpy(float), y[tr])(d.loc[te, MEMLESS].to_numpy(float))
        p_h[te] = _fit_logistic(d.loc[tr, HISTORY].to_numpy(float), y[tr])(d.loc[te, HISTORY].to_numpy(float))
    em, eh = (p_m - y) ** 2, (p_h - y) ** 2
    seeds = d.seed.to_numpy()
    useeds = np.unique(seeds)
    idx = {s: np.nonzero(seeds == s)[0] for s in useeds}
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[s] for s in rng.choice(useeds, len(useeds))])
        boots.append(1 - eh[pick].mean() / max(em[pick].mean(), 1e-12))
    return dict(brier_memless=em.mean(), brier_hist=eh.mean(), skill=1 - eh.mean() / max(em.mean(), 1e-12),
                ci_lo=float(np.quantile(boots, 0.025)), ci_hi=float(np.quantile(boots, 0.975)))


def score(out: Path):
    rows = []
    for f in sorted(out.glob("*_episodes.csv")):
        name = f.name.replace("_episodes.csv", "")
        ep = pd.read_csv(f)
        st = pd.read_csv(out / f"{name}_steps.csv.gz")
        at = st.merge(ep[["seed", "commit_step"]], on="seed")
        at = at[at.step == at.commit_step]
        w = window(st, ep)
        sk = skill(w)
        col = ep[ep.collided]
        r = dict(variant=name, episodes=len(ep), success=ep.success.mean(), collision=ep.collided.mean(),
                 timeout=ep.timeout.mean(), P1_y_at_commit=at.y.mean(), y_known_at_commit=at.y_known.mean(),
                 y_in_view_missed_at_commit=at.y_in_view.mean(), window_steps=len(w), window_y_rate=w.y.mean(),
                 collisions=len(col), partner_undetected_at_commit=int((col.partner_detected_at_commit == 0).sum()), **sk)
        r["PASS"] = bool(r["P1_y_at_commit"] >= 0.05 and sk["skill"] >= 0.10 and sk["ci_lo"] > 0)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "probe_scores.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(t.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["run", "score"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.step == "run":
        run(args.out, args.variants, args.episodes, args.workers)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
