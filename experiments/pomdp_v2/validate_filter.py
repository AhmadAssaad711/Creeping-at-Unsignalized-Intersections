"""POMDP v2, step 2: does the belief filter predict the target event better than the current observation?

Only variants that passed the step-1 probe enter (probe_scores.csv: D_L1 only). The same frozen policy
(C1 s1) drives the same seeds as the probe, so the trajectories, detections and Y(t) are identical to the
probe's (checked: the per-step Y column must match the probe's exactly). Belief filters run passively on
the actor's detections and per-cell visible fractions; none of them is seen by the policy.

Filters (all grid beliefs with the fitted approach prior):
  bayes_pd0.7 : missed-detection likelihood with the true detection probability (primary);
  bayes_pd0.5, bayes_pd0.9 : misspecified detection probability (robustness);
  v1          : the v1 update (ideal sensing; a visible cell without a detection is empty): negative control.
Prediction of Y(t) from a filter: P(an undetected car with d < 40 m) = 1 - prod over cells c with
centre d < 40 m and no detection at t of (1 - q_c), q_c the cell's occupancy probability.

PRE-REGISTERED CRITERION (fixed 2026-11-19 before running, same as P2):
  F1: Brier skill of bayes_pd0.7 (raw, uncalibrated) over the cross-fitted memoryless logistic, on the
      probe's window (3 s up to commitment), >= 0.10 with the 95 % episode-bootstrap CI above 0.
Reported regardless: the same skill for every filter, raw and recalibrated (cross-fitted logistic on the
memoryless features + logit of the filter), and the probe's history logistic for comparison.

  python validate_filter.py run   [--variant D_L1] [--episodes 100] [--workers 6]
  python validate_filter.py score [--variant D_L1]
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_information as PI  # noqa: E402  (sets sys.path / env for the workers)

NEAR = PI.NEAR
FILTERS = {"bayes_pd0.7": ("bayes", 0.7), "bayes_pd0.5": ("bayes", 0.5), "bayes_pd0.9": ("bayes", 0.9), "v1": ("v1", 1.0)}
DEFAULT_OUT = PI.DEFAULT_OUT.parent / "filter"


def p_undetected_near(belief, dets) -> float:
    from creeping import pomdp as P

    occ = np.clip(belief.p.sum(axis=1), 0.0, 1.0)
    d = (np.arange(P.N_CELLS) + 0.5) * P.CELL_M
    mask = d < NEAR
    for dd, _ in dets:
        mask[P.cell_of(dd)] = False
    return float(1.0 - np.prod(1.0 - occ[mask]))


def _work(job):
    seeds, overrides = job
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **overrides)
    env = make_continuous_env(cfg)
    policy = PPO.load(str(PI.INIT), device="cpu")
    w = env
    while not hasattr(w, "_pomdp"):
        w = w.env
    st = w._pomdp
    model = P.load_model(cfg)
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        u = env.unwrapped
        cz = P.compute_conflict_zone(env)
        filters = {k: P.ApproachBelief(model, "grid", filter=f, p_detect=pd) for k, (f, pd) in FILTERS.items()}
        done, step = False, 0
        while not done:
            last = st.last
            det = last.get("detected_ids", set())
            dets, frac = last.get("detections", []), last.get("cell_visible")
            truth = [(id(v), P.approach_coordinate(cz, v.position, v.lane_index)) for v in u.road.vehicles if v is not u.vehicle]
            y = int(any(d is not None and d < NEAR and vid not in det for vid, d in truth))
            r = dict(seed=int(seed), step=step, y=y)
            for k, b in filters.items():
                b.step(dets, frac)
                r[k] = p_undetected_near(b, dets)
            rows.append(r)
            a, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            step += 1
    env.close()
    return pd.DataFrame(rows)


def run(out: Path, variant: str, episodes: int, workers: int):
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(PI.SEED0, PI.SEED0 + episodes))
    cfg = dict(PI.BASE, **PI.VARIANTS[variant])
    chunks = [seeds[i::workers] for i in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_work, [(c, cfg) for c in chunks])
    st = pd.concat(parts).sort_values(["seed", "step"])
    st.to_csv(out / f"{variant}_filters.csv.gz", index=False, compression="gzip")
    print(f"{variant}: {st.seed.nunique()} episodes, {len(st)} steps", flush=True)


def _skill(e_ref, e_new, seeds, n_boot=1000, rng=None):
    rng = rng or np.random.default_rng(0)
    us = np.unique(seeds)
    idx = {s: np.nonzero(seeds == s)[0] for s in us}
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[s] for s in rng.choice(us, len(us))])
        boots.append(1 - e_new[pick].mean() / max(e_ref[pick].mean(), 1e-12))
    return 1 - e_new.mean() / max(e_ref.mean(), 1e-12), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def score(out: Path, probe: Path, variant: str):
    st = pd.read_csv(probe / f"{variant}_steps.csv.gz")
    ep = pd.read_csv(probe / f"{variant}_episodes.csv")
    fl = pd.read_csv(out / f"{variant}_filters.csv.gz")
    m = st.merge(fl, on=["seed", "step"], suffixes=("", "_f"), how="left")
    n_bad = int((m.y != m.y_f).sum() + m.y_f.isna().sum())
    print(f"replay check: {len(m)} probe steps, {n_bad} mismatches in Y", flush=True)
    assert n_bad == 0, "replay differs from the probe: trajectories are not identical"
    w = PI.window(m, ep).replace([np.inf, -np.inf], np.nan)
    w[PI.HISTORY] = w[PI.HISTORY].fillna(0.0)
    y = w.y.to_numpy(float)
    fold = (w.seed.to_numpy() % 2).astype(int)
    seeds = w.seed.to_numpy()

    def crossfit(cols, extra=None):
        p = np.zeros(len(w))
        X = w[cols].to_numpy(float)
        if extra is not None:
            X = np.c_[X, extra]
        for k in (0, 1):
            tr, te = fold != k, fold == k
            p[te] = PI._fit_logistic(X[tr], y[tr])(X[te])
        return p

    e_mem = (crossfit(PI.MEMLESS) - y) ** 2
    rows = [dict(predictor="memoryless logistic", brier=e_mem.mean(), skill=0.0, ci_lo=np.nan, ci_hi=np.nan)]
    e = (crossfit(PI.HISTORY) - y) ** 2
    rows.append(dict(predictor="history logistic (probe)", brier=e.mean(), **dict(zip(("skill", "ci_lo", "ci_hi"), _skill(e_mem, e, seeds)))))
    for k in FILTERS:
        pf = np.clip(w[k].to_numpy(float), 1e-4, 1 - 1e-4)
        e = (pf - y) ** 2
        rows.append(dict(predictor=f"{k} raw", brier=e.mean(), **dict(zip(("skill", "ci_lo", "ci_hi"), _skill(e_mem, e, seeds)))))
        e = (crossfit(PI.MEMLESS, np.log(pf / (1 - pf))) - y) ** 2
        rows.append(dict(predictor=f"{k} recalibrated", brier=e.mean(), **dict(zip(("skill", "ci_lo", "ci_hi"), _skill(e_mem, e, seeds)))))
    t = pd.DataFrame(rows)
    prim = t[t.predictor == "bayes_pd0.7 raw"].iloc[0]
    t["F1_PASS"] = ""
    t.loc[t.predictor == "bayes_pd0.7 raw", "F1_PASS"] = str(bool(prim.skill >= 0.10 and prim.ci_lo > 0))
    t.to_csv(out / f"{variant}_filter_scores.csv", index=False)
    print(f"window: {len(w)} steps, {w.seed.nunique()} episodes, Y rate {y.mean():.3f}")
    print(t.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["run", "score"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--probe", type=Path, default=PI.DEFAULT_OUT)
    ap.add_argument("--variant", default="D_L1")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.step == "run":
        run(args.out, args.variant, args.episodes, args.workers)
    else:
        score(args.out, args.probe, args.variant)


if __name__ == "__main__":
    main()
