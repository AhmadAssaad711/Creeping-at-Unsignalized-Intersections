"""Evaluate a continuous-acceleration policy (SB3 model) or the scripted teacher.

Dense left-turn benchmark (12 vehicles, spawn 0.5, 22 s) with every simulator fix on and no
safety shield (see creeping.route_continuous). Episodes run in parallel worker processes;
writes ``<out>/<name>_episodes.csv`` and ``<out>/<name>_summary.json``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import pandas as pd


def _work(job):
    seeds, model_path, teacher, cfg_overrides = job
    from creeping.route_continuous import ContinuousRouteConfig, evaluate, replace

    cfg = replace(ContinuousRouteConfig(), **cfg_overrides)
    policy = None
    if not teacher:
        from stable_baselines3 import PPO

        policy = PPO.load(model_path, device="cpu")
    return evaluate(cfg, seeds, policy=policy, teacher=teacher)


def run(name, out: Path, seeds, model=None, teacher=False, workers=4, cfg_overrides=None):
    from creeping.route_continuous import ContinuousRouteConfig, config_dict, replace, summarize

    seeds = list(seeds)
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    jobs = [(c, str(model) if model else None, teacher, cfg_overrides or {}) for c in chunks]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        frames = pool.map(_work, jobs)
    df = pd.concat(frames, ignore_index=True).sort_values("seed").reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}_episodes.csv", index=False)
    summary = summarize(df)
    summary.update(name=name, model=str(model) if model else "scripted_teacher", seeds=f"{seeds[0]}-{seeds[-1]}",
                   config=config_dict(replace(ContinuousRouteConfig(), **(cfg_overrides or {}))))
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return df, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-observe-acceleration", action="store_true")
    args = ap.parse_args()
    if not args.teacher and args.model is None:
        ap.error("give --model or --teacher")
    overrides = {"observe_acceleration": False} if args.no_observe_acceleration else {}
    _, summary = run(args.name, args.out, range(args.seed_start, args.seed_start + args.episodes), args.model,
                     args.teacher, args.workers, overrides)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2, default=str))


if __name__ == "__main__":
    main()
