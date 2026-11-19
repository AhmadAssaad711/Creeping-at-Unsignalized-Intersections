"""POMDP v1 full study driver (portable: paths relative to this file; Windows or Linux).

Main comparison: D vs E = PPO fine-tunes of the MDP checkpoint C1 seed 1 (``inputs/c1_seed1_final.zip``)
under the same corner occlusion; only E receives the belief grid. Two layouts:

- ``L1``: building setback 3 m, sensor range 60 m (the pilot layout; o1 is fully revealed by creeping
  before commitment, 48 m visible at the commitment pose);
- ``L2``: same building, sensor range 35 m for the actor observation only (23 m of o1 visible at the
  commitment pose, less than a priority car covers while the ego clears the CZ, so traffic beyond the
  visible part still matters at commitment). Reward, termination and teacher are unchanged.

Steps (each skips work already done, so it can be re-run after an interruption):

  python run_study.py train     [--layouts L1 L2] [--seeds 0 1 2] [--arms D E] [--jobs 4]
  python run_study.py select    [--workers 4]     # top 3 by validation -> 100-episode re-validation -> 250-episode test
  python run_study.py controls  [--workers 4]     # frozen C1 s1: A (MDP obs), B (clear, deployable), C (occluded) per layout
  python run_study.py summarize                   # tables + paired tests -> <out>/summary/
  python run_study.py plots                       # matched scenes and calibration -> <out>/summary/
  python run_study.py all       [--jobs 4]        # everything in order

Outputs go to ``--out`` (default: ``<repo parent>/agv-artifacts/pomdp_study``). See README.md.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CREEP = HERE.parents[1]                      # research/creeping
REPO = CREEP.parents[1]
INPUTS = HERE / "inputs"
INIT = INPUTS / "c1_seed1_final.zip"
PRIOR = INPUTS / "approach_model.npz"
DEFAULT_OUT = REPO.parent / "agv-artifacts" / "pomdp_study"

LAYOUTS = {"L1": dict(), "L2": dict(sensor_range=35.0)}
COMMON = dict(w_creep=1.0, obs_mode="deployable", occlusion=True, belief="grid")
ARMS = {"D": dict(visibility_features=True), "E": dict(visibility_features=True, belief_in_obs=True)}
TRAIN = dict(timesteps=100_000, n_envs=6, n_steps=512, eval_every=25_000, eval_episodes=20, eval_workers=3,
             critic_warmup_steps=15_360)
REVAL_SEEDS = list(range(410020, 410120))
TEST_SEEDS = list(range(201000, 201050)) + list(range(430000, 430200))
TRACE_SEEDS = list(range(201000, 201010))


def setup_env():
    paths = [str(CREEP / "src"), str(CREEP / "runners")]
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1", MPLBACKEND="Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")


def run_cfg(layout: str, arm: str) -> dict:
    return dict(COMMON, approach_model=str(PRIOR), **LAYOUTS[layout], **ARMS[arm])


def run_dir(out: Path, layout: str, arm: str, seed: int) -> Path:
    return out / "runs" / f"{layout}_{arm}_seed{seed}"


def cfg_args(cfg: dict) -> list[str]:
    args = []
    for k, v in cfg.items():
        args += ["--cfg", f"{k}={str(v).lower() if isinstance(v, bool) else v}"]
    return args


# ----------------------------------------------------------------------------- train

def train(out: Path, layouts, seeds, arms, jobs: int):
    todo = []
    for layout, seed, arm in itertools.product(layouts, seeds, arms):
        d = run_dir(out, layout, arm, seed)
        if (d / "final.zip").exists():
            print(f"skip {d.name} (final.zip exists)")
            continue
        cmd = [sys.executable, str(CREEP / "runners" / "run_continuous_ppo.py"), "--init", str(INIT), "--out", str(d),
               "--seed", str(seed)] + [x for k, v in TRAIN.items() for x in (f"--{k.replace('_', '-')}", str(v))] \
            + cfg_args(run_cfg(layout, arm))
        todo.append((d, cmd))
    running = []
    while todo or running:
        while todo and len(running) < jobs:
            d, cmd = todo.pop(0)
            d.parent.mkdir(parents=True, exist_ok=True)
            log = open(d.parent / f"{d.name}.log", "w")
            running.append((d, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(CREEP / "runners")), log))
            print(f"{time.strftime('%H:%M:%S')} start {d.name}", flush=True)
        for item in list(running):
            d, p, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                print(f"{time.strftime('%H:%M:%S')} {'done' if p.returncode == 0 else 'FAILED rc=%d' % p.returncode} {d.name}", flush=True)
        time.sleep(10)


# ----------------------------------------------------------------------------- select + test

def select_and_test(d: Path, cfg: dict, workers: int):
    import pandas as pd

    import run_pomdp_eval as E

    sel = d / "selection"
    if (sel / "test_summary.json").exists():
        print(f"skip {d.name} (tested)")
        return
    v = pd.read_csv(d / "validation.csv", dtype={"tag": str})
    if not (v.tag == "final").any():
        raise SystemExit(f"{d.name}: validation.csv has no final row (training unfinished?)")
    v = v[v.tag != "0"]
    top = v.assign(nc=-v.collision).sort_values(["success", "nc", "timesteps"], ascending=[False, False, True]).head(3)
    rows = []
    for _, r in top.iterrows():
        ck = d / ("final.zip" if r.tag == "final" else f"checkpoints/step_{r.tag}.zip")
        _, s = E.run(f"reval_{r.tag}", sel, REVAL_SEEDS, ck, cfg, workers)
        rows.append(dict(tag=r.tag, timesteps=int(r.timesteps), ckpt=str(ck), val20_success=r.success,
                         val20_collision=r.collision, success=s["success_rate"], collision=s["collided_rate"],
                         timeout=s["timeout_rate"], time_to_arrive=s["mean_time_to_arrive_s"]))
        pd.DataFrame(rows).to_csv(sel / "revalidation.csv", index=False)
    df = pd.DataFrame(rows)
    best = df.assign(nc=-df.collision).sort_values(["success", "nc", "timesteps"], ascending=[False, False, True]).iloc[0]
    (sel / "selected.json").write_text(json.dumps(best.drop("nc").to_dict(), indent=2, default=str))
    _, s = E.run("test", sel, TEST_SEEDS, Path(best.ckpt), cfg, workers, TRACE_SEEDS)
    print(f"TEST {d.name} {best.tag}: S {s['success_rate']:.3f} C {s['collided_rate']:.3f} T {s['timeout_rate']:.3f}", flush=True)


def select(out: Path, layouts, seeds, arms, workers: int):
    for layout, seed, arm in itertools.product(layouts, seeds, arms):
        d = run_dir(out, layout, arm, seed)
        if not (d / "final.zip").exists():
            print(f"skip {d.name} (not trained)")
            continue
        select_and_test(d, run_cfg(layout, arm), workers)


def controls(out: Path, layouts, workers: int):
    import run_pomdp_eval as E

    c = out / "controls"
    jobs = [("A_mdp", dict(w_creep=1.0))]
    for layout in layouts:
        jobs.append((f"{layout}_B_clear_deployable", dict(w_creep=1.0, obs_mode="deployable", belief="grid",
                                                          approach_model=str(PRIOR), **LAYOUTS[layout])))
        jobs.append((f"{layout}_C_occluded_frozen", dict(COMMON, approach_model=str(PRIOR), **LAYOUTS[layout])))
    for name, cfg in jobs:
        if (c / f"{name}_summary.json").exists():
            print(f"skip {name}")
            continue
        _, s = E.run(name, c, TEST_SEEDS, INIT, cfg, workers, TRACE_SEEDS)
        print(f"{name}: S {s['success_rate']:.3f} C {s['collided_rate']:.3f} T {s['timeout_rate']:.3f}", flush=True)


# ----------------------------------------------------------------------------- summarize

def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    """Exact two-sided McNemar on paired booleans; returns (only_a, only_b, p)."""
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return only_a, only_b, p


def summarize(out: Path, layouts, seeds):
    import pandas as pd

    s_dir = out / "summary"
    s_dir.mkdir(parents=True, exist_ok=True)
    rows, eps = [], {}

    def add(label, layout, arm, seed, folder: Path, name: str):
        f = folder / f"{name}_summary.json"
        if not f.exists():
            return
        sj = json.loads(f.read_text())
        ep = pd.read_csv(folder / f"{name}_episodes.csv").sort_values("seed").reset_index(drop=True)
        eps[(layout, arm, seed)] = ep
        n = len(ep)
        lo, hi = wilson(int(ep.collided.sum()), n)
        rows.append(dict(run=label, layout=layout, arm=arm, seed=seed, episodes=n,
                         success=sj["success_rate"], collision=sj["collided_rate"], collision_ci=f"[{lo:.3f}, {hi:.3f}]",
                         timeout=sj["timeout_rate"], time_to_arrive=sj["mean_time_to_arrive_s"],
                         creep_zone_speed=sj["mean_creep_zone_mean_speed"], stopped_s=sj["mean_ego_stopped_time_s"],
                         jerk=sj["mean_rms_jerk"], commit_t_median=float(ep.commit_t.median()),
                         commit_speed=sj["mean_commit_speed"], commit_vis_m=sj["mean_commit_vis_m"],
                         partner_hidden_at_commit=sj["collisions_partner_hidden_at_commit"],
                         partner_seen_at_commit=sj["collisions_partner_seen_at_commit"],
                         brier_occluded=sj.get("brier_occluded", math.nan),
                         brier_occluded_base_rate=sj.get("brier_occluded_climatology", math.nan)))

    c = out / "controls"
    add("A frozen, MDP observation", "-", "A", "-", c, "A_mdp")
    for layout in layouts:
        add(f"{layout} B frozen, clear, deployable", layout, "B", "-", c, f"{layout}_B_clear_deployable")
        add(f"{layout} C frozen, occluded", layout, "C", "-", c, f"{layout}_C_occluded_frozen")
        for arm, seed in itertools.product(ARMS, seeds):
            d = run_dir(out, layout, arm, seed) / "selection"
            add(f"{layout} {arm} seed {seed}", layout, arm, seed, d, "test")
    per_run = pd.DataFrame(rows)
    per_run.to_csv(s_dir / "per_run.csv", index=False)
    num = ["success", "collision", "timeout", "time_to_arrive", "creep_zone_speed", "stopped_s", "jerk",
           "commit_t_median", "commit_speed", "commit_vis_m", "brier_occluded"]
    trained = per_run[per_run.arm.isin(list(ARMS))]
    arm_means = trained.groupby(["layout", "arm"])[num].agg(["mean", "min", "max"]).round(4) if len(trained) else pd.DataFrame()
    arm_means.to_csv(s_dir / "arm_means.csv")

    tests = []
    for layout in layouts:
        pooled = {k: [0, 0] for k in ("collided", "timeout", "success")}
        for seed in seeds:
            if (layout, "D", seed) in eps and (layout, "E", seed) in eps:
                a, b = eps[(layout, "D", seed)], eps[(layout, "E", seed)]
                assert (a.seed.values == b.seed.values).all()
                for col in pooled:
                    oa, ob, p = mcnemar(a[col].astype(bool), b[col].astype(bool))
                    pooled[col][0] += oa
                    pooled[col][1] += ob
                    tests.append(dict(layout=layout, seed=seed, outcome=col, only_D=oa, only_E=ob, p_exact=round(p, 4)))
                both = a.success.astype(bool) & b.success.astype(bool)
                diff = (b.time_s - a.time_s)[both]
                tests.append(dict(layout=layout, seed=seed, outcome="time_to_arrive_E_minus_D_s",
                                  only_D=round(float(diff.mean()), 3), only_E=round(float(1.96 * diff.std() / math.sqrt(max(both.sum(), 1))), 3),
                                  p_exact=math.nan))
        for col, (oa, ob) in pooled.items():
            n, k = oa + ob, min(oa, ob)
            p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
            tests.append(dict(layout=layout, seed="pooled", outcome=col, only_D=oa, only_E=ob, p_exact=round(p, 4)))
    pd.DataFrame(tests).to_csv(s_dir / "paired_D_vs_E.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(per_run[["run", "success", "collision", "collision_ci", "timeout", "time_to_arrive", "creep_zone_speed",
                       "commit_t_median", "commit_vis_m", "partner_hidden_at_commit", "partner_seen_at_commit",
                       "brier_occluded"]].to_string(index=False))
        print(pd.DataFrame(tests).to_string(index=False))
    print(f"written: {s_dir}")


def plots(out: Path, layouts, seeds):
    import plot_pomdp_mechanism as M

    s_dir = out / "summary"
    s_dir.mkdir(parents=True, exist_ok=True)
    for layout in layouts:
        for seed in seeds:
            pol = {"C frozen": (INIT, dict(COMMON, approach_model=str(PRIOR), **LAYOUTS[layout]))}
            for arm in ARMS:
                sel = run_dir(out, layout, arm, seed) / "selection" / "selected.json"
                if sel.exists():
                    ck = json.loads(sel.read_text())["ckpt"]
                    pol[f"{arm} {'visibility' if arm == 'D' else 'visibility + belief'} (seed {seed})"] = (ck, run_cfg(layout, arm))
            if len(pol) == 1:
                continue
            for tag, (es, ev, car) in {"stopline": (97.5, 0.0, (40.0, 8.0)), "approach": (80.0, 5.0, (55.0, 8.0))}.items():
                M.plot_scenes(pol, s_dir / f"scenes_{layout}_seed{seed}_{tag}.png", es, ev, car, title=f"layout {layout}")
        items = {f"{layout} C frozen": (out / "controls" / f"{layout}_C_occluded_frozen_calibration.csv",
                                        out / "controls" / f"{layout}_C_occluded_frozen_summary.json")}
        for arm in ARMS:
            sel = run_dir(out, layout, arm, seeds[0]) / "selection"
            items[f"{layout} {arm} seed {seeds[0]}"] = (sel / "test_calibration.csv", sel / "test_summary.json")
        M.plot_calibration(items, s_dir / f"calibration_{layout}.png", title=f"Belief calibration, occluded cells, layout {layout}")
    print(f"written: {s_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["train", "select", "controls", "summarize", "plots", "all"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--layouts", nargs="+", default=list(LAYOUTS), choices=list(LAYOUTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--jobs", type=int, default=4, help="parallel trainings (each uses 6 env processes)")
    ap.add_argument("--workers", type=int, default=4, help="evaluation processes")
    ap.add_argument("--timesteps", type=int, default=TRAIN["timesteps"])
    ap.add_argument("--quick", action="store_true", help="smoke test: tiny budgets and seed lists (use a separate --out)")
    args = ap.parse_args()
    TRAIN["timesteps"] = args.timesteps
    if args.quick:
        TRAIN.update(timesteps=1024, n_envs=2, n_steps=256, eval_every=512, eval_episodes=2, eval_workers=1, critic_warmup_steps=512)
        REVAL_SEEDS[:] = REVAL_SEEDS[:2]
        TEST_SEEDS[:] = TEST_SEEDS[:4]
        TRACE_SEEDS[:] = TRACE_SEEDS[:1]
    setup_env()
    for f in (INIT, PRIOR):
        if not f.exists():
            raise SystemExit(f"missing input {f}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "study_config.json").write_text(json.dumps(dict(
        layouts={k: LAYOUTS[k] for k in args.layouts}, common=COMMON, arms=ARMS, train=TRAIN, init=str(INIT), prior=str(PRIOR),
        reval_seeds=f"{REVAL_SEEDS[0]}-{REVAL_SEEDS[-1]}", test_seeds="201000-201049 + 430000-430199",
        training_env_seeds="400000 + 1000 x seed", validation_seeds="410000-410019"), indent=2), encoding="utf-8")
    if args.step in ("train", "all"):
        train(args.out, args.layouts, args.seeds, args.arms, args.jobs)
    if args.step in ("select", "all"):
        select(args.out, args.layouts, args.seeds, args.arms, args.workers)
    if args.step in ("controls", "all"):
        controls(args.out, args.layouts, args.workers)
    if args.step in ("summarize", "all"):
        summarize(args.out, args.layouts, args.seeds)
    if args.step in ("plots", "all"):
        plots(args.out, args.layouts, args.seeds)


if __name__ == "__main__":
    main()
