"""POMDP v2, step 3: train D / Dm / E under the variant that passed steps 1-2 (D_L1: p_detect 0.7, L1).

Arms (all fine-tunes of C1 s1 final with the v1 study's budget and protocol, run_study.TRAIN; same
reward, occlusion, sensor and detection noise; they differ only in what is appended to the observation):
  D  : visibility features (memoryless, as in v1);
  Dm : D + per-cell detections of the 4 previous steps (memory_frames=4, 84 values; raw history);
  E  : D + 3 belief summaries from the Bayesian missed-detection filter (belief_filter="bayes"):
       commit risk, P(undetected car d < 40 m), P(undetected car 40-80 m).
  E_tok  : D + track tokens, Bayesian existence (track_tokens="bayes"): the belief as vehicle tokens, read by
           the pretrained attention (added after the zero-shot pilot, report section 3.4);
  Dm_tok : D + track tokens held 4 steps (track_tokens="hold"): memory in token form.
  F      : the full observation architecture (report section 3.10): D + conflict-zone features (cz_features)
           + phantom vehicle at the visible end of o1 (phantom_vehicle) + Bayesian track tokens.
Selection and test exactly as v1 (run_study.select_and_test: top 3 of the 20-episode validations ->
100-episode re-validation 410020-410119 -> 250-episode test 201000-201049 + 430000-430199).

PRE-REGISTERED SUCCESS CRITERIA (report section 3.3, fixed before training):
  usage   : for each E seed, one-step dose-response of the action to P(undetected car d < 40 m), set to
            0, 0.25, 0.5, 0.75, 1 on the states of the 3 s before commitment (usage seeds 490000-490049);
            slope (action units per unit probability) < 0, 95 % episode-bootstrap CI below 0.
  benefit : E vs D and E vs Dm on the paired test episodes, exact McNemar per seed and pooled over
            seeds, on collisions (two-sided, alpha 0.05); time to arrive on jointly successful episodes.
TOKEN ARMS (pre-registered 2026-11-19, before training them; report section 3.5):
  usage   : each selected E_tok / Dm_tok checkpoint is re-tested on the same test seeds with the tokens
            removed (track_tokens=""); usage = more collisions without tokens, pooled exact McNemar.
  benefit : E_tok vs D (primary), Dm_tok vs D, E_tok vs Dm_tok, E_tok vs E; pooled exact McNemar on collisions.
STEP 5, BUDGET (pre-registered 2026-11-21, before training; report section 3.13): D300 / F300 = D / F
  with 300k fine-tuning steps instead of 100k, otherwise identical.
  primary   : D300 vs F300, pooled exact McNemar on collisions (two-sided, alpha 0.05).
  secondary : D vs D300 and F vs F300 (budget effect), Holm over the two.

  python run_training.py train    [--seeds 0 1 2] [--arms D Dm E] [--jobs 3]
  python run_training.py select   [--workers 3]
  python run_training.py control  [--workers 3]   # frozen C1 s1 under the same observation (test seeds)
  python run_training.py usage    [--workers 3]
  python run_training.py ablate   [--workers 3]   # token arms re-tested without tokens
  python run_training.py summarize
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "pomdp_v1"
sys.path.insert(0, str(V1))
import run_study as RS  # noqa: E402

RS.setup_env()
DEFAULT_OUT = Path.home() / "agv-artifacts" / "pomdp_v2" / "study_D"
VARIANT = dict(p_detect=0.7)
ARMS = {
    "D": dict(visibility_features=True),
    "Dm": dict(visibility_features=True, memory_frames=4),
    "E": dict(visibility_features=True, belief_filter="bayes", belief_summary_in_obs=True),
    "E_tok": dict(visibility_features=True, track_tokens="bayes"),
    "Dm_tok": dict(visibility_features=True, track_tokens="hold", track_hold_steps=4),
    "F": dict(visibility_features=True, cz_features=True, phantom_vehicle=True, track_tokens="bayes"),
}
# Step 5 (report section 3.13): the same observations as D and F with 3x the fine-tuning budget.
ARMS["D300"] = dict(ARMS["D"])
ARMS["F300"] = dict(ARMS["F"])
BUDGET = {"D300": dict(timesteps=300_000), "F300": dict(timesteps=300_000)}   # overrides of RS.TRAIN
# Section 3.16: does the budget trend continue? F at 600k.
ARMS["F600"] = dict(ARMS["F"])
BUDGET["F600"] = dict(timesteps=600_000)  # stopped 2026-11-22 22:00 after ~45 min (no checkpoint past step 0); superseded by 3.17/3.18
# Section 3.17: reward under the POMDP. F observation; creeping-BC start (300k) or scratch (500k, lr 3e-4,
# no critic warm-up, as C4/C5); base reward (w_creep 0) against base + creeping (w_creep 1).
BC_INIT = Path.home() / "agv-artifacts" / "continuous" / "bc" / "bc_policy.zip"
INIT_OF = {}
for _r, _w in (("creep", 1.0), ("base", 0.0)):
    ARMS[f"FBC_{_r}"] = dict(ARMS["F"], w_creep=_w)
    BUDGET[f"FBC_{_r}"] = dict(timesteps=300_000)
    INIT_OF[f"FBC_{_r}"] = BC_INIT
    ARMS[f"FS_{_r}"] = dict(ARMS["F"], w_creep=_w)
    BUDGET[f"FS_{_r}"] = dict(timesteps=500_000, lr_start=3e-4, critic_warmup_steps=0)
    INIT_OF[f"FS_{_r}"] = None
# Section 3.20 (the focus): creeping reward x occlusion, from scratch. Plain static occlusion (corner building)
# with perfect detection (p_detect 1): a vehicle that comes into view stays in view. Observation: vehicles in
# view + visibility features. Control: the same with the building removed. Budget as the scratch arms of 3.17.
for _o, _occ in (("OC", True), ("NO", False)):
    for _r, _w in (("creep", 1.0), ("base", 0.0)):
        ARMS[f"{_o}_{_r}"] = dict(visibility_features=True, p_detect=1.0, occlusion=_occ, w_creep=_w)
        BUDGET[f"{_o}_{_r}"] = dict(timesteps=500_000, lr_start=3e-4, critic_warmup_steps=0)
        INIT_OF[f"{_o}_{_r}"] = None
# 3.20 stopped 2026-11-24 (OC arms: NPCs saw the ego through the building, report 3.21b). Section 3.23: the same
# 2x2 with realistic occlusion: OCM = OC + mutual_occlusion + 1.5 s NPC reaction. The NO arms are reused as they
# are (both options are inert without the building).
for _r in ("creep", "base"):
    ARMS[f"OCM_{_r}"] = dict(ARMS[f"OC_{_r}"], mutual_occlusion=True, npc_reaction_time=1.5)
    BUDGET[f"OCM_{_r}"] = dict(BUDGET[f"OC_{_r}"])
    INIT_OF[f"OCM_{_r}"] = None
# Section 3.24 (pre-registered 2026-11-28): creeping-term ablation under mutual occlusion. OCM_creep with one term
# removed; everything else (observation, scratch start, budget, seeds 0-4) as OCM_creep.
for _k, _off in (("K1", dict(creep_band_bonus=0.0)), ("K2", dict(creep_fast_penalty=0.0)),
                 ("K3", dict(creep_idle_penalty=0.0)), ("K4", dict(creep_conflict_bonus=0.0, creep_conflict_penalty=0.0))):
    ARMS[f"OCM_{_k}"] = dict(ARMS["OCM_creep"], **_off)
    BUDGET[f"OCM_{_k}"] = dict(BUDGET["OCM_creep"])
    INIT_OF[f"OCM_{_k}"] = None
# Section 3.26 (pre-registered 2026-11-29): keep-one-term ablation. OCM_creep with only one creeping term kept.
_TERMS = dict(band=dict(creep_band_bonus=0.0), fast=dict(creep_fast_penalty=0.0), idle=dict(creep_idle_penalty=0.0),
              ttc=dict(creep_conflict_bonus=0.0, creep_conflict_penalty=0.0))
for _l, _keep in (("L1", "band"), ("L2", "fast"), ("L3", "idle"), ("L4", "ttc")):
    _off = {k: v for t, d in _TERMS.items() if t != _keep for k, v in d.items()}
    ARMS[f"OCM_{_l}"] = dict(ARMS["OCM_creep"], **_off)
    BUDGET[f"OCM_{_l}"] = dict(BUDGET["OCM_creep"])
    INIT_OF[f"OCM_{_l}"] = None
TOKEN_ARMS = ("E_tok", "Dm_tok")
# usage tests: the selected checkpoint re-tested on the test seeds with one component removed
ABLATE = {"E_tok": [("test_notok", dict(track_tokens=""))], "Dm_tok": [("test_notok", dict(track_tokens=""))],
          "F": [("test_notok", dict(track_tokens="")), ("test_nophantom", dict(phantom_vehicle=False))]}
ABLATE["F300"] = list(ABLATE["F"])     # follow-up to step 5 (3.13): what F300's lower collision rate comes from
USAGE_SEEDS = list(range(490000, 490050))
DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)
WINDOW_STEPS = 15                       # 3 s at 5 Hz, as in the probe


def run_cfg(arm: str) -> dict:
    return dict(RS.COMMON, approach_model=str(RS.PRIOR), **{**VARIANT, **ARMS[arm]})   # an arm may override the variant


def run_dir(out: Path, arm: str, seed: int) -> Path:
    return out / "runs" / f"{arm}_seed{seed}"


def train(out: Path, seeds, arms, jobs: int):
    todo = []
    for seed, arm in itertools.product(seeds, arms):          # seed-major: every arm of seed 0 first
        d = run_dir(out, arm, seed)
        if (d / "final.zip").exists():
            print(f"skip {d.name} (final.zip exists)")
            continue
        init = INIT_OF.get(arm, RS.INIT)
        cmd = [sys.executable, str(RS.CREEP / "runners" / "run_continuous_ppo.py")] + (["--init", str(init)] if init else [])             + ["--out", str(d), "--seed", str(seed)] + [x for k, v in dict(RS.TRAIN, **BUDGET.get(arm, {})).items() for x in (f"--{k.replace('_', '-')}", str(v))] \
            + RS.cfg_args(run_cfg(arm)) + ["--resume"]   # continues an interrupted run from its last checkpoint
        todo.append((d, cmd))
    running = []
    while todo or running:
        while todo and len(running) < jobs:
            d, cmd = todo.pop(0)
            d.parent.mkdir(parents=True, exist_ok=True)
            log = open(d.parent / f"{d.name}.log", "a")
            running.append((d, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(RS.CREEP / "runners")), log))
            print(f"{time.strftime('%H:%M:%S')} start {d.name}", flush=True)
        for item in list(running):
            d, p, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                print(f"{time.strftime('%H:%M:%S')} {'done' if p.returncode == 0 else 'FAILED rc=%d' % p.returncode} {d.name}", flush=True)
        time.sleep(10)


def select(out: Path, seeds, arms, workers: int):
    for seed, arm in itertools.product(seeds, arms):
        d = run_dir(out, arm, seed)
        if not (d / "final.zip").exists():
            print(f"skip {d.name} (not trained)")
            continue
        RS.select_and_test(d, run_cfg(arm), workers)


def control(out: Path, workers: int):
    import run_pomdp_eval as E

    c = out / "controls"
    if (c / "C_frozen_summary.json").exists():
        print("skip control")
        return
    # Same sensor/detection as D but without the appended visibility features: the frozen MDP policy
    # has a 203-wide input (as in pomdp_v1's C_occluded_frozen control).
    cfg = dict(run_cfg("D"), visibility_features=False)
    _, s = E.run("C_frozen", c, RS.TEST_SEEDS, RS.INIT, cfg, workers, RS.TRACE_SEEDS)
    print(f"C_frozen: S {s['success_rate']:.3f} C {s['collided_rate']:.3f} T {s['timeout_rate']:.3f}", flush=True)


def ablate(out: Path, seeds, workers: int):
    """Usage test of the token arms: the selected checkpoint on the test seeds with the tokens removed."""
    import run_pomdp_eval as E

    for arm, seed in itertools.product(ABLATE, seeds):
        d = run_dir(out, arm, seed)
        sel = d / "selection" / "selected.json"
        if not sel.exists():
            print(f"skip {d.name} (not selected)")
            continue
        for name, over in ABLATE[arm]:
            if (d / "selection" / f"{name}_summary.json").exists():
                continue
            cfg = dict(run_cfg(arm), **over)
            _, s = E.run(name, d / "selection", RS.TEST_SEEDS, json.loads(sel.read_text())["ckpt"], cfg, workers)
            print(f"{d.name} {name}: S {s['success_rate']:.3f} C {s['collided_rate']:.3f} T {s['timeout_rate']:.3f}", flush=True)


# ----------------------------------------------------------------------------- usage (E only)

def _usage_work(job):
    seeds, ckpt, cfg_over = job
    import numpy as np
    from stable_baselines3 import PPO

    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **cfg_over)
    env = make_continuous_env(cfg)
    model = PPO.load(str(ckpt), device="cpu")
    w = env
    while not hasattr(w, "_pomdp"):
        w = w.env
    st = w._pomdp
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        done, step, hist = False, 0, []
        commit = None
        while not done:
            if commit is None and (st.last.get("committed") or st.last.get("in_cz")):
                commit = step
            if commit is None:
                batch = np.repeat(obs[None], len(DOSES), axis=0)
                batch[:, -2] = DOSES                               # summary[1] = P(undetected car d < 40 m)
                acts, _ = model.predict(batch, deterministic=True)
                hist.append((step, float(obs[-2]), acts[:, 0].astype(float)))
            a, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
            step += 1
        k = commit if commit is not None else step
        for s, p_now, acts in hist:
            if s >= k - WINDOW_STEPS:
                rows.append(dict(seed=int(seed), step=s, p_now=p_now, **{f"a_{x}": v for x, v in zip(DOSES, acts)}))
    env.close()
    return rows


def usage(out: Path, seeds, workers: int):
    import numpy as np
    import pandas as pd

    res = []
    for seed in seeds:
        d = run_dir(out, "E", seed)
        sel = d / "selection" / "selected.json"
        if not sel.exists():
            print(f"skip E seed {seed} (not selected)")
            continue
        ckpt = json.loads(sel.read_text())["ckpt"]
        f = out / "usage" / f"E_seed{seed}_dose.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            chunks = [USAGE_SEEDS[i::workers] for i in range(workers)]
            with mp.get_context("spawn").Pool(workers) as pool:
                parts = pool.map(_usage_work, [(c, ckpt, run_cfg("E")) for c in chunks])
            pd.DataFrame([r for p in parts for r in p]).to_csv(f, index=False)
        t = pd.read_csv(f)
        A = t[[f"a_{x}" for x in DOSES]].to_numpy()
        x = np.asarray(DOSES) - np.mean(DOSES)
        slope = (A - A.mean(1, keepdims=True)) @ x / (x @ x)        # per state, action units per unit probability
        eps = t.seed.to_numpy()
        us = np.unique(eps)
        idx = {s: np.nonzero(eps == s)[0] for s in us}
        rng = np.random.default_rng(0)
        boots = [slope[np.concatenate([idx[s] for s in rng.choice(us, len(us))])].mean() for _ in range(1000)]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        res.append(dict(seed=seed, states=len(t), episodes=len(us), slope=slope.mean(), ci_lo=lo, ci_hi=hi,
                        accel_per_unit=slope.mean() * 4.5, delta_a_0_to_1=float((A[:, -1] - A[:, 0]).mean()),
                        p_now_mean=t.p_now.mean(), PASS=bool(hi < 0)))
    r = pd.DataFrame(res)
    r.to_csv(out / "usage" / "usage_summary.csv", index=False)
    print(r.round(4).to_string(index=False))


# ----------------------------------------------------------------------------- summarize

def summarize(out: Path, seeds):
    import pandas as pd

    s_dir = out / "summary"
    s_dir.mkdir(parents=True, exist_ok=True)
    rows, eps = [], {}

    def add(label, arm, seed, folder: Path, name: str):
        f = folder / f"{name}_summary.json"
        if not f.exists():
            return
        sj = json.loads(f.read_text())
        ep = pd.read_csv(folder / f"{name}_episodes.csv").sort_values("seed").reset_index(drop=True)
        eps[(arm, seed)] = ep
        lo, hi = RS.wilson(int(ep.collided.sum()), len(ep))
        rows.append(dict(run=label, arm=arm, seed=seed, episodes=len(ep), success=sj["success_rate"],
                         collision=sj["collided_rate"], collision_ci=f"[{lo:.3f}, {hi:.3f}]", timeout=sj["timeout_rate"],
                         time_to_arrive=sj["mean_time_to_arrive_s"], creep_zone_speed=sj["mean_creep_zone_mean_speed"],
                         jerk=sj["mean_rms_jerk"], commit_t_median=float(ep.commit_t.median()),
                         commit_vis_m=sj["mean_commit_vis_m"],
                         partner_hidden_at_commit=sj["collisions_partner_hidden_at_commit"],
                         partner_seen_at_commit=sj["collisions_partner_seen_at_commit"]))

    add("C frozen C1 s1", "C", "-", out / "controls", "C_frozen")
    for arm, seed in itertools.product(ARMS, seeds):
        add(f"{arm} seed {seed}", arm, seed, run_dir(out, arm, seed) / "selection", "test")
    for arm, seed in itertools.product(ABLATE, seeds):
        for name, _ in ABLATE[arm]:
            add(f"{arm} seed {seed}, {name[5:]}", f"{arm}_{name[5:]}", seed, run_dir(out, arm, seed) / "selection", name)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(s_dir / "per_run.csv", index=False)
    tests = []
    pairs = [("D", "E"), ("Dm", "E"), ("D", "E_tok"), ("D", "Dm_tok"), ("Dm_tok", "E_tok"), ("E", "E_tok"),
             ("E_tok_notok", "E_tok"), ("Dm_tok_notok", "Dm_tok"),
             ("D", "F"), ("E_tok", "F"), ("F_nophantom", "F"), ("F_notok", "F"),
             ("D300", "F300"), ("D", "D300"), ("F", "F300"),
             ("F300_nophantom", "F300"), ("F300_notok", "F300"),
             ("F300", "F600"), ("F", "F600"),
             ("FBC_base", "FBC_creep"), ("FS_base", "FS_creep"), ("FBC_creep", "FS_creep"),
             ("OC_base", "OC_creep"), ("NO_base", "NO_creep"), ("NO_base", "OC_base"), ("NO_creep", "OC_creep"),
             ("OCM_base", "OCM_creep"), ("NO_base", "OCM_base"), ("NO_creep", "OCM_creep")]
    for ref, other in pairs:
        pooled = {k: [0, 0] for k in ("collided", "timeout", "success")}
        for seed in seeds:
            if (ref, seed) not in eps or (other, seed) not in eps:
                continue
            a, b = eps[(ref, seed)], eps[(other, seed)]
            assert (a.seed.values == b.seed.values).all()
            for col in pooled:
                oa, ob, p = RS.mcnemar(a[col].astype(bool), b[col].astype(bool))
                pooled[col][0] += oa
                pooled[col][1] += ob
                tests.append(dict(pair=f"{ref} vs {other}", seed=seed, outcome=col, only_ref=oa, only_other=ob, p_exact=round(p, 4)))
            both = a.success.astype(bool) & b.success.astype(bool)
            diff = (b.time_s - a.time_s)[both]
            tests.append(dict(pair=f"{ref} vs {other}", seed=seed, outcome="time_other_minus_ref_s", only_ref=round(float(diff.mean()), 3),
                              only_other=round(float(1.96 * diff.std() / math.sqrt(max(both.sum(), 1))), 3), p_exact=math.nan))
        for col, (oa, ob) in pooled.items():
            n, k = oa + ob, min(oa, ob)
            p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
            tests.append(dict(pair=f"{ref} vs {other}", seed="pooled", outcome=col, only_ref=oa, only_other=ob, p_exact=round(p, 4)))
    pd.DataFrame(tests).to_csv(s_dir / "paired.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(per_run.drop(columns=["arm", "seed"]).to_string(index=False))
        print(pd.DataFrame(tests).to_string(index=False))
    print(f"written: {s_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["train", "select", "control", "usage", "ablate", "summarize"])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.step == "train":
        train(args.out, args.seeds, args.arms, args.jobs)
    elif args.step == "select":
        select(args.out, args.seeds, args.arms, args.workers)
    elif args.step == "control":
        control(args.out, args.workers)
    elif args.step == "usage":
        usage(args.out, args.seeds, args.workers)
    elif args.step == "ablate":
        ablate(args.out, args.seeds, args.workers)
    else:
        summarize(args.out, args.seeds)


if __name__ == "__main__":
    main()
