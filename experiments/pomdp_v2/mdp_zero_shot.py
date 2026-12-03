"""Section 3.21: MDP-trained policies with and without creeping, dropped into the occluded intersection (zero-shot).

Each policy runs with occlusion on and off on the same seeds 590000-590199 (perfect detection, plain MDP
observation: hidden vehicles are simply absent). Per-episode metrics as creep_info (3.18). Creeping group:
C1 s1 (creeping BC + creeping reward), C5 s0 (scratch + creeping reward). Non-creeping group: C2 s0, C2 s1
(stop-go BC + base reward), C4 s0 (scratch + base reward). C4 s1 excluded (100 % timeouts fully observed).

  python mdp_zero_shot.py run [--workers 4]
  python mdp_zero_shot.py analyse
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import creep_info as CI  # noqa: E402
import run_training as T  # noqa: E402

ABL = Path.home() / "agv-artifacts" / "continuous" / "ablations"
OUT = Path.home() / "agv-artifacts" / "pomdp_v2" / "mdp_zero_shot"
CREEP = {"C1_s1": "C1_creepBC_creepR_seed1", "C5_s0": "C5_scratch_creepR_seed0"}
NOCREEP = {"C2_s0": "C2_stopgoBC_baseR_seed0", "C2_s1": "C2_stopgoBC_baseR_seed1", "C4_s0": "C4_scratch_baseR_seed0"}
CFG = dict(T.run_cfg("D"), visibility_features=False, p_detect=1.0)   # MDP observation (203 inputs)
# Section 3.22: the same comparison with realistic occlusion (mutual line of sight, 1.5 s NPC reaction), fresh seeds.
SCENARIOS = {
    "321": dict(out=OUT, seed0=590000, conds={"occ": dict(occlusion=True), "noocc": dict(occlusion=False)}),
    "322": dict(out=OUT.parent / "mdp_zero_shot_mutual", seed0=600000,
                conds={"occ": dict(occlusion=True, mutual_occlusion=True, npc_reaction_time=1.5), "noocc": dict(occlusion=False)}),
}


def policies():
    return {k: (str(ABL / v / "final.zip"), CFG) for k, v in {**CREEP, **NOCREEP}.items()}


def bootstrap_interaction(cost, B=10_000, rng=np.random.default_rng(321)):
    """cost: name -> per-episode (on - off) success difference, aligned seeds. Non-creeping mean minus creeping mean."""
    nc = np.stack([cost[k] for k in NOCREEP])
    cr = np.stack([cost[k] for k in CREEP])
    n = nc.shape[1]
    point = nc.mean() - cr.mean()
    boot = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        boot[b] = nc[:, i].mean() - cr[:, i].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, lo, hi, min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))


def analyse():
    import pandas as pd
    from scipy.stats import binomtest

    rows, cost = [], {}
    for name in {**CREEP, **NOCREEP}:
        a = pd.read_csv(OUT / f"{name}_occ_episodes.csv").set_index("seed")
        b = pd.read_csv(OUT / f"{name}_noocc_episodes.csv").set_index("seed")
        j = a.join(b, lsuffix="_on", rsuffix="_off", how="inner")
        cost[name] = (j.success_off.astype(float) - j.success_on.astype(float)).to_numpy()   # occlusion cost: off - on
        r = dict(policy=name, group="creep" if name in CREEP else "no-creep", n=len(j))
        for m in ("success", "collided", "timeout"):
            on, off = j[f"{m}_on"].astype(bool), j[f"{m}_off"].astype(bool)
            k1, k2 = int((on & ~off).sum()), int((~on & off).sum())
            r.update({f"{m}_on": on.mean(), f"{m}_off": off.mean(), f"{m}_disc": f"{k1}:{k2}",
                      f"{m}_p": binomtest(k1, k1 + k2, 0.5).pvalue if k1 + k2 else float("nan")})
        for m in ("zone_speed", "dwell_s", "commit_vis_m"):
            r[f"{m}_on"], r[f"{m}_off"] = j[f"{m}_on"].mean(), j[f"{m}_off"].mean()
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "analysis.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).T.to_string())
    d, lo, hi, p = bootstrap_interaction(cost)
    print(f"Q1 occlusion cost (success off - on), no-creep minus creep: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p {p:.4f}"
          "  (positive = non-creeping policies lose more under occlusion)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "analyse"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="321")
    a = ap.parse_args()
    sc = SCENARIOS[a.scenario]
    OUT = sc["out"]
    if a.step == "run":
        OUT.mkdir(parents=True, exist_ok=True)
        CI.OUT, CI.SEED0, CI.CONDS, CI.policies = OUT, sc["seed0"], sc["conds"], policies
        CI.run(list(policies()), a.episodes, a.workers)
    else:
        analyse()
