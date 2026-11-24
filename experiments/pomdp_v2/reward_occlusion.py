"""Section 3.20 analysis (written with the pre-registration, before any training): creeping reward x occlusion.

P1: OC_creep vs OC_base, success, pooled exact McNemar over seeds 0-2 (750 paired test episodes).
P2: interaction [S(OC_creep) - S(OC_base)] - [S(NO_creep) - S(NO_base)], pooled over seeds; 95 % percentile
    bootstrap over test episode seeds (10,000 resamples, the same resampled seeds for all four arms), two-sided
    p from the bootstrap distribution. Holm over P1, P2.
Secondary: NO_base vs OC_base, NO_creep vs OC_creep (cost of occlusion per reward), OC/NO creep vs base on
collisions and timeouts. Behaviour (descriptive): creep_info metrics of every policy with occlusion on and off.

  python reward_occlusion.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
STUDY = Path.home() / "agv-artifacts" / "pomdp_v2" / "study_D"
CI = Path.home() / "agv-artifacts" / "pomdp_v2" / "creep_info"
ARMS = ("OC_creep", "OC_base", "NO_creep", "NO_base")   # 3.20; 3.23 uses --occ OCM (realistic occlusion)
SEEDS = (0, 1, 2, 3, 4)   # 3.23: confirmatory on all five (amendment 2026-11-24); 3.20 had 0-2


def episodes(arm):
    out = {}
    for s in SEEDS:
        f = STUDY / "runs" / f"{arm}_seed{s}" / "selection" / "test_episodes.csv"
        if f.exists():
            out[s] = pd.read_csv(f).set_index("seed").sort_index()
    return out


def mcnemar(a, b, col):
    """Pooled over training seeds: a, b dicts seed -> episodes. Returns (only a, only b, p)."""
    n10 = n01 = 0
    for s in set(a) & set(b):
        j = a[s][[col]].join(b[s][[col]], lsuffix="_a", rsuffix="_b", how="inner")
        n10 += int((j[f"{col}_a"].astype(bool) & ~j[f"{col}_b"].astype(bool)).sum())
        n01 += int((~j[f"{col}_a"].astype(bool) & j[f"{col}_b"].astype(bool)).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else float("nan")
    return n10, n01, p


def interaction(E, B=10_000, rng=np.random.default_rng(320)):
    seeds_common = sorted(set.intersection(*(set(E[a]) for a in ARMS)))
    ep_ids = E[ARMS[0]][seeds_common[0]].index.to_numpy()
    # matrix: arm -> (training seed, episode) success
    M = {a: np.stack([E[a][s].loc[ep_ids, "success"].astype(float).to_numpy() for s in seeds_common]) for a in ARMS}

    def did(idx):
        m = {a: M[a][:, idx].mean() for a in ARMS}
        return (m["OC_creep"] - m["OC_base"]) - (m["NO_creep"] - m["NO_base"])

    point = did(np.arange(len(ep_ids)))
    boot = np.array([did(rng.integers(0, len(ep_ids), len(ep_ids))) for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return point, lo, hi, p, len(seeds_common)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def main():
    E = {a: episodes(ARM_OF[a]) for a in ARMS}
    rows = []
    for a in ARMS:
        for s, ep in E[a].items():
            rows.append(dict(arm=ARM_OF[a], seed=s, success=ep.success.mean(), collision=ep.collided.mean(),
                             timeout=ep.timeout.mean(), creep_zone_speed=ep.get("creep_zone_mean_speed", pd.Series(np.nan)).mean()))
    per = pd.DataFrame(rows)
    if per.empty:
        print("no arm tested yet")
        return
    print(per.round(3).to_string(index=False))
    print(per.groupby("arm")[["success", "collision", "timeout", "creep_zone_speed"]].mean().round(3).to_string())
    if not all(E[a] for a in ARMS):
        print("not all arms tested yet")
        return
    complete = min(len(E[a]) for a in ARMS)
    print(("CONFIRMATORY" if complete == len(SEEDS) else f"INTERIM, descriptive only ({complete} of {len(SEEDS)} seeds in every arm)"))
    tests = []
    n10, n01, p1 = mcnemar(E["OC_creep"], E["OC_base"], "success")
    tests.append(dict(test="P1 OC_creep vs OC_base (success)", only_first=n10, only_second=n01, p=p1))
    d, lo, hi, p2, ns = interaction(E)
    tests.append(dict(test=f"P2 interaction DiD success (seeds {ns})", estimate=d, ci_lo=lo, ci_hi=hi, p=p2))
    adj = holm(np.array([p1, p2]))
    tests[0]["p_holm"], tests[1]["p_holm"] = adj
    for first, second in (("NO_base", "OC_base"), ("NO_creep", "OC_creep"), ("OC_creep", "OC_base"), ("NO_creep", "NO_base")):
        for col in ("success", "collided", "timeout"):
            a, b, p = mcnemar(E[first], E[second], col)
            tests.append(dict(test=f"{first} vs {second} ({col})", only_first=a, only_second=b, p=p))
    t = pd.DataFrame(tests)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))
    t.to_csv(STUDY / "summary" / f"reward_occlusion{TAG}_tests.csv", index=False)
    per.to_csv(STUDY / "summary" / f"reward_occlusion{TAG}_per_run.csv", index=False)
    # behaviour from creep_info (if run)
    beh = []
    for a in ARMS:
        for s in SEEDS:
            for cond in ("occ", "noocc"):
                f = CI / f"{ARM_OF[a]}_s{s}_{cond}_episodes.csv"
                if f.exists():
                    ep = pd.read_csv(f)
                    beh.append(dict(arm=ARM_OF[a], seed=s, cond=cond, success=ep.success.mean(), collision=ep.collided.mean(),
                                    timeout=ep.timeout.mean(), zone_speed=ep.zone_speed.mean(), dwell_s=ep.dwell_s.mean(),
                                    commit_s=ep.commit_s.mean(), commit_vis_m=ep.commit_vis_m.mean()))
    if beh:
        b = pd.DataFrame(beh)
        b.to_csv(STUDY / "summary" / f"reward_occlusion{TAG}_behaviour.csv", index=False)
        print(b.groupby(["arm", "cond"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--occ", default="OC", choices=["OC", "OCM"])
    occ = ap.parse_args().occ
    # internal names keep the OC_ prefix (the formulas); ARM_OF maps them to the arms on disk
    ARM_OF = {a: a.replace("OC_", f"{occ}_") for a in ARMS}
    TAG = "" if occ == "OC" else "_mutual"
    CI = CI if occ == "OC" else CI.parent / "creep_info_mutual"
    main()
