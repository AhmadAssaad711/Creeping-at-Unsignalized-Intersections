"""Sections 3.24 / 3.26 analysis: creeping-term ablations under mutual occlusion (as pre-registered).

3.24 (--set K): T1 each K arm vs OCM_creep on success, pooled exact McNemar over seeds 0-4, Holm over 4 arms.
                T2 McNemar on collision and timeout; seed modes vs OCM_creep, Fisher exact.
3.26 (--set L): U1 each L arm vs OCM_base on success (Holm); U2 vs OCM_creep; U3 modes vs OCM_base, collisions, timeouts.
Table: test S/C/T and creep_info behaviour (with the building) per arm, mean over seeds with a 95 % seed bootstrap CI.

  python term_ablation.py --set K
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

import reward_occlusion as RO

CI = RO.STUDY.parent / "creep_info_mutual"
NAMES = {"OCM_creep": "full creeping", "OCM_base": "no creeping terms",
         "OCM_K1": "- band bonus", "OCM_K2": "- too-fast penalty", "OCM_K3": "- needless-stop penalty", "OCM_K4": "- TTC term",
         "OCM_L1": "band bonus only", "OCM_L2": "too-fast penalty only", "OCM_L3": "needless-stop penalty only",
         "OCM_L4": "TTC term only"}


def mode(ep):
    if ep.timeout.mean() >= 0.5:
        return "freeze"
    return "rush" if ep.creep_zone_mean_speed.mean() > 6 else "creep"


def boot(x, rng):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = rng.choice(x, (10_000, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main(which):
    arms = [f"OCM_{which}{i}" for i in range(1, 5)]
    ref = "OCM_creep" if which == "K" else "OCM_base"
    E = {a: RO.episodes(a) for a in arms + ["OCM_creep", "OCM_base"]}
    rng = np.random.default_rng(324)
    rows, modes = [], {}
    for a in ["OCM_creep"] + arms + ["OCM_base"]:
        per = []
        for s, ep in E[a].items():
            f = CI / f"{a}_s{s}_occ_episodes.csv"
            b = pd.read_csv(f) if f.exists() else None
            per.append(dict(S=100 * ep.success.mean(), C=100 * ep.collided.mean(), T=100 * ep.timeout.mean(),
                            zone=b.zone_speed.mean() if b is not None else np.nan, dwell=b.dwell_s.mean() if b is not None else np.nan,
                            commit=-b.commit_s.mean() if b is not None else np.nan, mode=mode(ep)))
        per = pd.DataFrame(per)
        modes[a] = per["mode"].tolist()
        r = dict(arm=NAMES[a], n=len(per), modes=", ".join(f"{(per['mode'] == m).sum()} {m}" for m in ("creep", "rush", "freeze")
                                                          if (per["mode"] == m).any()))
        for c in ("S", "C", "T", "zone", "dwell", "commit"):
            m, lo, hi = boot(per[c], rng)
            r[c] = f"{m:.1f} [{lo:.1f}, {hi:.1f}]" if c in "SCT" else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
        r["per_seed_S"] = " ".join(f"{v:.0f}" for v in per.S)
        rows.append(r)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
    print(pd.DataFrame(rows).to_string(index=False))

    def tests(other, label, correct):
        out = []
        for a in arms:
            for col in ("success", "collided", "timeout"):
                n10, n01, p = RO.mcnemar(E[a], E[other], col)
                out.append(dict(test=f"{a} vs {other}", col=col, only_arm=n10, only_ref=n01, p=p))
            nc = lambda m: sum(x != "creep" for x in m)
            _, pf = fisher_exact([[nc(modes[a]), 5 - nc(modes[a])], [nc(modes[other]), 5 - nc(modes[other])]])
            out.append(dict(test=f"{a} vs {other}", col="non-creep seeds", only_arm=nc(modes[a]), only_ref=nc(modes[other]), p=pf))
        t = pd.DataFrame(out)
        if correct:
            m = t.col == "success"
            t.loc[m, "p_holm"] = RO.holm(t.loc[m, "p"].to_numpy())
        print(f"\n{label}"); print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    if which == "K":
        tests("OCM_creep", "T1 (success, Holm) and T2: each K arm vs full creeping", True)
    else:
        tests("OCM_base", "U1 (success, Holm) and U3: each L arm vs no creeping terms", True)
        tests("OCM_creep", "U2: each L arm vs full creeping", True)
    pd.DataFrame(rows).to_csv(RO.STUDY / "summary" / f"term_ablation_{which}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="K", choices=["K", "L"])
    main(ap.parse_args().set)
