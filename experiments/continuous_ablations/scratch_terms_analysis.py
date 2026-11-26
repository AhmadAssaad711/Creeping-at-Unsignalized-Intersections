"""MDP section 10 (pre-registered 2026-11-26): creeping reward from scratch, 5 seeds, and term ablations.

T1 (primary): C5 vs C4 on success, pooled exact McNemar over seeds 0-4 x 250 paired test episodes.
Failure modes (primary): per selected policy, freeze if timeouts >= 50 %, else rush if mean creep-zone speed > 6 m/s,
else creep; non-creep counts C4 vs C5, Fisher exact. T2 (secondary): each K arm vs C5 on success, Holm over four.
Runs not yet tested are listed and left out; the output says INTERIM unless every arm has seeds 0-4.

  python scratch_terms_analysis.py [--ablations DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

ARMS = {"C4": "C4_scratch_baseR", "C5": "C5_scratch_creepR", "K1": "K1_scratch_creepR_noBand",
        "K2": "K2_scratch_creepR_noFast", "K3": "K3_scratch_creepR_noIdle", "K4": "K4_scratch_creepR_noConflict"}
SEEDS = (0, 1, 2, 3, 4)


def load(abl: Path, run: str) -> pd.DataFrame | None:
    sel = abl / run / "selection" / "selected.json"
    if not sel.exists():
        return None
    tag = json.loads(sel.read_text())["tag"]
    f = abl / run / "selection" / f"test_{tag}_episodes.csv"
    return pd.read_csv(f).set_index("seed").sort_index() if f.exists() else None


def mode(ep: pd.DataFrame) -> str:
    if ep.timeout.mean() >= 0.5:
        return "freeze"
    return "rush" if ep.creep_zone_mean_speed.mean() > 6.0 else "creep"


def mcnemar(a: pd.Series, b: pd.Series) -> tuple[int, int, float]:
    """a, b: boolean outcome per paired episode. Returns (only a, only b, two-sided exact p)."""
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return n10, n01, (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablations", default=str(Path.home() / "agv-artifacts" / "continuous" / "ablations"))
    abl = Path(ap.parse_args().ablations)
    data, missing, rows = {}, [], []
    for arm, prefix in ARMS.items():
        for s in SEEDS:
            ep = load(abl, f"{prefix}_seed{s}")
            if ep is None:
                missing.append(f"{arm} s{s}")
                continue
            data[(arm, s)] = ep
            rows.append(dict(arm=arm, seed=s, success=ep.success.mean(), collision=ep.collided.mean(),
                             timeout=ep.timeout.mean(), zone_speed=ep.creep_zone_mean_speed.mean(),
                             stopped_s=ep.ego_stopped_time_s.mean(), mode=mode(ep)))
    final = not missing
    print("CONFIRMATORY (all arms, seeds 0-4)" if final else f"INTERIM, descriptive only. Missing: {', '.join(missing)}")
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nPer policy (250 test episodes each):")
    print(t.round(3).to_string(index=False))
    print("\nPer arm (mean over seeds) and failure modes:")
    agg = t.groupby("arm").agg(seeds=("seed", "count"), success=("success", "mean"), collision=("collision", "mean"),
                               timeout=("timeout", "mean"), zone_speed=("zone_speed", "mean"))
    agg["modes"] = t.groupby("arm")["mode"].apply(lambda m: ", ".join(f"{k} {v}" for k, v in m.value_counts().items()))
    print(agg.round(3).to_string())

    def pooled(x: str, y: str):
        seeds = [s for s in SEEDS if (x, s) in data and (y, s) in data]
        if not seeds:
            return None
        a = pd.concat([data[(x, s)].success.astype(bool) for s in seeds], ignore_index=True)
        b = pd.concat([data[(y, s)].success.astype(bool) for s in seeds], ignore_index=True)
        return seeds, mcnemar(a, b)

    print("\nT1 (primary): C4 vs C5, success (only C4 : only C5)")
    r = pooled("C4", "C5")
    if r:
        seeds, (n10, n01, p) = r
        print(f"  pooled over seeds {seeds}: {n10} : {n01}, p {p:.2g}")
        for s in seeds:
            a, b, ps = mcnemar(data[("C4", s)].success.astype(bool), data[("C5", s)].success.astype(bool))
            print(f"  seed {s}: {a} : {b}, p {ps:.2g}")
        nc = {arm: int((t[t.arm == arm]["mode"] != "creep").sum()) for arm in ("C4", "C5")}
        n = {arm: int((t.arm == arm).sum()) for arm in ("C4", "C5")}
        _, pf = fisher_exact([[nc["C4"], n["C4"] - nc["C4"]], [nc["C5"], n["C5"] - nc["C5"]]])
        print(f"  failure modes: non-creep policies C4 {nc['C4']}/{n['C4']}, C5 {nc['C5']}/{n['C5']}; Fisher p {pf:.3g}")

    print("\nT2 (secondary): K arm vs C5, success (only K : only C5), Holm over four")
    res = []
    for k in ("K1", "K2", "K3", "K4"):
        r = pooled(k, "C5")
        if r:
            res.append((k, r[0], *r[1]))
    order = np.argsort([x[4] for x in res])
    m, running = len(res), 0.0
    for rank, i in enumerate(order):
        k, seeds, n10, n01, p = res[i]
        running = max(running, min(1.0, (m - rank) * p))
        print(f"  {k} (seeds {seeds}): {n10} : {n01}, p {p:.2g}, Holm {running:.2g}")


if __name__ == "__main__":
    main()
