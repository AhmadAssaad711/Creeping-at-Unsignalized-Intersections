"""Section 3.19: discrete-time hazard of commitment during the creep, from the 3.18 per-step traces (occlusion on).

Rows: steps with s_rel in [-12, 0) before commitment. Event: commit at the next step.
Logit: event ~ det + C(s_bin) + C(vis_bin) + v, SEs clustered by episode. Also OLS of dv on the same.

  python creep_hazard.py [--policies C1 F300_s0 ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

OUT = Path.home() / "agv-artifacts" / "pomdp_v2" / "creep_info"
ZONE_FROM = -12.0


def rows(name: str) -> pd.DataFrame:
    st = pd.read_csv(OUT / f"{name}_occ_steps.csv").sort_values(["seed", "step"])
    g = st.groupby("seed")
    st["event"] = g.committed.shift(-1).fillna(True).astype(bool)
    st["dv"] = g.v.shift(-1) - st.v
    st["last"] = g.step.transform("max") == st.step
    r = st[(st.s_rel >= ZONE_FROM) & (st.s_rel < 0.0) & (~st.committed.astype(bool)) & (~st["last"])].copy()
    r["det"] = (r.n_det > 0).astype(int)
    r["event"] = r.event.astype(int)
    r["s_bin"] = np.floor(r.s_rel / 2.0).astype(int)
    r["vis_bin"] = np.minimum(np.floor(r.vis_m.fillna(0.0) / 10.0), 4).astype(int)
    return r


def fit(name: str, support: bool = False) -> dict:
    """support: deviation from the pre-registration. Every commit lies in s_bin >= -2 and vis_bin 4, so zero-event
    bins make the pre-registered MLE not exist (separation). Restrict to that support; the vis term then drops."""
    r = rows(name)
    out = dict(policy=name, n_rows_all=len(r), events_outside=int(r[(r.s_bin < -2) | (r.vis_bin < 4)].event.sum()))
    if support:
        r = r[(r.s_bin >= -2) & (r.vis_bin == 4)]
    formula = "event ~ det + C(s_bin) + v" if support else "event ~ det + C(s_bin) + C(vis_bin) + v"
    out.update(n_rows=len(r), n_eps=r.seed.nunique(), n_events=int(r.event.sum()),
               det_frac=r.det.mean(), haz_det=r[r.det == 1].event.mean(), haz_nodet=r[r.det == 0].event.mean())
    m = smf.logit(formula, data=r).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": r.seed}, maxiter=200)
    b, se = m.params["det"], m.bse["det"]
    out.update(converged=bool(m.mle_retvals.get("converged", True)),
               det_logOR=b, det_OR=float(np.exp(b)), det_se=se, p_less=float(norm.cdf(b / se)))
    o = smf.ols(formula.replace("event", "dv"), data=r.dropna(subset=["dv"])).fit(
        cov_type="cluster", cov_kwds={"groups": r.dropna(subset=["dv"]).seed})
    out.update(dv_det=o.params["det"], dv_p=float(o.pvalues["det"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*", default=["C1", "F300_s0", "F300_s1", "F300_s2"])
    ap.add_argument("--support", action="store_true")
    a = ap.parse_args()
    res = pd.DataFrame([fit(n, a.support) for n in a.policies])
    f = res.policy.str.startswith("F300")
    p = res.loc[f, "p_less"].to_numpy()
    order = np.argsort(p)
    holm = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        holm[j] = run
    res.loc[f, "p_holm"] = holm
    res.to_csv(OUT / ("hazard_support.csv" if a.support else "hazard.csv"), index=False)
    pd.set_option("display.width", 250)
    print(res.round(4).T.to_string())
