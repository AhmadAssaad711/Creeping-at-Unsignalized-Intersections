"""MDP section 11 (pre-registered 2026-11-28): implicit negotiation. Logs the regulation's decisions on every conflict
with the ego (occupancy yield / priority decision / forced brake) by wrapping three RegulatedRoad methods without
changing their return values, plus ego and NPC kinematics per policy step.

  python negotiation.py run [--workers 2]      -> agv-artifacts/continuous/negotiation/<policy>_{steps,events}.csv
  python negotiation.py analyse                -> N1-N3, negotiation_analysis.txt
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

A = Path("C:/Users/aha173/agv-artifacts/continuous/ablations")
OUT = Path("C:/Users/aha173/agv-artifacts/continuous/negotiation")
POLICIES = [f"C4_scratch_baseR_seed{s}" for s in range(5)] + [f"C5_scratch_creepR_seed{s}" for s in range(5)]
SEEDS = list(range(620000, 620200))
PRIORITY_ORIGINS = ("o1", "o3", "ir1", "ir3")

CTX = {"ego": None, "step": 0, "events": None}


def install_hooks():
    from highway_env.road.regulation import RegulatedRoad as RR
    if getattr(RR, "_negotiation_hooks", False):
        return
    occ0, pri0, brk0 = RR.respect_occupancy.__func__, RR.respect_priorities, RR.brake_for_conflict

    def log(npc, kind, ego_yields=False):
        if CTX["events"] is not None:
            CTX["events"].append(dict(step=CTX["step"], npc=id(npc), kind=kind, ego_yields=ego_yields,
                                      npc_lane=str(npc.lane_index[0]), npc_v=float(npc.speed)))

    def occ(cls, v1, v2):
        y = occ0(cls, v1, v2)
        ego = CTX["ego"]
        if y is not None and ego is not None and (v1 is ego or v2 is ego) and y is not ego:
            log(y, "occupancy")
        return y

    def pri(v1, v2):
        y = pri0(v1, v2)
        ego = CTX["ego"]
        if ego is not None and (v1 is ego or v2 is ego):
            log(v2 if v1 is ego else v1, "priority", ego_yields=y is ego)
        return y

    def brk(self, vehicle, other=None):
        if other is not None and other is CTX["ego"]:
            log(vehicle, "forced")
        return brk0(self, vehicle, other)

    RR.respect_occupancy = classmethod(occ)
    RR.respect_priorities = staticmethod(pri)
    RR.brake_for_conflict = brk
    RR._negotiation_hooks = True


def own_s(road, v, state):
    """Signed distance along the vehicle's own route relative to its stop line (< 0 before it)."""
    li = v.lane_index
    p = np.array(v.position, dtype=float)   # copy: highway-env moves position in place
    if str(li[0]).startswith("o"):
        lane = road.network.get_lane(li)
        return float(lane.local_coordinates(p)[0] - lane.length)
    prev = state.get(id(v))
    if prev is None:
        state[id(v)] = (p, 0.0)
        return 0.0
    q, s = prev
    s += float(np.linalg.norm(p - q))
    state[id(v)] = (p, s)
    return s


def episode(env, pol, seed, keep_frames=None):
    """Steps (ego + all NPCs) and regulation events for one episode. keep_frames: list to append rendered frames to."""
    install_hooks()
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    CTX.update(ego=u.vehicle, step=0, events=[])
    rows, done, info, st_in = [], False, {}, {}
    k = 0
    while not done:
        ego = u.vehicle
        CTX["ego"] = ego
        rows.append(dict(step=k, t=round(0.2 * k, 2), vid=0, lane=str(ego.lane_index[0]), s=own_s(u.road, ego, st_in),
                         v=float(ego.speed), x=float(ego.position[0]), y=float(ego.position[1])))
        for v in u.road.vehicles:
            if v is not ego:
                rows.append(dict(step=k, t=round(0.2 * k, 2), vid=id(v), lane=str(v.lane_index[0]), s=own_s(u.road, v, st_in),
                                 v=float(v.speed), x=float(v.position[0]), y=float(v.position[1])))
        if keep_frames is not None:
            img = np.asarray(u.render()).copy(); sf = u.viewer.sim_surface
            pix = {(0 if v is ego else id(v)): sf.pos2pix(float(v.position[0]), float(v.position[1])) for v in u.road.vehicles}
            keep_frames.append((k, img, pix, sf.pos2pix(0.0, 0.0)))
        a, _ = pol.predict(obs, deterministic=True)
        CTX["step"] = k + 1   # regulation passes during this env.step act on step k+1's state
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
        k += 1
    oc = "collision" if info.get("crashed") else ("success" if info.get("arrived") else "timeout")
    ev = CTX["events"]; CTX["events"] = None
    return rows, ev, oc


def job(run):
    import pandas as pd
    from stable_baselines3 import PPO
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env
    f_steps, f_ev = OUT / f"{run}_steps.csv.gz", OUT / f"{run}_events.csv"
    if f_ev.exists():
        return f"skip {run}"
    ck = json.loads((A / run / "selection" / "selected.json").read_text())["ckpt"]
    pol = PPO.load(ck, device="cpu")
    env = make_continuous_env(ContinuousRouteConfig())
    S, E = [], []
    for seed in SEEDS:
        rows, ev, oc = episode(env, pol, seed)
        conf = {e["npc"] for e in ev}
        S += [dict(r, seed=seed, outcome=oc) for r in rows if r["vid"] == 0 or r["vid"] in conf]
        E += [dict(e, seed=seed, outcome=oc) for e in ev]
    env.close()
    pd.DataFrame(S).to_csv(f_steps, index=False)
    pd.DataFrame(E).to_csv(f_ev, index=False)
    return f"done {run}"


def load_steps(run):
    """Step log with s repaired: runs logged before the copy fix kept s = 0 past the stop line (position aliased),
    so s there is rebuilt as the path length from the logged x, y."""
    import pandas as pd
    st = pd.read_csv(OUT / f"{run}_steps.csv.gz").sort_values(["seed", "vid", "step"]).reset_index(drop=True)
    past = ~st.lane.astype(str).str.startswith("o")
    dx = st.groupby(["seed", "vid"]).x.diff().fillna(0); dy = st.groupby(["seed", "vid"]).y.diff().fillna(0)
    ds = np.hypot(dx, dy).where(past, 0.0)
    cum = ds.groupby([st.seed, st.vid]).cumsum()
    st.loc[past, "s"] = cum[past]
    return st


def classify(steps, ev):
    """Per (seed): category over priority NPCs, plus per-event NPC braking. Returns (episodes df, events df)."""
    import pandas as pd
    eps, evs = [], []
    for seed, g in ev.groupby("seed"):
        st = steps[steps.seed == seed]
        oc = st.outcome.iloc[0]
        first_lane = g.groupby("npc").npc_lane.first()
        prio = [n for n, l in first_lane.items() if l in PRIORITY_ORIGINS]
        if not prio:
            continue
        neg, forced = False, False
        for n in prio:
            gn = g[g.npc == n]
            fz = gn[gn.kind == "forced"]; oz = gn[gn.kind == "occupancy"]
            onset = None
            if len(fz):
                forced = True; kind = "forced"; onset = int(min(fz.step.min(), oz.step.min() if len(oz) else 1e9))
            elif len(oz):
                neg = True; kind = "negotiated"; onset = int(oz.step.min())
            else:
                continue
            tr = st[st.vid == n].sort_values("step")
            w = tr[(tr.step >= onset) & (tr.step <= onset + 15)]
            dec = float(np.max(-np.diff(w.v.to_numpy()) / 0.2)) if len(w) > 1 else np.nan
            eg = st[(st.vid == 0) & (st.step == onset)]
            evs.append(dict(seed=seed, npc=n, kind=kind, onset=onset, npc_peak_decel=dec,
                            npc_v_onset=float(w.v.iloc[0]) if len(w) else np.nan,
                            ego_v_onset=float(eg.v.iloc[0]) if len(eg) else np.nan,
                            ego_s_onset=float(eg.s.iloc[0]) if len(eg) else np.nan, outcome=oc))
        cat = "forced" if forced else ("negotiated" if neg else "gave way")
        eps.append(dict(seed=seed, category=cat, outcome=oc))
    return pd.DataFrame(eps), pd.DataFrame(evs)


def analyse():
    import pandas as pd
    from scipy.stats import fisher_exact, mannwhitneyu
    out = []
    P = lambda *a: out.append(" ".join(str(x) for x in a))
    modes = {}
    for run in POLICIES:
        summ = json.loads(sorted((A / run / "selection").glob("test_*_summary.json"))[0].read_text())
        modes[run] = "freeze" if summ["timeout_rate"] >= 0.5 else ("rush" if summ["mean_creep_zone_mean_speed"] > 6 else "creep")
    E, V = [], []
    for run in POLICIES:
        steps = load_steps(run); ev = pd.read_csv(OUT / f"{run}_events.csv")
        e, v = classify(steps, ev)
        arm = "creeping" if run.startswith("C5") else "base"
        E.append(e.assign(run=run, arm=arm, mode=modes[run])); V.append(v.assign(run=run, arm=arm, mode=modes[run]))
    E, V = pd.concat(E), pd.concat(V)
    E.to_csv(OUT / "episodes.csv", index=False); V.to_csv(OUT / "events_classified.csv", index=False)
    pd.set_option("display.width", 200)
    P("Episodes with a priority-NPC conflict, by policy (share of those episodes):")
    tab = E.groupby(["arm", "run", "mode"]).category.value_counts(normalize=True).unstack().fillna(0).round(3)
    tab["n"] = E.groupby(["arm", "run", "mode"]).size()
    P(tab.to_string())
    for cat, name in (("negotiated", "N1 (primary)"), ("forced", "N2 (secondary)")):
        a = E[E.arm == "creeping"].category.eq(cat); b = E[E.arm == "base"].category.eq(cat)
        t = [[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]]
        P(f"{name} {cat}: creeping {a.mean():.3f} ({t[0][0]}/{len(a)}) vs base {b.mean():.3f} ({t[1][0]}/{len(b)}), "
          f"Fisher p {fisher_exact(t)[1]:.2g}")
        sa = E[E.arm == "creeping"].groupby("run").category.apply(lambda c: (c == cat).mean())
        sb = E[E.arm == "base"].groupby("run").category.apply(lambda c: (c == cat).mean())
        P(f"   seed-level Mann-Whitney 5 vs 5: p {mannwhitneyu(sa, sb).pvalue:.2g}")
        nf = E[E["mode"] != "freeze"]
        a = nf[nf.arm == "creeping"].category.eq(cat); b = nf[nf.arm == "base"].category.eq(cat)
        P(f"   excluding freezing seeds: creeping {a.mean():.3f} vs base {b.mean():.3f}, Fisher p "
          f"{fisher_exact([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])[1]:.2g}")
    P("N3 events (priority NPCs): median NPC peak deceleration, ego speed and position at onset")
    P(V.groupby(["kind"])[["npc_peak_decel", "ego_v_onset", "ego_s_onset", "npc_v_onset"]].median().round(2).to_string())
    P(V.groupby(["arm", "kind"]).size().to_string())
    P("By mode, category shares:")
    P(E.groupby("mode").category.value_counts(normalize=True).unstack().fillna(0).round(3).to_string())
    P("Outcome by category:")
    P(E.groupby(["arm", "category"]).outcome.value_counts(normalize=True).unstack().fillna(0).round(3).to_string())
    txt = "\n".join(out)
    (OUT / "negotiation_analysis.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "run":
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2
        with mp.get_context("spawn").Pool(w) as pool:
            for r in pool.imap_unordered(job, POLICIES):
                print(r, flush=True)
    elif sys.argv[1] == "analyse":
        analyse()
