"""How do the policy's actions depend on the belief, and on how it evolves?

Only arm E receives the belief (84 values, the last block of its observation: 21 cells of 5 m along o1 x
4 speed bins, cell-major). D is the matched policy without it. Three analyses on seeds 480000+ (the
partition also used by ``belief_vs_creeping.py``):

1. ``onestep``: along E's own trajectories, at every step, re-query the policy with the belief block
   edited and everything else identical (same detections, visibility, ego state). The trajectory is
   not changed; this measures what the current belief contributes to the current action:
   - ``hidden_empty``: hidden cells (visible fraction < 1, incl. out of range) set to empty;
   - ``hidden_threat``: a car at 9 m/s in the nearest hidden cell within 40 m of the CZ;
   - ``scale_<a>``: belief mass in hidden cells multiplied by a (0, 0.5, 2, 4; occupancy capped at 1);
   - ``prior`` / ``zero``: whole block replaced by the episode-start prior / by zeros;
   - saliency: +0.3 occupancy at 9 m/s in each cell c separately.
   Actions are reported as the commanded acceleration [m/s2] (action -1..1 -> -6..+3 m/s2).
   D is run the same way (actual actions only) for the correlation plots.
2. ``closedloop``: E driven with its belief input replaced at every step by the prior or by zeros,
   full episodes with the standard metrics (``run_pomdp_eval``), next to E and D.
3. ``plot``: belief effect on acceleration vs position, dose-response, saliency maps (distance along o1
   x ego position), acceleration vs commit risk (D vs E), and single-episode belief-evolution figures
   (belief over time with truth and the visible boundary, actual vs hidden-empty acceleration).

Policies: ``--source pilot`` (L1 pilot D/E final, seed 0) or ``--source study`` (each layout x seed's
selected D/E checkpoint from run_study.py). Runs at below-normal CPU priority.

  python belief_actions.py onestep    --source pilot [--episodes 100]
  python belief_actions.py closedloop --source pilot [--episodes 200]
  python belief_actions.py plot       --source pilot
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import run_study as RS
from belief_vs_creeping import below_normal_priority, _style, INK, MUTED, GRID

RS.setup_env()

N_CELLS, N_SPEED, BELIEF = 21, 4, 84
REL_CELLS = 8                   # d < 40 m
THREAT_BIN = 3                  # 9 m/s
SAL_DELTA = 0.3
SCALES = (0.0, 0.5, 2.0, 4.0)
SEED0 = 480000
PILOT = Path.home() / "agv-artifacts" / "pomdp" / "pilot"


def accel(a, cfg):
    return cfg.accel_min + (np.asarray(a, dtype=float).reshape(-1) + 1.0) * 0.5 * (cfg.accel_max - cfg.accel_min)


def policies(source: str, study_out: Path):
    """label -> dict(model, overrides, layout, arm)."""
    out = {}
    if source == "pilot":
        for arm, folder in (("D", "D_occl_vis_seed0"), ("E", "E_occl_vis_belief_seed0")):
            meta = json.loads((PILOT / folder / "meta.json").read_text())
            out[f"L1 {arm} pilot"] = dict(model=str(PILOT / folder / "final.zip"), overrides=meta["overrides"], layout="L1", arm=arm)
    else:
        for d in sorted((study_out / "runs").glob("L*_*_seed*")):
            sel = d / "selection" / "selected.json"
            if not d.is_dir() or not sel.exists():
                continue
            layout, arm, seed = d.name.split("_")
            out[f"{layout} {arm} {seed.replace('seed', 's')}"] = dict(
                model=json.loads(sel.read_text())["ckpt"], overrides=RS.run_cfg(layout, arm), layout=layout, arm=arm)
    return out


def pomdp_state(env):
    w = env
    while not hasattr(w, "_pomdp"):
        w = w.env
    return w._pomdp


def edited_beliefs(b: np.ndarray, frac: np.ndarray, prior: np.ndarray):
    """b: (84,) belief block. Returns names and (n, 84) edited blocks."""
    p = b.reshape(N_CELLS, N_SPEED)
    hid = frac < 1.0
    names, rows = [], []

    def add(name, q):
        names.append(name)
        rows.append(np.asarray(q, dtype=np.float32).reshape(-1))

    q = p.copy(); q[hid] = 0.0; add("hidden_empty", q)
    q = p.copy(); near = [c for c in range(REL_CELLS) if hid[c]]
    if near:
        q[near[0]] = 0.0; q[near[0], THREAT_BIN] = 1.0
    add("hidden_threat", q if near else np.full_like(p, np.nan))
    for a in SCALES:
        q = p.copy(); q[hid] *= a
        occ = q.sum(axis=1, keepdims=True)
        q = np.where(occ > 1.0, q / np.maximum(occ, 1e-9), q)
        add(f"scale_{a:g}", q)
    add("prior", prior)
    add("zero", np.zeros_like(p))
    for c in range(N_CELLS):
        q = p.copy(); q[c, THREAT_BIN] += SAL_DELTA
        occ = q[c].sum()
        if occ > 1.0:
            q[c] /= occ
        add(f"sal_{c}", q)
    return names, np.stack(rows)


def _onestep_work(job):
    seeds, model_path, overrides, has_belief = job
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **overrides)
    env = make_continuous_env(cfg)
    policy = PPO.load(model_path, device="cpu")
    st = pomdp_state(env)
    prior = st.belief.model.init.reshape(N_CELLS, N_SPEED).astype(np.float32)
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        cz = P.compute_conflict_zone(env)
        done, step = False, 0
        while not done:
            last = st.last
            a, _ = policy.predict(obs, deterministic=True)
            rec = dict(seed=int(seed), step=step, t=step / cfg.policy_frequency, s=last.get("s_route", np.nan),
                       v=float(env.unwrapped.vehicle.speed), vis_m=last.get("vis_contiguous_m", np.nan),
                       risk=last.get("commit_risk", np.nan), committed=bool(last.get("committed", False)),
                       in_cz=bool(last.get("in_cz", False)), n_det_o1=len(last.get("detections", [])),
                       accel=float(accel(a, cfg)[0]))
            frac = last.get("cell_visible")
            if "belief" in last:
                occ = last["belief"].sum(axis=1)
                truth = P.ground_truth_grid(env, cz).sum(axis=1)
                hid = frac < 1.0
                rec.update(hidden_mass_rel=float(occ[:REL_CELLS][hid[:REL_CELLS]].sum()),
                           car_hidden_rel=bool(((truth[:REL_CELLS] > 0) & hid[:REL_CELLS]).any()),
                           **{f"b{c}": float(occ[c]) for c in range(N_CELLS)},
                           **{f"g{c}": float(truth[c]) for c in range(N_CELLS)},
                           **{f"f{c}": float(frac[c]) for c in range(N_CELLS)})
            if has_belief and "belief" in last:
                names, blocks = edited_beliefs(obs[-BELIEF:], frac, prior)
                batch = np.repeat(obs[None, :], len(names), axis=0)
                batch[:, -BELIEF:] = np.nan_to_num(blocks, nan=0.0)
                acts, _ = policy.predict(batch, deterministic=True)
                acc = accel(acts, cfg)
                for n, x, blk in zip(names, acc, blocks):
                    rec[f"cf_{n}"] = float(x) if np.isfinite(blk).all() else np.nan
            rows.append(rec)
            obs, _, done, _, info = env.step(a)
            step += 1
        rows[-1]["outcome"] = "collided" if info["crashed"] else ("success" if info["arrived"] else "timeout")
    env.close()
    return pd.DataFrame(rows)


class EditedPolicy:
    """Wraps a policy: replaces the belief block of every observation (closed-loop test)."""

    def __init__(self, policy, block):
        self.policy, self.block = policy, block

    def predict(self, obs, deterministic=True):
        obs = np.array(obs, dtype=np.float32, copy=True)
        obs[..., -BELIEF:] = self.block
        return self.policy.predict(obs, deterministic=deterministic)


def _closed_work(job):
    seeds, model_path, overrides, mode = job
    from stable_baselines3 import PPO

    import run_pomdp_eval as E
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **overrides)
    env = make_continuous_env(cfg)
    policy = PPO.load(model_path, device="cpu")
    prior = pomdp_state(env).belief.model.init.astype(np.float32)
    if mode != "true":
        policy = EditedPolicy(policy, prior if mode == "prior" else np.zeros(BELIEF, dtype=np.float32))
    rows = [E._episode(env, s, policy, cfg, False)[0] for s in seeds]
    env.close()
    return pd.DataFrame(rows)


def _pool(fn, seeds, workers, extra):
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    with mp.get_context("spawn").Pool(len(chunks)) as pool:
        parts = pool.map(fn, [(c, *extra) for c in chunks])
    return pd.concat(parts, ignore_index=True)


def onestep(out: Path, pols: dict, episodes: int, workers: int):
    seeds = list(range(SEED0, SEED0 + episodes))
    for label, p in pols.items():
        f = out / f"onestep_{label.replace(' ', '_')}.csv.gz"
        if f.exists():
            print("skip", label, flush=True)
            continue
        df = _pool(_onestep_work, seeds, workers, (p["model"], p["overrides"], p["arm"] == "E"))
        df.assign(policy=label, layout=p["layout"], arm=p["arm"]).to_csv(f, index=False, compression="gzip")
        print(f"onestep {label}: {len(df)} steps", flush=True)


def closedloop(out: Path, pols: dict, episodes: int, workers: int):
    seeds = list(range(SEED0, SEED0 + episodes))
    rows = []
    for label, p in pols.items():
        modes = ("true", "prior", "zero") if p["arm"] == "E" else ("true",)
        for mode in modes:
            f = out / f"closed_{label.replace(' ', '_')}_{mode}.csv"
            if not f.exists():
                _pool(_closed_work, seeds, workers, (p["model"], p["overrides"], mode)).to_csv(f, index=False)
            df = pd.read_csv(f)
            rows.append(dict(policy=label, belief_input=mode, episodes=len(df), success=df.success.mean(),
                             collision=df.collided.mean(), timeout=df.timeout.mean(),
                             time_s=df[df.success].time_s.mean(), creep_zone_speed=df.creep_zone_mean_speed.mean(),
                             stopped_s=df.ego_stopped_time_s.mean(), commit_speed=df.commit_speed.mean(),
                             commit_vis_m=df.commit_vis_m.mean()))
            print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "closedloop_table.csv", index=False)
    print(t.round(3).to_string(index=False))


# ----------------------------------------------------------------------------- plots

BANDS = {"far  s < 92 m": (0, 92), "corner  92-100 m": (92, 100), "stop line  100 m - CZ": (100, 104.5)}
BAND_COL = ("#2a78d6", "#eb6834", "#1baf7a")
ARM_COL = {"D": "#2a78d6", "E": "#eb6834"}


def plot(out: Path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    files = sorted(out.glob("onestep_*.csv.gz"))
    if not files:
        sys.exit(f"no onestep results in {out}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    pre = df[~df.in_cz & df.s.notna()].copy()
    e = pre[pre.arm == "E"]
    sbins = np.arange(70, 105.5, 1.5)

    # 1. belief effect: actual - hidden_empty, and threat - actual, vs position
    for label, d in e.groupby("policy"):
        d = d.assign(xb=pd.cut(d.s, sbins))
        g = d.groupby("xb", observed=True)
        x = [b.mid for b in g.size().index]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.plot(x, (g.accel.mean() - g.cf_hidden_empty.mean()).values, color="#2a78d6", lw=2,
                label="actual belief minus 'hidden part empty'")
        ax.plot(x, (g.cf_hidden_threat.mean() - g.accel.mean()).values, color="#eb6834", lw=2,
                label="'car at 9 m/s in nearest hidden cell' minus actual")
        ax.set_xlabel("ego position along route s [m]  (CZ entry 104.5)", color=MUTED, fontsize=9)
        ax.set_ylabel("change in commanded accel. [m/s²]", color=MUTED, fontsize=9)
        ax.set_title(f"{label}: what the belief about the hidden part does to the action", color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        _style(ax)
        fig.tight_layout(); fig.savefig(out / f"effect_vs_position_{label.replace(' ', '_')}.png", dpi=150); plt.close(fig)

    # 2. dose-response: accel vs hidden-mass multiplier, per position band
    for label, d in e.groupby("policy"):
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        xs = [0.0, 0.5, 1.0, 2.0, 4.0]
        for (band, (lo, hi)), col in zip(BANDS.items(), BAND_COL):
            m = d[(d.s >= lo) & (d.s < hi)]
            ys = [m.cf_scale_0.mean(), m["cf_scale_0.5"].mean(), m.accel.mean(), m.cf_scale_2.mean(), m.cf_scale_4.mean()]
            ax.plot(xs, ys, "-o", color=col, lw=2, ms=6, mec="white", mew=1.5, label=f"{band}  (n={len(m)})")
        ax.set_xlabel("belief mass in hidden cells x multiplier (1 = actual)", color=MUTED, fontsize=9)
        ax.set_ylabel("mean commanded accel. [m/s²]", color=MUTED, fontsize=9)
        ax.set_title(f"{label}: dose-response to hidden-traffic belief", color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        _style(ax)
        fig.tight_layout(); fig.savefig(out / f"dose_response_{label.replace(' ', '_')}.png", dpi=150); plt.close(fig)

    # 3. saliency map: d accel per +0.3 occupancy at 9 m/s, by cell distance x ego position
    for label, d in e.groupby("policy"):
        d = d.assign(xb=pd.cut(d.s, sbins))
        g = d.groupby("xb", observed=True)
        x = np.array([b.mid for b in g.size().index])
        sal = np.stack([(g[f"cf_sal_{c}"].mean() - g.accel.mean()).values for c in range(N_CELLS)])
        lim = max(np.nanmax(np.abs(sal)), 1e-3)
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        im = ax.pcolormesh(np.append(x - 0.75, x[-1] + 0.75), np.arange(N_CELLS + 1) * 5.0, sal, cmap="RdBu",
                           norm=TwoSlopeNorm(0.0, -lim, lim), shading="flat")
        ax.plot(x, g.vis_m.mean().values, color=INK, lw=1.5, label="mean visible length of o1")
        ax.set_ylim(0, 60)
        ax.set_xlabel("ego position along route s [m]  (CZ entry 104.5)", color=MUTED, fontsize=9)
        ax.set_ylabel("cell distance from the CZ along o1 [m]", color=MUTED, fontsize=9)
        ax.set_title(f"{label}: accel. change for +{SAL_DELTA} car probability (9 m/s) in one cell", color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
        cb = fig.colorbar(im, ax=ax); cb.set_label("Δ commanded accel. [m/s²]  (red = brakes)", color=MUTED, fontsize=9)
        _style(ax)
        fig.tight_layout(); fig.savefig(out / f"saliency_{label.replace(' ', '_')}.png", dpi=150); plt.close(fig)

    # 4. accel vs commit risk near the corner, D vs E per layout (correlational)
    near = pre[(pre.s >= 95) & (pre.s < 104.5) & pre.risk.notna()].copy()
    rb = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    for layout, dl in near.groupby("layout"):
        fig, ax = plt.subplots(figsize=(5.6, 3.8))
        for label, d in dl.groupby("policy"):
            arm = d.arm.iloc[0]
            g = d.assign(rb=pd.cut(d.risk, rb)).groupby("rb", observed=True)
            m = g.accel.mean()[g.size() >= 20]
            ax.plot([b.mid for b in m.index], m.values, "-o", color=ARM_COL[arm], lw=2 if "pilot" in label or label.endswith("s0") else 1,
                    ms=5, mec="white", mew=1.2, label=label, alpha=1.0)
        ax.set_xscale("symlog", linthresh=0.02)
        ax.set_xlabel("belief commit risk (P car in CZ during ego's crossing window)", color=MUTED, fontsize=9)
        ax.set_ylabel("mean commanded accel. [m/s²]", color=MUTED, fontsize=9)
        ax.set_title(f"{layout}: action vs belief risk, ego 95 m to CZ (D does not see the belief)", color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        _style(ax)
        fig.tight_layout(); fig.savefig(out / f"accel_vs_risk_{layout}.png", dpi=150); plt.close(fig)

    # 5. single episodes: belief evolution and actual vs hidden-empty action (E, episodes with a hidden car)
    for label, d in e.groupby("policy"):
        cand = d[d.car_hidden_rel & (d.s > 95)].groupby("seed").size().sort_values(ascending=False)
        for seed in cand.index[:3]:
            ep = df[(df.policy == label) & (df.seed == seed)]
            b = ep[[f"b{c}" for c in range(N_CELLS)]].to_numpy().T
            fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
            im = a0.pcolormesh(np.append(ep.t, ep.t.iloc[-1] + 0.2), np.arange(N_CELLS + 1) * 5.0, b, cmap="Blues",
                               vmin=0, vmax=1, shading="flat")
            gt = ep[[f"g{c}" for c in range(N_CELLS)]].to_numpy()
            ti, ci = np.nonzero(gt > 0)
            a0.plot(ep.t.to_numpy()[ti] + 0.1, ci * 5.0 + 2.5, "o", ms=3, color="#eb6834", label="true car")
            a0.plot(ep.t, ep.vis_m, color=INK, lw=1.5, label="visible length")
            a0.set_ylim(0, 60)
            a0.set_ylabel("distance from CZ along o1 [m]", color=MUTED, fontsize=9)
            fig.colorbar(im, ax=[a0, a1], fraction=0.04).set_label("belief: P(car in cell)", color=MUTED, fontsize=9)
            a0.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.06), ncol=2, labelcolor=INK)
            a1.plot(ep.t, ep.accel, color="#eb6834", lw=2, label="actual")
            a1.plot(ep.t, ep.cf_hidden_empty, color="#2a78d6", lw=2, label="same step, hidden part believed empty")
            tc = ep[ep.committed].t
            for ax in (a0, a1):
                if len(tc):
                    ax.axvline(tc.iloc[0], color=MUTED, lw=1, ls="--")
                _style(ax)
            a1.set_ylabel("commanded accel. [m/s²]", color=MUTED, fontsize=9)
            a1.set_xlabel(f"time [s]   (dashed: commitment; outcome: {ep.outcome.dropna().iloc[-1] if ep.outcome.notna().any() else '?'})",
                          color=MUTED, fontsize=9)
            a1.legend(frameon=False, fontsize=8, labelcolor=INK)
            fig.suptitle(f"{label}, seed {seed}: belief evolution and the action it produces", color=INK, fontsize=10, x=0.02, ha="left")
            fig.savefig(out / f"episode_{label.replace(' ', '_')}_{seed}.png", dpi=150); plt.close(fig)

    # summary numbers
    rows = []
    for label, d in e.groupby("policy"):
        for band, (lo, hi) in BANDS.items():
            m = d[(d.s >= lo) & (d.s < hi)]
            rows.append(dict(policy=label, band=band, steps=len(m), accel=m.accel.mean(),
                             effect_vs_hidden_empty=(m.accel - m.cf_hidden_empty).mean(),
                             effect_threat=(m.cf_hidden_threat - m.accel).mean(),
                             effect_prior=(m.cf_prior - m.accel).mean(), effect_zero=(m.cf_zero - m.accel).mean(),
                             abs_effect_hidden_empty=(m.accel - m.cf_hidden_empty).abs().mean()))
    t = pd.DataFrame(rows)
    t.to_csv(out / "onestep_effects.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("written:", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["onestep", "closedloop", "plot"])
    ap.add_argument("--source", choices=["pilot", "study"], default="pilot")
    ap.add_argument("--study-out", type=Path, default=Path.home() / "agv-artifacts" / "pomdp_study")
    ap.add_argument("--out", type=Path, default=None, help="default: <study-out>/belief_actions_<source>")
    ap.add_argument("--episodes", type=int, default=None, help="default 100 (onestep) / 200 (closedloop)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, help="policy labels to run")
    args = ap.parse_args()
    out = args.out or args.study_out / f"belief_actions_{args.source}"
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "plot":
        return plot(out)
    below_normal_priority()
    pols = policies(args.source, args.study_out)
    if args.only:
        pols = {k: v for k, v in pols.items() if k in args.only}
    if not pols:
        sys.exit("no policies found")
    if args.step == "onestep":
        onestep(out, pols, args.episodes or 100, args.workers)
    else:
        closedloop(out, pols, args.episodes or 200, args.workers)


if __name__ == "__main__":
    main()
