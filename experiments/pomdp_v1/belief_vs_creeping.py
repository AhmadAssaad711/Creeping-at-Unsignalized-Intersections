"""How much does creeping improve the belief? Belief quality along the trajectories of policies trained
with and without the creeping reward, all driven under the same corner occlusion.

The belief filter is the same for every policy (grid belief, prior ``inputs/approach_model.npz``) and is
computed passively: it is NOT in the policies' observation (they are MDP-trained checkpoints driven with
deployable, occluded detections, like control C). So any difference in belief quality comes only from
how each policy drives: where it slows down, how long it spends near the corner, where it commits.

Main contrast (start fixed, reward differs): C2 (stop-or-go BC + base reward) vs C3 (stop-or-go BC + base
+ creeping reward). References: C1 (creeping BC + creeping reward) and C5 (scratch + creeping reward).

Per step before the ego enters the conflict zone (CZ), against simulator truth on approach o1:
- ``vis_m``: contiguous visible distance along o1;
- ``brier_rel``: Brier score of the belief's cell occupancy over the *relevant* cells, d < 40 m from the
  CZ (a car at <= 10 m/s reaches the CZ within the ~4 s the ego needs to clear it);
- ``brier_hid_rel``: same, only over relevant cells not fully visible (what the belief has to infer);
- ``ent_rel``: summed binary entropy of the relevant cells' occupancy [bits];
- ``brier_all``: Brier over all 21 cells (0-105 m).
Episode summaries also record these at the commitment step (first step the ego cannot stop before the CZ
at 6 m/s2; ``run_pomdp_eval``) and whether a car was present in a hidden relevant cell at commitment.

  python belief_vs_creeping.py run   [--layouts L1 L2] [--episodes 200] [--workers 3]
  python belief_vs_creeping.py plot

Seeds 480000-480199 (a fresh partition used only here). Policies: ``final.zip`` of each ablation run
(``--ablations`` folder). Runs at below-normal CPU priority so it does not slow the POMDP trainings.
Outputs: ``<out>/belief_vs_creeping/``.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_study as RS

RS.setup_env()

ABLATIONS = Path.home() / "agv-artifacts" / "continuous" / "ablations"   # override with --ablations
POLICIES = {   # label -> (run folder, start, reward)
    "C2 s0": ("C2_stopgoBC_baseR_seed0", "stop-or-go BC", "base"),
    "C2 s1": ("C2_stopgoBC_baseR_seed1", "stop-or-go BC", "base"),
    "C3 s0": ("C3_stopgoBC_creepR_seed0", "stop-or-go BC", "base + creep"),
    "C3 s1": ("C3_stopgoBC_creepR_seed1", "stop-or-go BC", "base + creep"),
    "C1 s0": ("C1_creepBC_creepR_seed0", "creeping BC", "base + creep"),
    "C1 s1": ("C1_creepBC_creepR_seed1", "creeping BC", "base + creep"),
    "C5 s0": ("C5_scratch_creepR_seed0", "scratch", "base + creep"),
}
SEEDS = list(range(480000, 480200))
REL_CELLS = 8          # d < 40 m
N_CELLS = 21


def below_normal_priority():
    if sys.platform == "win32":
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000):   # BELOW_NORMAL; spawned workers inherit it
            print("warning: could not lower the process priority", flush=True)


def bin_entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def step_metrics(tr: pd.DataFrame) -> pd.DataFrame:
    b = np.clip(tr[[f"b{c}" for c in range(N_CELLS)]].to_numpy(), 0, 1)
    g = np.minimum(tr[[f"g{c}" for c in range(N_CELLS)]].to_numpy(), 1)
    f = tr[[f"f{c}" for c in range(N_CELLS)]].to_numpy()
    r = slice(0, REL_CELLS)
    err = (b - g) ** 2
    hid = f[:, r] < 1.0
    n_hid = hid.sum(axis=1)
    out = tr[["step", "t", "s", "v", "vis_m", "risk", "committed", "in_cz"]].copy()
    out["brier_all"] = err.mean(axis=1)
    out["brier_rel"] = err[:, r].mean(axis=1)
    out["brier_hid_rel"] = np.where(n_hid > 0, (err[:, r] * hid).sum(axis=1) / np.maximum(n_hid, 1), 0.0)
    out["n_hid_rel"] = n_hid
    out["ent_rel"] = bin_entropy(b[:, r]).sum(axis=1)
    out["car_hidden_rel"] = ((g[:, r] > 0) & hid).any(axis=1)
    out["mass_on_hidden_car"] = np.where(((g[:, r] > 0) & hid).any(axis=1),
                                         (b[:, r] * ((g[:, r] > 0) & hid)).sum(axis=1) /
                                         np.maximum(((g[:, r] > 0) & hid).sum(axis=1), 1), np.nan)
    return out


def _work(job):
    seeds, model_path, overrides = job
    from stable_baselines3 import PPO

    import run_pomdp_eval as E
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **overrides)
    env = make_continuous_env(cfg)
    policy = PPO.load(model_path, device="cpu")
    eps, steps = [], []
    for s in seeds:
        row, _, tr = E._episode(env, s, policy, cfg, trace=True)
        m = step_metrics(tr).assign(seed=int(s))
        pre = m[~m.in_cz]
        at = m[m.committed].head(1)
        row.update({f"{k}_at_commit": (float(at[k].iloc[0]) if len(at) else np.nan)
                    for k in ("vis_m", "brier_rel", "brier_hid_rel", "ent_rel", "brier_all", "risk", "car_hidden_rel")})
        row.update(t_commit_to_cz=(float(m[m.in_cz].t.iloc[0] - at.t.iloc[0]) if len(at) and m.in_cz.any() else np.nan),
                   mean_brier_rel_pre_cz=float(pre.brier_rel.mean()) if len(pre) else np.nan,
                   time_near_corner_s=float(((pre.s > 95.0)).sum() / cfg.policy_frequency))
        eps.append(row)
        steps.append(m)
    env.close()
    return pd.DataFrame(eps), pd.concat(steps, ignore_index=True)


def run(out: Path, layouts, labels, episodes: int, workers: int, wait_h: float, ablations: Path = ABLATIONS):
    below_normal_priority()
    if not ablations.is_dir():
        sys.exit(f"ablation folder not found: {ablations}")
    seeds = SEEDS[:episodes]
    out.mkdir(parents=True, exist_ok=True)
    for layout in layouts:
        cfg = dict(RS.COMMON, approach_model=str(RS.PRIOR), **RS.LAYOUTS[layout])
        for label in labels:
            folder = POLICIES[label][0]
            name = f"{layout}_{label.replace(' ', '_')}"
            if (out / f"{name}_episodes.csv").exists():
                print(f"skip {name}", flush=True)
                continue
            model = ablations / folder / "final.zip"
            t0 = time.time()
            if not model.exists():
                print(f"waiting for {model}", flush=True)
            while not model.exists() and time.time() - t0 < wait_h * 3600:
                time.sleep(300)
            if not model.exists():
                print(f"missing {model}", flush=True)
                continue
            chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
            with mp.get_context("spawn").Pool(len(chunks)) as pool:
                parts = pool.map(_work, [(c, str(model), cfg) for c in chunks])
            eps = pd.concat([p[0] for p in parts]).sort_values("seed").assign(policy=label, layout=layout, model=str(model))
            st = pd.concat([p[1] for p in parts]).assign(policy=label, layout=layout)
            st.to_csv(out / f"{name}_steps.csv.gz", index=False, compression="gzip")
            eps.to_csv(out / f"{name}_episodes.csv", index=False)
            print(f"{name}: S {eps.success.mean():.3f} C {eps.collided.mean():.3f} T {eps.timeout.mean():.3f} "
                  f"vis@commit {eps.vis_m_at_commit.mean():.1f} m brier_rel@commit {eps.brier_rel_at_commit.mean():.4f} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    (out / "config.json").write_text(json.dumps(dict(seeds=f"{seeds[0]}-{seeds[-1]}", rel_cells=REL_CELLS,
                                                     policies=POLICIES, layouts={l: RS.LAYOUTS[l] for l in layouts},
                                                     common=RS.COMMON, prior=str(RS.PRIOR)), indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------- tables and plots

FAMILIES = {   # fixed order and colour (reference categorical palette, slots 1-4)
    "C2": ("C2  stop-or-go BC, base reward", "#2a78d6"),
    "C3": ("C3  stop-or-go BC, base + creep reward", "#eb6834"),
    "C1": ("C1  creeping BC, base + creep reward", "#1baf7a"),
    "C5": ("C5  scratch, base + creep reward", "#eda100"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"


def load(out: Path):
    eps = [pd.read_csv(p) for p in sorted(out.glob("*_episodes.csv"))]
    st = [pd.read_csv(p) for p in sorted(out.glob("*_steps.csv.gz"))]
    if not eps:
        sys.exit(f"no results in {out}")
    eps, st = pd.concat(eps, ignore_index=True), pd.concat(st, ignore_index=True)
    for d in (eps, st):
        d["family"] = d.policy.str.split().str[0]
    return eps, st


def table(eps: pd.DataFrame) -> pd.DataFrame:
    g = eps.groupby(["layout", "family", "policy"])
    t = g.agg(episodes=("seed", "size"), success=("success", "mean"), collision=("collided", "mean"),
              timeout=("timeout", "mean"), creep_zone_speed=("creep_zone_mean_speed", "mean"),
              time_near_corner_s=("time_near_corner_s", "mean"), commit_speed=("commit_speed", "mean"),
              commit_s=("commit_s", "mean"), vis_at_commit_m=("vis_m_at_commit", "mean"),
              brier_rel_at_commit=("brier_rel_at_commit", "mean"), brier_hidden_at_commit=("brier_hid_rel_at_commit", "mean"),
              entropy_rel_at_commit_bits=("ent_rel_at_commit", "mean"),
              car_hidden_at_commit=("car_hidden_rel_at_commit", "mean"),
              collisions_partner_hidden=("partner_detected_at_commit", lambda x: int((x == 0).sum())),
              commit_to_cz_s=("t_commit_to_cz", "median"))
    return t.reset_index()


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def _families(df):
    return [f for f in FAMILIES if f in set(df.family)]


def plot_curve(st, eps, x, y, xbins, xlabel, ylabel, title, png, layouts):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(layouts), figsize=(5.2 * len(layouts), 3.9), sharey=True, squeeze=False)
    for ax, layout in zip(axes[0], layouts):
        d = st[(st.layout == layout) & (~st.in_cz)].copy()
        d["xb"] = pd.cut(d[x], xbins)
        for fam in _families(d):
            name, col = FAMILIES[fam]
            for pol, dp in d[d.family == fam].groupby("policy"):     # one thin line per seed
                m = dp.groupby("xb", observed=True)[y].mean()
                ax.plot([b.mid for b in m.index], m.values, color=col, lw=1.0, alpha=0.45)
            m = d[d.family == fam].groupby("xb", observed=True)[y].mean()   # pooled over seeds
            ax.plot([b.mid for b in m.index], m.values, color=col, lw=2.0, label=name)
        ax.set_title(f"{layout}  ({'35 m sensor' if layout == 'L2' else '60 m sensor'})", color=INK, fontsize=10, loc="left")
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
        _style(ax)
    axes[0][0].set_ylabel(ylabel, color=MUTED, fontsize=9)
    axes[0][-1].legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def plot_at_commit(eps, col, xlabel, title, png, layouts):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(layouts), figsize=(5.2 * len(layouts), 2.9), sharex=True, squeeze=False)
    for ax, layout in zip(axes[0], layouts):
        d = eps[eps.layout == layout]
        fams = _families(d)
        for i, fam in enumerate(fams):
            name, c = FAMILIES[fam]
            for j, (pol, dp) in enumerate(d[d.family == fam].groupby("policy")):
                v = dp[col].dropna()
                ax.plot([v.mean()], [i + (j - 0.5) * 0.18], "o", ms=8, color=c, mec="white", mew=2)
                ax.text(v.mean(), i + (j - 0.5) * 0.18 + 0.27, pol.split()[1], fontsize=7, color=MUTED, ha="center")
        ax.set_yticks(range(len(fams)), [FAMILIES[f][0].split("  ")[0] for f in fams])
        ax.set_ylim(-0.7, len(fams) - 0.3)
        ax.invert_yaxis()
        ax.set_title(f"{layout}  ({'35 m sensor' if layout == 'L2' else '60 m sensor'})", color=INK, fontsize=10, loc="left")
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def plot(out: Path):
    eps, st = load(out)
    layouts = [l for l in ("L1", "L2") if l in set(eps.layout)]
    t = table(eps)
    t.to_csv(out / "belief_vs_creeping_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.round(3).to_string(index=False))
    # align each step on its episode's commitment time
    ct = eps.set_index(["layout", "policy", "seed"]).commit_t
    st["t_rel"] = st.t - ct.reindex(pd.MultiIndex.from_frame(st[["layout", "policy", "seed"]])).to_numpy()
    plot_curve(st, eps, "s", "brier_rel", np.arange(70, 105.5, 1.5), "ego position along route s [m]  (CZ entry 104.5)",
               "belief error, cells < 40 m (Brier)", "Belief error over the near approach vs ego position",
               out / "brier_vs_position.png", layouts)
    plot_curve(st, eps, "t_rel", "brier_rel", np.arange(-8, 0.01, 0.5), "time relative to commitment [s]",
               "belief error, cells < 40 m (Brier)", "Belief error over the near approach before commitment",
               out / "brier_vs_time_to_commit.png", layouts)
    plot_curve(st, eps, "s", "vis_m", np.arange(70, 105.5, 1.5), "ego position along route s [m]  (CZ entry 104.5)",
               "visible length of o1 [m]", "Visible length of the hidden approach vs ego position",
               out / "visibility_vs_position.png", layouts)
    plot_curve(st, eps, "s", "v", np.arange(70, 105.5, 1.5), "ego position along route s [m]  (CZ entry 104.5)",
               "ego speed [m/s]", "Ego speed profile before the conflict zone",
               out / "speed_vs_position.png", layouts)
    plot_at_commit(eps, "brier_rel_at_commit", "belief error at commitment, cells < 40 m (Brier)",
                   "Belief error at the commitment step (one dot per training seed)", out / "brier_at_commit.png", layouts)
    plot_at_commit(eps, "vis_m_at_commit", "visible length of o1 at commitment [m]",
                   "Visible length at the commitment step (one dot per training seed)", out / "vis_at_commit.png", layouts)
    print("written:", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["run", "plot"])
    ap.add_argument("--out", type=Path, default=RS.DEFAULT_OUT / "belief_vs_creeping")
    ap.add_argument("--layouts", nargs="+", default=["L2", "L1"])
    ap.add_argument("--policies", nargs="+", default=["C3 s0", "C3 s1", "C1 s0", "C1 s1", "C5 s0", "C2 s0", "C2 s1"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ablations", type=Path, default=ABLATIONS, help="folder holding the ablation runs")
    ap.add_argument("--wait-hours", type=float, default=3.0, help="wait this long for a missing final.zip")
    args = ap.parse_args()
    if args.step == "run":
        run(args.out, args.layouts, args.policies, args.episodes, args.workers, args.wait_hours, args.ablations)
    else:
        plot(args.out)


if __name__ == "__main__":
    main()
