"""POMDP: how the belief over the occluded approach evolves during one episode (one policy, one episode per figure).

Drives a policy under the corner occlusion and draws a space-time picture of approach o1:
- background: the belief's occupancy P(car in cell) for every 5 m cell (0-105 m upstream of the conflict
  zone) at every step (the actor-side grid filter, run passively unless the policy itself uses it);
- orange line: the far end of the contiguous visible stretch of o1 (the road below it is seen);
- dots: where the cars really are (simulator truth, for display only): filled = in view, hollow = hidden;
- 40 m guide: the stretch a 10 m/s car covers while the ego clears the conflict zone (about 4 s);
- vertical lines: commitment (the ego can no longer stop before the conflict zone) and entry.
Lower panels: the ego's speed and distance to the conflict zone, and the belief's commit risk
P(an o1 car occupies the conflict zone if the ego commits now).

  python belief_timeline.py --policy "C2 s1" --layout L2 --seeds 480012 [--cfg p_detect=0.7 ...] [--tag X]
  python belief_timeline.py --model path/to.zip --name E_tok_s0 --layout L1 --seeds ...

Policies by label are the ablation runs of belief_vs_creeping.POLICIES (final.zip). Outputs:
<out>/<layout>_<name>_<seed><tag>.png and the per-step trace CSV next to it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pomdp_v1"))
import run_study as RS  # noqa: E402

RS.setup_env()
DEFAULT_OUT = Path.home() / "agv-artifacts" / "pomdp_v2" / "belief_timeline"
N_CELLS, CELL_M = 21, 5.0
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
ORANGE = "#eb6834"


def _parse(kv: list[str]) -> dict:
    out = {}
    for item in kv:
        k, v = item.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        else:
            v = {"true": True, "false": False}.get(v.lower(), v)
        out[k] = v
    return out


def trace(model: str, cfg_over: dict, seed: int):
    import pandas as pd
    from stable_baselines3 import PPO

    import run_pomdp_eval as E
    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **cfg_over)
    env = make_continuous_env(cfg)
    row, _, tr = E._episode(env, seed, PPO.load(model, device="cpu"), cfg, trace=True)
    env.reset(seed=int(seed))
    cz = P.compute_conflict_zone(env)
    env.close()
    tr["gap_to_cz"] = cz.s_entry - tr.s
    return row, pd.DataFrame(tr)


def plot(row: dict, tr, title: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    t = tr.t.to_numpy()
    b = np.clip(tr[[f"b{c}" for c in range(N_CELLS)]].to_numpy(), 0, 1)
    g = tr[[f"g{c}" for c in range(N_CELLS)]].to_numpy() > 0
    f = tr[[f"f{c}" for c in range(N_CELLS)]].to_numpy()
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
    commit_t = row.get("commit_t")
    entry_t = row.get("entry_t")
    outcome = "collision" if row["collided"] else ("timeout" if row["timeout"] else "success")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlecolor": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.2), sharex=True, gridspec_kw=dict(height_ratios=[3.2, 1, 1], hspace=0.12))
    ax = axes[0]
    im = ax.pcolormesh(np.r_[t - dt / 2, t[-1] + dt / 2], np.arange(N_CELLS + 1) * CELL_M, b.T, cmap=cmap, vmin=0, vmax=1,
                       shading="flat", rasterized=True)
    ax.step(t, np.minimum(tr.vis_m, N_CELLS * CELL_M), where="mid", color=ORANGE, lw=2)
    ii, cc = np.nonzero(g)
    seen = f[ii, cc] >= 1.0
    yc = (cc + 0.5) * CELL_M
    ax.scatter(t[ii][seen], yc[seen], s=16, color=INK, zorder=3, linewidths=0)
    ax.scatter(t[ii][~seen], yc[~seen], s=16, facecolors=SURFACE, edgecolors=INK, linewidths=1.0, zorder=3)
    ax.axhline(40, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(t[0], 41, "  40 m: covered by a 10 m/s car while the ego clears the zone", color=INK2, fontsize=8, va="bottom")
    ax.set_ylabel("distance upstream of the conflict zone (m)")
    ax.set_ylim(0, N_CELLS * CELL_M)
    ax.set_title(f"{title}: {outcome}, {row['time_s']:.1f} s", loc="left", fontsize=11)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01, aspect=40)
    cb.set_label("belief: P(car in cell)", color=INK2)
    cb.outline.set_visible(False)
    handles = [Line2D([], [], color=ORANGE, lw=2, label="end of the visible stretch"),
               Line2D([], [], marker="o", ls="", color=INK, ms=5, label="true car, in view"),
               Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=INK, ms=5, label="true car, hidden")]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=8)

    axes[1].plot(t, tr.v, color="#2a78d6", lw=2, label="ego speed (m/s)")
    axes[1].plot(t, np.clip(tr.gap_to_cz, 0, None) / 5.0, color=INK2, lw=1.2, ls=(0, (2, 2)), label="distance to zone (m) / 5")
    axes[1].set_ylabel("ego")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    axes[1].set_ylim(bottom=0)
    if "risk" in tr:
        axes[2].plot(t, tr.risk, color="#2a78d6", lw=2)
    axes[2].set_ylabel("commit risk")
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("time (s)")
    for a in axes:
        a.grid(axis="y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for spine in ("top", "right"):
            a.spines[spine].set_visible(False)
        for x, lab in ((commit_t, "commit"), (entry_t, "enters zone")):
            if x == x and x is not None:
                a.axvline(x, color=INK, lw=1.0, ls="-" if lab == "commit" else (0, (1, 2)))
    for x, lab in ((commit_t, "commit"), (entry_t, "enters zone")):
        if x == x and x is not None:
            axes[0].text(x, N_CELLS * CELL_M, f" {lab}", color=INK, fontsize=8, va="top", rotation=90, ha="right")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    import belief_vs_creeping as BVC

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", help="label in belief_vs_creeping.POLICIES, e.g. 'C2 s1'")
    ap.add_argument("--model", help="explicit checkpoint instead of --policy")
    ap.add_argument("--name", default=None)
    ap.add_argument("--layout", default="L2", choices=list(RS.LAYOUTS))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--cfg", nargs="*", default=[], help="extra config overrides KEY=VALUE")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    model = args.model or str(BVC.ABLATIONS / BVC.POLICIES[args.policy][0] / "final.zip")
    name = args.name or (args.policy or Path(model).stem).replace(" ", "_")
    cfg = dict(RS.COMMON, approach_model=str(RS.PRIOR), **RS.LAYOUTS[args.layout], **_parse(args.cfg))
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        row, tr = trace(model, cfg, seed)
        stem = f"{args.layout}_{name}_{seed}{args.tag}"
        tr.to_csv(args.out / f"{stem}_trace.csv", index=False)
        extra = " ".join(args.cfg)
        plot(row, tr, f"{args.layout}, {args.policy or name}, seed {seed}" + (f" ({extra})" if extra else ""), args.out / f"{stem}.png")
        print(stem, "collided" if row["collided"] else ("timeout" if row["timeout"] else "success"),
              f"commit_t {row['commit_t']:.1f} vis@commit {row['commit_vis_m']:.0f} m", flush=True)


if __name__ == "__main__":
    main()
