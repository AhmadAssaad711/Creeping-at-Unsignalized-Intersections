"""Mechanism plots for the POMDP study (creeping.pomdp).

``plot_scenes``: matched controlled scenes. Spawning off, road cleared, ego on o0 at route position
``ego_s`` with speed ``ego_v``; the same scene with o1 empty or with one car ``car = (d upstream of the
CZ, speed)`` going straight. Per policy (one column each): ego speed, contiguous visible distance along
o1, commit-now risk over time (reveal = first detection, dotted; commitment, dashed) and the belief
occupancy over cells and time in the occupied scene with the simulator truth overlaid.

``plot_calibration``: belief calibration in occluded cells from ``run_pomdp_eval`` calibration tables.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
EMPTY_C, OCC_C = "#2a78d6", "#eb6834"                      # categorical slots 1-2
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]     # slots 1-4, fixed order


def scene(cfg_kw: dict, cars, ego_s: float, ego_v: float):
    from highway_env import utils

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    env = make_continuous_env(replace(ContinuousRouteConfig(), spawn_probability=0.0, **cfg_kw))
    env.reset(seed=0)
    u = env.unwrapped
    ego, road, net = u.vehicle, u.road, u.road.network
    road.vehicles = [ego]
    lane = net.get_lane(("o0", "ir0", 0))
    ego.lane_index = ego.target_lane_index = ("o0", "ir0", 0)
    ego.lane = lane
    ego.position, ego.heading, ego.speed = lane.position(ego_s, 0.0), lane.heading_at(ego_s), ego_v
    env.prev_position = np.asarray(ego.position, dtype=float).copy()
    cz = P.compute_conflict_zone(env)
    cls = utils.class_from_path(u.config["other_vehicles_type"])
    o1 = net.get_lane(("o1", "ir1", 0))
    for d, v in cars:
        car = cls.make_on_lane(road, ("o1", "ir1", 0), longitudinal=(cz.x0 - d) - o1.position(0, 0)[0], speed=v)
        car.plan_route_to("o3")
        road.vehicles.append(car)
    env._pomdp.reset()
    return env, env._observe()[0], cz


def rollout(model, cfg_kw: dict, cars, ego_s: float, ego_v: float):
    from creeping import pomdp as P

    env, obs, cz = scene(cfg_kw, cars, ego_s, ego_v)
    rows, done, info, t = [], False, {}, 0
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(a)
        t += 1
        last, ego = env._pomdp.last, env.unwrapped.vehicle
        s = P.ego_route_s(env)
        rows.append(dict(t=t / env.cfg.policy_frequency, s=s, v=float(ego.speed), vis=last["vis_contiguous_m"],
                         risk=last["commit_risk"], det=len(last["detections"]) > 0,
                         committed=bool(P.committed(s, float(ego.speed), cz) or s >= cz.s_entry),
                         occ=env._pomdp.belief.occupancy().copy(), gt=P.ground_truth_grid(env, cz).sum(axis=1)))
    out = "collision" if info.get("crashed") else ("arrived" if info.get("arrived") else "timeout")
    env.close()
    return pd.DataFrame(rows), out


def _first(df, col):
    m = df[df[col]]
    return float(m.t.iloc[0]) if len(m) else None


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def plot_scenes(policies: dict, out_png: Path, ego_s: float = 97.5, ego_v: float = 0.0, car=(40.0, 8.0), title: str = ""):
    """policies: {label: (model zip, ContinuousRouteConfig overrides)}. Writes out_png and a JSON summary."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from stable_baselines3 import PPO

    from creeping import pomdp as P

    res, summary = {}, {}
    for name, (path, kw) in policies.items():
        model = PPO.load(str(path), device="cpu")
        res[name] = {k: rollout(model, kw, cars, ego_s, ego_v) for k, cars in (("empty", []), ("occupied", [car]))}
        summary[name] = {k: dict(outcome=o, end_t=float(df.t.iloc[-1]), commit_t=_first(df, "committed"),
                                 reveal_t=_first(df, "det"))
                         for k, (df, o) in res[name].items()}
    out_png = Path(out_png)
    out_png.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    n = len(policies)
    fig, axes = plt.subplots(4, n, figsize=(4.4 * n, 11), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=[1, 1, 1, 1.2]))
    im = None
    for j, name in enumerate(policies):
        for k, colour in (("empty", EMPTY_C), ("occupied", OCC_C)):
            df, outcome = res[name][k]
            for i, col in enumerate(("v", "vis", "risk")):
                axes[i, j].plot(df.t, df[col], color=colour, lw=2, label=f"{k} o1 ({outcome})")
            ct = _first(df, "committed")
            if ct is not None:
                for i in range(3):
                    axes[i, j].axvline(ct, color=colour, lw=1, ls="--")
        df = res[name]["occupied"][0]
        rt = _first(df, "det")
        for i in range(4):
            if rt is not None:
                axes[i, j].axvline(rt, color=INK2, lw=1, ls=":")
        occ = np.stack(df["occ"].values).T
        im = axes[3, j].imshow(occ, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1,
                               extent=[df.t.iloc[0] - 0.1, df.t.iloc[-1] + 0.1, 0, P.N_CELLS * P.CELL_M])
        gt = np.stack(df["gt"].values)
        ti, ci = np.nonzero(gt > 0)
        axes[3, j].plot(df.t.values[ti], (ci + 0.5) * P.CELL_M, "o", color=OCC_C, ms=3, label="true car (simulator)")
        axes[0, j].set_title(name, color=INK, fontsize=11)
        for i in range(4):
            _style(axes[i, j])
        axes[3, j].set_xlabel("time (s)", color=INK)
    axes[0, 0].set_ylabel("ego speed (m/s)", color=INK)
    axes[1, 0].set_ylabel("visible o1 from CZ edge (m)", color=INK)
    axes[2, 0].set_ylabel("commit-now risk", color=INK)
    axes[3, 0].set_ylabel("belief: d upstream of CZ (m)\noccupied scene", color=INK)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
    axes[3, 0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01, shrink=0.25, anchor=(0.0, 0.0),
                 label="belief occupancy")
    fig.suptitle((title + "\n" if title else "") +
                 f"ego at s = {ego_s} m, {ego_v} m/s (stop line 97.5 m); o1 empty vs one car at {car[0]:.0f} m, {car[1]:.0f} m/s\n"
                 "dashed: commitment (cannot stop before the CZ at 6 m/s²); dotted: first detection of the car",
                 color=INK, fontsize=11)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return summary


def plot_calibration(items: dict, out_png: Path, title: str = "Belief calibration, occluded cells"):
    """items: {label: (calibration csv, summary json)} from run_pomdp_eval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="perfect calibration")
    for (label, (cal_csv, summ)), colour in zip(items.items(), SERIES):
        if not Path(cal_csv).exists():
            continue
        cal = pd.read_csv(cal_csv)
        cal = cal[(cal.region == "occluded") & (cal.n >= 30)]
        sj = json.loads(Path(summ).read_text())
        ax.plot(cal.mean_pred, cal.freq, "-o", color=colour, lw=2, ms=6,
                label=f"{label}: Brier {sj['brier_occluded']:.3f} (base rate {sj['brier_occluded_climatology']:.3f})")
    _style(ax)
    ax.set_xlabel("predicted occupancy (bins with n ≥ 30)", color=INK)
    ax.set_ylabel("observed frequency", color=INK)
    ax.set_title(title, color=INK, fontsize=11)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
