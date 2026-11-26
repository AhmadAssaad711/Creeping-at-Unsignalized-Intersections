"""Speed profiles with no building vs realistic occlusion (mutual line of sight + 1.5 s NPC reaction), same 50 seeds
(580000-580049). MDP-trained C5 s0, C1 s1, C4 s0 vs POMDP-trained (3.17: old occlusion + p_detect 0.7) FS_creep s0/s1,
FS_base s0. Data: agv-artifacts/pomdp_v2/info_profiles/profiles.csv (scratchpad script info_profiles.py, copied here
as occlusion_speed_rollouts.py). Position is relative to the ego's conflict-zone entry."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path.home() / "agv-artifacts" / "pomdp_v2" / "info_profiles"
OUT = Path(__file__).resolve().parents[1]
df = pd.read_csv(D / "profiles.csv")
# Route-position glitch (pomdp.ego_route_s, plain version): on single steps the ego is matched to the straight-through
# lane and s jumps to the route length minus the conflict-zone entry (115.92 m). Those steps are dropped and the
# commitment is recomputed from the remaining steps: first step with s >= 0 or v^2/12 > -s.
df = df[(df.s - 115.92).abs() > 0.01].copy()
df["commit"] = 0
_c = (df.s >= 0) | (df.v ** 2 / 12.0 > -df.s)
df.loc[df[_c].groupby(["policy", "cond", "seed"]).head(1).index, "commit"] = 1
PANELS = [("C5_s0", "MDP-trained: scratch + creeping reward (C5 s0)"),
          ("C1_s1", "MDP-trained: creeping BC + creeping reward (C1 s1)"),
          ("C4_s0", "MDP-trained: scratch + base reward (C4 s0)"),
          ("FS_creep_s0", "POMDP-trained: scratch + creeping reward (FS_creep s0)"),
          ("FS_creep_s1", "POMDP-trained: scratch + creeping reward (FS_creep s1)"),
          ("FS_base_s0", "POMDP-trained: scratch + base reward (FS_base s0)")]
COND = [("noocc", "no building", "#2a78d6"), ("occm", "realistic occlusion", "#eb6834")]
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e6e6e3", "#fcfcfb"
GRID_S = np.arange(-50, 30, 1.0)
MIN_N = 10

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK})
fig, axes = plt.subplots(3, 2, figsize=(12, 9.6), sharex=True, sharey=True, facecolor=SURF)
rows = []
for ax, (pol, title) in zip(axes.T.ravel(), PANELS):
    ax.set_facecolor(SURF); ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    txt = []
    for cond, lab, col in COND:
        d = df[(df.policy == pol) & (df.cond == cond)]
        V = np.full((d.seed.nunique(), len(GRID_S)), np.nan)
        for i, (_, e) in enumerate(d.groupby("seed")):
            e = e.sort_values("t")
            s, v = e.s.to_numpy(), e.v.to_numpy()
            s = np.maximum.accumulate(s)   # monotone for interpolation (the ego never reverses)
            ok = (GRID_S >= s.min()) & (GRID_S <= s.max())
            V[i, ok] = np.interp(GRID_S[ok], s, v)
        n = np.sum(~np.isnan(V), 0); m = np.nanmean(V, 0); sd = np.nanstd(V, 0); k = n >= MIN_N
        ax.fill_between(GRID_S[k], (m - sd)[k], (m + sd)[k], color=col, alpha=0.16, lw=0)
        ax.plot(GRID_S[k], m[k], color=col, lw=2.4, label=lab)
        ep = d.groupby("seed")
        com = d[d.commit == 1].groupby("seed").first()
        out = ep.outcome.first()
        rows.append(dict(policy=pol, cond=cond, success=(out == "success").mean(), collision=(out == "collision").mean(),
                         timeout=(out == "timeout").mean(), commit_s=com.s.mean(), commit_v=com.v.mean(),
                         commit_t=com.t.mean(), vis_at_commit=com.vis.mean() if cond == "occm" else np.nan,
                         v_min_pre=np.nanmin(np.where((GRID_S < 0) & k, m, np.nan))))
        if len(com):
            ax.plot(com.s.mean(), com.v.mean(), "o", ms=8, mfc=col, mec=SURF, mew=2, zorder=5)
        c = (out == "collision").mean() * 100
        txt.append(f"{lab}: commit {com.s.mean():+.1f} m at {com.v.mean():.1f} m/s, coll {c:.0f} %")
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    ax.text(0.01, 0.03, "\n".join(txt), transform=ax.transAxes, fontsize=7.8, color=MUTED, va="bottom")
    ax.set_xlim(-50, 28); ax.set_ylim(-0.3, 10.5)
for ax in axes[-1]:
    ax.set_xlabel("position relative to the conflict-zone entry [m]")
for ax in axes[:, 0]:
    ax.set_ylabel("speed [m/s]")
axes[0, 0].text(0.4, 10.0, "conflict zone", color=MUTED, fontsize=8)
h = [plt.Line2D([], [], color=c, lw=2.4, label=l) for _, l, c in COND] + \
    [plt.Line2D([], [], ls="", marker="o", ms=8, mfc=MUTED, mec=SURF, label="mean commitment point")]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.005, "Mean over 50 episodes (seeds 580000-580049), band +- 1 SD, same seeds in both conditions. "
         "Commitment: first step at which the ego can no longer stop before the conflict zone (v^2/12 > distance).",
         color=MUTED, fontsize=7.8)
fig.tight_layout(rect=(0, 0.02, 1, 0.965))
fig.savefig(OUT / "fig_occlusion_speed_profiles.png", dpi=150, facecolor=SURF)
t = pd.DataFrame(rows)
t.to_csv(D / "summary.csv", index=False)
pd.set_option("display.width", 200)
print(t.round(2).to_string(index=False))
