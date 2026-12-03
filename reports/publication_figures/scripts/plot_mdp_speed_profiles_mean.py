"""Mean +- 1 SD speed profiles of the MDP policies on one figure (50 test seeds each)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

D = Path("C:/Users/aha173/agv-artifacts/continuous/profiles_mdp")
df = pd.read_csv(D / "profiles.csv")


def _fix(e):   # in-intersection distance was aliased to 0 in the rollout: rebuild by integrating speed
    e = e.copy(); inside = (e.s == 0.0).to_numpy()
    if inside.sum() > 1:   # only data from the first rollout version (distance aliased to 0 inside)
        e.loc[inside, "s"] = np.cumsum(e.v.to_numpy()[inside] * 0.2)
    return e


df = pd.concat([_fix(e) for _, e in df.groupby(["run", "seed"])], ignore_index=True)
# fixed categorical order (reference palette slots 1-5)
POL = [("C5_scratch_creepR_seed0", "C5  scratch + creeping reward", "#2a78d6"),
       ("C4_scratch_baseR_seed0", "C4 s0  scratch + base (rush)", "#eb6834"),
       ("C4_scratch_baseR_seed1", "C4 s1  scratch + base (freeze)", "#1baf7a"),
       ("C1_creepBC_creepR_seed1", "C1  creeping BC + creeping reward", "#eda100"),
       ("C2_stopgoBC_baseR_seed0", "C2  stop-or-go BC + base reward", "#e87ba4")]
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e6e6e3", "#fcfcfb"
ZONE0, STOP, EXIT = -12.1, 0.0, 19.8
MIN_N_T = 25  # time panel: at least half the episodes still running (survivors are biased slow)
MIN_N = 10   # show a bin only if at least this many episodes pass through it

plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK})
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, facecolor=SURF, gridspec_kw=dict(width_ratios=[1.35, 1]))
for ax in axes:
    ax.set_facecolor(SURF); ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
ax = axes[0]
ax.fill_between([ZONE0, EXIT], 0.8, 4.8, color="#d3e2f6", lw=0, zorder=1)
axes[1].axhspan(0.8, 4.8, color="#eef3fb", lw=0, zorder=0)
ax.axvspan(ZONE0, EXIT, color="#f3f6fb", lw=0, zorder=0)
for x, lab, y in [(ZONE0, "creep zone start", 10.35), (STOP, "stop line", 9.85), (EXIT, "exit lane", 10.35)]:
    ax.axvline(x, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(x + 0.5, y, lab, color=MUTED, fontsize=8, va="bottom")
ax.text(ZONE0 + 0.5, 0.95, "creep band", color=MUTED, fontsize=8, va="bottom")
axes[1].text(21.9, 0.95, "creep band 0.8-4.8 m/s", ha="right", color=MUTED, fontsize=8, va="top")

summary = []
for run, lab, col in POL:
    d = df[df.run == run].copy()
    # position: per-episode speed interpolated on a 1 m grid, then mean/SD over episodes
    grid = np.arange(-44, 46, 1.0)
    V = np.full((d.seed.nunique(), len(grid)), np.nan)
    for i, (_, e) in enumerate(d.groupby("seed")):
        s, v = e.s.to_numpy(), e.v.to_numpy()
        ok = (grid >= s.min()) & (grid <= s.max())
        V[i, ok] = np.interp(grid[ok], s, v)
    n = np.sum(~np.isnan(V), 0); m = np.nanmean(V, 0); sd = np.nanstd(V, 0)
    k = n >= MIN_N
    axes[0].fill_between(grid[k], (m - sd)[k], (m + sd)[k], color=col, alpha=0.16, lw=0, zorder=2)
    axes[0].plot(grid[k], m[k], color=col, lw=2.6, zorder=3, label=lab)
    # time: same on a 0.2 s grid
    tg = np.round(np.arange(0.2, 22.21, 0.2), 1)
    W = d.pivot_table(index="seed", columns="t", values="v").reindex(columns=tg)
    nt = W.notna().sum(0).to_numpy(); mt = W.mean(0).to_numpy(); st = W.std(0, ddof=0).to_numpy()
    kt = nt >= MIN_N_T
    axes[1].fill_between(tg[kt], (mt - st)[kt], (mt + st)[kt], color=col, alpha=0.16, lw=0, zorder=2)
    axes[1].plot(tg[kt], mt[kt], color=col, lw=2.6, zorder=3)
    pre = (grid >= ZONE0) & (grid < 0) & k
    summary.append((lab, np.nanmin(m[pre]) if pre.any() else np.nan, grid[pre][np.nanargmin(m[pre])] if pre.any() else np.nan))

axes[0].set_xlim(-44, 45); axes[0].set_ylim(-0.3, 10.8)
axes[1].set_xlim(0, 22.2)
axes[0].set_xlabel("position along the route relative to the stop line [m]")
axes[1].set_xlabel("time since episode start [s]")
axes[0].set_ylabel("speed [m/s]")
axes[0].set_title("Speed against position", loc="left", color=INK, fontsize=10.5)
axes[1].set_title("Speed against time", loc="left", color=INK, fontsize=10.5)
fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=9)
fig.text(0.01, 0.005, f"Thick line: mean over 50 test episodes (seeds 201000-201049); band: mean +- 1 SD. "
         f"Drawn only where >= {MIN_N} episodes (position) or >= {MIN_N_T} of 50 (time) are still running; ended episodes drop out.",
         color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
fig.savefig(Path(__file__).resolve().parents[1] / "fig_mdp_speed_profiles_mean.png", dpi=150, facecolor=SURF)
print(D / "velocity_profiles_mean.png")
for r in summary:
    print(f"{r[0]:40s} min mean speed before stop line {r[1]:.2f} m/s at {r[2]:+.0f} m")
