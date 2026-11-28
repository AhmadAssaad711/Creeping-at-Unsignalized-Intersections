"""Speed vs position for the creeping-term table: one panel per arm (no creeping terms, full creeping reward, minus
each term), one line per seed (mean over 50 test episodes, band +-1 SD), coloured by the seed's pre-registered
failure mode (section 10: freeze if timeouts >= 50 %, else rush if creep-zone speed > 6 m/s, else creep, from the
250-episode test). Shaded: the creep band (0.8-4.8 m/s) and the creep zone (12 m before to 20 m past the stop line).
Data: agv-artifacts/continuous/profiles_terms/<run>.csv (mdp_terms_rollouts.py). Arms without data say so."""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = Path("C:/Users/aha173/agv-artifacts/continuous/ablations")
D = Path("C:/Users/aha173/agv-artifacts/continuous/profiles_terms")
OUT = Path(__file__).resolve().parents[1]
PANELS = [("C4_scratch_baseR", "No creeping terms"), ("C5_scratch_creepR", "Full creeping reward"),
          ("K1_scratch_creepR_noBand", "− band bonus"), ("K2_scratch_creepR_noFast", "− too-fast penalty"),
          ("K3_scratch_creepR_noIdle", "− needless-stop penalty"), ("K4_scratch_creepR_noConflict", "− TTC conflict term")]
MODE_COL = {"creep": "#2a78d6", "rush": "#eb6834", "freeze": "#1baf7a"}
INK, MUTED, GRID, SURF, SHADE = "#0b0b0b", "#52514e", "#e6e6e3", "#fcfcfb", "#efeeea"
GRID_S = np.arange(-40, 31, 1.0)
MIN_N = 10


def mode_of(run):
    f = sorted((A / run / "selection").glob("test_*_summary.json"))
    if not f:
        return None, None
    d = json.loads(f[0].read_text())
    zv, to = d["mean_creep_zone_mean_speed"], d["timeout_rate"]
    m = "freeze" if to >= 0.5 else ("rush" if zv > 6.0 else "creep")
    return m, d


plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK})
fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True, sharey=True, facecolor=SURF)
for ax, (arm, title) in zip(axes.ravel(), PANELS):
    ax.set_facecolor(SURF)
    ax.axvspan(-12, 20, color=SHADE, lw=0, zorder=0)
    ax.axhspan(0.8, 4.8, color="#2a78d6", alpha=0.07, lw=0, zorder=0)
    ax.grid(color=GRID, lw=0.6, zorder=1); ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=2)
    files = sorted(glob.glob(str(D / f"{arm}_seed*.csv")))
    stats, used = [], []
    for f in files:
        run = Path(f).stem
        seed = run.rsplit("seed", 1)[1]
        mode, summ = mode_of(run)
        df = pd.read_csv(f)
        V = np.full((df.seed.nunique(), len(GRID_S)), np.nan)
        for i, (_, e) in enumerate(df.groupby("seed")):
            e = e.sort_values("t")
            s = np.maximum.accumulate(e.s.to_numpy()); v = e.v.to_numpy()
            ok = (GRID_S >= s.min()) & (GRID_S <= s.max())
            V[i, ok] = np.interp(GRID_S[ok], s, v)
        n = np.sum(~np.isnan(V), 0); k = n >= MIN_N
        m, sd = np.nanmean(V, 0), np.nanstd(V, 0)
        col = MODE_COL.get(mode, MUTED)
        ax.fill_between(GRID_S[k], (m - sd)[k], (m + sd)[k], color=col, alpha=0.07, lw=0, zorder=2)
        ax.plot(GRID_S[k], m[k], color=col, lw=1.8, zorder=3)
        mk = np.where(k, m, np.inf); last = int(np.argmin(mk))   # label at the slowest point of the mean
        y = m[last] - 0.35
        while any(abs(y - u) < 0.4 for u in used):
            y -= 0.4
        used.append(y)
        ax.text(GRID_S[last], y, f"s{seed}", color=col, fontsize=7.5, va="top", ha="center")
        if summ:
            stats.append(f"s{seed}: {summ['success_rate']*100:.0f}/{summ['collided_rate']*100:.0f}/"
                         f"{summ['timeout_rate']*100:.0f} %")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    if not files:
        ax.text(0.5, 0.5, "training (results pending)", transform=ax.transAxes, ha="center", color=MUTED)
    else:
        ax.text(0.01, 0.98, "S/C/T  " + "   ".join(stats[:3]) + ("\n" + "   ".join(stats[3:]) if len(stats) > 3 else ""),
                transform=ax.transAxes, fontsize=7.2, color=MUTED, va="top")
    ax.set_xlim(-40, 33); ax.set_ylim(-0.3, 10.8)
for ax in axes[-1]:
    ax.set_xlabel("position relative to the stop line [m]")
for ax in axes[:, 0]:
    ax.set_ylabel("speed [m/s]")
axes[0, 0].text(-11.5, 9.6, "creep zone", color=MUTED, fontsize=8)
axes[0, 0].text(-39, 2.6, "creep band", color="#2a78d6", fontsize=8, va="center")
h = [plt.Line2D([], [], color=c, lw=2, label=f"seed mode: {m}") for m, c in MODE_COL.items()]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.005, "One line per training seed: mean over 50 test episodes (seeds 201000-201049), band +-1 SD. "
         "Mode from the 250-episode test: freeze if timeouts >= 50 %, else rush if creep-zone speed > 6 m/s, else creep. "
         "S/C/T: success/collision/timeout.", color=MUTED, fontsize=7.5)
fig.tight_layout(rect=(0, 0.02, 1, 0.965))
fig.savefig(OUT / "fig_mdp_terms_speed_profiles.png", dpi=150, facecolor=SURF)
print("saved", OUT / "fig_mdp_terms_speed_profiles.png")
