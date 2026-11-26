import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

D = Path("C:/Users/aha173/agv-artifacts/continuous/profiles_mdp")
df = pd.read_csv(D / "profiles.csv")
# inside the intersection the rollout's distance counter was aliased to 0: rebuild it by integrating speed (0.2 s steps)
def _fix(e):
    e = e.copy(); inside = (e.s == 0.0).to_numpy()
    if inside.sum() > 1:   # only data from the first rollout version (distance aliased to 0 inside)
        e.loc[inside, "s"] = np.cumsum(e.v.to_numpy()[inside] * 0.2)
    return e
df = pd.concat([_fix(e) for _, e in df.groupby(["run", "seed"])], ignore_index=True)
PANELS = [("C5_scratch_creepR_seed0", "Scratch + creeping reward (C5 s0)"),
          ("C4_scratch_baseR_seed0", "Scratch + base reward (C4 s0)"),
          ("C4_scratch_baseR_seed1", "Scratch + base reward (C4 s1)"),
          ("C1_creepBC_creepR_seed1", "Creeping BC + creeping reward (C1 s1)"),
          ("C2_stopgoBC_baseR_seed0", "Stop-or-go BC + base reward (C2 s0)")]
COL = {"success": "#8a8a86", "collision": "#d03b3b", "timeout": "#fab219"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e6e6e3"
ZONE0, STOP, EXIT = -12.1, 0.0, 19.8   # creep zone start (22 m from centre), stop line, exit lane (measured)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(len(PANELS), 2, figsize=(11, 2.3 * len(PANELS)), sharex="col", sharey=True,
                         facecolor="#fcfcfb")
for i, (run, title) in enumerate(PANELS):
    d = df[df.run == run]
    for j, (xcol, xlab) in enumerate([("s", "position along route relative to the stop line [m]"), ("t", "time [s]")]):
        ax = axes[i, j]
        ax.set_facecolor("#fcfcfb")
        if xcol == "s":
            ax.axvspan(ZONE0, EXIT, ymin=0, ymax=1, color="#eef3fb", lw=0)
            ax.fill_between([ZONE0, EXIT], 0.8, 4.8, color="#cfe0f7", lw=0)
            for x, lab in [(ZONE0, "zone start"), (STOP, "stop line"), (EXIT, "exit lane")]:
                ax.axvline(x, color=MUTED, lw=0.8, ls=(0, (3, 3)))
                if i == 0:
                    ax.text(x + 0.6, 9.3, lab, ha="left", va="center", color=MUTED, fontsize=7.5)
        else:
            ax.axhspan(0.8, 4.8, color="#eef3fb", lw=0)
        for oc in ["success", "timeout", "collision"]:
            for _, e in d[d.outcome == oc].groupby("seed"):
                ax.plot(e[xcol], e.v, color=COL[oc], lw=0.9 if oc != "success" else 0.7,
                        alpha=0.9 if oc != "success" else 0.45, zorder=3 if oc != "success" else 2)
                if oc == "collision":
                    ax.plot(e[xcol].iloc[-1], e.v.iloc[-1], "x", color=COL[oc], ms=6, mew=1.6, zorder=4)
        ax.set_ylim(-0.3, 10)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            n = d.groupby("seed").outcome.first().value_counts()
            ax.set_ylabel("speed [m/s]")
            ax.set_title(f"{title}   S {n.get('success', 0)} / C {n.get('collision', 0)} / T {n.get('timeout', 0)} of 50",
                         loc="left", color=INK, fontsize=9.5, pad=4)
            ax.set_xlim(-48, 45)
        else:
            ax.set_xlim(0, 22.5)
        if i == len(PANELS) - 1:
            ax.set_xlabel(xlab)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=COL["success"], lw=1.5, label="success"),
     Line2D([], [], color=COL["timeout"], lw=1.5, label="timeout"),
     Line2D([], [], color=COL["collision"], lw=1.5, marker="x", label="collision (x = impact)"),
     plt.Rectangle((0, 0), 1, 1, color="#cfe0f7", label="creep band 0.8-4.8 m/s (inside creep zone)")]
fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(Path(__file__).resolve().parents[1] / "fig_mdp_speed_profiles_episodes.png", dpi=150, facecolor=fig.get_facecolor())
print(D / "velocity_profiles.png")

# summary: speed at stop line (crossing s=0) and min speed in the pre-stop-line part of the zone
rows = []
for (run, seed), e in df.groupby(["run", "seed"]):
    pre = e[(e.s >= ZONE0) & (e.s < 0)]
    box = e[(e.s >= 0) & (e.s < EXIT)]
    rows.append(dict(run=run, outcome=e.outcome.iloc[0], v_pre_mean=pre.v.mean(), v_pre_min=pre.v.min(),
                     v_box_mean=box.v.mean(), t_pre=0.2 * len(pre), t_box=0.2 * len(box)))
s = pd.DataFrame(rows)
print(s.groupby("run")[["v_pre_mean", "v_pre_min", "v_box_mean", "t_pre", "t_box"]].median().round(2))
