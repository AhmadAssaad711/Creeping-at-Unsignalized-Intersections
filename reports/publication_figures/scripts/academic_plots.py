"""Academic versions of every data plot, one graph per file (academic/<name>.pdf/.png). Same data and processing as the
original composite scripts (plot_mdp_terms_profiles, plot_mdp_speed_profiles_mean/_episodes, plot_occlusion_speed_profiles,
inside_analysis.profiles); only the layout and styling differ. Captions: academic/CAPTIONS.md.

  python academic_plots.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import academic_style as S
from academic_style import BLUE, ORANGE, GREEN, VIOLET, PINK, AMBER, INK, MUTED, MODE_COL, BAND, ZONE
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

ART = Path("C:/Users/aha173/agv-artifacts")
R = Path(__file__).resolve().parents[3]


def interp_profiles(d, grid, s_col="s"):
    V = np.full((d.seed.nunique(), len(grid)), np.nan)
    for i, (_, e) in enumerate(d.groupby("seed")):
        e = e.sort_values("t")
        s = np.maximum.accumulate(e[s_col].to_numpy()); v = e.v.to_numpy()
        ok = (grid >= s.min()) & (grid <= s.max())
        V[i, ok] = np.interp(grid[ok], s, v)
    return V


def shade_stopline(ax, zone=(-12, 20), band=True):
    ax.axvspan(*zone, color=ZONE, lw=0, zorder=0)
    if band:
        ax.axhspan(0.8, 4.8, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)


def place_curve_labels(ax, grid, curves, window=(-12, 8), x_label=-38.5, y_first=0.75, dy=0.85):
    """Labels stacked in the empty lower-left corner, each joined by a thin leader line to its own curve's lowest point
    inside `window` (marked with a dot). Ordered by that point's height so the leaders do not cross.
    curves: (y on grid, text, colour)."""
    inw = (grid >= window[0]) & (grid <= window[1])
    anchors = []
    for y, txt, col in curves:
        yy = np.where(inw, y, np.nan)
        j = int(np.nanargmin(yy))
        anchors.append((float(grid[j]), float(y[j]), txt, col))
    anchors.sort(key=lambda r: r[1])
    for i, (x, y, txt, col) in enumerate(anchors):
        ax.plot(x, y, "o", ms=3.2, mfc=col, mec="white", mew=0.6, zorder=6)
        ax.annotate(txt, xy=(x, y), xytext=(x_label, y_first + i * dy), ha="left", va="center", fontsize=9, color=col,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=col, shrinkA=1.5, shrinkB=2.5), zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])


# ------------------------------------------------------------------ MDP: base vs creeping reward, one line per seed
def mdp_seeds():
    A = ART / "continuous" / "ablations"; D = ART / "continuous" / "profiles_terms"
    grid = np.arange(-40, 31, 1.0)
    for arm, name in (("C4_scratch_baseR", "mdp_seeds_base_reward"), ("C5_scratch_creepR", "mdp_seeds_creeping_reward")):
        f, ax = S.fig()
        shade_stopline(ax)
        labels = []
        for s in range(5):
            run = f"{arm}_seed{s}"
            summ = json.loads(sorted((A / run / "selection").glob("test_*_summary.json"))[0].read_text())
            mode = "freeze" if summ["timeout_rate"] >= 0.5 else ("rush" if summ["mean_creep_zone_mean_speed"] > 6 else "creep")
            V = interp_profiles(pd.read_csv(D / f"{run}.csv"), grid)
            k = np.sum(~np.isnan(V), 0) >= 10
            m = np.nanmean(V, 0)
            ax.plot(grid[k], m[k], color=MODE_COL[mode], lw=1.2)
            labels.append((np.where(k, m, np.nan), f"seed {s} ({summ['mean_creep_zone_mean_speed']:.1f})", MODE_COL[mode]))
        place_curve_labels(ax, grid, labels)
        ax.set_xlim(-40, 30); ax.set_ylim(0, 10.5)
        ax.set_xlabel("Position relative to the stop line (m)"); ax.set_ylabel("Speed (m/s)")
        h = [Line2D([], [], color=c, lw=1.2, label=m) for m, c in MODE_COL.items()] + \
            [Patch(fc=BAND, ec=MUTED, lw=0.4, label="creep band"), Patch(fc=ZONE, ec=MUTED, lw=0.4, label="creep zone")]
        S.top_legend(ax, h, ncol=3)
        S.save(f, name)


# ------------------------------------------------------------------ MDP: representative policies (mean +- SD)
POL_MDP = [("C5_scratch_creepR_seed0", "C5: creeping reward", BLUE, "c5s0"),
           ("C4_scratch_baseR_seed0", "C4 s0: base reward (rush)", ORANGE, "c4s0"),
           ("C4_scratch_baseR_seed1", "C4 s1: base reward (freeze)", GREEN, "c4s1"),
           ("C1_creepBC_creepR_seed1", "C1: creeping BC + creeping reward", AMBER, "c1s1"),
           ("C2_stopgoBC_baseR_seed0", "C2: stop-or-go BC + base reward", PINK, "c2s0")]


def mdp_df():
    df = pd.read_csv(ART / "continuous" / "profiles_mdp" / "profiles.csv")

    def _fix(e):   # distance inside the intersection was aliased to 0 in the first rollout: integrate speed
        e = e.copy(); inside = (e.s == 0.0).to_numpy()
        if inside.sum() > 1:
            e.loc[inside, "s"] = np.cumsum(e.v.to_numpy()[inside] * 0.2)
        return e
    return pd.concat([_fix(e) for _, e in df.groupby(["run", "seed"])], ignore_index=True)


def mdp_representative(df):
    grid = np.arange(-44, 46, 1.0); tg = np.round(np.arange(0.2, 22.21, 0.2), 1)
    fp, axp = S.fig(S.COL, 2.5); ft, axt = S.fig(S.COL, 2.5)
    shade_stopline(axp, zone=(-12.1, 19.8)); axt.axhspan(0.8, 4.8, color=BAND, lw=0, zorder=0)
    for run, lab, col, _ in POL_MDP:
        d = df[df.run == run]
        V = np.full((d.seed.nunique(), len(grid)), np.nan)
        for i, (_, e) in enumerate(d.groupby("seed")):
            s, v = e.s.to_numpy(), e.v.to_numpy(); ok = (grid >= s.min()) & (grid <= s.max())
            V[i, ok] = np.interp(grid[ok], s, v)
        k = np.sum(~np.isnan(V), 0) >= 10; m, sd = np.nanmean(V, 0), np.nanstd(V, 0)
        axp.fill_between(grid[k], (m - sd)[k], (m + sd)[k], color=col, alpha=0.13, lw=0)
        axp.plot(grid[k], m[k], color=col, label=lab)
        W = d.pivot_table(index="seed", columns="t", values="v").reindex(columns=tg)
        kt = W.notna().sum(0).to_numpy() >= 25; mt = W.mean(0).to_numpy(); st = W.std(0, ddof=0).to_numpy()
        axt.fill_between(tg[kt], (mt - st)[kt], (mt + st)[kt], color=col, alpha=0.13, lw=0)
        axt.plot(tg[kt], mt[kt], color=col, label=lab)
    axp.set_xlim(-44, 45); axp.set_ylim(0, 11); axt.set_xlim(0, 22.2); axt.set_ylim(0, 11)
    axp.set_xlabel("Position relative to the stop line (m)"); axt.set_xlabel("Time (s)")
    for a in (axp, axt):
        a.set_ylabel("Speed (m/s)")
    S.top_legend(axp, ncol=1, fontsize=8.5)
    S.top_legend(axt, ncol=1, fontsize=8.5)
    S.save(fp, "mdp_policies_speed_vs_position"); S.save(ft, "mdp_policies_speed_vs_time")


def mdp_episodes(df):
    OC = {"success": "#9a9a96", "timeout": AMBER, "collision": "#c62828"}
    for run, lab, _, tag in POL_MDP:
        d = df[df.run == run]
        for xcol, xlab, nm in (("s", "Position relative to the stop line (m)", "position"), ("t", "Time (s)", "time")):
            f, ax = S.fig(S.COL, 2.1)
            if xcol == "s":
                shade_stopline(ax, zone=(-12.1, 19.8))
            else:
                ax.axhspan(0.8, 4.8, color=BAND, lw=0, zorder=0)
            for oc in ("success", "timeout", "collision"):
                for _, e in d[d.outcome == oc].groupby("seed"):
                    ax.plot(e[xcol], e.v, color=OC[oc], lw=0.5 if oc == "success" else 0.7,
                            alpha=0.55 if oc == "success" else 0.9, zorder=2 if oc == "success" else 3)
                    if oc == "collision":
                        ax.plot(e[xcol].iloc[-1], e.v.iloc[-1], "x", color=OC[oc], ms=4, mew=1.0, zorder=4)
            ax.set_xlim((-48, 45) if xcol == "s" else (0, 22.5)); ax.set_ylim(0, 10)
            ax.set_xlabel(xlab); ax.set_ylabel("Speed (m/s)")
            h = [Line2D([], [], color=OC["success"], label="success"), Line2D([], [], color=OC["timeout"], label="timeout"),
                 Line2D([], [], color=OC["collision"], marker="x", ms=4, label="collision")]
            S.top_legend(ax, h, ncol=3)
            S.save(f, f"mdp_episodes_{tag}_{nm}")


# ------------------------------------------------------------------ zero-shot: with vs without the building
POL_OCC = [("C5_s0", "occlusion_mdp_c5s0"), ("C1_s1", "occlusion_mdp_c1s1"), ("C4_s0", "occlusion_mdp_c4s0"),
           ("FS_creep_s0", "occlusion_pomdp_creep_s0"), ("FS_creep_s1", "occlusion_pomdp_creep_s1"),
           ("FS_base_s0", "occlusion_pomdp_base_s0")]


def occlusion():
    df = pd.read_csv(ART / "pomdp_v2" / "info_profiles" / "profiles.csv")
    df = df[(df.s - 115.92).abs() > 0.01].copy()   # route-position glitch steps (see plot_occlusion_speed_profiles.py)
    c = (df.s >= 0) | (df.v ** 2 / 12.0 > -df.s)
    df["commit"] = 0
    df.loc[df[c].groupby(["policy", "cond", "seed"]).head(1).index, "commit"] = 1
    grid = np.arange(-50, 30, 1.0)
    for pol, name in POL_OCC:
        f, ax = S.fig()
        ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        for cond, lab, col in (("noocc", "no building", BLUE), ("occm", "building (mutual occlusion)", ORANGE)):
            d = df[(df.policy == pol) & (df.cond == cond)]
            V = interp_profiles(d, grid)
            k = np.sum(~np.isnan(V), 0) >= 10; m, sd = np.nanmean(V, 0), np.nanstd(V, 0)
            ax.fill_between(grid[k], (m - sd)[k], (m + sd)[k], color=col, alpha=0.13, lw=0)
            ax.plot(grid[k], m[k], color=col, label=lab)
            com = d[d.commit == 1]
            ax.plot(com.s.mean(), com.v.mean(), "o", ms=4.5, mfc=col, mec="white", mew=0.8, zorder=5)
        ax.plot([], [], "o", ms=4.5, mfc=MUTED, mec="white", ls="", label="mean commitment point")
        ax.set_xlim(-50, 28); ax.set_ylim(0, 10.5)
        ax.set_xlabel("Position relative to the conflict-zone entry (m)"); ax.set_ylabel("Speed (m/s)")
        S.top_legend(ax, ncol=3, fontsize=8)
        S.save(f, name)


# ------------------------------------------------------------------ inside the policy (3.25)
def inside():
    sys.path.insert(0, str(R / "experiments" / "pomdp_v2"))
    import inside_analysis as IA
    df = IA.load()
    ARMS = [("OCM_creep", "creeping, trained with building", BLUE), ("NO_creep", "creeping, trained without building", GREEN),
            ("C5", "creeping, MDP-trained (C5)", VIOLET), ("C1", "creeping, MDP-trained (C1)", PINK),
            ("OCM_base", "non-creeping, trained with building", ORANGE), ("NO_base", "non-creeping, trained without building", AMBER)]
    panels = [("att_o1", "Attention share on the occluded road", "inside_attention_occluded_road"),
              ("dvis", r"Visibility-driven acceleration (m/s$^2$)", "inside_visibility_braking"),
              ("v", "Speed (m/s)", "inside_speed")]
    for col, ylab, name in panels:
        f, ax = S.fig(S.COL, 2.5)
        ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        if col == "dvis":
            ax.axhline(0, color=INK, lw=0.5)
        for arm, lab, c in ARMS:
            x = df[(df.arm == arm) & (df.world == "occm") & (df["mode"] == "plain")]
            if col == "dvis" and x.dvis.isna().all():
                continue
            x = x.assign(b=np.round(x.s)).groupby("b")[col].agg(["mean", "count"])
            x = x[x["count"] >= 30].reindex(np.arange(-40.0, 11.0))   # gaps stay gaps, not straight lines
            ax.plot(x.index, x["mean"], color=c, label=lab)
        ax.set_xlim(-40, 10)
        ax.set_xlabel("Position relative to the conflict-zone entry (m)"); ax.set_ylabel(ylab)
        S.top_legend(ax, ncol=2, fontsize=7.5)
        S.save(f, name)


if __name__ == "__main__":
    mdp_seeds()
    d = mdp_df(); mdp_representative(d); mdp_episodes(d)
    occlusion()
    inside()
