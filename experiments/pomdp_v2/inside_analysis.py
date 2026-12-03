"""Section 3.25 analysis (pre-registered): H1 visibility attribution, H2 closed-loop clamp, H3 attention at commitment,
plus profiles against position. Reads agv-artifacts/pomdp_v2/inside_policy/*.csv (inside_policy.py).

Sign convention (as pre-registered): dvis = a - a(building-free visibility input); negative = braking because it cannot see.
Commitment: first step with s >= 0 or v^2/12 > -s.  o1 = cars whose lane starts at node o1 (the occluded approach).

  python inside_analysis.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

D = Path.home() / "agv-artifacts" / "pomdp_v2" / "inside_policy"
FIG = Path(__file__).resolve().parents[2] / "reports" / "publication_figures"


def load():
    df = pd.concat([pd.read_csv(f) for f in sorted(D.glob("*.csv"))], ignore_index=True)
    df["arm"] = df.policy.str.rsplit("_s", n=1).str[0]
    df["dvis"] = df.a - df.a_fv if "a_fv" in df else np.nan
    df["dcars"] = df.a - df.a_nc
    lab = df.att_labels.fillna("").str.split("|")
    w = df.att_w.fillna("").astype(str).str.split("|")
    df["att_o1"] = [sum(float(x) for l_, x in zip(L, W) if l_ == "o1" and x not in ("", "nan")) for L, W in zip(lab, w)]
    df["o1_vis"] = [("o1" in L) for L in lab]
    c = (df.s >= 0) | (df.v ** 2 / 12.0 > -df.s)
    df["commit"] = False
    df.loc[df[c].groupby(["policy", "world", "mode", "seed"]).head(1).index, "commit"] = True
    return df


def h1(df):
    x = df[(df.world == "occm") & (df["mode"] == "plain") & (df.s >= -10) & (df.s < 0) & df.arm.isin(["OCM_creep", "NO_creep"])]
    per = x.groupby(["arm", "policy"]).dvis.mean().reset_index()
    a, b = per[per.arm == "OCM_creep"].dvis, per[per.arm == "NO_creep"].dvis
    p = mannwhitneyu(a, b, alternative="less").pvalue if len(a) and len(b) else np.nan
    chk = df[(df.world == "noocc") & (df["mode"] == "plain") & (df.s >= -10) & (df.s < 0) & df.arm.isin(["OCM_creep", "NO_creep"])]
    print("H1  mean dvis in the last 10 m before the zone, mutual occlusion (per seed; negative = brakes because it cannot see)")
    print(per.round(3).to_string(index=False))
    print(f"    OCM_creep mean {a.mean():+.3f}  NO_creep mean {b.mean():+.3f}  one-sided Mann-Whitney p {p:.4f} (n {len(a)} vs {len(b)})")
    print(f"    check without the building: {chk.groupby('arm').dvis.mean().round(4).to_dict()}")


def h2(df):
    com = df[df.commit & df.arm.isin(["OCM_creep", "NO_creep"])]
    print("H2  speed at commitment, mutual occlusion: plain vs clamped visibility input (paired episodes)")
    for arm in ("OCM_creep", "NO_creep"):
        signs = []
        for pol in sorted(com[com.arm == arm].policy.unique()):
            g = com[com.policy == pol]
            pl = g[(g.world == "occm") & (g["mode"] == "plain")].set_index("seed").v
            cl = g[(g.world == "occm") & (g["mode"] == "clamp")].set_index("seed").v
            no = g[(g.world == "noocc") & (g["mode"] == "plain")].v.mean()
            j = pl.index.intersection(cl.index)
            if len(j) < 5:
                continue
            p = wilcoxon(cl[j], pl[j], alternative="greater").pvalue
            frac = (cl[j].mean() - pl[j].mean()) / (no - pl[j].mean()) if abs(no - pl[j].mean()) > 1e-6 else np.nan
            signs.append(cl[j].mean() > pl[j].mean())
            print(f"    {pol}: plain {pl[j].mean():.2f}  clamped {cl[j].mean():.2f}  no building {no:.2f} m/s  "
                  f"Wilcoxon p {p:.2g}  fraction of the way to no-building {frac:.2f}  (n {len(j)})")
        if signs:
            print(f"    {arm}: clamped faster in {sum(signs)}/{len(signs)} seeds, sign test p {binomtest(sum(signs), len(signs), 0.5, alternative='greater').pvalue:.3f}")
    out = df[df["mode"] == "clamp"].groupby(["policy", "seed"]).outcome.first().groupby(level=0).value_counts(normalize=True).unstack().fillna(0)
    ref = df[(df["mode"] == "plain") & (df.world == "occm") & df.arm.isin(["OCM_creep", "NO_creep"])].groupby(["policy", "seed"]).outcome.first().groupby(level=0).value_counts(normalize=True).unstack().fillna(0)
    print("    outcomes clamped:\n" + out.round(2).to_string() + "\n    outcomes plain:\n" + ref.round(2).to_string())


def h3(df, B=5000, rng=np.random.default_rng(325)):
    com = df[df.commit & df.o1_vis & (df.world == "occm") & (df["mode"] == "plain")]
    print("H3  attention share on o1 cars at commitment (episodes with an o1 car visible at commitment), mutual occlusion")
    for arm, g in com.groupby("arm"):
        v = g.att_o1.to_numpy()
        bs = [rng.choice(v, len(v)).mean() for _ in range(B)]
        print(f"    {arm:10s} mean {v.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]  n {len(v)} episodes")


def profiles(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = np.arange(-40, 11, 1.0)
    ARMS = [("OCM_creep", "creeping, trained under occlusion", "#2a78d6"), ("NO_creep", "creeping, trained without building", "#1baf7a"),
            ("C5", "creeping, MDP-trained (C5)", "#6250d6"), ("C1", "creeping, MDP-trained (C1)", "#e87ba4"),
            ("OCM_base", "non-creeping (OCM_base s3)", "#eb6834"), ("NO_base", "non-creeping (NO_base s0)", "#eda100")]
    INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e6e6e3", "#fcfcfb"
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), facecolor=SURF)
    panels = [("att_o1", "attention share on the o1 road (cars behind the building)", "occm"),
              ("dvis", "a − a(building-free visibility)  [m/s²]\n< 0: braking because it cannot see", "occm"),
              ("v", "speed [m/s]", "occm")]
    for ax, (col, ylab, world) in zip(axes, panels):
        ax.set_facecolor(SURF); ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        for arm, lab, colr in ARMS:
            x = df[(df.arm == arm) & (df.world == world) & (df["mode"] == "plain")]
            if col == "dvis" and x.dvis.isna().all():
                continue
            x = x.assign(b=np.round(x.s)).groupby("b")[col].agg(["mean", "count"])
            x = x[(x.index >= G[0]) & (x.index <= G[-1]) & (x["count"] >= 30)]
            ax.plot(x.index, x["mean"], color=colr, lw=2.2, label=lab)
        ax.set_xlabel("position relative to the conflict-zone entry [m]"); ax.set_ylabel(ylab)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Inside the policy under mutual occlusion: where attention goes and when it brakes because it cannot see",
                 x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.005, "Means per 1 m bin over 50 episodes per policy (5 seeds for the creeping arms trained in the POMDP world), "
             "bins with >= 30 steps. Attention is over visible cars only.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(FIG / "fig_pomdp_inside_policy_profiles.png", dpi=150, facecolor=SURF)
    print("saved", FIG / "fig_pomdp_inside_policy_profiles.png")


if __name__ == "__main__":
    df = load()
    print("files", df.groupby(["policy", "world", "mode"]).ngroups, " map_ok", round(df.map_ok.mean(), 4))
    pd.set_option("display.width", 200)
    h1(df); h2(df); h3(df); profiles(df)
