"""Select and render the website videos. Selection rules are fixed here, before rendering, so clips are not hand-picked.

Fresh traffic seeds from 650000 (never used for training, selection or testing). "Creeps" = succeeds and its lowest
speed in the 12 m before the conflict zone is inside the creep band 0.8-4.8 m/s.

  A  MDP world (no building). First seed where C5_s0 (creeping reward) creeps.
     Same seed: C4_s0 and C4_s1 (base reward; the rushing and the freezing seed), whatever happens.
  B  POMDP world (corner building, mutual occlusion). First seed where OCM_creep_s0 creeps.
     Same seed: OCM_base_s0 and OCM_base_s3 (no creeping terms; the freezing and the rushing seed), whatever happens.
  C  Hidden car. The first 3 seeds where OCM_base_s3 (rushes) collides with a car from the occluded approach o1.
     Same seeds: OCM_creep_s0, whatever happens.
  D  Adaptation. OCM_creep_s0 on seed B without the building (paired with its B clip, with the building).

  python make_videos.py            # writes ../media/*.mp4, ../media/*.jpg and ../media/manifest.json
"""
from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

import compose as C
import site_episode as E

MEDIA = Path(__file__).resolve().parents[1] / "media"
SEED0, MAX_SEEDS, FPS = 650000, 200, 15


def creeps(r):
    if r["outcome"] != "success":
        return False
    v = [st["v"] for st in r["steps"] if -12 <= st["s"] <= 0]
    return bool(v) and 0.8 <= min(v) <= 4.8


def first(name, building, test, n=1):
    out = []
    for seed in range(SEED0, SEED0 + MAX_SEEDS):
        if test(E.run(name, seed, building, render=False)):
            out.append(seed)
            if len(out) == n:
                return out
    raise SystemExit(f"rule not met for {name} in {MAX_SEEDS} seeds (found {out})")


def render(clip_id, name, seed, building, manifest, title=None):
    r = E.run(name, seed, building, render=True)
    title = title or E.LABEL[name]
    frames = [C.frame(img, h, title) for img, h in r["frames"]]
    frames += [C.outcome_card(frames[-1], r["outcome"])] * int(1.5 * FPS)
    w = imageio.get_writer(MEDIA / f"{clip_id}.mp4", fps=FPS, codec="libx264", quality=7, pixelformat="yuv420p",
                           macro_block_size=1, ffmpeg_params=["-movflags", "+faststart"])
    for f in frames:
        w.append_data(f)
    w.close()
    imageio.imwrite(MEDIA / f"{clip_id}.jpg", frames[int(len(frames) * 0.45)], quality=88)
    manifest[clip_id] = dict(policy=name, seed=seed, building=building, outcome=r["outcome"],
                             partner_origin=r["partner_origin"], seconds=round(len(frames) / FPS, 1))
    print(clip_id, manifest[clip_id], flush=True)


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    E.run("OCM_creep_s0", SEED0, True, render=True)   # warm-up: the first rendered episode in a process is black
    a = first("C5_s0", False, creeps)[0]
    b = first("OCM_creep_s0", True, creeps)[0]
    c = first("OCM_base_s3", True, lambda r: r["outcome"] == "collision" and str(r["partner_origin"]).startswith("o1"), n=3)
    print("seeds", a, b, c, flush=True)
    m = dict(_rules=__doc__, _seeds=dict(A=a, B=b, C=c))
    render("mdp_creeping", "C5_s0", a, False, m)
    render("mdp_base_rush", "C4_s0", a, False, m)
    render("mdp_base_freeze", "C4_s1", a, False, m)
    render("pomdp_creeping", "OCM_creep_s0", b, True, m)
    render("pomdp_base_freeze", "OCM_base_s0", b, True, m)
    render("pomdp_base_rush", "OCM_base_s3", b, True, m)
    for i, s in enumerate(c, 1):
        render(f"hidden{i}_rush", "OCM_base_s3", s, True, m)
        render(f"hidden{i}_creeping", "OCM_creep_s0", s, True, m)
    render("adapt_no_building", "OCM_creep_s0", b, False, m, title="Creeping reward, no building")
    (MEDIA / "manifest.json").write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
