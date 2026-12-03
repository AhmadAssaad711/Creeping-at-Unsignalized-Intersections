"""Additional website clips, selected by rules fixed here before rendering (same seeds as make_videos.py).

  E  Every training seed. Seed A (MDP) for C5_s0..s4 and C4_s0..s4; seed B (POMDP, building) for OCM_creep_s0..s4
     and OCM_base_s0..s4. Shows each reward's spread of behaviours across training seeds on identical traffic.
  K  One creeping term removed (section 3.24): OCM_K1..K4 seed 0 on seed B with the building.
  H  More hidden-car scenes: the 4th-6th seeds (continuing the search of make_videos.py rule C) on which OCM_base_s3
     collides with a vehicle from the occluded road; OCM_creep_s0 on the same seeds.

  python make_more_videos.py      # adds clips to ../media and entries to ../media/manifest.json
"""
from __future__ import annotations

import json

import make_videos as V
import site_episode as E


def main():
    m = json.loads((V.MEDIA / "manifest.json").read_text())
    a, b, c = m["_seeds"]["A"], m["_seeds"]["B"], m["_seeds"]["C"]
    E.run("OCM_creep_s0", V.SEED0, True, render=True)   # warm-up: the first rendered episode in a process is black
    hidden = []
    for seed in range(max(c) + 1, V.SEED0 + 400):
        r = E.run("OCM_base_s3", seed, True, render=False)
        if r["outcome"] == "collision" and str(r["partner_origin"]).startswith("o1"):
            hidden.append(seed)
            if len(hidden) == 3:
                break
    print("more hidden seeds", hidden, flush=True)
    m["_seeds"]["H"] = hidden
    m["_rules_more"] = __doc__
    for s in range(5):
        V.render(f"seeds_mdp_creep_s{s}", f"C5_s{s}", a, False, m, title=f"Creeping reward, seed {s}")
        V.render(f"seeds_mdp_base_s{s}", f"C4_s{s}", a, False, m, title=f"Base reward, seed {s}")
        V.render(f"seeds_pomdp_creep_s{s}", f"OCM_creep_s{s}", b, True, m, title=f"Creeping reward, seed {s}")
        V.render(f"seeds_pomdp_base_s{s}", f"OCM_base_s{s}", b, True, m, title=f"No creeping terms, seed {s}")
    for k in range(1, 5):
        V.render(f"ablation_K{k}", f"OCM_K{k}_s0", b, True, m)
    for i, s in enumerate(hidden, 4):
        V.render(f"hidden{i}_rush", "OCM_base_s3", s, True, m)
        V.render(f"hidden{i}_creeping", "OCM_creep_s0", s, True, m)
    (V.MEDIA / "manifest.json").write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
