"""Layout 2 design sweep: visible distance along o1 (from the CZ edge) at the stop-line pose and the commitment
pose, for building setback x sensor range; plus how far a priority car travels while C1 (frozen, occluded)
clears the CZ after commitment (from run_pomdp_eval traces of the frozen occluded policy, optional).

Usage: python layout_sweep.py [TRACE_DIR]   (PYTHONPATH must include research/creeping/src)
"""
import glob
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env
from creeping import pomdp as P

env = make_continuous_env(ContinuousRouteConfig()); env.reset(seed=410000)
u = env.unwrapped; ego = u.vehicle; cz = P.compute_conflict_zone(env)
S, POS, HEAD = P.ego_route_samples(env)


class Pose:
    def __init__(self, s):
        i = int(np.argmin(abs(S - s))); self.position, self.heading = POS[i], HEAD[i]
        self.LENGTH, self.WIDTH = ego.LENGTH, ego.WIDTH


poses = {"stop line": 97.5, "commit @3 m/s": cz.s_entry - 9 / 12, "commit @1.5 m/s": cz.s_entry - 2.25 / 12}
rows = []
for sb in (0.0, 1.0, 2.0, 3.0):
    rect = P.building_rect(sb)
    for rng in (60.0, 45.0, 40.0, 35.0, 30.0):
        r = dict(setback=sb, range=rng)
        for name, s in poses.items():
            pose = Pose(s)
            vis = P.Visibility(pose, rng, rect)
            r[name] = round(P.visibility_features(vis, cz)[0] * 60, 1)
        rows.append(r)
df = pd.DataFrame(rows)
print(f"CZ entry s = {cz.s_entry:.2f}, exit s = {cz.s_exit:.2f}; sensor at commit@3 = {np.round(P.sensor_point(Pose(poses['commit @3 m/s'])), 2)}")
print(df.to_string(index=False))
df.to_csv(Path(__file__).with_name("layout_sweep.csv"), index=False)

# time from commitment to leaving the CZ for the frozen policy (C traces, 10 episodes) and C pilot episodes
clear = []
for f in glob.glob(str(Path(sys.argv[1]) / "*C_occluded_frozen_trace_*.csv")) if len(sys.argv) > 1 else []:
    t = pd.read_csv(f)
    c = t[t.committed]; e = t[t.s >= cz.s_exit]
    if len(c) and len(e):
        clear.append(e.t.iloc[0] - c.t.iloc[0])
clear = np.array(clear)
if not len(clear):
    sys.exit(0)
print("commit -> leave CZ (s):", np.round(np.sort(clear), 1), "median", np.median(clear))
for v in (6.0, 8.0, 9.0):
    print(f"car at {v} m/s covers {v * np.median(clear):.0f} m (+2.5 m half length) during the median clearing time")
