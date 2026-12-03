"""POMDP videos: one policy, one episode per video, with what the ego can see drawn on the frame.

Corner building: grey. Other vehicles: green box + sight line = detected this step; orange = in view but missed
(p_detect); red = hidden (occluded or out of range). Header: policy, seed, condition, speed, accel, distance to
the conflict zone, contiguous visible distance along the approach, detections, committed, outcome.

  python render_pomdp.py OUTDIR POLICY[:noocc|:occm] ... -- SEED ...     (POLICY as in creep_info.policies())
"""
from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FPS = 15


def episode(name, ckpt, cfg_over, seed, cond):
    import cv2
    import numpy as np
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **cfg_over)
    env = make_continuous_env(cfg, render_mode="rgb_array")
    policy = PPO.load(ckpt, device="cpu")
    seen = {"calls": {}, "now": {}}
    orig_missed = P._missed

    def missed(st, c, v, p):
        m = orig_missed(st, c, v, p)
        seen["calls"][id(v)] = not m
        return m
    P._missed = missed

    obs, _ = env.reset(seed=int(seed))
    u = env.unwrapped
    u.config["offscreen_rendering"] = True
    cz = P.compute_conflict_zone(env)
    rects = P.static_occluders(cfg) or []
    hud = {"a": 0.0, "s": 0.0, "vis": 0.0, "ndet": 0, "commit": False}
    frames = []
    orig_step = u.road.step

    def step(dt):
        orig_step(dt)
        f = u.render()
        if f is None:
            return
        img = np.asarray(f).copy()
        pix = lambda p: tuple(int(round(c)) for c in u.viewer.sim_surface.pos2pix(float(p[0]), float(p[1])))
        for x0, x1, y0, y1 in rects:
            pts = np.array([pix((x0, y0)), pix((x1, y0)), pix((x1, y1)), pix((x0, y1))], np.int32)
            cv2.fillPoly(img, [pts], (150, 150, 150))
        ego = u.vehicle
        sp = pix(P.sensor_point(ego))
        for v in u.road.vehicles:
            if v is ego:
                continue
            det = seen["now"].get(id(v))
            col = (0, 170, 0) if det else ((255, 140, 0) if det is not None else (220, 0, 0))
            if det:
                cv2.line(img, sp, pix(v.position), (0, 170, 0), 1, cv2.LINE_AA)
            fp = np.array([pix(p) for p in P.footprint(v.position, v.heading, v.LENGTH, v.WIDTH)], np.int32)
            cv2.polylines(img, [fp], True, col, 2, cv2.LINE_AA)
            # NPC's awareness of the ego (label under the car, NPCs within 50 m). One-sided occlusion: the NPC's
            # right-of-way logic ignores the building. Mutual: blind while the line of sight is blocked, then the
            # regulation's own reaction clock (started at its first conflict check with the ego in sight).
            if cond in ("occ", "occm") and np.linalg.norm(np.asarray(v.position) - np.asarray(ego.position)) < 50:
                road = u.road
                blocked = any(road._segment_blocked(P.sensor_point(ego), v.position, r) for r in rects)
                if cond == "occ":
                    lab, lc = ("sees ego THROUGH wall", (160, 0, 160)) if blocked else ("sees ego", (0, 120, 0))
                elif blocked:
                    lab, lc = "blind to ego", (200, 0, 0)
                else:
                    t0 = getattr(road, "_ego_seen_at", {}).get(id(v))
                    left = None if t0 is None else float(getattr(road, "ego_reaction_time", 0) or 0) - (road._time - t0)
                    lab, lc = (f"reacting {left:.1f}s", (220, 110, 0)) if left is not None and left > 0 else ("sees ego", (0, 120, 0))
                px, py = pix(v.position)
                cv2.putText(img, lab, (px - 30, py + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, lc, 1, cv2.LINE_AA)
        x, y = pix(ego.position)
        cv2.putText(img, "EGO", (x - 14, y - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 90, 200), 2, cv2.LINE_AA)
        frames.append((img, float(u.time), float(ego.speed), dict(hud)))
    u.road.step = step

    done, info = False, {}
    while not done:
        a, _ = policy.predict(obs, deterministic=True)
        hud["a"] = float(np.clip(np.asarray(a).reshape(-1)[0], -1, 1)) * 4.5 - 1.5
        seen["calls"] = {}
        obs, _, done, _, info = env.step(a)
        # in view = the observation's own line-of-sight test; detected unless the p_detect draw missed it
        # (with p_detect 1 there is no draw, so every vehicle in view counts as detected)
        vis = P.Visibility(u.vehicle, P.sensor_range(cfg), P.static_occluders(cfg))
        seen["now"] = {id(v): seen["calls"].get(id(v), True) for v in u.road.vehicles
                       if v is not u.vehicle and vis.visible(v.position, exclude=id(v))}
        last = info.get("pomdp", {})
        s_rel = P.ego_route_s(env, robust=True) - cz.s_entry
        hud.update(s=s_rel, vis=float(last.get("vis_contiguous_m", 0.0)), ndet=len(last.get("detections", [])))
        hud["commit"] = hud["commit"] or s_rel >= 0.0 or P.committed(s_rel + cz.s_entry, float(u.vehicle.speed), cz)
    P._missed = orig_missed
    outcome = "COLLISION" if info.get("crashed") else ("SUCCESS" if info.get("arrived") else "TIMEOUT")
    env.close()
    out = []
    col = {"COLLISION": (200, 0, 0), "SUCCESS": (0, 140, 0), "TIMEOUT": (200, 130, 0)}[outcome]
    for img, t, v, h in frames:
        img = img.copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 84), (255, 255, 255), -1)
        put = lambda s, y, c=(0, 0, 0), w=1: cv2.putText(img, s, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, w, cv2.LINE_AA)
        put(f"{name}   seed {seed}   occlusion {dict(occ='ON (one-sided: NPCs see through the building)', occm='ON (mutual line of sight, NPC reaction 1.5 s)').get(cond, 'OFF')}", 16)
        put(f"t={t:5.2f}s  v={v:4.1f} m/s  accel={h['a']:+4.1f}  to zone={-h['s']:5.1f} m", 34)
        put(f"visible approach={h['vis']:4.0f} m  detections={h['ndet']}  {'COMMITTED' if h['commit'] else 'not committed'}",
            52, (0, 0, 160) if h["commit"] else (0, 0, 0))
        put(f"outcome: {outcome}", 72, col, 1 + (outcome != "SUCCESS"))
        out.append(img)
    return outcome, out


def job(args):
    import imageio.v2 as imageio
    import os

    import creep_info as CI
    os.environ.pop("SDL_VIDEODRIVER", None)   # probe_information sets the dummy driver, which renders black frames

    name, cond, seed, outdir = args
    pol = CI.policies()
    if name not in pol:   # the fully observed policies of 3.21/3.22
        import mdp_zero_shot as Z
        pol = Z.policies()
    ckpt, cfg = pol[name]
    conds = dict(CI.CONDS, occm=dict(occlusion=True, mutual_occlusion=True, npc_reaction_time=1.5))  # occm: realistic occlusion (3.22/3.23)
    over = dict(cfg, **conds[cond])
    outcome, frames = episode(name, ckpt, over, seed, cond)
    frames += [frames[-1]] * FPS
    path = Path(outdir) / f"{name}_{cond}_seed{seed}_{outcome.lower()}.mp4"
    w = imageio.get_writer(path, fps=FPS, macro_block_size=1)
    for f in frames:
        w.append_data(f)
    w.close()
    return str(path)


if __name__ == "__main__":
    outdir = sys.argv[1]
    k = sys.argv.index("--")
    pols = [(p.split(":")[0], p.split(":")[1] if ":" in p else "occ") for p in sys.argv[2:k]]
    seeds = [int(s) for s in sys.argv[k + 1:]]
    Path(outdir).mkdir(parents=True, exist_ok=True)
    jobs = [(n, c, s, outdir) for n, c in pols for s in seeds]
    with mp.get_context("spawn").Pool(min(4, len(jobs))) as pool:
        for r in pool.imap_unordered(job, jobs):
            print(r, flush=True)
