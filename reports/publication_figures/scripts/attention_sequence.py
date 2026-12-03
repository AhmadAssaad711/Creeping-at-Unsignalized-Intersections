"""Three-frame sequence of one POMDP creeping episode (OCM_creep, mutual occlusion): before, at and after commitment.
Each visible car carries a green sight line and outline whose width is the policy's attention weight on it; hidden
cars are drawn as red outlines. The header shows the visibility channel: visible road along o1 and how much the
policy brakes because it cannot see (a with building-free visibility features minus a, same observation otherwise).

Episode choice (fixed rule, first seed from 610000 that meets it): success, and an o1 car visible at commitment that
was hidden 2 s earlier (so the frames show a reveal).

  python attention_sequence.py [--policy OCM_creep_s0]
"""
import math
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(R / "src"), str(R / "runners"), str(R / "experiments" / "pomdp_v2")]
OUT = Path(__file__).resolve().parents[1]
TOK, NTOK, AUX = 13, 15, 8
WORLD = dict(occlusion=True, mutual_occlusion=True, npc_reaction_time=1.5)


def episode(name, seed, render):
    import torch
    from stable_baselines3 import PPO
    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace
    import inside_policy as I
    import os
    os.environ.pop("SDL_VIDEODRIVER", None)   # creep_info sets the dummy driver, which renders black frames

    ckpt, over = I.policies()[name]
    cfg = replace(ContinuousRouteConfig(), **dict(over, **WORLD))
    env = make_continuous_env(cfg, render_mode="rgb_array" if render else None)
    m = PPO.load(ckpt, device="cpu"); pol = m.policy
    fe = getattr(pol, "features_extractor", None) or pol.pi_features_extractor
    to_acc = lambda a: cfg.accel_min + (np.clip(a, -1, 1) + 1) * 0.5 * (cfg.accel_max - cfg.accel_min)
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    if render:
        u.config.update(offscreen_rendering=True, screen_width=1500, screen_height=800)   # wide view: the road behind the building
    cz = P.compute_conflict_zone(env); rects = P.static_occluders(cfg)
    steps, done, t, info = [], False, 0.0, {}
    while not done:
        ego = u.vehicle
        o = np.asarray(obs, np.float32)
        fv = P.visibility_features(P.Visibility(ego, P.sensor_range(cfg), None), cz)
        x = o.copy(); x[NTOK * TOK + AUX: NTOK * TOK + AUX + 2] = fv
        X = torch.as_tensor(np.stack([o, x]))
        with torch.no_grad():
            mu = pol.get_distribution(X).distribution.mean[:, 0].numpy()
            tk = X[:1, : NTOK * TOK].reshape(1, NTOK, TOK); ot = tk[:, 1:, :]; mask = ot[:, :, 0] > 0.5
            q = fe.query(fe.ego_encoder(tk[:, 0, :])).unsqueeze(1); k = fe.key(fe.vehicle_encoder(ot))
            sc = (q * k).sum(-1) / math.sqrt(k.shape[-1]) - fe.distance_bias * ot[:, :, 7].clamp(0, 2)
            w = torch.softmax(sc.masked_fill(~mask, -1e9), 1) * mask.float()
            w = (w / w.sum(1, keepdim=True).clamp_min(1e-6))[0].numpy()
        vis = P.Visibility(ego, P.sensor_range(cfg), rects); ep = np.asarray(ego.position, float)
        seen = sorted([v for v in u.road.vehicles if v is not ego and vis.visible(v.position, exclude=id(v))],
                      key=lambda v: float(np.linalg.norm(np.asarray(v.position) - ep)))[: NTOK - 1]
        # reaction to each visible car: a(observation) - a(same observation with that car's token removed);
        # token row i + 1 is seen[i] (the mapping checked in 3.25, map_ok 1.000)
        da_car = {}
        if seen:
            Xs = []
            for i in range(len(seen)):
                y = o.copy(); y[(i + 1) * TOK: (i + 2) * TOK] = 0.0
                Xs.append(y)
            with torch.no_grad():
                mc = pol.get_distribution(torch.as_tensor(np.stack(Xs))).distribution.mean[:, 0].numpy()
            da_car = {id(v): float(to_acc(mu[0]) - to_acc(mc[i])) for i, v in enumerate(seen)}
        s_rel =P.ego_route_s(env, robust=True) - cz.s_entry
        st = dict(t=t, s=s_rel, v=float(ego.speed), vis_m=float(o[NTOK * TOK + AUX] * 60), a=float(to_acc(mu[0])),
                  da_vis=float(to_acc(mu[1]) - to_acc(mu[0])),
                  att={id(v): float(w[i]) for i, v in enumerate(seen)}, da_car=da_car,
                  lane={id(v): str(v.lane_index[0]) for v in u.road.vehicles if v is not ego},
                  # o1 approach cars upstream of the conflict zone: id -> (metres to the CZ, speed, visible to the ego)
                  o1={id(v): (d, float(v.speed), id(v) in {id(x) for x in seen}) for v in u.road.vehicles if v is not ego
                      for d in [P.approach_coordinate(cz, v.position, v.lane_index)] if d is not None},
                  near=min(((float(np.linalg.norm(np.asarray(v.position) - ep)), str(v.lane_index[0]), id(v)) for v in u.road.vehicles
                            if v is not ego), default=(np.inf, "", None)),   # nearest car (the collision partner on the last step)
                  pos={id(v): (float(v.position[0]), float(v.position[1])) for v in u.road.vehicles if v is not ego})
        if render:
            capture(u, st, P, ego, rects)
        steps.append(st)
        a, _ = m.predict(o, deterministic=True)
        obs, _, term, trunc, info = env.step(a); done = term or trunc; t += 0.2
    if render:   # the terminal frame (e.g. the impact), no policy readout
        last = dict(steps[-1], t=t, att={}, final=True)
        capture(u, last, P, u.vehicle, rects)
        steps.append(last)
    env.close()
    for st in steps:
        st["committed"] = st["s"] >= 0 or st["v"] ** 2 / 12 > -st["s"]
    ci = next((i for i, st in enumerate(steps) if st["committed"]), None)
    oc = "collision" if info.get("crashed") else ("success" if info.get("arrived") else "timeout")
    return steps, ci, oc


def capture(u, st, P, ego, rects):
    f = u.render()
    pix = lambda p: tuple(int(round(c)) for c in u.viewer.sim_surface.pos2pix(float(p[0]), float(p[1])))
    st["frame"] = np.asarray(f).copy()
    sf = u.viewer.sim_surface
    st["ego_xy"] = (float(ego.position[0]), float(ego.position[1])); st["ego_heading"] = float(ego.heading)
    st["geo"] = dict(sensor=pix(P.sensor_point(ego)), ego=pix(ego.position), centre=pix((0.0, 0.0)),
                     # affine world -> pixel map of this frame (the camera follows the ego): pixel = c0 + x * ex + y * ey
                     affine=(np.array(sf.pos2pix(0.0, 0.0), float),
                             np.subtract(sf.pos2pix(100.0, 0.0), sf.pos2pix(0.0, 0.0)) / 100.0,
                             np.subtract(sf.pos2pix(0.0, 100.0), sf.pos2pix(0.0, 0.0)) / 100.0),
                     cars=[(id(v), [pix(p) for p in P.footprint(v.position, v.heading, v.LENGTH, v.WIDTH)], pix(v.position))
                           for v in u.road.vehicles if v is not ego],
                     rects=[[pix((x0, y0)), pix((x1, y0)), pix((x1, y1)), pix((x0, y1))] for x0, x1, y0, y1 in (rects or [])])


def o1_att(st):
    return sum(w for k, w in st["att"].items() if st["lane"].get(k, "").startswith("o1"))


def pick(name):
    for seed in range(610000, 610100):
        steps, ci, oc = episode(name, seed, False)
        if oc != "success" or ci is None or ci < 12:
            continue
        o1_now = [k for k in steps[ci]["att"] if steps[ci]["lane"].get(k, "").startswith("o1")]
        o1_before = [k for k in steps[ci - 10]["att"] if steps[ci - 10]["lane"].get(k, "").startswith("o1")]
        if o1_now and not o1_before:
            return seed
    raise SystemExit("no episode meets the rule")


def draw(st, title):
    import cv2
    img = st["frame"].copy(); g = st["geo"]
    for poly in g["rects"]:
        cv2.fillPoly(img, [np.array(poly, np.int32)], (150, 150, 150))
    over = img.copy()
    for vid, fp, c in g["cars"]:
        w = st["att"].get(vid)
        if w is None:
            cv2.polylines(img, [np.array(fp, np.int32)], True, (220, 0, 0), 3, cv2.LINE_AA)
            continue
        cv2.line(over, g["sensor"], c, (0, 160, 0), max(1, int(round(1 + 16 * w))), cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.55, img, 0.45, 0)
    for vid, fp, c in g["cars"]:
        w = st["att"].get(vid)
        if w is None:
            continue
        cv2.polylines(img, [np.array(fp, np.int32)], True, (0, 150, 0), max(1, int(round(1 + 8 * w))), cv2.LINE_AA)
        if w >= 0.1:
            cv2.putText(img, f"{w:.2f}", (c[0] + 10, c[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 100, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "EGO", (g["ego"][0] - 16, g["ego"][1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 80, 200), 2, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    name = sys.argv[sys.argv.index("--policy") + 1] if "--policy" in sys.argv else "OCM_creep_s0"
    seed = pick(name)
    steps, ci, oc = episode(name, seed, True)
    before = max(0, ci - 10)                    # 2 s before commitment
    after = min(len(steps) - 1, ci + 8)         # 1.6 s after
    picks = [(before, "1 · before commitment"), (ci, "2 · commitment (point of no return)"), (after, "3 · after commitment")]
    INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.4), facecolor=SURF)
    for ax, (i, ttl) in zip(axes, picks):
        st = steps[i]; img = draw(st, ttl)
        cx, cy = st["geo"]["centre"]; h, w = img.shape[:2]   # the camera follows the ego: crop around this frame's intersection
        x0, y0 = max(0, cx - 700), max(0, cy - 150)
        ax.imshow(img[y0: min(h, cy + 200), x0: min(w, cx + 200)]); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#d8d7d2")
        ax.set_title(ttl, loc="left", fontsize=11, color=INK)
        ax.text(0, -0.04, f"t = {st['t']:.1f} s   v = {st['v']:.1f} m/s   {(f'{-st["s"]:.1f} m before' if st['s'] < 0 else f'{st["s"]:.1f} m past')} the conflict-zone entry\n"
                f"visible road behind the building: {st['vis_m']:.0f} m\n"
                f"braking because it cannot see: {max(st['da_vis'], 0):.2f} m/s²\n"
                f"attention on the revealed road (o1): {o1_att(st):.2f}",
                transform=ax.transAxes, va="top", fontsize=9.5, color=MUTED)
    fig.suptitle(f"How a creeping policy trained under occlusion gathers information ({name}, seed {seed}, outcome: {oc})",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Green line and outline width = attention weight on that car (weights sum to 1 over visible cars). "
             "Red outline = hidden from the ego. Grey = corner building. 'Braking because it cannot see' = acceleration with the "
             "building-free visibility input minus the actual acceleration.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "fig_pomdp_attention_sequence.png", dpi=150, facecolor=SURF)
    print("seed", seed, "commit step", ci, "saved")
