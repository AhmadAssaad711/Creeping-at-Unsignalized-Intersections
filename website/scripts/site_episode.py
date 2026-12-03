"""One episode of a paper policy, recorded for the project website.

Every simulation step (15 Hz) is rendered with what the policy sees and attends to:
- the corner building (grey, POMDP world only);
- hidden cars (red outline): outside the ego's line of sight;
- attention: a green line from the ego's sensor to each observed car, width proportional to the attention weight.
Attention is the policy's own softmax over its vehicle tokens, recomputed at every decision (5 Hz). Tokens are
mapped to cars by their relative position (token columns 1-2), so the mapping is exact in both worlds.

Policies (the selected checkpoints used in the paper):
  MDP world (no building, full observation): C5_s0 creeping reward; C4_s0 base reward (rushes); C4_s1 base reward (freezes)
  POMDP world (corner building, mutual occlusion, 1.5 s NPC reaction): OCM_creep_s0 creeping reward;
      OCM_base_s0 no creeping terms (freezes); OCM_base_s3 no creeping terms (rushes)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CREEP = HERE.parents[1]
sys.path.insert(0, str(CREEP / "experiments" / "pomdp_v2"))
# Training outputs live in ~/agv-artifacts; on the L5 PC they were moved to the X: home drive (2026-12-03).
# The research scripts locate them through Path.home(), so point the home directory there when needed.
_C_ART = Path(r"C:\Users\aha173\agv-artifacts")
_X_ART = Path(r"X:\agv-artifacts")
if not (_C_ART / "pomdp_v2").exists() and (_X_ART / "pomdp_v2").exists():
    os.environ["USERPROFILE"] = "X:\\"
ART = Path.home() / "agv-artifacts"
ABL = ART / "continuous" / "ablations"
TOK = 13
POMDP_WORLD = dict(occlusion=True, mutual_occlusion=True, npc_reaction_time=1.5)
MDP_RUNS = {f"C{r}_s{s}": f"C{r}_scratch_{'creepR' if r == 5 else 'baseR'}_seed{s}" for r in (4, 5) for s in range(5)}
LABEL = {**{f"C5_s{s}": "Creeping reward" for s in range(5)}, **{f"C4_s{s}": "Base reward" for s in range(5)},
         **{f"OCM_creep_s{s}": "Creeping reward" for s in range(5)}, **{f"OCM_base_s{s}": "No creeping terms" for s in range(5)},
         "OCM_K1_s0": "Band bonus removed", "OCM_K2_s0": "Too-fast penalty removed",
         "OCM_K3_s0": "Needless-stop penalty removed", "OCM_K4_s0": "Conflict term removed"}


def _local(ck):
    """Selected-checkpoint paths were recorded under C:\\Users\\aha173\\agv-artifacts; map them to where they are now."""
    p = Path(ck)
    if not p.exists():
        try:
            p = ART / p.relative_to(_C_ART)
        except ValueError:
            pass
    return str(p)


def policy(name, building):
    """(checkpoint, config overrides). building: the POMDP world with the corner building (else no building)."""
    if name in MDP_RUNS:
        ck = json.loads((ABL / MDP_RUNS[name] / "selection" / "selected.json").read_text())["ckpt"]
        over = {}
    else:
        import creep_info as CI
        ck, over = CI.policies()[name]
        over = dict(over)
    over.update(POMDP_WORLD if building else dict(occlusion=False))
    return _local(ck), over


def run(name, seed, building, render=True, wide=(1500, 800)):
    """Returns dict(frames=[(img, hud)], outcome, partner_origin, steps=[per-decision summary])."""
    import torch
    from stable_baselines3 import PPO

    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace
    os.environ.pop("SDL_VIDEODRIVER", None)   # a dummy SDL driver renders black frames

    ck, over = policy(name, building)
    cfg = replace(ContinuousRouteConfig(), **over)
    env = make_continuous_env(cfg, render_mode="rgb_array" if render else None)
    model = PPO.load(ck, device="cpu"); pol = model.policy
    fe = getattr(pol, "features_extractor", None) or pol.pi_features_extractor
    nt = cfg.vehicles_count
    to_acc = lambda a: cfg.accel_min + (np.clip(a, -1, 1) + 1) * 0.5 * (cfg.accel_max - cfg.accel_min)
    obs, _ = env.reset(seed=int(seed))
    u = env.unwrapped
    if render:
        u.config.update(offscreen_rendering=True, screen_width=wide[0], screen_height=wide[1])
    cz = P.compute_conflict_zone(env)
    rects = P.static_occluders(cfg) if building else []
    rng = P.sensor_range(cfg)
    origin = {}                       # vehicle id -> first lane seen (its approach)
    state = dict(att={}, a=0.0, s=-99.0, committed=False)
    frames, steps = [], []

    def visible_ids(ego):
        vis = P.Visibility(ego, rng, rects or None)
        return {id(v) for v in u.road.vehicles if v is not ego and vis.visible(v.position, exclude=id(v))}

    def draw():
        f = u.render()
        if f is None:
            return
        ego = u.vehicle
        sf = u.viewer.sim_surface
        pix = lambda p: tuple(int(round(c)) for c in sf.pos2pix(float(p[0]), float(p[1])))
        cars = []
        seen = visible_ids(ego) if building else None
        for v in u.road.vehicles:
            if v is ego:
                continue
            cars.append(dict(id=id(v), fp=[pix(p) for p in P.footprint(v.position, v.heading, v.LENGTH, v.WIDTH)],
                             c=pix(v.position), hidden=building and id(v) not in seen))
        geo = dict(sensor=pix(P.sensor_point(ego)), ego=pix(ego.position), centre=pix((0.0, 0.0)), cars=cars,
                   rects=[[pix((x0, y0)), pix((x1, y0)), pix((x1, y1)), pix((x0, y1))] for x0, x1, y0, y1 in rects])
        frames.append((np.asarray(f).copy(), dict(t=float(u.time), v=float(ego.speed), geo=geo, **state)))

    if render:
        orig_step = u.road.step

        def step(dt):
            orig_step(dt)
            draw()
        u.road.step = step

    done, info = False, {}
    while not done:
        ego = u.vehicle
        for v in u.road.vehicles:
            origin.setdefault(id(v), str(v.lane_index[0]))
        o = np.asarray(obs, np.float32)
        X = torch.as_tensor(o[None])
        with torch.no_grad():
            mu = float(pol.get_distribution(X).distribution.mean[0, 0])
            tk = X[:, : nt * TOK].reshape(1, nt, TOK); ot = tk[:, 1:, :]; mask = ot[:, :, 0] > 0.5
            q = fe.query(fe.ego_encoder(tk[:, 0, :])).unsqueeze(1); k = fe.key(fe.vehicle_encoder(ot))
            sc = (q * k).sum(-1) / math.sqrt(k.shape[-1]) - fe.distance_bias * ot[:, :, 7].clamp(0, 2)
            w = torch.softmax(sc.masked_fill(~mask, -1e9), 1) * mask.float()
            w = (w / w.sum(1, keepdim=True).clamp_min(1e-6))[0].numpy()
        # token -> car by relative position in the ego frame
        c, s = math.cos(ego.heading), math.sin(ego.heading); rot = np.array([[c, s], [-s, c]])
        ep = np.asarray(ego.position, float)
        rel = {id(v): rot @ (np.asarray(v.position, float) - ep) for v in u.road.vehicles if v is not ego}
        att = {}
        for i in range(nt - 1):
            if ot[0, i, 0] <= 0.5:
                continue
            r = np.array([float(ot[0, i, 1]) * 50, float(ot[0, i, 2]) * 50])
            best = min(rel.items(), key=lambda kv: float(np.linalg.norm(kv[1] - r)), default=None)
            if best is not None and float(np.linalg.norm(best[1] - r)) < 2.0:
                att[best[0]] = att.get(best[0], 0.0) + float(w[i])
        s_rel = P.ego_route_s(env, robust=True) - cz.s_entry
        state.update(att=att, a=float(to_acc(mu)), s=float(s_rel),
                     committed=state["committed"] or s_rel >= 0 or ego.speed ** 2 / 12 > -s_rel)
        steps.append(dict(t=float(u.time), s=float(s_rel), v=float(ego.speed), committed=state["committed"],
                          vis=visible_ids(ego) if building else None,
                          o1={id(v) for v in u.road.vehicles if v is not ego and str(v.lane_index[0]).startswith("o1")}))
        a, _ = model.predict(o, deterministic=True)
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    outcome = "collision" if info.get("crashed") else ("success" if info.get("arrived") else "timeout")
    partner = None
    if outcome == "collision":
        ego = u.vehicle; ep = np.asarray(ego.position, float)
        near = min((v for v in u.road.vehicles if v is not ego), key=lambda v: float(np.linalg.norm(np.asarray(v.position) - ep)))
        partner = origin.get(id(near), str(near.lane_index[0]))
    env.close()
    return dict(frames=frames, outcome=outcome, partner_origin=partner, steps=steps)
