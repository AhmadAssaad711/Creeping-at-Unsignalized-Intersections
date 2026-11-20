"""Corner occlusion, deployable observation, explicit belief and checkpoint transfer (creeping.pomdp).

Deterministic scenes: the road is cleared after reset, spawning is off, and vehicles are placed
by hand on approach o1. Run: ``python -m pytest research/creeping/tests/test_pomdp_occlusion.py -q``.
The transfer test needs the C1 seed 1 checkpoint (skipped if absent).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from creeping import pomdp as P
from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

REF = Path("C:/Users/aha173/agv-artifacts/continuous/ablations/C1_creepBC_creepR_seed1/final.zip")
WAIT_S = 97.5          # ego front bumper at the stop line (o0 is 100 m long, ego 5 m)
POMDP = dict(obs_mode="deployable", occlusion=True, visibility_features=True, belief="grid", belief_in_obs=True)


def scene(ego_s=WAIT_S, ego_v=0.0, cars=(), behind=None, **kw):
    """Empty intersection with the ego on o0 at route position ego_s; cars = [(d upstream of CZ, speed)] on o1."""
    from highway_env import utils

    cfg = replace(ContinuousRouteConfig(), spawn_probability=0.0, **dict(POMDP, **kw))
    env = make_continuous_env(cfg)
    env.reset(seed=0)
    u = env.unwrapped
    ego, road, net = u.vehicle, u.road, u.road.network
    road.vehicles = [ego]
    lane = net.get_lane(("o0", "ir0", 0))
    ego.lane_index, ego.lane = ("o0", "ir0", 0), lane
    ego.target_lane_index = ("o0", "ir0", 0)
    ego.position, ego.heading, ego.speed = lane.position(ego_s, 0.0), lane.heading_at(ego_s), ego_v
    env.prev_position = np.asarray(ego.position, dtype=float).copy()
    cz = P.compute_conflict_zone(env)
    cls = utils.class_from_path(u.config["other_vehicles_type"])
    o1 = net.get_lane(("o1", "ir1", 0))
    for d, v in cars:
        car = cls.make_on_lane(road, ("o1", "ir1", 0), longitudinal=(cz.x0 - d) - o1.position(0, 0)[0], speed=v)
        car.plan_route_to("o3")
        road.vehicles.append(car)
    if behind is not None:
        car = cls.make_on_lane(road, ("o0", "ir0", 0), longitudinal=ego_s - behind, speed=0.0)
        car.plan_route_to("o2")
        road.vehicles.append(car)
    env._pomdp.reset()
    obs = env._observe()[0]
    return env, obs, cz


def act(env, target_speed, brake_at=None):
    """Normalised action tracking a target speed; full brake once the route position passes brake_at."""
    cfg = env.cfg
    ego = env.unwrapped.vehicle
    a = 1.5 * (target_speed - ego.speed)
    if brake_at is not None and P.ego_route_s(env) >= brake_at:
        a = cfg.accel_min
    a = float(np.clip(a, cfg.accel_min, cfg.accel_max))
    return np.array([2 * (a - cfg.accel_min) / (cfg.accel_max - cfg.accel_min) - 1], dtype=np.float32)


def detected_on_approach(env):
    return env._pomdp.last["detections"]


# ----------------------------------------------------------------------------- geometry

def test_building_off_road_and_edge_convention():
    rect = P.building_rect(3.0)
    corner = np.array([rect[1], rect[2]])
    assert np.linalg.norm(corner - np.array([-11.0, 11.0])) < 7.0      # inside o1's right-turn inner kerb
    assert not P.segment_blocked((rect[1], 0.0), (rect[1], 50.0), rect)  # ray along an edge: visible
    assert P.segment_blocked((0.0, 20.0), (-30.0, 20.0), rect)          # ray through the interior: blocked


def test_rear_vehicle_visible():
    env, obs, _ = scene(ego_s=60.0, behind=20.0)
    tokens = obs[:15 * 13].reshape(15, 13)
    assert tokens[1, 0] == 1.0 and tokens[1, 1] < 0          # present, behind the ego (ego-frame x < 0)


# ----------------------------------------------------------------------------- hidden vs empty

def test_hidden_car_leaves_observation_and_belief_unchanged():
    env_a, obs_a, cz = scene(cars=[])
    env_b, obs_b, _ = scene(cars=[(40.0, 8.0)])
    vis = P.Visibility(env_b.unwrapped.vehicle, 60.0, P.building_rect(3.0))
    assert not vis.visible((cz.x0 - 40.0, P.APPROACH_Y))
    assert np.array_equal(obs_a, obs_b)
    for _ in range(2):                                           # identical histories while still hidden
        obs_a = env_a.step(np.array([-1.0], dtype=np.float32))[0]
        obs_b = env_b.step(np.array([-1.0], dtype=np.float32))[0]
        assert np.array_equal(obs_a, obs_b)


# ----------------------------------------------------------------------------- wait vs creep, belief updates

def _run(env, steps, creep):
    log = []
    for _ in range(steps):
        a = act(env, 2.5, brake_at=103.0) if creep else np.array([-1.0], dtype=np.float32)
        env.step(a)
        last = env._pomdp.last
        log.append(dict(dets=list(last["detections"]), in_cz=last["in_cz"], occ=env._pomdp.belief.occupancy().copy(),
                        risk=last["commit_risk"], vis=last["cell_visible"].copy(), s=last["s_route"]))
    return log


def test_creeping_reveals_car_waiting_does_not():
    car = [(45.0, 8.0)]
    wait = _run(scene(cars=car)[0], 12, creep=False)
    creep = _run(scene(cars=car)[0], 12, creep=True)
    assert not any(step["in_cz"] for step in creep)               # creeping stays outside the CZ
    first_creep = next(i for i, s in enumerate(creep) if s["dets"])
    assert all(not s["dets"] for s in wait[: first_creep + 1])    # at that time the waiting ego still sees nothing


def test_empty_road_update_lowers_newly_visible_cells_only():
    env, _, _ = scene(cars=[])
    before_occ = env._pomdp.belief.occupancy().copy()
    before_vis = env._pomdp.last["cell_visible"].copy()
    log = _run(env, 12, creep=True)
    after = log[-1]
    newly = (after["vis"] >= 1.0) & (before_vis < 1.0)
    hidden = after["vis"] == 0.0
    assert newly.any() and hidden.any()
    assert np.all(after["occ"][newly] < 1e-9)                     # revealed empty cells
    assert np.all(after["occ"][hidden] > 0.0)                     # still-hidden cells keep uncertainty
    assert after["risk"] < 0.05


def test_occupied_road_update_localises_car_and_raises_commit_risk():
    log_occ = _run(scene(cars=[(45.0, 8.0)])[0], 20, creep=True)
    log_empty = _run(scene(cars=[])[0], 20, creep=True)
    i = next(i for i, s in enumerate(log_occ) if s["dets"])
    d, v = log_occ[i]["dets"][0]
    env, _, _ = scene(cars=[(45.0, 8.0)])
    _run(env, i + 1, creep=True)
    p = env._pomdp.belief.p
    assert p[P.cell_of(d), P.speed_bin(v)] == 1.0
    # timing: right after the reveal the car (~30 m out) arrives after a commit-now ego would clear the CZ, so
    # the risk is low; as it closes in, its CZ window overlaps the ego's and the risk rises to ~q (non-right-turners)
    q = env._pomdp.model.p_conflict_route
    after = [s["risk"] for s in log_occ[i:]]
    assert max(after) > 0.8 * q
    # empty road: prior uncertainty in hidden cells gives some risk at the stop line; once revealed it vanishes
    assert log_empty[-1]["risk"] < 0.05 < log_empty[0]["risk"]


def test_grid_keeps_second_hidden_vehicle_possible_single_does_not():
    near_far = [(15.0, 6.0), (75.0, 8.0)]                          # near car visible after the creep, far one beyond range
    out = {}
    for mode in ("grid", "single"):
        env, _, _ = scene(cars=near_far, belief=mode)
        log = _run(env, 12, creep=True)
        hidden = log[-1]["vis"] == 0.0
        out[mode] = (env._pomdp.belief.occupancy()[hidden].sum(), log[-1]["dets"])
    assert out["grid"][1] and out["grid"][0] > 0.05               # detection did not erase the far possibility
    assert out["single"][0] < 1e-9                                # the single-car model does (expected)


# ----------------------------------------------------------------------------- reward / dynamics equivalence

def test_rewards_and_trajectories_identical_across_observation_modes():
    rng = np.random.default_rng(1)
    actions = rng.uniform(-0.2, 0.6, size=(60, 1)).astype(np.float32)
    traces = []
    for kw in (dict(), POMDP, dict(POMDP, sensor_range=35.0), dict(POMDP, belief_in_obs=False, belief_summary_in_obs=True),
               dict(POMDP, vehicle_occlusion=True, p_detect=0.7, parked_van_d=25.0),   # v2 B/C/D: observation only
               dict(POMDP, p_detect=0.7, memory_frames=4, belief_filter="bayes", belief_summary_in_obs=True),  # v2 Dm / E
               dict(POMDP, p_detect=0.7, track_tokens="bayes")):                                              # v2 token belief
        env = make_continuous_env(replace(ContinuousRouteConfig(), **kw))
        env.reset(seed=410005)
        rows = []
        for a in actions:
            _, r, done, trunc, info = env.step(a)
            ego = env.unwrapped.vehicle
            rows.append((r, done, trunc, info["crashed"], info["arrived"], *ego.position, ego.speed,
                         info["path_ttc"], info["center_ttc"]))
            if done:
                break
        traces.append(np.array(rows, dtype=float))
    for other in traces[1:]:
        assert traces[0].shape == other.shape
        assert np.array_equal(traces[0], other)


def test_belief_summary_appended_and_consistent():
    env, obs, _ = scene(belief_in_obs=False, belief_summary_in_obs=True)
    assert obs.shape[0] == P.observation_size(env.cfg) == 203 + P.VIS_FEATURES + P.BELIEF_SUMMARY_SIZE
    s0 = env._pomdp.last["belief_summary"].copy()
    assert np.allclose(obs[-3:], s0) and np.isclose(s0[0], env._pomdp.last["commit_risk"])
    assert 0.0 < s0[1] < 1.0                                       # prior: a car may be hidden near the CZ
    _, both, _ = scene(belief_summary_in_obs=True)                # grid and summary together
    assert both.shape[0] == 203 + P.VIS_FEATURES + P.BELIEF_SIZE + P.BELIEF_SUMMARY_SIZE
    _run(env, 20, creep=True)                                     # creeping reveals an empty approach
    assert env._pomdp.last["belief_summary"][1] < s0[1]


def test_sensor_range_limits_detection_only():
    far = [(40.0, 0.0)]                                           # stopped car on o1, 40 m upstream of the CZ
    _, obs60, _ = scene(ego_s=103.5, cars=far, occlusion=False)
    env35, obs35, _ = scene(ego_s=103.5, cars=far, occlusion=False, sensor_range=35.0)
    assert obs60[13] == 1.0 and obs35[13] == 0.0                  # slot 1 present at 60 m, empty at 35 m
    assert not env35._pomdp.last["detections"]


def test_clear_view_deployable_matches_mdp_except_privileged_features():
    env_a = make_continuous_env(ContinuousRouteConfig())
    env_b = make_continuous_env(replace(ContinuousRouteConfig(), obs_mode="deployable"))
    oa, _ = env_a.reset(seed=410003)
    ob, _ = env_b.reset(seed=410003)
    ta, tb = oa[:195].reshape(15, 13), ob[:195].reshape(15, 13)
    same = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12]
    assert np.allclose(ta[:, same], tb[:, same])                  # same vehicles, same order, same kinematics
    assert np.allclose(oa[195:199], ob[195:199])                  # ego speed/acc, distances
    assert np.allclose(oa[201:], ob[201:])                        # time remaining, inside flag


# ----------------------------------------------------------------------------- transfer

@pytest.mark.skipif(not REF.exists(), reason="reference checkpoint not available")
def test_checkpoint_transfer_exact_and_new_weights_learn():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from creeping.pomdp_policy import load_mdp_into, verify_transfer
    from creeping.route_continuous import continuous_policy_kwargs

    ref = PPO.load(REF, device="cpu")
    cfg = replace(ContinuousRouteConfig(), **POMDP)
    env = make_continuous_env(cfg)
    obs = []
    o, _ = env.reset(seed=460000)
    for _ in range(40):
        obs.append(o)
        o, _, done, _, _ = env.step(ref.predict(o[:203], deterministic=True)[0])
        if done:
            o, _ = env.reset(seed=460001)
    obs = np.asarray(obs, np.float32)
    vec = DummyVecEnv([lambda: make_continuous_env(cfg, seed=460002)])
    model = PPO("MlpPolicy", vec, n_steps=64, batch_size=64, n_epochs=2, device="cpu", seed=0,
                policy_kwargs=continuous_policy_kwargs(cfg, float(ref.policy.log_std.mean())))
    load_mdp_into(model, REF)
    res = verify_transfer(ref, model, obs[:, :203], obs)
    assert res["passed"], res
    head = dict(model.policy.named_parameters())["features_extractor.head.0.weight"]
    assert float(head[:, 136:].abs().sum()) == 0.0
    model.learn(64)
    assert float(head[:, 136:].abs().sum()) > 0.0                 # the new input weights moved during PPO


# ----------------------------------------------------------------------------- v2 information-structure variants

class _Ego:
    def __init__(self, x, y, heading=0.0):
        self.position, self.heading, self.LENGTH = np.array([x, y], dtype=float), heading, 5.0


def test_vehicle_box_blocks_line_of_sight_except_its_own():
    ego = _Ego(-2.5, 0.0)                                         # sensor at the origin, looking along +x
    box = ("car", np.array([10.0, 0.0]), 0.0, 5.0, 2.0)
    vis = P.Visibility(ego, 60.0, None, [box])
    assert not vis.visible((20.0, 0.0))                           # behind the box
    assert vis.visible((20.0, 6.0))                               # line passes beside it
    assert vis.visible((10.0, 0.0), exclude="car")                # a vehicle does not hide itself
    vis2 = P.Visibility(ego, 60.0, [(5.0, 6.0, -1.0, 1.0), (30.0, 31.0, 5.0, 7.0)])   # list of static rects
    assert not vis2.visible((20.0, 0.0)) and vis2.visible((20.0, 8.0)) and not vis2.visible((40.0, 8.0))


def test_missed_detections_hide_in_view_cars_only_from_the_actor():
    env, obs, _ = scene(ego_s=103.5, cars=[(20.0, 0.0)], occlusion=False, p_detect=0.0)
    last = env._pomdp.last
    assert last["in_view_ids"] and not last["detected_ids"] and obs[13] == 0.0
    env1, obs1, _ = scene(ego_s=103.5, cars=[(20.0, 0.0)], occlusion=False, p_detect=1.0)
    assert env1._pomdp.last["detected_ids"] and obs1[13] == 1.0


def test_density_level_drawn_per_seed_and_applied():
    cfg = replace(ContinuousRouteConfig(), **dict(POMDP, density_levels="3:0.1,20:0.9"))
    env = make_continuous_env(cfg)
    seen = {}
    for seed in range(6):
        env.reset(seed=seed)
        k = env._pomdp.density_level
        seen.setdefault(k, set()).add(env.unwrapped.config["initial_vehicle_count"])
        env.reset(seed=seed)
        assert env._pomdp.density_level == k                       # deterministic per seed
    assert set(seen) == {0, 1} and seen[0] == {3} and seen[1] == {20}



def test_bayes_filter_missed_detection_update():
    m = P.ApproachModel.kinematic()
    f = np.zeros(P.N_CELLS)
    f[3] = 1.0                                                    # cell 3 fully visible, no detection
    v1, by = P.ApproachBelief(m, "grid"), P.ApproachBelief(m, "grid", filter="bayes", p_detect=0.7)
    for b in (v1, by):
        b.p[:] = 0.0
        b.p[3, 2], b.p[5, 1] = 0.5, 0.4                           # cell 5 hidden (f = 0)
        b.update([], f)
    assert v1.p[3, 2] == 0.0                                      # v1: seen empty
    assert np.isclose(by.p[3, 2], 0.5 * 0.3 / (1 - 0.5 * 0.7))    # Bayes: missed with prob 0.3
    assert np.isclose(by.p[5, 1], 0.4) and np.isclose(v1.p[5, 1], 0.4)
    by.update([(3 * P.CELL_M + 1.0, 6.0)], f)                     # a detection still makes its cell certain
    assert by.p[3, 2] == 1.0 and by.p[3].sum() == 1.0
    env, _, _ = scene(belief_filter="bayes", p_detect=0.7)
    assert env._pomdp.belief.filter == "bayes" and env._pomdp.belief.p_detect == 0.7
    env, _, _ = scene(belief_filter="bayes", p_detect=0.7, belief_p_detect=0.5)
    assert env._pomdp.belief.p_detect == 0.5
    assert scene()[0]._pomdp.belief.filter == "v1"                # default unchanged


def test_memory_frames_hold_previous_detections():
    env, obs, _ = scene(ego_s=103.5, cars=[(22.0, 0.0)], occlusion=False, belief_in_obs=False, memory_frames=4)
    k = 4 * P.N_CELLS
    assert obs.shape[0] == P.observation_size(env.cfg) == 203 + P.VIS_FEATURES + k
    assert not obs[-k:].any()                                     # nothing before the first step
    obs, *_ = env.step(np.array([-1.0], dtype=np.float32))
    mem = obs[-k:].reshape(4, P.N_CELLS)
    c = P.cell_of(22.0)
    assert 0.5 <= mem[0, c] < 0.6 and np.count_nonzero(mem[0]) == 1 and not mem[1:].any()  # t-1: slow car at 22 m
    prev = mem[0].copy()
    obs, *_ = env.step(np.array([-1.0], dtype=np.float32))
    mem = obs[-k:].reshape(4, P.N_CELLS)
    assert np.array_equal(mem[1], prev) and mem[0, c] >= 0.5 and not mem[2:].any()       # shifted by one frame


class _AlwaysMiss:
    def random(self):
        return 0.99


def test_track_tokens_coast_missed_vehicles():
    brake = np.array([-1.0], dtype=np.float32)
    kw = dict(ego_s=103.5, cars=[(22.0, 0.0)], occlusion=False, belief_in_obs=False, p_detect=0.7)
    env_b, _, _ = scene(track_tokens="bayes", **kw)
    env_h, _, _ = scene(track_tokens="hold", track_hold_steps=2, **kw)
    for e in (env_b, env_h):
        e._pomdp.rng = np.random.default_rng(0)                # until the car is detected once
        while e._pomdp.last["detections"] == []:
            e.step(brake)
        e._pomdp.rng = _AlwaysMiss()                           # from now on the car is always missed
    r, pres_b, pres_h = 1.0, [], []
    for k in range(4):
        ob = env_b.step(brake)[0]
        oh = env_h.step(brake)[0]
        pres_b.append(ob[13])                                  # token row 1, presence
        pres_h.append(oh[13])
        r = r * 0.98
        r = r * 0.3 / (1 - r * 0.7)
        assert np.isclose(ob[13], r, atol=1e-5)
    assert pres_h == [1.0, 1.0, 0.0, 0.0]                      # hold 2 steps, then dropped
    assert pres_b[0] > 0.9 and pres_b[-1] < 0.5                # Bayesian existence decays with misses


def test_track_presence_binary_and_oracle_state():
    brake = np.array([-1.0], dtype=np.float32)
    kw = dict(ego_s=103.5, cars=[(22.0, 0.0)], occlusion=False, belief_in_obs=False, p_detect=0.7)
    env_bin, _, _ = scene(track_tokens="bayes", track_presence="binary", **kw)
    env_or, _, _ = scene(track_tokens="hold", track_hold_steps=10, track_oracle_state=True, **kw)
    for e in (env_bin, env_or):
        e._pomdp.rng = np.random.default_rng(0)
        while e._pomdp.last["detections"] == []:
            e.step(brake)
        e._pomdp.rng = _AlwaysMiss()
    pres = [float(env_bin.step(brake)[0][13]) for _ in range(3)]
    assert pres == [1.0, 1.0, 0.0]                             # existence 0.936, 0.77, 0.48 -> binary presence
    for _ in range(5):
        env_or.step(brake)
    (tr,) = env_or._pomdp.tracks.values()
    assert tr["miss"] == 5 and np.allclose(tr["pos"], tr["veh"].position)   # oracle: true state, not coasted


def test_track_motion_lane_and_bracket():
    brake = np.array([-1.0], dtype=np.float32)
    kw = dict(ego_s=103.5, cars=[(30.0, 6.0)], occlusion=False, belief_in_obs=False, p_detect=0.7,
              track_tokens="hold", track_hold_steps=10)
    env_l, _, _ = scene(track_motion="lane", **kw)
    env_b, _, _ = scene(track_motion="bracket", **kw)
    for e in (env_l, env_b):
        e._pomdp.rng = np.random.default_rng(0)
        while e._pomdp.last["detections"] == []:
            e.step(brake)
        e._pomdp.rng = _AlwaysMiss()
    for _ in range(4):
        o_l, o_b = env_l.step(brake)[0], env_b.step(brake)[0]
    (tr,) = env_l._pomdp.tracks.values()
    assert tr["miss"] == 4 and np.allclose(tr["pos"], tr["pos0"] + tr["speed"] * tr["t"] * np.array([1.0, 0.0]), atol=1e-6)
    assert o_l[13] == 1.0 and o_l[26] == 0.0                      # lane: one token (o1 is straight: same as cv)
    assert o_b[13] == 1.0 and o_b[26] == 1.0                      # bracket: fast and slow token
    (fd, fv), (sd, sv) = P._bracket(8.0, 3.0, env_b.cfg)           # +1 m/s2 to 10 m/s after 2 s; -2 m/s2
    assert np.isclose(fd, 16.0 + 2.0 + 10.0) and fv == 10.0 and np.isclose(sd, 24.0 - 9.0) and np.isclose(sv, 2.0)
    (_, _), (sd2, sv2) = P._bracket(4.0, 3.0, env_b.cfg)           # stops after 2 s, 4 m
    assert np.isclose(sd2, 4.0) and sv2 == 0.0


def test_commit_clear_blocks_braking_after_commitment():
    brake = np.array([-1.0], dtype=np.float32)
    env, _, cz = scene(ego_s=103.5, ego_v=5.0, occlusion=False, belief_in_obs=False, commit_clear_accel=1.0)
    assert P.committed(103.5, 5.0, cz)                              # 2.1 m braking distance > 1.0 m to the zone
    env.step(brake)
    assert env.unwrapped.vehicle.speed > 5.0 and env.commit_clear_active == 1
    env2, _, _ = scene(ego_s=90.0, ego_v=5.0, occlusion=False, belief_in_obs=False, commit_clear_accel=1.0)
    env2.step(brake)                                                # far from the zone: braking allowed
    assert env2.unwrapped.vehicle.speed < 5.0 and env2.commit_clear_active == 0


def test_phantom_vehicle_at_visible_end():
    env, obs, cz = scene(ego_s=96.0, occlusion=True, belief_in_obs=False, phantom_vehicle=True)
    st = env._pomdp
    contiguous = st.last["vis_contiguous_m"]
    assert contiguous < 45.0 and obs[13] == 1.0                       # empty road, corner hides o1: phantom in row 1
    ph = P.make_phantom(env.cfg, P.Visibility(env.unwrapped.vehicle, P.sensor_range(env.cfg), P.static_occluders(env.cfg)), cz)
    assert np.isclose(cz.x0 - ph.position[0], contiguous + 2.5) and ph.velocity[0] > 0
    _, obs_open, _ = scene(ego_s=96.0, occlusion=False, belief_in_obs=False, phantom_vehicle=True)
    assert obs_open[13] == 0.0                                        # nothing hidden within 45 m: no phantom


def test_conflict_zone_features():
    base = dict(occlusion=False, belief_in_obs=False)
    _, obs0, _ = scene(ego_s=90.0, ego_v=5.0, **base)
    env, obs, cz = scene(ego_s=90.0, ego_v=5.0, cz_features=True, **base)
    assert obs.shape[0] == obs0.shape[0] + P.CZ_FEATURES
    f = obs[-P.CZ_FEATURES:]
    assert np.isclose(f[0], (cz.s_entry - 90.0) / 10.0) and np.isclose(f[1], (cz.s_exit - 90.0) / 10.0)
    assert f[2] == 0.0 and f[3] > 0.0                                    # 14.5 m away at 5 m/s: not committed
    _, obs_c, _ = scene(ego_s=103.5, ego_v=5.0, cz_features=True, **base)
    assert obs_c[-2] == 1.0                                              # 1 m away at 5 m/s: committed
