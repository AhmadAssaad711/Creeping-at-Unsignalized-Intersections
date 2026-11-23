"""Continuous-acceleration route-intersection formulation (no safety shield).

The ego follows its planned route (steering is automatic) and the policy outputs one value in
[-1, 1] mapped to a longitudinal acceleration in ``[accel_min, accel_max]`` m/s2 at
``policy_frequency`` Hz (HighwayEnv ``RouteAccelerationAction``). Speed stays in [0, max_speed]
without reversing.

Observation (built directly from the road, ego frame):
- ``vehicles_count`` tokens of ``TOKEN_FEATURES`` values: the ego first, then the nearest
  vehicles by Euclidean distance (vehicles behind the ego included). Each token holds relative
  position/velocity in the ego frame, relative heading, distance, speed, the instantaneous
  acceleration, whether the vehicle's path crosses the ego's route ahead and where, and a
  closing-time feature. Distance is at index 7 (used by the attention distance bias).
- ``AUX_FEATURES`` route values: ego speed, ego acceleration, distance along the route to the
  intersection entry and to the arrival point, path-aware conflict time, centre conflict time,
  time remaining, inside-intersection flag.
No hand-designed target speed is observed or rewarded.

Reward per decision step: progress [m] * w_progress - w_time - w_accel (a/3)^2 - w_jerk (da/6)^2
- w_risk * max(0, 1 - path_conflict_time / risk_ttc); terminal +arrive / -collision / -timeout.
Optional creeping reward (w_creep > 0): creep-zone speed band, too-fast, needless-stop and
slow-while-conflicting (path TTC) terms; see ContinuousRouteConfig.
The episode ends at arrival, ego collision or the time limit; the time limit is a true terminal
(time remaining is observed), so it is reported as ``terminated`` and PPO does not bootstrap it.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from creeping.route_attention import (
    NearVehicleAttentionExtractor,
    has_arrived,
    highway_route_env_config,
    new_social_crashes,
    route_config_for,
    route_min_conflict_ttc,
)

TOKEN_FEATURES = 13
AUX_FEATURES = 8


@dataclass(frozen=True)
class ContinuousRouteConfig:
    maneuver: str = "left"
    policy_frequency: int = 5
    simulation_frequency: int = 15
    duration: int = 22
    initial_vehicle_count: int = 12
    spawn_probability: float = 0.5
    vehicles_count: int = 15
    perception_distance: float = 60.0
    accel_min: float = -6.0
    accel_max: float = 3.0
    max_speed: float = 9.0
    # Simulator: every fix on (the "fixes8" set).
    clear_crashed_vehicles: bool = True
    occupancy_yield: bool = True
    npc_no_reverse: bool = True
    regulation_frequency: int | None = 5
    regulation_horizon: float | None = 4.0
    crossing_brake: bool = True
    defensive_yield: bool = True
    yield_hold: float | None = 0.6
    regulation_time_step: float | None = 0.1
    yield_before_path: bool = True
    conflict_full_width: bool = True
    # Observation
    observe_acceleration: bool = True
    path_length: float = 40.0
    # Actor observation for the POMDP study (creeping.pomdp). "mdp" is the original observation, bit for
    # bit; "deployable" uses detected vehicles only and no NPC plan/controller features. The reward,
    # termination and teacher always read the simulator (``extra`` in _observe), whatever is set here.
    obs_mode: str = "mdp"
    occlusion: bool = False            # corner building between the ego road and approach o1
    occluder_setback: float = 3.0      # building setback from the lane edges [m]
    mutual_occlusion: bool = False     # the building also hides the ego from NPCs: an NPC yields/brakes for the ego only once they see each other
    npc_reaction_time: float = 0.0     # with mutual_occlusion: NPC perception-reaction time after first seeing the ego [s]
    sensor_range: float | None = None  # actor-observation detection range [m]; None = perception_distance (reward path unchanged)
    visibility_features: bool = False  # + 2 geometric visibility values of approach o1
    belief: str = "none"               # "none" | "grid" | "single": explicit belief over approach o1
    belief_in_obs: bool = False        # append the belief grid to the observation
    belief_summary_in_obs: bool = False  # append 3 belief summaries (pomdp.belief_summary) instead of / besides the grid
    # POMDP v2 information-structure variants (observation side only; all off = v1)
    density_levels: str = ""           # A: "n0:p0,n1:p1,..." initial vehicles : spawn probability, one drawn per episode (seeded)
    parked_van_d: float | None = None  # B: parked van on o1's near shoulder, centre this far upstream of x=0 [m]
    vehicle_occlusion: bool = False    # C: every other vehicle's footprint blocks line of sight
    p_detect: float = 1.0              # D: per-step detection probability of a visible vehicle (seeded, independent)
    miss_persistence: float = 0.0      # D2: P(missed | missed at the previous step) per vehicle; the mean miss rate stays 1 - p_detect
    track_tokens: str = ""             # "" | "hold" | "bayes": coasted tracks of missed vehicles as extra vehicle tokens
    track_hold_steps: int = 4          # "hold": keep a missed track (presence 1) for this many steps
    track_hazard: float = 0.02         # "bayes": per-step prior probability that a track ends (vehicle left / spurious)
    track_presence: str = "soft"       # "soft": token presence = existence; "binary": 1 if existence > 0.5 else 0
    track_oracle_state: bool = False   # diagnostic: coasted tracks take the missed vehicle's true position/velocity
    track_motion: str = "cv"           # coasting: "cv" straight line | "lane" along the lane matched at the last detection |
                                       # "bracket": two lane-following tokens, fast (+track_a_fast) and slow (-track_a_slow)
    track_a_fast: float = 1.0          # "bracket": acceleration of the fast hypothesis [m/s2], capped at track_v_max
    track_a_slow: float = 2.0          # "bracket": deceleration of the slow hypothesis (to a stop) [m/s2]
    track_v_max: float = 10.0          # "bracket": speed cap of the fast hypothesis [m/s]
    cz_features: bool = False          # ego state relative to the o1 conflict zone (4 values, after the visibility features)
    phantom_vehicle: bool = False      # a virtual car token at the far end of o1's contiguous visible stretch
    phantom_speed: float = 9.0         # its speed toward the conflict zone [m/s]
    phantom_max_d: float = 45.0        # no phantom once the visible stretch reaches this far [m]
    commit_clear_accel: float | None = None  # diagnostic: once committed (cannot stop before the conflict zone) and until
                                             # the ego leaves it, the commanded acceleration is at least this [m/s2]
    commit_gate: str = ""              # diagnostic gap-acceptance gate (report section 3.14): "" off | "detected" | "all".
                                       # On the step that would commit the ego, the plan "commit now, then clear at
                                       # commit_gate_accel" is swept against each vehicle's footprint moving at constant
                                       # speed along its own route (intent oracle). "detected": only vehicles detected this
                                       # step; "all": every vehicle within 80 m. If the sweeps overlap, the ego brakes to stop
                                       # before the conflict zone instead.
    commit_gate_accel: float = 1.0     # ego clearing acceleration assumed by the gate [m/s2]
    commit_gate_margin: float = 1.0    # footprint inflation (length and width) [m]
    commit_gate_horizon: float = 8.0   # longest sweep [s]
    commit_gate_other_accel: float = 0.0  # > 0: also sweep each vehicle accelerating at this rate [m/s2] (to 10 m/s)
    memory_frames: int = 0             # Dm baseline: + memory_frames x 21 per-cell detection values of the previous steps
    belief_filter: str = "v1"          # "v1" (ideal sensing) | "bayes": missed-detection likelihood (1 - f*pd), renormalised per cell
    belief_p_detect: float | None = None  # detection probability assumed by the bayes filter; None = p_detect
    approach_model: str = ""           # fitted motion model / priors (.npz); kinematic fallback if empty
    # Reward
    w_progress: float = 0.1
    w_time: float = 0.1
    w_accel: float = 0.05
    w_jerk: float = 0.02
    w_risk: float = 0.0
    risk_ttc: float = 3.0
    arrive_reward: float = 20.0
    collision_penalty: float = 50.0
    timeout_penalty: float = 10.0
    # Creeping reward (off when w_creep = 0). Inside the creep zone (within creep_radius of the
    # centre, not yet on the exit lane), per decision step and scaled by w_creep:
    #   +creep_band_bonus             if creep_band_low <= v <= creep_band_high
    #   -creep_fast_penalty*(v-high)  if v > creep_band_high
    #   -creep_idle_penalty*(low-v)   if v < creep_band_low and path TTC > creep_ttc (way clear)
    #   +creep_conflict_bonus if v <= high, else -creep_conflict_penalty,  when path TTC < creep_ttc
    # With the default progress/time weights the band bonus moves the in-zone break-even speed
    # from 5 to 2.5 m/s, so crawling with nothing coming still costs reward.
    w_creep: float = 0.0
    creep_radius: float = 22.0
    creep_band_low: float = 0.8
    creep_band_high: float = 4.8
    creep_ttc: float = 3.5
    creep_band_bonus: float = 0.05
    creep_fast_penalty: float = 0.10
    creep_idle_penalty: float = 0.10
    creep_conflict_bonus: float = 0.05
    creep_conflict_penalty: float = 0.10
    # Scripted teacher: "creep" (creeping teacher) or "stopgo" (no creep band: stop or go at 8.5 m/s).
    teacher_mode: str = "creep"


def simulator_dict(cfg: ContinuousRouteConfig) -> dict:
    keys = ("clear_crashed_vehicles", "occupancy_yield", "npc_no_reverse", "regulation_frequency",
            "regulation_horizon", "crossing_brake", "defensive_yield", "yield_hold", "regulation_time_step",
            "yield_before_path", "conflict_full_width")
    return {k: getattr(cfg, k) for k in keys}


def continuous_env_config(cfg: ContinuousRouteConfig) -> dict:
    route_cfg = route_config_for(
        cfg.maneuver,
        policy_frequency=cfg.policy_frequency,
        simulation_frequency=cfg.simulation_frequency,
        duration=cfg.duration,
        initial_vehicle_count=cfg.initial_vehicle_count,
        spawn_probability=cfg.spawn_probability,
        negotiating_traffic=False,
        **simulator_dict(cfg),
    )
    config = highway_route_env_config(route_cfg)
    config["action"] = {
        "type": "RouteAccelerationAction",
        "acceleration_range": [cfg.accel_min, cfg.accel_max],
        "speed_range": [0.0, cfg.max_speed],
    }
    return config


# ----------------------------------------------------------------------------- route geometry


def route_polyline(vehicle, length: float, step: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(distances ahead (N,), positions (N, 2), headings (N,)) along the vehicle's planned route."""
    route = getattr(vehicle, "route", None) or [vehicle.lane_index]
    s0 = float(vehicle.lane.local_coordinates(vehicle.position)[0])
    network = vehicle.road.network
    ds = np.arange(0.0, length + 1e-6, step)
    positions, headings = [], []
    for d in ds:
        p, h = network.position_heading_along_route(route, s0 + d, 0, vehicle.lane_index)
        positions.append(p)
        headings.append(h)
    return ds, np.asarray(positions, dtype=float), np.asarray(headings, dtype=float)


def route_distance_to_entry(ego) -> float:
    """Distance along the route to the end of the approach lane (0 once inside)."""
    lane_index = ego.lane_index
    if not str(lane_index[0]).startswith("o"):
        return 0.0
    s = float(ego.lane.local_coordinates(ego.position)[0])
    return max(0.0, float(ego.lane.length) - s)


def route_distance_to_arrival(ego, exit_distance: float = 25.0) -> float:
    """Distance along the route to the arrival point (25 m into the exit lane)."""
    route = list(getattr(ego, "route", None) or [ego.lane_index])
    network = ego.road.network
    try:
        start = route.index(ego.lane_index)
    except ValueError:
        start = 0
    s = float(ego.lane.local_coordinates(ego.position)[0])
    remaining = -s
    for lane_index in route[start:]:
        if str(lane_index[0]).startswith("il"):
            return max(0.0, remaining + exit_distance)
        remaining += float(network.get_lane(lane_index).length)
    return max(0.0, remaining)


def path_crossing(ego_ds, ego_pos, other, other_length: float = 25.0, radius: float = 2.5) -> float:
    """Distance along the ego route where ``other``'s route passes within ``radius`` m (inf if none)."""
    try:
        _, other_pos, _ = route_polyline(other, other_length, 1.0)
    except Exception:
        other_pos = np.asarray([other.position], dtype=float)
    d = np.linalg.norm(ego_pos[:, None, :] - other_pos[None, :, :], axis=2)
    close = np.flatnonzero(d.min(axis=1) <= radius)
    return float(ego_ds[close[0]]) if close.size else math.inf


def path_obstacle(ego, vehicles, ego_ds, ego_pos, ego_head, margin: float = 0.5):
    """First vehicle whose current footprint lies on the ego route ahead: (distance, vehicle)."""
    from highway_env import utils as hw_utils

    best = (math.inf, None)
    L, W = float(ego.LENGTH) + margin, float(ego.WIDTH) + margin
    for other in vehicles:
        q = np.asarray(other.position, dtype=float)
        dist = np.linalg.norm(ego_pos - q, axis=1)
        near = np.flatnonzero(dist <= 0.5 * (math.hypot(L, W) + math.hypot(other.LENGTH + margin, other.WIDTH + margin)))
        near = near[ego_ds[near] > 0.0]
        for k in near:
            if ego_ds[k] >= best[0]:
                break
            if hw_utils.rotated_rectangles_intersect(
                (ego_pos[k], L, W, ego_head[k]),
                (q, float(other.LENGTH) + margin, float(other.WIDTH) + margin, float(other.heading)),
            ):
                best = (float(ego_ds[k]), other)
                break
    return best


def acceleration_of(vehicle) -> float:
    action = getattr(vehicle, "action", None) or {}
    return float(action.get("acceleration", 0.0))


# ----------------------------------------------------------------------------- environment wrapper


class ContinuousRouteEnv(gym.Wrapper):
    """Observation, reward and termination of the continuous formulation (see module docstring)."""

    def __init__(self, env: gym.Env, cfg: ContinuousRouteConfig):
        super().__init__(env)
        self.cfg = cfg
        from creeping.pomdp import PomdpState, load_model, observation_size

        size = observation_size(cfg)
        self._pomdp = PomdpState(cfg, load_model(cfg)) if cfg.obs_mode != "mdp" else None
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self._reset_stats()

    # -- episode bookkeeping
    def _reset_stats(self):
        self.prev_position = None
        self.prev_accel = 0.0
        self.steps = 0
        self.commit_clear_active = 0
        self.commit_gate_active = 0
        self.seen_social: list = []
        self.stats = dict(progress=0.0, accel_sq=0.0, jerk_sq=0.0, zone_steps=0, zone_speed=0.0, stop_steps=0,
                          min_path_ttc=math.inf, min_center_ttc=math.inf, social_crashes=0, traffic_delay=0.0,
                          creep_reward=0.0)

    def _creep_reward(self, speed: float, extra: dict, path_ttc: float) -> float:
        cfg = self.cfg
        if extra["exit_lane"] or extra["dist_center"] > cfg.creep_radius:
            return 0.0
        lo, hi = cfg.creep_band_low, cfg.creep_band_high
        conflict = math.isfinite(path_ttc) and path_ttc < cfg.creep_ttc
        r = 0.0
        if lo <= speed <= hi:
            r += cfg.creep_band_bonus
        elif speed > hi:
            r -= cfg.creep_fast_penalty * (speed - hi)
        elif not conflict:
            r -= cfg.creep_idle_penalty * (lo - speed)
        if conflict:
            r += cfg.creep_conflict_bonus if speed <= hi else -cfg.creep_conflict_penalty
        return cfg.w_creep * r

    def reset(self, **kwargs):
        self._apply_density_level(kwargs.get("seed"))
        obs, info = self.env.reset(**kwargs)
        self._reset_stats()
        u = self.env.unwrapped
        if self.cfg.occlusion and self.cfg.mutual_occlusion:
            from creeping.pomdp import static_occluders

            u.road.ego_occluders = static_occluders(self.cfg)
            u.road.ego_reaction_time = float(self.cfg.npc_reaction_time)
        self.prev_position = np.asarray(u.vehicle.position, dtype=float).copy()
        new_social_crashes(self.env, self.seen_social)
        if self._pomdp is not None:
            self._pomdp.reset(kwargs.get("seed"))
            self._pomdp.density_level = self._density_level
        return self._observe()[0], info

    def _commit_clear(self, a: float) -> float:
        """Diagnostic shield: no braking below commit_clear_accel between commitment and conflict-zone exit."""
        from creeping import pomdp as P

        st = self._pomdp
        if st is None or st.cz is None:
            return a
        s_now = P.ego_route_s(self.env)
        v = float(self.env.unwrapped.vehicle.speed)
        if s_now >= st.cz.s_exit or not (P.committed(s_now, v, st.cz) or s_now >= st.cz.s_entry):
            return a
        floor = 2.0 * (self.cfg.commit_clear_accel - self.cfg.accel_min) / (self.cfg.accel_max - self.cfg.accel_min) - 1.0
        self.commit_clear_active += 1
        return max(a, floor)

    def _commit_gate(self, a: float) -> float:
        """Diagnostic gap-acceptance gate: refuse the commitment step if the commit-and-clear sweep meets a vehicle."""
        from creeping import pomdp as P

        st = self._pomdp
        if st is None or st.cz is None:
            return a
        u = self.env.unwrapped
        ego = u.vehicle
        s_now = P.ego_route_s(self.env)
        v = float(ego.speed)
        if s_now >= st.cz.s_entry or P.committed(s_now, v, st.cz):
            return a
        dt = 1.0 / float(u.config.get("policy_frequency", 5))
        acc = self.cfg.accel_min + (a + 1.0) * 0.5 * (self.cfg.accel_max - self.cfg.accel_min)
        v1 = min(max(v + acc * dt, 0.0), self.cfg.max_speed)
        s1 = s_now + 0.5 * (v + v1) * dt
        if not (s1 >= st.cz.s_entry or P.committed(s1, v1, st.cz)):
            return a
        if self._gap_clear(ego, s_now, v, st):
            return a
        self.commit_gate_active += 1
        need = min(v * v / (2.0 * max(st.cz.s_entry - s_now - 0.5, 0.1)), -self.cfg.accel_min)
        brake = -max(need, 0.5)
        return 2.0 * (brake - self.cfg.accel_min) / (self.cfg.accel_max - self.cfg.accel_min) - 1.0

    def _gap_clear(self, ego, s_now: float, v: float, st) -> bool:
        from highway_env import utils as hw_utils
        from creeping.route_attention import _route_samples

        cfg, u = self.cfg, self.env.unwrapped
        ego_pos = np.asarray(ego.position, dtype=float)
        if cfg.commit_gate == "detected":
            ids = (st.last or {}).get("detected_ids", set())
            others = [o for o in u.road.vehicles if o is not ego and id(o) in ids]
        else:
            others = [o for o in u.road.vehicles if o is not ego and np.linalg.norm(np.asarray(o.position) - ego_pos) < 80.0]
        # vehicles behind the ego in its own lane are not part of the gap it accepts
        others = [o for o in others if not (o.lane_index == ego.lane_index
                                            and ego.lane.local_coordinates(o.position)[0] < ego.lane.local_coordinates(ego_pos)[0])]
        if not others:
            return True
        H, step, m = cfg.commit_gate_horizon, 0.5, cfg.commit_gate_margin
        clear_ds = st.cz.s_exit - s_now + float(ego.LENGTH)
        try:
            ego_s = _route_samples(ego, clear_ds + 5.0, step)
        except Exception:
            return True
        v_cap = 10.0
        hyps = [0.0] + ([cfg.commit_gate_other_accel] if cfg.commit_gate_other_accel > 0 else [])

        def travelled(spd, acc, t):
            if acc <= 0 or spd >= v_cap:
                return spd * t
            t_c = (v_cap - spd) / acc
            return spd * t + 0.5 * acc * t * t if t <= t_c else spd * t_c + 0.5 * acc * t_c * t_c + v_cap * (t - t_c)

        sweeps = []
        for o in others:
            spd = max(float(o.speed), 0.0)
            try:
                smp = _route_samples(o, max(travelled(spd, acc, H) for acc in hyps) + 1.0, step)
            except Exception:
                continue
            sweeps += [(o, spd, acc, smp) for acc in hyps]

        def at(samples, x):
            _, p, h = samples[min(int(round(x / step)), len(samples) - 1)]
            return p, h

        t, ds, ve, dt = 0.0, 0.0, v, 0.2
        while t <= H and ds <= clear_ds:
            p, h = at(ego_s, ds)
            for o, spd, acc, smp in sweeps:
                q, qh = at(smp, travelled(spd, acc, t))
                if float(np.linalg.norm(p - q)) > 10.0:
                    continue
                if hw_utils.rotated_rectangles_intersect(
                        (p, float(ego.LENGTH) + m, float(ego.WIDTH) + m, h),
                        (q, float(getattr(o, "LENGTH", 5.0)) + m, float(getattr(o, "WIDTH", 2.0)) + m, qh)):
                    return False
            vn = min(ve + cfg.commit_gate_accel * dt, cfg.max_speed)
            ds += 0.5 * (ve + vn) * dt
            ve, t = vn, t + dt
        return True

    def _apply_density_level(self, seed) -> None:
        """Variant A: draw this episode's traffic level from a seed-derived stream (the simulator RNG is untouched)."""
        self._density_level = None
        if not self.cfg.density_levels:
            return
        levels = [tuple(float(x) for x in item.split(":")) for item in self.cfg.density_levels.split(",")]
        k = int(np.random.default_rng([int(seed or 0), 20261119]).integers(len(levels)))
        n, p = levels[k]
        self.env.unwrapped.config.update(initial_vehicle_count=int(n), spawn_probability=float(p))
        self._density_level = k

    def step(self, action):
        a = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))
        if self.cfg.commit_clear_accel is not None:
            a = self._commit_clear(a)
        if self.cfg.commit_gate:
            a = self._commit_gate(a)
        _, _, terminated, truncated, info = self.env.step(np.asarray([a], dtype=np.float32))
        u = self.env.unwrapped
        ego = u.vehicle
        accel_cmd = self.cfg.accel_min + (a + 1.0) * 0.5 * (self.cfg.accel_max - self.cfg.accel_min)
        obs, extra = self._observe()
        self.steps += 1
        pos = np.asarray(ego.position, dtype=float)
        progress = float(np.linalg.norm(pos - self.prev_position))
        self.prev_position = pos.copy()
        jerk = accel_cmd - self.prev_accel
        self.prev_accel = accel_cmd

        crashed = bool(ego.crashed)
        arrived = has_arrived(self.env, info)
        timeout = bool(truncated or terminated) and not crashed and not arrived
        if new_social_crashes(self.env, self.seen_social) and not crashed:
            self.stats["social_crashes"] += 1

        cfg = self.cfg
        path_ttc = extra["path_ttc"]
        reward = cfg.w_progress * progress - cfg.w_time
        reward -= cfg.w_accel * (accel_cmd / 3.0) ** 2 + cfg.w_jerk * (jerk / 6.0) ** 2
        if cfg.w_risk > 0 and math.isfinite(path_ttc):
            reward -= cfg.w_risk * max(0.0, 1.0 - path_ttc / cfg.risk_ttc)
        creep_r = self._creep_reward(float(ego.speed), extra, path_ttc) if cfg.w_creep > 0 else 0.0
        reward += creep_r
        if arrived and not crashed:
            reward += cfg.arrive_reward
        if crashed:
            reward -= cfg.collision_penalty
        if timeout:
            reward -= cfg.timeout_penalty

        st = self.stats
        st["progress"] += progress
        st["creep_reward"] += creep_r
        st["accel_sq"] += accel_cmd**2
        st["jerk_sq"] += jerk**2
        in_zone = extra["dist_center"] <= 22.0 and not extra["exit_lane"]
        if in_zone:
            st["zone_steps"] += 1
            st["zone_speed"] += float(ego.speed)
        st["stop_steps"] += int(ego.speed <= 0.5)
        st["min_path_ttc"] = min(st["min_path_ttc"], path_ttc)
        st["min_center_ttc"] = min(st["min_center_ttc"], extra["center_ttc"])
        for v in u.road.vehicles:
            if v is not ego:
                st["traffic_delay"] += max(0.0, 8.0 - float(v.speed)) / 8.0 / cfg.policy_frequency

        done = bool(terminated or truncated or crashed or arrived)
        n = max(self.steps, 1)
        info = dict(info or {})
        info.update(
            arrived=arrived, crashed=crashed, timeout=timeout, accel_cmd=accel_cmd, ego_speed=float(ego.speed),
            path_ttc=path_ttc, center_ttc=extra["center_ttc"], progress_m=st["progress"],
            rms_accel=math.sqrt(st["accel_sq"] / n), rms_jerk=math.sqrt(st["jerk_sq"] / n),
            creep_zone_mean_speed=st["zone_speed"] / max(st["zone_steps"], 1), ego_stopped_time_s=st["stop_steps"] / cfg.policy_frequency,
            min_path_ttc=st["min_path_ttc"], min_center_ttc=st["min_center_ttc"], social_crashes=st["social_crashes"],
            traffic_delay_s=st["traffic_delay"], episode_time_s=float(u.time), creep_reward=st["creep_reward"],
        )
        if self._pomdp is not None:
            info["pomdp"] = self._pomdp.last
        # The time limit is a true terminal: time remaining is part of the observation.
        return obs, float(reward), done, False, info

    # -- observation
    def _observe(self):
        cfg = self.cfg
        u = self.env.unwrapped
        ego = u.vehicle
        road = u.road
        tokens = np.zeros((cfg.vehicles_count, TOKEN_FEATURES), dtype=np.float32)
        c, s = math.cos(ego.heading), math.sin(ego.heading)
        rot = np.array([[c, s], [-s, c]])  # world -> ego frame
        ego_pos = np.asarray(ego.position, dtype=float)
        ego_vel = np.asarray(ego.velocity, dtype=float)
        ego_acc = acceleration_of(ego) if cfg.observe_acceleration else 0.0
        try:
            ego_ds, ego_path, ego_head = route_polyline(ego, cfg.path_length, 1.0)
        except Exception:
            ego_ds, ego_path, ego_head = np.zeros(1), ego_pos[None, :], np.array([ego.heading])
        tokens[0] = [1.0, 0.0, 0.0, ego.speed / 10.0, 0.0, 1.0, 0.0, 0.0, ego.speed / 10.0, ego_acc / 6.0, 0.0, 0.0, 1.0]

        others = [v for v in road.vehicles if v is not ego]
        dists = [float(np.linalg.norm(np.asarray(v.position) - ego_pos)) for v in others]
        order = [i for i in np.argsort(dists) if dists[i] <= cfg.perception_distance][: cfg.vehicles_count - 1]
        for row, i in enumerate(order, start=1):
            v = others[i]
            rel = rot @ (np.asarray(v.position, dtype=float) - ego_pos)
            rel_v = rot @ (np.asarray(v.velocity, dtype=float) - ego_vel)
            dh = v.heading - ego.heading
            dist = dists[i]
            closing = -float(np.dot(rel, rel_v)) / max(dist, 1e-3)
            ttc_feat = 1.0 if closing <= 1e-3 else min(dist / closing, 10.0) / 10.0
            cross = path_crossing(ego_ds, ego_path, v)
            acc = acceleration_of(v) if cfg.observe_acceleration else 0.0
            tokens[row] = [
                1.0, np.clip(rel[0] / 50.0, -2, 2), np.clip(rel[1] / 50.0, -2, 2),
                np.clip(rel_v[0] / 10.0, -3, 3), np.clip(rel_v[1] / 10.0, -3, 3),
                math.cos(dh), math.sin(dh), min(dist / 50.0, 2.0), v.speed / 10.0, np.clip(acc / 6.0, -1.5, 1.5),
                float(math.isfinite(cross)), min(cross, cfg.path_length) / cfg.path_length if math.isfinite(cross) else 1.0,
                ttc_feat,
            ]

        obstacle_d, obstacle = path_obstacle(ego, [others[i] for i in order], ego_ds, ego_path, ego_head)
        path_ttc = math.inf
        if math.isfinite(obstacle_d):
            closing = max(float(ego.speed) - float(getattr(obstacle, "speed", 0.0)), 0.0)
            path_ttc = obstacle_d / max(closing, 1.0) if obstacle.speed < ego.speed + 1.0 else math.inf
        center_ttc = route_min_conflict_ttc(self.env)
        lane = ego.lane_index
        exit_lane = str(lane[0]).startswith("il")
        inside = str(lane[0]).startswith("ir")
        aux = np.asarray([
            ego.speed / cfg.max_speed,
            ego_acc / 6.0,
            min(route_distance_to_entry(ego), 80.0) / 50.0,
            min(route_distance_to_arrival(ego), 150.0) / 100.0,
            min(path_ttc, 10.0) / 10.0,
            min(center_ttc, 10.0) / 10.0,
            max(0.0, cfg.duration - float(u.time)) / cfg.duration,
            float(inside),
        ], dtype=np.float32)
        obs = np.concatenate([tokens.reshape(-1), aux]).astype(np.float32)
        extra = dict(path_ttc=path_ttc, center_ttc=center_ttc, obstacle_d=obstacle_d, obstacle=obstacle,
                     dist_center=float(np.linalg.norm(ego_pos)), exit_lane=exit_lane)
        self.last_extra = extra
        if self._pomdp is not None:
            from creeping.pomdp import deployable_observation

            obs = deployable_observation(self, self._pomdp)
        return obs, extra


def make_continuous_env(cfg: ContinuousRouteConfig, seed: int | None = None, render_mode: str | None = None) -> gym.Env:
    import highway_env  # noqa: F401  (registers the environments)

    env = gym.make("intersection-v0", render_mode=render_mode)
    env.unwrapped.configure(continuous_env_config(cfg))
    env.unwrapped.PERCEPTION_DISTANCE = cfg.perception_distance
    env = ContinuousRouteEnv(env, cfg)
    if seed is not None:
        env.reset(seed=seed)
    return env


def make_continuous_vec_env(cfg: ContinuousRouteConfig, n_envs: int, seed: int, backend: str = "subproc"):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    def thunk(rank):
        def _init():
            return make_continuous_env(cfg, seed=seed + rank)
        return _init

    fns = [thunk(r) for r in range(n_envs)]
    vec = SubprocVecEnv(fns, start_method="spawn") if backend == "subproc" else DummyVecEnv(fns)
    return VecMonitor(vec)


def continuous_policy_kwargs(cfg: ContinuousRouteConfig, log_std_init: float = -1.0) -> dict:
    from creeping.pomdp import observation_size

    extra = observation_size(cfg) - (cfg.vehicles_count * TOKEN_FEATURES + AUX_FEATURES)
    extractor_kwargs = {
        "features_dim": 128,
        "vehicles_count": cfg.vehicles_count,
        "token_features": TOKEN_FEATURES,
        "aux_features": AUX_FEATURES,
    }
    if extra > 0:  # POMDP inputs (visibility, belief) join after vehicle aggregation
        from creeping.pomdp_policy import ExtendedAttentionExtractor

        return {
            "features_extractor_class": ExtendedAttentionExtractor,
            "features_extractor_kwargs": dict(extractor_kwargs, extra_features=extra),
            "net_arch": {"pi": [128, 64], "vf": [128, 64]},
            "log_std_init": log_std_init,
        }
    return {
        "features_extractor_class": NearVehicleAttentionExtractor,
        "features_extractor_kwargs": extractor_kwargs,
        "net_arch": {"pi": [128, 64], "vf": [128, 64]},
        "log_std_init": log_std_init,
    }


# ----------------------------------------------------------------------------- scripted teacher


class ContinuousCreepingTeacher:
    """Scripted creeping driver with privileged simulator access (BC teacher only).

    Target speed by zone and conflict time (centre and path-aware), capped so the ego can stop
    (or match a slower vehicle) before the first vehicle on its route ahead at ``comfort_decel``;
    acceleration = gain * (target - speed), clipped to the action range.
    """

    def __init__(self, cfg: ContinuousRouteConfig, gain: float = 1.5, comfort_decel: float = 3.0,
                 stop_gap: float = 2.5):
        self.cfg = cfg
        self.gain = gain
        self.comfort_decel = comfort_decel
        self.stop_gap = stop_gap

    def target_speed(self, env: ContinuousRouteEnv) -> float:
        u = env.env.unwrapped
        ego = u.vehicle
        extra = env.last_extra
        d = extra["dist_center"]
        ttc = min(extra["center_ttc"], extra["path_ttc"])
        if extra["exit_lane"] and d > 15.0:
            target = self.cfg.max_speed
        elif self.cfg.teacher_mode == "stopgo":
            # No creep band: inside the zone stop for any conflict under 3.5 s, otherwise go.
            target = 0.0 if (d <= 22.0 and not extra["exit_lane"] and ttc < 3.5) else 8.5
        elif d > 36.0:
            target = 8.5
        elif d > 22.0:
            target = 3.8 if ttc < 3.5 else 6.4
        else:
            if ttc < 1.5:
                target = 0.0
            elif ttc < 3.5:
                target = 2.5
            else:
                target = 4.8
        obstacle_d, obstacle = extra["obstacle_d"], extra["obstacle"]
        if math.isfinite(obstacle_d) and obstacle is not None:
            room = max(obstacle_d - self.stop_gap, 0.0)
            v_other = max(float(obstacle.speed), 0.0)
            target = min(target, math.sqrt(v_other**2 + 2.0 * self.comfort_decel * room))
        return float(min(target, self.cfg.max_speed))

    def accel(self, env: ContinuousRouteEnv) -> float:
        ego = env.env.unwrapped.vehicle
        a = self.gain * (self.target_speed(env) - float(ego.speed))
        return float(np.clip(a, self.cfg.accel_min, self.cfg.accel_max))

    def action(self, env: ContinuousRouteEnv) -> np.ndarray:
        a = self.accel(env)
        cfg = self.cfg
        return np.asarray([2.0 * (a - cfg.accel_min) / (cfg.accel_max - cfg.accel_min) - 1.0], dtype=np.float32)


# ----------------------------------------------------------------------------- evaluation


def run_episode(env: ContinuousRouteEnv, seed: int, act_fn) -> dict:
    obs, _ = env.reset(seed=seed)
    done, ret, info, steps = False, 0.0, {}, 0
    while not done:
        action = act_fn(obs, env)
        obs, r, done, _, info = env.step(action)
        ret += r
        steps += 1
    return dict(
        seed=seed, return_=ret, steps=steps, success=bool(info["arrived"] and not info["crashed"]),
        collided=bool(info["crashed"]), timeout=bool(info["timeout"]), time_s=info["episode_time_s"],
        rms_accel=info["rms_accel"], rms_jerk=info["rms_jerk"], creep_zone_mean_speed=info["creep_zone_mean_speed"],
        ego_stopped_time_s=info["ego_stopped_time_s"], min_path_ttc=info["min_path_ttc"],
        min_center_ttc=info["min_center_ttc"], social_crashes=info["social_crashes"],
        traffic_delay_s=info["traffic_delay_s"], progress_m=info["progress_m"], creep_reward=info["creep_reward"],
    )


def evaluate(cfg: ContinuousRouteConfig, seeds, policy=None, teacher: bool = False, deterministic: bool = True) -> pd.DataFrame:
    """Evaluate a SB3 policy (``policy``) or the scripted teacher on the given seeds."""
    env = make_continuous_env(cfg)
    tch = ContinuousCreepingTeacher(cfg) if teacher else None

    def act_fn(obs, e):
        if tch is not None:
            return tch.action(e)
        a, _ = policy.predict(obs, deterministic=deterministic)
        return a

    rows = [run_episode(env, int(s), act_fn) for s in seeds]
    env.close()
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)

    def wilson(k):
        if n == 0:
            return (math.nan, math.nan)
        p, z = k / n, 1.96
        den = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / den
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return (centre - half, centre + half)

    out = dict(episodes=n)
    for key in ("success", "collided", "timeout"):
        k = int(df[key].sum())
        lo, hi = wilson(k)
        out[f"{key}_rate"] = k / max(n, 1)
        out[f"{key}_ci95"] = f"[{lo:.2f}, {hi:.2f}]"
    for key in ("time_s", "rms_accel", "rms_jerk", "creep_zone_mean_speed", "ego_stopped_time_s", "traffic_delay_s",
                "social_crashes", "return_"):
        out[f"mean_{key}"] = float(df[key].mean())
    succ = df[df.success]
    out["mean_time_to_arrive_s"] = float(succ.time_s.mean()) if len(succ) else math.nan
    return out


def config_dict(cfg: ContinuousRouteConfig) -> dict:
    return asdict(cfg)


def parse_overrides(items) -> dict:
    """``["w_creep=1", "teacher_mode=stopgo"]`` -> typed ContinuousRouteConfig overrides."""
    defaults = asdict(ContinuousRouteConfig())
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        if key not in defaults:
            raise KeyError(f"unknown ContinuousRouteConfig field: {key}")
        ref = defaults[key]
        if isinstance(ref, bool):
            out[key] = value.lower() in ("1", "true", "yes", "on")
        elif isinstance(ref, int) and not isinstance(ref, bool):
            out[key] = int(value)
        elif isinstance(ref, float):
            out[key] = float(value)
        elif ref is None:                    # optional field: infer none / bool / int / float, else text
            low = value.lower()
            if low in ("none", "null", ""):
                out[key] = None
            elif low in ("true", "false"):
                out[key] = low == "true"
            else:
                try:
                    out[key] = int(value)
                except ValueError:
                    try:
                        out[key] = float(value)
                    except ValueError:
                        out[key] = value
        else:
            out[key] = value
    return out


__all__ = [
    "ContinuousRouteConfig", "ContinuousRouteEnv", "ContinuousCreepingTeacher", "make_continuous_env",
    "make_continuous_vec_env", "continuous_policy_kwargs", "evaluate", "summarize", "config_dict", "parse_overrides", "replace",
    "TOKEN_FEATURES", "AUX_FEATURES", "Path",
]
