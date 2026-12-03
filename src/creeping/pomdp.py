"""Corner occlusion, deployable observation and explicit belief for the continuous left turn.

Everything here is off by default: ``ContinuousRouteConfig(obs_mode="mdp")`` reproduces the MDP
observation bit for bit. The reward, termination and teacher keep reading the simulator through
``ContinuousRouteEnv._observe``'s ``extra`` dict; this module only builds what the *actor* sees.

Geometry (intersection-v0, lane width 4 m; the ego drives o0 -> left -> o1, i.e. it enters at
(2, 11) heading -y and leaves along y = -2 towards -x):

- **Occluded approach**: ``o1`` (traffic from x = -111 moving +x on y = +2; main road, priority 3,
  the ego yields to it). It is the near lane the ego crosses first.
- **Building**: the opaque axis-aligned rectangle filling the corner between the ego's road and
  o1, ``x in [-110, -(4 + s)], y in [4 + s, 110]`` for setback ``s`` from the lane edges. For
  ``s > 2.05`` its corner lies inside the inner kerb of o1's right-turn lane (radius 7 around
  (-11, 11)), so it never covers drivable road.
- **Sensor**: one point, the centre of the ego's front bumper (position + L/2 along the heading).
  A vehicle is *detected* if its centre is within the sensor range (``sensor_range``, default
  ``perception_distance`` = 60 m, measured from the ego centre exactly as in the MDP so the clear-view
  control has the same candidate set; only the actor observation reads ``sensor_range``) and the
  segment sensor -> vehicle centre does not pass through the building's open interior (rays that
  touch or graze the building boundary are visible). 360 degrees; vehicles behind are kept.
- **Conflict zone (CZ)**: the part of o1's through lane (y in [0, 4]) swept by the ego's footprint
  on its left-turn route, ``x in [cz_x0, cz_x1]``. Approach coordinate ``d = cz_x0 - x`` (m
  upstream of the CZ, along o1).

Deployable observation (``obs_mode="deployable"``): same 15 x 13 + 8 layout as the MDP.
- slots filled with *detected* vehicles only (filter, then sort by distance, then keep 14);
- token feature 9 (acceleration): finite difference of the tracked vehicle's observed speed over
  one decision step; 0 on a first detection or re-detection (no history);
- token features 10-11 (crossing flag / location): instead of the NPC's planned route, every
  route that is possible from its map-matched lane (closest lane given position and heading):
  on an approach lane all three movements, on a connector or exit lane that lane's movement; the
  nearest crossing over these hypotheses. A turning vehicle early in its turn may still be matched
  to the straight connector; the hypothesis set narrows as its heading diverges;
- aux path TTC and centre TTC recomputed from detected vehicles only (centre TTC also limited to
  the sensor range instead of 70 m).

Visibility features (``visibility_features=True``, appended after the 203 values): visible
distance along o1 contiguous from the CZ edge (capped at 60 m, /60) and the visible fraction of
d in [0, 60] m. Pure geometry from the ego pose; identical for every policy that receives them.

Belief (``belief="grid" | "single"``): see :class:`ApproachBelief`. ``belief_in_obs=True`` appends
the flattened grid (cells x speed bins) after the visibility features.
``belief_summary_in_obs=True`` appends 3 compact summaries of the same belief after that
(:func:`belief_summary`): commit risk, P(a car in a hidden cell with d < 40 m) and P(a car in a
hidden cell with 40 <= d < 80 m). Hidden = visible fraction < 1 (includes out of sensor range).
With ``belief_filter="bayes"`` (v2, variant D) the update models missed detections and the two
summaries are over cells *without a detection* instead (an undetected car may sit in view).

Memory baseline (``memory_frames=K``, v2 arm Dm): appends, last of all, the per-cell detections of
the K previous steps (most recent first, K x 21 values): 0 = no detection in the cell, else
0.5 + 0.5 min(v, 10)/10 for the detected speed v. Raw observation history, no motion model or prior.

Track tokens (``track_tokens="hold" | "bayes"``, v2): the belief is given to the policy in the form it
already understands, as vehicle tokens. Every detected vehicle starts / refreshes a track; a track
not detected at a step is coasted at constant velocity and shown in a free token slot after the real
detections (nearest first), with the existence probability as the presence feature (token[0]):
- "hold": presence 1 for ``track_hold_steps`` missed steps, then dropped (memory in token form);
- "bayes": existence r <- r (1 - h), then r <- r (1 - f pd) / (1 - r f pd), f = 1 if the predicted
  position is visible; dropped below 0.05. The attention masks tokens with presence <= 0.5.
Coasted tracks with presence > 0.5 also enter the path-obstacle and centre-TTC aux features.
``track_presence="binary"`` shows kept tracks with presence 1 (existence > 0.5) instead of the soft value;
``track_oracle_state`` (diagnostic only, not deployable) moves coasted tracks to the missed vehicle's true
state, isolating the prediction error of constant-velocity coasting from the existence logic.
``track_motion`` sets the coasting model: "cv" (straight line, default); "lane" (constant speed along the lane
the vehicle was map-matched to at its last detection, straight on past the lane's end); "bracket" (two
lane-following tokens per coasted track, a fast hypothesis accelerating at ``track_a_fast`` up to
``track_v_max`` and a slow one braking at ``track_a_slow`` to a stop: "the car is somewhere in here", for a
car that may be yielding or pulling away). The track's own position (visibility, dropping) is the "lane" point.
Association uses the simulator's vehicle identity (ideal data association; the detections themselves
are the actor's).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LANE_W = 4.0
BUILDING_FAR = 110.0
CELL_M = 5.0
N_CELLS = 21                      # d in [0, 105) m: o1 spawns at d ~ 101 m
SPEED_EDGES = (1.5, 4.5, 7.5)     # bins [0,1.5) [1.5,4.5) [4.5,7.5) [7.5, inf)
SPEED_CENTRES = (0.0, 3.0, 6.0, 9.0)
N_SPEED = len(SPEED_CENTRES)
SUBSAMPLES = 5                    # visibility samples per cell (cell centres of 1 m sub-cells)
VIS_FEATURES = 2
BELIEF_SIZE = N_CELLS * N_SPEED
BELIEF_SUMMARY_SIZE = 3
SUMMARY_NEAR_M, SUMMARY_FAR_M = 40.0, 80.0
DT = 0.2
APPROACH_Y = 2.0                  # o1 lane centre line


# ----------------------------------------------------------------------------- geometry

def building_rect(setback: float) -> tuple[float, float, float, float]:
    """(x0, x1, y0, y1) of the corner building between the ego road (o0) and o1."""
    return (-BUILDING_FAR, -(LANE_W + setback), LANE_W + setback, BUILDING_FAR)


def segment_blocked(p, q, rect, eps: float = 1e-9) -> bool:
    """True if segment p->q passes through the open interior of the axis-aligned rect (Liang-Barsky)."""
    x0, x1, y0, y1 = rect[0] + eps, rect[1] - eps, rect[2] + eps, rect[3] - eps
    px, py = float(p[0]), float(p[1])
    dx, dy = float(q[0]) - px, float(q[1]) - py
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, px - x0), (dx, x1 - px), (-dy, py - y0), (dy, y1 - py)):
        if abs(pk) < 1e-12:
            if qk < 0:
                return False
            continue
        t = qk / pk
        if pk < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return t1 - t0 > 1e-9


def sensor_point(ego) -> np.ndarray:
    h = float(ego.heading)
    return np.asarray(ego.position, dtype=float) + 0.5 * float(ego.LENGTH) * np.array([math.cos(h), math.sin(h)])


class Visibility:
    """Range + line-of-sight test shared by the observation builder and the belief.

    rect: None, one axis-aligned (x0, x1, y0, y1) or a list of them (static occluders).
    occluders: optional list of (key, centre, heading, length, width) oriented boxes (variant C: other
    vehicles); ``visible(point, exclude=key)`` ignores the box of the vehicle being tested."""

    def __init__(self, ego, perception_distance: float, rect, occluders=()):
        self.centre = np.asarray(ego.position, dtype=float)
        self.sensor = sensor_point(ego)
        self.range = float(perception_distance)
        self.rects = [] if rect is None else ([rect] if isinstance(rect[0], (int, float)) else list(rect))
        self.rect = rect
        self.occluders = list(occluders)

    def visible(self, point, exclude=None) -> bool:
        point = np.asarray(point, dtype=float)
        if np.linalg.norm(point - self.centre) > self.range:
            return False
        if any(segment_blocked(self.sensor, point, r) for r in self.rects):
            return False
        for key, centre, heading, length, width in self.occluders:
            if key == exclude:
                continue
            c, s_ = math.cos(heading), math.sin(heading)
            rot = np.array([[c, s_], [-s_, c]])
            a, b = rot @ (self.sensor - centre), rot @ (point - centre)
            if segment_blocked(a, b, (-length / 2, length / 2, -width / 2, width / 2)):
                return False
        return True


VAN_LENGTH, VAN_WIDTH = 8.0, 2.4
VAN_Y = (LANE_W + 0.3, LANE_W + 0.3 + VAN_WIDTH)      # on o1's near shoulder, between the lane and the building


def static_occluders(cfg):
    """Corner building (if occlusion) plus the variant-B parked van (if parked_van_d)."""
    rects = [building_rect(cfg.occluder_setback)] if cfg.occlusion else []
    d = getattr(cfg, "parked_van_d", None)
    if d is not None:
        rects.append((-float(d) - VAN_LENGTH / 2, -float(d) + VAN_LENGTH / 2, *VAN_Y))
    return rects or None


def vehicle_occluders(road, ego):
    return [(id(v), np.asarray(v.position, dtype=float), float(v.heading), float(v.LENGTH), float(v.WIDTH))
            for v in road.vehicles if v is not ego]


def footprint(position, heading, length, width):
    c, s = math.cos(heading), math.sin(heading)
    f, l = np.array([c, s]) * length / 2, np.array([-s, c]) * width / 2
    p = np.asarray(position, dtype=float)
    return np.array([p + f + l, p + f - l, p - f - l, p - f + l])


@dataclass
class ConflictZone:
    x0: float          # upstream edge along o1 (traffic moves +x)
    x1: float
    s_entry: float     # ego route distance (from the route start) where its footprint first touches the CZ
    s_exit: float      # ... where it last touches it
    y0: float = 0.0
    y1: float = LANE_W

    @property
    def width(self) -> float:
        return self.x1 - self.x0


# The ego's fixed left-turn route. (The vehicle's own ``route`` list is consumed as it plans ahead, so it
# cannot serve as a coordinate frame.)
EGO_ROUTE = (("o0", "ir0", 0), ("ir0", "il1", 0), ("il1", "o1", 0))


def ego_route_samples(env, step: float = 0.25):
    """(s, position, heading) along the ego's full route, s from the start of o0."""
    u = env.unwrapped
    net = u.road.network
    out_s, out_p, out_h, base = [], [], [], 0.0
    for idx in EGO_ROUTE:
        lane = net.get_lane(idx)
        for s in np.arange(0.0, lane.length, step):
            out_s.append(base + s)
            out_p.append(lane.position(s, 0.0))
            out_h.append(lane.heading_at(s))
        base += lane.length
    return np.asarray(out_s), np.asarray(out_p), np.asarray(out_h)


def ego_route_s(env, robust: bool = False) -> float:
    """Ego distance along its route from the start of its first lane.

    Known flaw (found 2026-11-26): when the simulator's closest-lane match puts the ego on a lane that is not on its
    route (it happens at low speed near the stop line), the plain version returns the full route length (about
    116 m) for that step. The observation keeps the plain version, so trained policies see the environment they
    were trained in. Measurement code passes ``robust=True``: the ego is then projected onto the nearest lane of
    its own route instead."""
    u = env.unwrapped
    ego = u.vehicle
    net = u.road.network
    base = 0.0
    for key in EGO_ROUTE:
        if key[:2] == ego.lane_index[:2]:
            return base + float(ego.lane.local_coordinates(ego.position)[0])
        base += net.get_lane(key).length
    if not robust:
        return base
    best, base = None, 0.0
    for key in EGO_ROUTE:
        lane = net.get_lane(key)
        s, r = lane.local_coordinates(ego.position)
        d = abs(r) + max(s - lane.length, 0.0) + max(-s, 0.0)
        if best is None or d < best[0]:
            best = (d, base + float(s))
        base += lane.length
    return best[1]


def compute_conflict_zone(env) -> ConflictZone:
    """Footprint-based CZ between the ego left-turn route and o1's through lane (y in [0, 4])."""
    u = env.unwrapped
    ego = u.vehicle
    s, p, h = ego_route_samples(env)
    hits, xs = [], []
    for si, pi, hi in zip(s, p, h):
        fp = footprint(pi, hi, ego.LENGTH, ego.WIDTH)
        if fp[:, 1].min() < LANE_W and fp[:, 1].max() > 0.0 and pi[0] > -11.0:
            hits.append(si)
            xs.extend(np.clip(fp[:, 0], -1e9, 1e9))
    return ConflictZone(x0=float(min(xs)), x1=float(max(xs)), s_entry=float(min(hits)), s_exit=float(max(hits)))


# ----------------------------------------------------------------------------- approach model

def approach_coordinate(cz: ConflictZone, position, lane_index):
    """d (m upstream of the CZ) for a vehicle on o1's approach (lane o1->ir1 or an ir1 connector, before the CZ)."""
    lane = lane_index
    if not (lane[:2] == ("o1", "ir1") or lane[0] == "ir1"):
        return None
    d = cz.x0 - float(position[0])
    if d < 0.0 or d >= N_CELLS * CELL_M:
        return None
    return d


def speed_bin(v: float) -> int:
    return int(np.searchsorted(SPEED_EDGES, max(float(v), 0.0), side="right"))


def cell_of(d: float) -> int:
    return min(int(d // CELL_M), N_CELLS - 1)


def cell_visible_fraction(vis: Visibility, cz: ConflictZone) -> np.ndarray:
    """Fraction of each approach cell's centre-line sub-samples that are visible (same test as detection)."""
    out = np.zeros(N_CELLS)
    for c in range(N_CELLS):
        pts = [(cz.x0 - (c * CELL_M + (k + 0.5) * CELL_M / SUBSAMPLES), APPROACH_Y) for k in range(SUBSAMPLES)]
        out[c] = np.mean([vis.visible(q) for q in pts])
    return out


def sensor_range(cfg) -> float:
    """Detection range of the actor observation (falls back to the MDP perception distance)."""
    return float(cfg.sensor_range) if getattr(cfg, "sensor_range", None) else float(cfg.perception_distance)


def visibility_features(vis: Visibility, cz: ConflictZone, horizon: float = 60.0) -> np.ndarray:
    ds = np.arange(0.5, horizon, 1.0)
    ok = np.array([vis.visible((cz.x0 - d, APPROACH_Y)) for d in ds])
    contiguous = horizon if ok.all() else float(ds[np.argmin(ok)] - 0.5)
    return np.array([contiguous / horizon, ok.mean()], dtype=np.float32)


@dataclass
class ApproachModel:
    """Motion model and priors on o1's approach, fitted on training scenarios (runners/fit_approach_prior.py).

    trans[i, j]: P(state j at t+1 | state i at t) over cell x speed states (row sums <= 1; the rest exits).
    entry[j]: expected number of vehicles entering state j per step. init[j]: P(state j occupied) at t = 0.
    p_conflict_route: fraction of o1 vehicles whose route crosses the ego path (not turning right).
    """
    trans: np.ndarray
    entry: np.ndarray
    init: np.ndarray
    p_conflict_route: float

    @classmethod
    def load(cls, path) -> "ApproachModel":
        z = np.load(path)
        return cls(z["trans"], z["entry"], z["init"], float(z["p_conflict_route"]))

    @classmethod
    def kinematic(cls, entry_rate: float = 0.02, p_conflict_route: float = 2 / 3) -> "ApproachModel":
        """Hand-written fallback: constant speed per bin, linear split between cells, no speed change."""
        n = BELIEF_SIZE
        trans = np.zeros((n, n))
        for c in range(N_CELLS):
            for k, v in enumerate(SPEED_CENTRES):
                i = c * N_SPEED + k
                shift = v * DT / CELL_M
                lo = int(math.floor(shift))
                frac = shift - lo
                for dc, w in ((lo, 1 - frac), (lo + 1, frac)):
                    c2 = c - dc
                    if w > 0 and c2 >= 0:
                        trans[i, c2 * N_SPEED + k] += w
        entry = np.zeros(n)
        entry[(N_CELLS - 1) * N_SPEED + 3] = entry_rate
        init = np.full(n, 0.02)
        return cls(trans, entry, init, p_conflict_route)


class ApproachBelief:
    """Explicit belief over traffic on the occluded approach (o1), from ego observations only.

    State: cells of 5 m along d (0-105 m upstream of the CZ) x 4 speed bins (0/3/6/9 m/s).
    - ``mode="grid"`` (dense traffic): ``P[c, k]`` = probability (= expected count, since car-following
      spacing keeps at most one vehicle per 5 m cell) that cell c holds a vehicle in speed bin k.
      Cells are *not* normalised against each other, so seeing one vehicle never removes another
      possible vehicle elsewhere. Prediction propagates expected counts linearly through the
      fitted transition matrix and adds the fitted entry rate (exact for expected counts under
      independent vehicles and Poisson entries; per-cell totals are clipped at 1).
    - ``mode="single"`` (controlled scenes): one categorical over {empty} U cells x bins.

    Update (ideal sensing): a detected vehicle sets its own cell to certainty in its speed bin;
    a cell with visible fraction f and no detection keeps (1 - f) of its probability (vehicle
    position uniform inside the cell). Hidden cells (f = 0) keep their predicted probability.
    The estimator never reads the simulator: inputs are detections (d, v) of visible vehicles and
    the per-cell visible fraction, both produced by the observation builder.

    ``filter="bayes"`` (grid mode, POMDP v2 variant D): a vehicle in a cell with visible fraction f is
    detected with probability f * p_detect, so a cell without a detection is updated by Bayes' rule
    P[c, k] <- P[c, k] (1 - f pd) / (1 - q_c f pd), q_c = sum_k P[c, k] (occupied vs empty).
    With pd = 1 this differs from v1 only by that per-cell renormalisation.
    """

    def __init__(self, model: ApproachModel, mode: str = "grid", filter: str = "v1", p_detect: float = 1.0):
        assert mode in ("grid", "single") and filter in ("v1", "bayes")
        assert filter == "v1" or mode == "grid"
        self.model, self.mode, self.filter, self.p_detect = model, mode, filter, float(p_detect)
        self.reset()

    def reset(self):
        if self.mode == "grid":
            self.p = self.model.init.reshape(N_CELLS, N_SPEED).copy()
        else:
            occ = min(float(self.model.init.sum()), 0.99)
            self.p = self.model.init.reshape(N_CELLS, N_SPEED) / max(self.model.init.sum(), 1e-12) * occ
            self.p_empty = 1.0 - occ
        self.started = False

    def predict(self):
        flat = self.p.reshape(-1)
        m = self.model
        if self.mode == "grid":
            new = flat @ m.trans + m.entry
            new = new.reshape(N_CELLS, N_SPEED)
            tot = new.sum(axis=1, keepdims=True)
            self.p = np.where(tot > 1.0, new / np.maximum(tot, 1e-12), new)
        else:
            exit_mass = float((flat * (1.0 - m.trans.sum(axis=1))).sum())
            new = flat @ m.trans + self.p_empty * m.entry
            self.p_empty = self.p_empty * (1.0 - m.entry.sum()) + exit_mass
            self.p = new.reshape(N_CELLS, N_SPEED)
            self._normalise()

    def update(self, detections, visible_fraction):
        """detections: list of (d, v) for visible vehicles on the approach; visible_fraction: (N_CELLS,)."""
        f = np.clip(np.asarray(visible_fraction, dtype=float), 0.0, 1.0)
        if self.mode == "grid" and self.filter == "bayes":
            miss = f * self.p_detect                      # P(detected | occupied) per cell
            q = np.clip(self.p.sum(axis=1), 0.0, 1.0)
            self.p *= ((1.0 - miss) / np.maximum(1.0 - q * miss, 1e-12))[:, None]
            for d, v in detections:
                c, k = cell_of(d), speed_bin(v)
                self.p[c, :] = 0.0
                self.p[c, k] = 1.0
        elif self.mode == "grid":
            self.p *= (1.0 - f)[:, None]
            for d, v in detections:
                c, k = cell_of(d), speed_bin(v)
                self.p[c, :] = 0.0
                self.p[c, k] = 1.0
        else:
            if detections:
                d, v = min(detections)               # the single-car model keeps the vehicle nearest the CZ
                self.p[:] = 0.0
                self.p[cell_of(d), speed_bin(v)] = 1.0
                self.p_empty = 0.0
            else:
                self.p *= (1.0 - f)[:, None]
            self._normalise()

    def step(self, detections, visible_fraction):
        if self.started:
            self.predict()
        self.started = True
        self.update(detections, visible_fraction)
        return self.vector()

    def _normalise(self):
        z = self.p.sum() + self.p_empty
        self.p /= max(z, 1e-12)
        self.p_empty /= max(z, 1e-12)

    def vector(self) -> np.ndarray:
        return self.p.reshape(-1).astype(np.float32)

    def occupancy(self) -> np.ndarray:
        return self.p.sum(axis=1)

    def commit_risk(self, t_in: float, t_out: float, cz_width: float, vehicle_length: float = 5.0) -> float:
        """P(an o1 vehicle occupies the CZ during the ego's [t_in, t_out] window), constant speed per bin.

        A vehicle at cell centre d with speed v occupies the CZ for t in [(d - L/2)/v, (d + w + L/2)/v].
        Grid mode: 1 - prod over overlapping states of (1 - q P[c, k]) (independence across states);
        single mode: q * sum of overlapping mass. q = p_conflict_route (vehicles not turning right).
        Stopped vehicles (bin 0) are taken not to reach the CZ within the window.
        """
        q = self.model.p_conflict_route
        overlap = np.zeros((N_CELLS, N_SPEED), dtype=bool)
        for c in range(N_CELLS):
            d = (c + 0.5) * CELL_M
            for k, v in enumerate(SPEED_CENTRES):
                if v <= 0:
                    continue
                ta, tb = (d - vehicle_length / 2) / v, (d + cz_width + vehicle_length / 2) / v
                overlap[c, k] = ta <= t_out and tb >= t_in
        if self.mode == "grid":
            return float(1.0 - np.prod(1.0 - q * self.p[overlap]))
        return float(q * self.p[overlap].sum())


def ground_truth_grid(env, cz: ConflictZone) -> np.ndarray:
    """Simulator truth on the approach (scoring/logging only; never passed to the estimator)."""
    u = env.unwrapped
    g = np.zeros((N_CELLS, N_SPEED), dtype=np.float32)
    for v in u.road.vehicles:
        if v is u.vehicle:
            continue
        d = approach_coordinate(cz, v.position, v.lane_index)
        if d is not None:
            g[cell_of(d), speed_bin(v.speed)] = 1.0
    return g


def commit_now_window(s_now: float, v_now: float, cz: ConflictZone, ego_length: float,
                      accel: float = 3.0, v_max: float = 9.0) -> tuple[float, float]:
    """Times the ego footprint occupies the CZ if it commits now: full acceleration (accel_max) to v_max."""
    def time_to(dist):
        if dist <= 0:
            return 0.0
        v = max(v_now, 0.0)
        t_acc = (v_max - v) / accel
        d_acc = v * t_acc + 0.5 * accel * t_acc ** 2
        if dist <= d_acc:
            return (-v + math.sqrt(v * v + 2 * accel * dist)) / accel
        return t_acc + (dist - d_acc) / v_max
    return time_to(cz.s_entry - s_now), time_to(cz.s_exit - s_now)


def committed(s_now: float, v_now: float, cz: ConflictZone, brake: float = 6.0) -> bool:
    """Commitment: the ego can no longer stop before its footprint enters the CZ braking at |accel_min|."""
    return v_now * v_now / (2.0 * brake) > (cz.s_entry - s_now)


# ----------------------------------------------------------------------------- deployable observation

def _lane_polyline(network, lane_seq, position, length: float = 25.0, step: float = 1.0):
    lane = network.get_lane(lane_seq[0])
    s = float(lane.local_coordinates(position)[0])
    pts, i, remaining = [], 0, length
    while remaining >= 0 and i < len(lane_seq):
        lane = network.get_lane(lane_seq[i])
        while s <= lane.length and remaining >= 0:
            pts.append(lane.position(s, 0.0))
            s += step
            remaining -= step
        s -= lane.length
        i += 1
    return np.asarray(pts if pts else [position], dtype=float)


def possible_lane_sequences(network, lane_index):
    a, b, _ = lane_index
    if a.startswith("o"):
        seqs = []
        for il in network.graph.get(b, {}):
            for o in network.graph.get(il, {}):
                seqs.append([lane_index, (b, il, 0), (il, o, 0)])
        return seqs or [[lane_index]]
    if a.startswith("ir"):
        return [[lane_index] + [(b, o, 0) for o in network.graph.get(b, {})][:1]]
    return [[lane_index]]


def deployable_crossing(network, ego_ds, ego_pos, vehicle, radius: float = 2.5) -> float:
    """Nearest distance along the ego route crossed by any route possible from the vehicle's map-matched lane."""
    lane_index = network.get_closest_lane_index(np.asarray(vehicle.position), float(vehicle.heading))
    best = math.inf
    for seq in possible_lane_sequences(network, lane_index):
        try:
            other = _lane_polyline(network, seq, vehicle.position)
        except Exception:
            other = np.asarray([vehicle.position], dtype=float)
        d = np.linalg.norm(ego_pos[:, None, :] - other[None, :, :], axis=2)
        close = np.flatnonzero(d.min(axis=1) <= radius)
        if close.size:
            best = min(best, float(ego_ds[close[0]]))
    return best


def centre_ttc_from(ego, vehicles, max_distance: float, overlap_window: float = 4.0, center_radius: float = 20.0) -> float:
    """route_attention.route_min_conflict_ttc restricted to a given vehicle list."""
    from creeping.route_attention import _time_to_intersection_center, _vehicle_velocity

    ego_position = np.asarray(ego.position, dtype=np.float32)
    ego_time = _time_to_intersection_center(ego_position, _vehicle_velocity(ego))
    if not math.isfinite(ego_time):
        return math.inf
    best = math.inf
    for other in vehicles:
        p = np.asarray(other.position, dtype=np.float32)
        dist = float(np.linalg.norm(p))
        if dist > max_distance:
            continue
        t = _time_to_intersection_center(p, _vehicle_velocity(other))
        if not math.isfinite(t):
            continue
        if abs(ego_time - t) <= overlap_window or (float(np.linalg.norm(ego_position)) <= center_radius and dist <= center_radius):
            best = min(best, max(ego_time, t))
    return best


class PomdpState:
    """Per-episode actor-side state: speed tracker (acceleration estimates), conflict zone, belief, logs."""

    def __init__(self, cfg, model: ApproachModel | None):
        self.cfg = cfg
        self.model = model
        self.belief = None
        if cfg.belief != "none" and model is not None:
            filt = getattr(cfg, "belief_filter", "v1")
            pd_b = getattr(cfg, "belief_p_detect", None)
            pd_b = float(getattr(cfg, "p_detect", 1.0)) if pd_b is None else float(pd_b)
            self.belief = ApproachBelief(model, cfg.belief, filter=filt, p_detect=pd_b)
        self.reset()

    def reset(self, seed=None):
        self.prev_speed: dict[int, float] = {}
        self.cz: ConflictZone | None = None
        self.last: dict = {}
        self.density_level = None
        # variant D detection draws: own stream, so the simulator's RNG and traffic are unchanged
        self.rng = np.random.default_rng([int(seed or 0), 4711])
        self.tracks: dict = {}
        self.missed: dict = {}            # D2: vehicle id -> missed at its previous in-view step
        k = int(getattr(self.cfg, "memory_frames", 0))
        self.memory = [np.zeros(N_CELLS, dtype=np.float32) for _ in range(k)]
        if self.belief is not None:
            self.belief.reset()


def deployable_observation(wrapper, st: PomdpState):
    """Actor observation from detected vehicles only (layout of route_continuous._observe)."""
    from creeping.route_continuous import acceleration_of, path_obstacle, route_distance_to_arrival, \
        route_distance_to_entry, route_polyline, TOKEN_FEATURES

    cfg = wrapper.cfg
    u = wrapper.env.unwrapped
    ego, road = u.vehicle, u.road
    net = road.network
    if st.cz is None:
        st.cz = compute_conflict_zone(wrapper.env)
    occ = vehicle_occluders(road, ego) if getattr(cfg, "vehicle_occlusion", False) else ()
    vis = Visibility(ego, sensor_range(cfg), static_occluders(cfg), occ)

    tokens = np.zeros((cfg.vehicles_count, TOKEN_FEATURES), dtype=np.float32)
    c, s = math.cos(ego.heading), math.sin(ego.heading)
    rot = np.array([[c, s], [-s, c]])
    ego_pos = np.asarray(ego.position, dtype=float)
    ego_vel = np.asarray(ego.velocity, dtype=float)
    ego_acc = acceleration_of(ego) if cfg.observe_acceleration else 0.0
    try:
        ego_ds, ego_path, ego_head = route_polyline(ego, cfg.path_length, 1.0)
    except Exception:
        ego_ds, ego_path, ego_head = np.zeros(1), ego_pos[None, :], np.array([ego.heading])
    tokens[0] = [1.0, 0.0, 0.0, ego.speed / 10.0, 0.0, 1.0, 0.0, 0.0, ego.speed / 10.0, ego_acc / 6.0, 0.0, 0.0, 1.0]

    in_view = [v for v in road.vehicles if v is not ego and vis.visible(v.position, exclude=id(v))]
    p_det = float(getattr(cfg, "p_detect", 1.0))
    detected = in_view if p_det >= 1.0 else [v for v in in_view if not _missed(st, cfg, v, p_det)]
    st.road_vehicles = road.vehicles
    coasted = update_tracks(st, cfg, detected, vis, ego_pos) if getattr(cfg, "track_tokens", "") else []
    dists = [float(np.linalg.norm(np.asarray(v.position) - ego_pos)) for v in detected]
    order = list(np.argsort(dists, kind="stable"))[: cfg.vehicles_count - 1]
    cdist = [float(np.linalg.norm(c.position - ego_pos)) for c in coasted]
    corder = list(np.argsort(cdist, kind="stable"))[: max(cfg.vehicles_count - 1 - len(order), 0)]
    phantom = make_phantom(cfg, vis, st.cz) if getattr(cfg, "phantom_vehicle", False) else None
    if phantom is not None and len(order) >= cfg.vehicles_count - 1:
        order = order[:-1]                                     # the phantom takes the last slot
    rows_v = [(detected[i], dists[i], 1.0) for i in order]
    if phantom is not None:
        rows_v.append((phantom, float(np.linalg.norm(phantom.position - ego_pos)), 1.0))
    corder = corder[: max(cfg.vehicles_count - 1 - len(rows_v), 0)]
    rows_v += [(coasted[i], cdist[i], coasted[i].existence) for i in corder]
    speeds = {}
    for row, (v, dist, presence) in enumerate(rows_v, start=1):
        rel = rot @ (np.asarray(v.position, dtype=float) - ego_pos)
        rel_v = rot @ (np.asarray(v.velocity, dtype=float) - ego_vel)
        dh = v.heading - ego.heading
        closing = -float(np.dot(rel, rel_v)) / max(dist, 1e-3)
        ttc_feat = 1.0 if closing <= 1e-3 else min(dist / closing, 10.0) / 10.0
        cross = deployable_crossing(net, ego_ds, ego_path, v)
        if cfg.observe_acceleration and id(v) in st.prev_speed:
            acc = (float(v.speed) - st.prev_speed[id(v)]) / (1.0 / cfg.policy_frequency)
        else:
            acc = 0.0
        tokens[row] = [
            presence, np.clip(rel[0] / 50.0, -2, 2), np.clip(rel[1] / 50.0, -2, 2),
            np.clip(rel_v[0] / 10.0, -3, 3), np.clip(rel_v[1] / 10.0, -3, 3),
            math.cos(dh), math.sin(dh), min(dist / 50.0, 2.0), v.speed / 10.0, np.clip(acc / 6.0, -1.5, 1.5),
            float(math.isfinite(cross)), min(cross, cfg.path_length) / cfg.path_length if math.isfinite(cross) else 1.0,
            ttc_feat,
        ]
    # speed tracker over every detected vehicle (not only the 14 in slots)
    for v in detected:
        speeds[id(v)] = float(v.speed)
    st.prev_speed = speeds

    sure = [c for c in coasted if c.existence > 0.5]
    shown = [detected[i] for i in order] + [coasted[i] for i in corder if coasted[i].existence > 0.5]
    if phantom is not None:
        sure = sure + [phantom]
        shown = shown + [phantom]
    obstacle_d, obstacle = path_obstacle(ego, shown, ego_ds, ego_path, ego_head)
    path_ttc = math.inf
    if math.isfinite(obstacle_d):
        closing = max(float(ego.speed) - float(getattr(obstacle, "speed", 0.0)), 0.0)
        path_ttc = obstacle_d / max(closing, 1.0) if obstacle.speed < ego.speed + 1.0 else math.inf
    center_ttc = centre_ttc_from(ego, list(detected) + sure, max_distance=sensor_range(cfg))
    lane = ego.lane_index
    inside = str(lane[0]).startswith("ir")
    aux = np.asarray([
        ego.speed / cfg.max_speed, ego_acc / 6.0,
        min(route_distance_to_entry(ego), 80.0) / 50.0, min(route_distance_to_arrival(ego), 150.0) / 100.0,
        min(path_ttc, 10.0) / 10.0, min(center_ttc, 10.0) / 10.0,
        max(0.0, cfg.duration - float(u.time)) / cfg.duration, float(inside),
    ], dtype=np.float32)
    parts = [tokens.reshape(-1), aux]

    # visibility, belief and diagnostics (geometry + detections only)
    vfeat = visibility_features(vis, st.cz)
    frac = cell_visible_fraction(vis, st.cz)
    dets = []
    for v in detected:
        # map matching from the observed pose (not the simulator's lane bookkeeping)
        d = approach_coordinate(st.cz, v.position, net.get_closest_lane_index(np.asarray(v.position), float(v.heading)))
        if d is not None:
            dets.append((d, float(v.speed)))
    if cfg.visibility_features:
        parts.append(vfeat)
    s_now = ego_route_s(wrapper.env)
    if getattr(cfg, "cz_features", False):
        parts.append(conflict_zone_features(s_now, float(ego.speed), st.cz, float(ego.LENGTH), cfg))
    log = dict(vis_contiguous_m=float(vfeat[0] * 60.0), vis_fraction=float(vfeat[1]), cell_visible=frac,
               detections=dets, detected_ids={id(v) for v in detected}, in_view_ids={id(v) for v in in_view}, s_route=s_now,
               committed=committed(s_now, float(ego.speed), st.cz), in_cz=bool(s_now >= st.cz.s_entry))
    if st.belief is not None:
        vec = st.belief.step(dets, frac)
        t_in, t_out = commit_now_window(s_now, float(ego.speed), st.cz, float(ego.LENGTH), cfg.accel_max, cfg.max_speed)
        log.update(belief=st.belief.p.copy(), commit_risk=st.belief.commit_risk(t_in, t_out, st.cz.width))
        det_cells = {cell_of(d) for d, _ in dets} if st.belief.filter == "bayes" else None
        log.update(belief_summary=belief_summary(st.belief.p, frac, log["commit_risk"], det_cells))
        if cfg.belief_in_obs:
            parts.append(vec)
        if getattr(cfg, "belief_summary_in_obs", False):
            parts.append(log["belief_summary"])
    if st.memory:
        parts.extend(st.memory)                               # previous steps, most recent first
        now = np.zeros(N_CELLS, dtype=np.float32)
        for d, v in dets:
            now[cell_of(d)] = 0.5 + 0.5 * min(max(v, 0.0), 10.0) / 10.0
        st.memory = [now] + st.memory[:-1]
        log.update(memory=np.stack(st.memory))
    st.last = log
    return np.concatenate(parts).astype(np.float32)


def _missed(st, cfg, v, p_det: float) -> bool:
    """Detection draw for an in-view vehicle. Independent (D) unless miss_persistence > 0 (D2): a per-vehicle
    two-state Markov chain with P(miss | missed before) = rho and P(miss | detected before) chosen so the
    stationary miss rate is 1 - p_det (mean burst 1 / (1 - rho) steps)."""
    rho = float(getattr(cfg, "miss_persistence", 0.0))
    if rho <= 0.0:
        return st.rng.random() >= p_det
    q = 1.0 - p_det
    p_miss = rho if st.missed.get(id(v), False) else q * (1.0 - rho) / p_det
    m = bool(st.rng.random() < p_miss)
    st.missed[id(v)] = m
    return m


class PhantomVehicle:
    """A virtual car just beyond the visible end of o1, driving toward the conflict zone: "could be a car here"."""
    crashed = False
    action: dict = {}
    LENGTH, WIDTH = 5.0, 2.0
    existence = 1.0

    def __init__(self, d: float, cz: "ConflictZone", speed: float):
        self.position = np.array([cz.x0 - d, APPROACH_Y], dtype=float)
        self.velocity = np.array([speed, 0.0], dtype=float)
        self.heading, self.speed = 0.0, float(speed)


def make_phantom(cfg, vis: Visibility, cz: "ConflictZone"):
    """Phantom at the far end of the contiguous visible stretch of o1 (centre half a car length beyond it)."""
    contiguous = float(visibility_features(vis, cz)[0] * 60.0)
    if contiguous >= cfg.phantom_max_d:
        return None
    return PhantomVehicle(contiguous + PhantomVehicle.LENGTH / 2, cz, cfg.phantom_speed)


class CoastedVehicle:
    """A missed vehicle's track, predicted at constant velocity (duck-types the fields the builder reads)."""
    crashed = False
    action: dict = {}

    def __init__(self, tr: dict):
        self.position, self.velocity = tr["pos"], tr["vel"]
        self.heading, self.speed, self.existence = tr["heading"], tr["speed"], tr["r"]
        self.LENGTH, self.WIDTH = tr["L"], tr["W"]


def update_tracks(st, cfg, detected, vis: Visibility, ego_pos) -> list:
    """Refresh tracks from detections, coast and score the missed ones; returns the coasted tracks."""
    mode = cfg.track_tokens
    assert mode in ("hold", "bayes"), mode
    dt = 1.0 / cfg.policy_frequency
    pd_b = cfg.belief_p_detect if cfg.belief_p_detect is not None else cfg.p_detect
    det_ids = {id(v) for v in detected}
    for v in detected:
        pos = np.asarray(v.position, dtype=float).copy()
        lane = getattr(v, "lane", None)
        s0, lat0 = lane.local_coordinates(pos) if lane is not None else (0.0, 0.0)
        st.tracks[id(v)] = dict(pos=pos, vel=np.asarray(v.velocity, dtype=float).copy(),
                                heading=float(v.heading), speed=float(v.speed), L=float(v.LENGTH), W=float(v.WIDTH),
                                r=1.0, miss=0, veh=v, pos0=pos.copy(), lane=lane, s0=float(s0), lat0=float(lat0), t=0.0)
    oracle = bool(getattr(cfg, "track_oracle_state", False))
    binary = getattr(cfg, "track_presence", "soft") == "binary"
    alive = {id(v) for v in getattr(st, "road_vehicles", [])} if oracle else set()
    out = []
    for vid in list(st.tracks):
        if vid in det_ids:
            continue
        tr = st.tracks[vid]
        if oracle:                                                       # diagnostic: perfect prediction
            if vid not in alive:
                del st.tracks[vid]
                continue
            v = tr["veh"]
            tr.update(pos=np.asarray(v.position, dtype=float).copy(), vel=np.asarray(v.velocity, dtype=float).copy(),
                      heading=float(v.heading), speed=float(v.speed))
        else:
            tr["t"] = tr.get("t", 0.0) + dt
            if getattr(cfg, "track_motion", "cv") == "cv":
                tr["pos"] = tr["pos"] + tr["vel"] * dt
            else:
                tr["pos"], h = _along_lane(tr, tr["speed"] * tr["t"])
                tr["vel"], tr["heading"] = tr["speed"] * np.array([math.cos(h), math.sin(h)]), float(h)
        tr["miss"] += 1
        if mode == "hold":
            keep = tr["miss"] <= cfg.track_hold_steps
        else:
            r = tr["r"] * (1.0 - cfg.track_hazard)
            rho = float(getattr(cfg, "miss_persistence", 0.0))
            if rho <= 0.0:
                p_hit = pd_b                                             # D: independent misses
            elif tr["miss"] <= 1:
                p_hit = 1.0 - (1.0 - pd_b) * (1.0 - rho) / pd_b          # D2: a burst rarely starts
            else:
                p_hit = 1.0 - rho                                        # D2: a burst rarely ends
            m = p_hit if vis.visible(tr["pos"]) else 0.0
            tr["r"] = r * (1.0 - m) / max(1.0 - r * m, 1e-12)
            keep = tr["r"] >= 0.05
        if not keep or np.linalg.norm(tr["pos"] - ego_pos) > sensor_range(cfg) + 20.0:
            del st.tracks[vid]
            continue
        hyps = [CoastedVehicle(tr)]
        if getattr(cfg, "track_motion", "cv") == "bracket" and not oracle:
            hyps = [_hypothesis(tr, d, v) for d, v in _bracket(tr["speed"], tr["t"], cfg)]
        for c in hyps:
            if binary:
                c.existence = 1.0 if c.existence > 0.5 else 0.0
            out.append(c)
    return out


def _along_lane(tr: dict, d: float):
    """Position and heading after travelling d metres along the track's map-matched lane from its last detection."""
    lane = tr.get("lane")
    if lane is None:
        h = tr["heading"]
        return tr["pos0"] + d * np.array([math.cos(h), math.sin(h)]), h
    s = tr["s0"] + d
    if s <= lane.length:
        return np.asarray(lane.position(s, tr["lat0"]), dtype=float), float(lane.heading_at(s))
    h = float(lane.heading_at(lane.length))
    end = np.asarray(lane.position(lane.length, tr["lat0"]), dtype=float)
    return end + (s - lane.length) * np.array([math.cos(h), math.sin(h)]), h


def _bracket(v0: float, t: float, cfg):
    """(distance, speed) after t seconds for the fast and the slow hypothesis, from speed v0."""
    af, as_, vmax = float(cfg.track_a_fast), float(cfg.track_a_slow), float(cfg.track_v_max)
    if v0 >= vmax or af <= 0.0:
        fast = (v0 * t, v0)
    else:
        t1 = (vmax - v0) / af
        fast = ((v0 * t + 0.5 * af * t * t, v0 + af * t) if t <= t1 else
                (v0 * t1 + 0.5 * af * t1 * t1 + vmax * (t - t1), vmax))
    ts = min(t, v0 / as_) if as_ > 0.0 else t
    slow = (v0 * ts - 0.5 * as_ * ts * ts, max(v0 - as_ * t, 0.0) if as_ > 0.0 else v0)
    return [fast, slow]


def _hypothesis(tr: dict, d: float, speed: float) -> "CoastedVehicle":
    pos, h = _along_lane(tr, d)
    c = CoastedVehicle(dict(tr, pos=pos, heading=h, speed=speed, vel=speed * np.array([math.cos(h), math.sin(h)])))
    return c


def belief_summary(p: np.ndarray, frac: np.ndarray, risk: float, detected_cells=None) -> np.ndarray:
    """[commit risk, P(car in hidden cells d < 40 m), P(car in hidden cells 40 <= d < 80 m)], each in [0, 1].

    p: (N_CELLS, N_SPEED) belief; frac: (N_CELLS,) visible fraction per cell. Cells taken independent.
    detected_cells given (bayes filter): the masks are cells without a detection instead of hidden cells,
    i.e. the summaries are P(an undetected car) near / far."""
    occ = np.clip(np.asarray(p).sum(axis=1), 0.0, 1.0)
    d = (np.arange(N_CELLS) + 0.5) * CELL_M
    if detected_cells is None:
        hid = np.asarray(frac) < 1.0
    else:
        hid = np.ones(N_CELLS, dtype=bool)
        hid[list(detected_cells)] = False

    def p_any(mask):
        return float(1.0 - np.prod(1.0 - occ[mask])) if mask.any() else 0.0

    return np.asarray([np.clip(risk, 0.0, 1.0), p_any(hid & (d < SUMMARY_NEAR_M)),
                       p_any(hid & (d >= SUMMARY_NEAR_M) & (d < SUMMARY_FAR_M))], dtype=np.float32)


CZ_FEATURES = 4


def conflict_zone_features(s_now: float, v: float, cz: ConflictZone, ego_length: float, cfg) -> np.ndarray:
    """Ego state relative to the o1 conflict zone, from the map and odometry only (deployable):
    signed distance to entry / 10, signed distance to exit / 10 (both clipped to [-2, 4]), committed flag
    (cannot stop before the zone braking at 6 m/s2, or already inside), and the time to clear the zone if the
    ego accelerates now (accel_max to max_speed) / 5, clipped to [0, 2]."""
    inside_or_committed = float(committed(s_now, v, cz) or s_now >= cz.s_entry)
    _, t_out = commit_now_window(s_now, v, cz, ego_length, cfg.accel_max, cfg.max_speed)
    return np.array([np.clip((cz.s_entry - s_now) / 10.0, -2, 4), np.clip((cz.s_exit - s_now) / 10.0, -2, 4),
                     inside_or_committed, np.clip(t_out / 5.0, 0, 2)], dtype=np.float32)


def observation_size(cfg) -> int:
    from creeping.route_continuous import AUX_FEATURES, TOKEN_FEATURES

    n = cfg.vehicles_count * TOKEN_FEATURES + AUX_FEATURES
    if cfg.obs_mode != "mdp":
        n += VIS_FEATURES if cfg.visibility_features else 0
        n += CZ_FEATURES if getattr(cfg, "cz_features", False) else 0
        n += BELIEF_SIZE if (cfg.belief != "none" and cfg.belief_in_obs) else 0
        n += BELIEF_SUMMARY_SIZE if (cfg.belief != "none" and getattr(cfg, "belief_summary_in_obs", False)) else 0
        n += N_CELLS * int(getattr(cfg, "memory_frames", 0))
    return n


def load_model(cfg) -> ApproachModel | None:
    if cfg.belief == "none":
        return None
    if cfg.approach_model and Path(cfg.approach_model).exists():
        return ApproachModel.load(cfg.approach_model)
    return ApproachModel.kinematic()
