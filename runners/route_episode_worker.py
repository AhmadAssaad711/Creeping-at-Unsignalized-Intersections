from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from creeping.paths import ROUTE_ATTENTION_RESULTS

from creeping.route_attention import (
    RouteFastPolicy,
    evaluate_route_agent,
    load_route_ppo,
    route_config_for,
)


MIN_INITIAL_VEHICLES = 12
MIN_SPAWN_PROBABILITY = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one route-intersection episode and emit JSON.")
    parser.add_argument("--maneuver", choices=["straight", "left"], required=True)
    parser.add_argument(
        "--policy",
        choices=[
            "learned_creeping",
            "fast_non_creeping",
            "learned_safety",
            "learned_safety_progress",
            "learned_safety_timegate",
            "trained_safety_interaction_v3",
        ],
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--initial-vehicles", type=int, default=MIN_INITIAL_VEHICLES)
    parser.add_argument("--spawn-probability", type=float, default=MIN_SPAWN_PROBABILITY)
    parser.add_argument("--duration", type=int, default=22)
    parser.add_argument("--results-dir", type=Path, default=ROUTE_ATTENTION_RESULTS)
    parser.add_argument(
        "--clear-crashed-vehicles",
        action="store_true",
        help="Remove crashed social vehicles (wrecks) from the road each step; off = native HighwayEnv.",
    )
    parser.add_argument(
        "--occupancy-yield",
        action="store_true",
        help="Vehicles inside the intersection or stopped keep the right of way; off = native priorities.",
    )
    parser.add_argument("--npc-no-reverse", action="store_true", help="Social vehicles stop at 0 m/s instead of reversing.")
    parser.add_argument("--regulation-frequency", type=int, default=None, help="Conflict checks per second (native 2).")
    parser.add_argument("--regulation-horizon", type=float, default=None, help="Conflict look-ahead [s] (native 3).")
    parser.add_argument(
        "--crossing-brake",
        action="store_true",
        help="The vehicle with the right of way brakes when the yielding one can no longer stop.",
    )
    parser.add_argument(
        "--defensive-yield",
        action="store_true",
        help="NPCs yield to the ego once it is inside the intersection, whatever the lane priorities.",
    )
    parser.add_argument("--yield-hold", type=float, default=None, help="Minimum yield duration [s] (native 0).")
    parser.add_argument(
        "--regulation-time-step", type=float, default=None, help="Conflict sampling step [s] (native 0.25)."
    )
    parser.add_argument(
        "--yield-before-path",
        action="store_true",
        help="Yielding NPCs stop before the other vehicle's path; NPCs already inside it drive on to clear it.",
    )
    parser.add_argument(
        "--conflict-full-width",
        action="store_true",
        help="Regulation conflict boxes use the full vehicle width + 0.4 m (native 0.9 x width).",
    )
    parser.add_argument(
        "--conflict-cue",
        choices=["center", "path"],
        default="center",
        help="Policy conflict cue: centre-approach time (models trained so far) or also stopped vehicles on the route.",
    )
    parser.add_argument(
        "--observe-behind",
        action="store_true",
        help="Observation keeps vehicles behind the ego and ranks by Euclidean distance (needs a model trained with it).",
    )
    parser.add_argument(
        "--shield-braking",
        action="store_true",
        help="Safety shield predicts braking vehicles with their deceleration instead of constant velocity.",
    )
    parser.add_argument(
        "--shield-footprint",
        action="store_true",
        help="Safety shield checks stopped vehicles with route-swept footprints instead of inflated ellipses.",
    )
    parser.add_argument(
        "--model-path", type=Path, default=None, help="Override the learned policy's model file."
    )
    args = parser.parse_args()
    if args.initial_vehicles < MIN_INITIAL_VEHICLES:
        parser.error(f"--initial-vehicles must be at least {MIN_INITIAL_VEHICLES} for this benchmark")
    if args.spawn_probability < MIN_SPAWN_PROBABILITY:
        parser.error(f"--spawn-probability must be at least {MIN_SPAWN_PROBABILITY} for this benchmark")
    return args


def main() -> None:
    args = parse_args()
    cfg_kwargs = {
        "initial_vehicle_count": args.initial_vehicles,
        "spawn_probability": args.spawn_probability,
        "duration": args.duration,
        "negotiating_traffic": False,
        "clear_crashed_vehicles": args.clear_crashed_vehicles,
        "occupancy_yield": args.occupancy_yield,
        "npc_no_reverse": args.npc_no_reverse,
        "regulation_frequency": args.regulation_frequency,
        "regulation_horizon": args.regulation_horizon,
        "crossing_brake": args.crossing_brake,
        "defensive_yield": args.defensive_yield,
        "yield_hold": args.yield_hold,
        "regulation_time_step": args.regulation_time_step,
        "yield_before_path": args.yield_before_path,
        "conflict_full_width": args.conflict_full_width,
        "conflict_cue": args.conflict_cue,
        "observe_behind": args.observe_behind,
        "safety_stopped_footprint": args.shield_footprint,
        "safety_braking_prediction": args.shield_braking,
    }
    variant = "creeping"
    use_attention_obs = True

    if args.policy in {
        "learned_safety",
        "learned_safety_progress",
        "learned_safety_timegate",
        "trained_safety_interaction_v3",
    }:
        cfg_kwargs.update(
            {
                "safety_shield": True,
                "safety_ellipse_margin": 0.15,
                "safety_conflict_radius": 18.0,
                "safety_prediction_horizon": 3.0,
                "safety_near_field_radius": 12.0,
                "safety_near_field_horizon": 0.6,
                "safety_time_gate": False,
                "safety_min_clearance": 0.0,
                "safety_emergency_decel": 7.0,
                "interaction_reward_focus": True,
            }
        )
    if args.policy == "learned_safety_timegate":
        cfg_kwargs.update(
            {
                "safety_ellipse_margin": 0.10,
                "safety_conflict_radius": 14.0,
                "safety_prediction_horizon": 2.5,
                "safety_time_gate": True,
                "safety_time_gate_buffer": 0.2,
                "safety_progress_assist": False,
            }
        )
    if args.policy == "learned_safety_progress":
        cfg_kwargs.update(
            {
                "safety_progress_assist": True,
                "safety_progress_assist_radius": 55.0,
            }
        )
    cfg = route_config_for(args.maneuver, **cfg_kwargs)

    if args.policy == "fast_non_creeping":
        model = RouteFastPolicy()
        variant = "standard"
    elif args.policy == "trained_safety_interaction_v3":
        model_path = args.model_path or (
            args.results_dir / "models" / f"{args.maneuver}_ppo_attention_safety12_05_interaction_v3_5000.zip"
        )
        model = load_route_ppo(model_path, device="cpu")
    else:
        model_path = args.model_path or (
            args.results_dir / "models" / f"{args.maneuver}_ppo_attention_bc_creeping_calibrated_v2.zip"
        )
        model = load_route_ppo(model_path, device="cpu")

    tag = f"benchmark{args.initial_vehicles}_{str(args.spawn_probability).replace('.', '_')}"
    df, _ = evaluate_route_agent(
        model,
        agent_name=f"{tag}_{args.maneuver}_{args.policy}",
        variant=variant,
        cfg=cfg,
        episodes=1,
        seed=args.seed,
        deterministic=True,
        use_attention_obs=use_attention_obs,
    )
    row = df.iloc[0].to_dict()
    row.update(
        {
            "policy_family": args.policy,
            "initial_vehicle_count": args.initial_vehicles,
            "spawn_probability": args.spawn_probability,
            "duration": args.duration,
            "negotiating_traffic": False,
            "surrounding_vehicle_control": "unmodified_highway_env_IDMVehicle",
            "simulator_crash": False,
            "worker_seed": args.seed,
            "model_path": "" if args.policy == "fast_non_creeping" else str(model_path),
        }
    )
    for key, value in list(row.items()):
        if isinstance(value, (np.bool_, bool)):
            row[key] = bool(value)
        elif isinstance(value, (np.integer,)):
            row[key] = int(value)
        elif isinstance(value, (np.floating,)):
            row[key] = None if not np.isfinite(value) else float(value)
        elif isinstance(value, float) and not np.isfinite(value):
            row[key] = None
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
