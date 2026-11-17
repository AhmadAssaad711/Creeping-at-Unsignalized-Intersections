from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from creeping.paths import ROUTE_ATTENTION_RESULTS

from creeping.route_attention import summarize_route_metrics


MIN_INITIAL_VEHICLES = 12
MIN_SPAWN_PROBABILITY = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crash-tolerant 12/0.5 dense benchmark.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=140000)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["learned_creeping", "fast_non_creeping", "learned_safety"],
        choices=[
            "learned_creeping",
            "fast_non_creeping",
            "learned_safety",
            "learned_safety_progress",
            "learned_safety_timegate",
            "trained_safety_interaction_v3",
        ],
    )
    parser.add_argument("--maneuvers", nargs="+", default=["straight", "left"], choices=["straight", "left"])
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
        "--model-override",
        nargs="*",
        default=[],
        metavar="POLICY=PATH",
        help="Use PATH as the model of POLICY (e.g. learned_creeping=models/left_ft.zip).",
    )
    args = parser.parse_args()
    if args.initial_vehicles < MIN_INITIAL_VEHICLES:
        parser.error(f"--initial-vehicles must be at least {MIN_INITIAL_VEHICLES} for this benchmark")
    if args.spawn_probability < MIN_SPAWN_PROBABILITY:
        parser.error(f"--spawn-probability must be at least {MIN_SPAWN_PROBABILITY} for this benchmark")
    return args


def crash_row(maneuver: str, policy: str, episode: int, seed: int, returncode: int, stderr: str) -> dict:
    return {
        "maneuver": maneuver,
        "agent": f"benchmark12_05_{maneuver}_{policy}",
        "episode": episode,
        "return": 0.0,
        "steps": 0,
        "survival_time_s": 0.0,
        "collided": True,
        "collision_count": 1,
        "success": False,
        "timeout": False,
        "time_to_collision_s": 0.0,
        "policy_family": policy,
        "initial_vehicle_count": None,
        "spawn_probability": None,
        "duration": None,
        "negotiating_traffic": False,
        "surrounding_vehicle_control": "unmodified_highway_env_IDMVehicle",
        "simulator_crash": True,
        "worker_seed": seed,
        "worker_returncode": returncode,
        "worker_stderr": stderr[-2000:],
    }


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).resolve().parent / "route_episode_worker.py"
    all_rows: list[dict] = []
    all_summaries: list[pd.DataFrame] = []
    overrides = dict(item.split("=", 1) for item in args.model_override)

    for maneuver_index, maneuver in enumerate(args.maneuvers):
        for policy_index, policy in enumerate(args.policies):
            rows: list[dict] = []
            base_seed = args.seed + 10_000 * maneuver_index + 1_000 * policy_index
            print(f"=== {maneuver} {policy} ===", flush=True)
            for episode in range(args.episodes):
                seed = base_seed + episode
                cmd = [
                    sys.executable,
                    "-X",
                    "faulthandler",
                    str(worker),
                    "--maneuver",
                    maneuver,
                    "--policy",
                    policy,
                    "--seed",
                    str(seed),
                    "--initial-vehicles",
                    str(args.initial_vehicles),
                    "--spawn-probability",
                    str(args.spawn_probability),
                    "--duration",
                    str(args.duration),
                    "--results-dir",
                    str(args.results_dir),
                ]
                if args.clear_crashed_vehicles:
                    cmd.append("--clear-crashed-vehicles")
                if args.occupancy_yield:
                    cmd.append("--occupancy-yield")
                if args.npc_no_reverse:
                    cmd.append("--npc-no-reverse")
                if args.regulation_frequency:
                    cmd += ["--regulation-frequency", str(args.regulation_frequency)]
                if args.regulation_horizon:
                    cmd += ["--regulation-horizon", str(args.regulation_horizon)]
                if args.crossing_brake:
                    cmd.append("--crossing-brake")
                if args.defensive_yield:
                    cmd.append("--defensive-yield")
                if args.yield_hold is not None:
                    cmd += ["--yield-hold", str(args.yield_hold)]
                if args.regulation_time_step:
                    cmd += ["--regulation-time-step", str(args.regulation_time_step)]
                if args.yield_before_path:
                    cmd.append("--yield-before-path")
                if args.conflict_full_width:
                    cmd.append("--conflict-full-width")
                if args.conflict_cue != "center":
                    cmd += ["--conflict-cue", args.conflict_cue]
                if args.observe_behind:
                    cmd.append("--observe-behind")
                if args.shield_footprint:
                    cmd.append("--shield-footprint")
                if args.shield_braking:
                    cmd.append("--shield-braking")
                if policy in overrides:
                    cmd += ["--model-path", overrides[policy]]
                completed = subprocess.run(cmd, cwd=Path.cwd(), capture_output=True, text=True, timeout=90)
                if completed.returncode == 0:
                    try:
                        row = json.loads(completed.stdout.strip().splitlines()[-1])
                    except Exception as exc:
                        row = crash_row(maneuver, policy, episode, seed, completed.returncode, f"{exc}\n{completed.stderr}")
                else:
                    row = crash_row(maneuver, policy, episode, seed, completed.returncode, completed.stderr)
                row["episode"] = episode
                row["initial_vehicle_count"] = args.initial_vehicles
                row["spawn_probability"] = args.spawn_probability
                row["duration"] = args.duration
                rows.append(row)
                all_rows.append(row)
                if (episode + 1) % 10 == 0:
                    successes = sum(bool(r.get("success", False)) for r in rows)
                    collisions = sum(bool(r.get("collided", False)) for r in rows)
                    crashes = sum(bool(r.get("simulator_crash", False)) for r in rows)
                    discarded = sum(bool(r.get("discarded", False)) for r in rows)
                    print(
                        f"{episode + 1:03d}/{args.episodes}: success={successes} collision={collisions} "
                        f"simulator_crash={crashes} discarded={discarded}",
                        flush=True,
                    )

            df = pd.DataFrame(rows)
            tag = f"benchmark{args.initial_vehicles}_{str(args.spawn_probability).replace('.', '_')}"
            episode_path = args.results_dir / f"{tag}_{maneuver}_{policy}_{args.episodes}eps_subprocess_eval_episodes.csv"
            df.to_csv(episode_path, index=False)
            summary = summarize_route_metrics(df)
            summary["policy_family"] = policy
            summary["initial_vehicle_count"] = args.initial_vehicles
            summary["spawn_probability"] = args.spawn_probability
            summary["duration"] = args.duration
            summary["negotiating_traffic"] = False
            summary["surrounding_vehicle_control"] = "unmodified_highway_env_IDMVehicle"
            summary["simulator_crash_rate"] = df["simulator_crash"].astype(bool).mean()
            summary["clear_crashed_vehicles"] = bool(args.clear_crashed_vehicles)
            summary["occupancy_yield"] = bool(args.occupancy_yield)
            summary["npc_no_reverse"] = bool(args.npc_no_reverse)
            summary["regulation_frequency"] = args.regulation_frequency or 2
            summary["regulation_horizon"] = args.regulation_horizon or 3.0
            summary["crossing_brake"] = bool(args.crossing_brake)
            summary["defensive_yield"] = bool(args.defensive_yield)
            summary["yield_hold"] = args.yield_hold if args.yield_hold is not None else 0.0
            summary["regulation_time_step"] = args.regulation_time_step or 0.25
            summary["yield_before_path"] = bool(args.yield_before_path)
            summary["conflict_full_width"] = bool(args.conflict_full_width)
            summary["conflict_cue"] = args.conflict_cue
            summary["observe_behind"] = bool(args.observe_behind)
            summary["safety_stopped_footprint"] = bool(args.shield_footprint)
            summary["safety_braking_prediction"] = bool(args.shield_braking)
            summary["model_override"] = overrides.get(policy, "")
            summary_path = args.results_dir / f"{tag}_{maneuver}_{policy}_{args.episodes}eps_subprocess_summary.csv"
            summary.to_csv(summary_path, index=False)
            all_summaries.append(summary)
            print(summary.to_string(index=False), flush=True)

    all_eval = pd.DataFrame(all_rows)
    tag = f"benchmark{args.initial_vehicles}_{str(args.spawn_probability).replace('.', '_')}"
    all_eval.to_csv(args.results_dir / f"{tag}_all_{args.episodes}eps_subprocess_eval_episodes.csv", index=False)
    combined = pd.concat(all_summaries, ignore_index=True)
    combined.to_csv(args.results_dir / f"{tag}_all_{args.episodes}eps_subprocess_summary.csv", index=False)
    print("=== COMBINED ===", flush=True)
    print(combined.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
