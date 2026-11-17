"""Fine-tune the calibrated creeping policy on the fixed simulator (dense 12 / 0.5 / 22 s).

The base model (``{maneuver}_ppo_attention_bc_creeping_calibrated_v2.zip``) was trained on the
native HighwayEnv regulation, where crossing NPCs never yielded to the ego. This runner continues
PPO training with every simulator option on (wreck clearing, occupancy rule, no reversing,
5 Hz / 4 s / 0.1 s regulation, crossing brake, defensive yield, 0.6 s yield hold,
yield-before-path and full-width conflict boxes) and, by default, the policy-side changes: the path-aware conflict cue and the
see-behind / Euclidean-ranked observation. ``--role safety`` trains under the safety shield
(with the route-footprint check for stopped vehicles), matching the learned_safety benchmark
policies; ``--role creeping`` trains unshielded, matching learned_creeping.

Write outputs outside tracked result directories (``--out-dir``). Checkpoints are saved during
training so an interrupted run keeps its progress.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from creeping.paths import ROUTE_ATTENTION_RESULTS
from creeping.route_attention import load_route_ppo, make_route_vec_env, route_config_for

SIMULATOR_FIXES = dict(
    clear_crashed_vehicles=True,
    occupancy_yield=True,
    npc_no_reverse=True,
    regulation_frequency=5,
    regulation_horizon=4.0,
    crossing_brake=True,
    defensive_yield=True,
    yield_hold=0.6,
    regulation_time_step=0.1,
    yield_before_path=True,
    conflict_full_width=True,
)

# Same shield settings as the learned_safety benchmark policies (route_episode_worker.py).
SHIELD = dict(
    safety_shield=True,
    safety_ellipse_margin=0.15,
    safety_conflict_radius=18.0,
    safety_prediction_horizon=3.0,
    safety_near_field_radius=12.0,
    safety_near_field_horizon=0.6,
    safety_time_gate=False,
    safety_min_clearance=0.0,
    safety_emergency_decel=7.0,
    interaction_reward_focus=True,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", choices=["creeping", "safety"], required=True)
    parser.add_argument("--maneuver", choices=["straight", "left"], default="left")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=12)
    parser.add_argument("--backend", choices=["dummy", "subproc"], default="subproc")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=300000)
    parser.add_argument("--base-model", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=20_000, help="Environment steps between checkpoints.")
    parser.add_argument("--conflict-cue", choices=["center", "path"], default="path")
    parser.add_argument("--no-observe-behind", action="store_true")
    parser.add_argument("--no-shield-footprint", action="store_true")
    parser.add_argument("--no-shield-braking", action="store_true")
    return parser.parse_args()


def main() -> None:
    from stable_baselines3.common.callbacks import CheckpointCallback

    args = parse_args()
    base_model = args.base_model or (
        ROUTE_ATTENTION_RESULTS / "models" / f"{args.maneuver}_ppo_attention_bc_creeping_calibrated_v2.zip"
    )
    if not base_model.exists():
        raise FileNotFoundError(base_model)
    kwargs = dict(
        initial_vehicle_count=12,
        spawn_probability=0.5,
        duration=22,
        negotiating_traffic=False,
        conflict_cue=args.conflict_cue,
        observe_behind=not args.no_observe_behind,
        **SIMULATOR_FIXES,
    )
    if args.role == "safety":
        kwargs.update(SHIELD)
        kwargs["safety_stopped_footprint"] = not args.no_shield_footprint
        kwargs["safety_braking_prediction"] = not args.no_shield_braking
    cfg = route_config_for(args.maneuver, **kwargs)

    name = f"{args.maneuver}_ft_fixedsim_{args.role}_{args.timesteps // 1000}k"
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    env = make_route_vec_env(
        variant="creeping",
        cfg=cfg,
        n_envs=args.n_envs,
        seed=args.seed,
        backend=args.backend,
        use_attention_obs=True,
    )
    model = load_route_ppo(base_model, env=env, device=args.device)
    model.learning_rate = args.learning_rate
    model.lr_schedule = lambda _: args.learning_rate
    model.ent_coef = args.ent_coef
    model.tensorboard_log = None
    model.verbose = 1
    start = time.time()
    meta = {
        "name": name,
        "role": args.role,
        "maneuver": args.maneuver,
        "base_model": str(base_model),
        "timesteps": args.timesteps,
        "n_envs": args.n_envs,
        "learning_rate": args.learning_rate,
        "ent_coef": args.ent_coef,
        "seed": args.seed,
        "device": args.device,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
    }
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    checkpoint = CheckpointCallback(
        save_freq=max(1, args.checkpoint_every // args.n_envs),
        save_path=str(out / f"{name}_checkpoints"),
        name_prefix=name,
    )
    model.learn(total_timesteps=args.timesteps, reset_num_timesteps=False, progress_bar=False, callback=checkpoint)
    model.save(out / f"{name}.zip")
    meta["wall_time_s"] = time.time() - start
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    env.close()
    print(f"saved {out / (name + '.zip')} in {meta['wall_time_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
