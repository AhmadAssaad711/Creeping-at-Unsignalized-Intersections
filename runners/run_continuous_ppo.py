"""PPO for the continuous-acceleration formulation, started from the behaviour-cloned policy.

Dense left-turn traffic only (12 / 0.5 / 22 s), every simulator fix on, no safety shield.
Training environment seeds start at 400000 + 1000 * training_seed. Every ``--eval-every``
steps a checkpoint is saved and evaluated on the validation seeds (410000...); the best
checkpoint by validation success (ties: fewer collisions) is kept as ``best.zip``. The test
seeds (201000-201049 and the fresh 200-episode set) are never used here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--init", type=Path, required=True, help="behaviour-cloned PPO zip (run_continuous_bc.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--n-envs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0, help="training seed (0, 1, 2 ...)")
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-epochs", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-range", type=float, default=0.2)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--lr-start", type=float, default=1e-4)
    ap.add_argument("--lr-end", type=float, default=3e-5)
    ap.add_argument("--ent-coef", type=float, default=0.001)
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--eval-seed-start", type=int, default=410000)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--w-risk", type=float, default=0.0)
    ap.add_argument("--no-observe-acceleration", action="store_true")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    from creeping.route_continuous import ContinuousRouteConfig, config_dict, continuous_policy_kwargs, make_continuous_vec_env, replace

    import run_continuous_eval as E

    overrides = {"w_risk": args.w_risk}
    if args.no_observe_acceleration:
        overrides["observe_acceleration"] = False
    cfg = replace(ContinuousRouteConfig(), **overrides)
    out = args.out
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    env = make_continuous_vec_env(cfg, args.n_envs, seed=400000 + 1000 * args.seed)
    lr_start, lr_end = args.lr_start, args.lr_end
    init = PPO.load(args.init, device="cpu")
    log_std_init = float(init.policy.log_std.detach().mean())
    model = PPO(
        "MlpPolicy", env, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs, gamma=args.gamma,
        gae_lambda=args.gae_lambda, clip_range=args.clip_range, target_kl=args.target_kl,
        learning_rate=lambda progress: lr_end + (lr_start - lr_end) * progress, ent_coef=args.ent_coef,
        policy_kwargs=continuous_policy_kwargs(cfg, log_std_init), seed=args.seed, device="cpu", verbose=1,
    )
    model.policy.load_state_dict(init.policy.state_dict())

    meta = dict(vars(args), init=str(args.init), out=str(out), config=config_dict(cfg))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    rows = []
    best = {"key": None}

    def evaluate_checkpoint(tag: str, path: Path):
        _, s = E.run(f"val_{tag}", out / "val", range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes),
                     model=path, workers=args.eval_workers, cfg_overrides=overrides)
        row = dict(tag=tag, timesteps=model.num_timesteps, success=s["success_rate"], collision=s["collided_rate"],
                   timeout=s["timeout_rate"], time_to_arrive=s["mean_time_to_arrive_s"], rms_jerk=s["mean_rms_jerk"])
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)
        key = (row["success"], -row["collision"])
        if best["key"] is None or key > best["key"]:
            best["key"] = key
            PPO.load(path, device="cpu").save(out / "best.zip")
            (out / "best.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        print("VALIDATION", json.dumps(row), flush=True)

    class Checkpoint(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next = args.eval_every

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next:
                self.next += args.eval_every
                path = out / "checkpoints" / f"step_{self.num_timesteps}.zip"
                self.model.save(path)
                evaluate_checkpoint(str(self.num_timesteps), path)
            return True

    start = time.time()
    path0 = out / "checkpoints" / "step_0.zip"
    model.save(path0)
    evaluate_checkpoint("0", path0)
    model.learn(total_timesteps=args.timesteps, callback=Checkpoint(), progress_bar=False)
    model.save(out / "final.zip")
    evaluate_checkpoint("final", out / "final.zip")
    meta["wall_time_s"] = time.time() - start
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    env.close()
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
