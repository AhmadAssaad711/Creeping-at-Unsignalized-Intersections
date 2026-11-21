"""PPO for the continuous-acceleration formulation, from a behaviour-cloned policy or from scratch.

Dense left-turn traffic only (12 / 0.5 / 22 s), every simulator fix on, no safety shield.
Training environment seeds start at 400000 + 1000 * training_seed. Every ``--eval-every``
steps a checkpoint is saved and evaluated on the validation seeds (410000...); the best
checkpoint by validation success (ties: fewer collisions) is kept as ``best.zip``. The test
seeds (201000-201049 and the fresh 200-episode set) are never used here.

Reward and teacher variants are set with ``--cfg KEY=VALUE`` (ContinuousRouteConfig fields, e.g.
``--cfg w_creep=1``). When the reward differs from the one the behaviour-cloned critic was fitted
on, ``--critic-warmup-steps`` first trains only the value function (actor and shared features
frozen) on the new reward; those steps are not counted in ``--timesteps``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--init", type=Path, default=None, help="behaviour-cloned PPO zip (run_continuous_bc.py); omit to train from scratch")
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
    ap.add_argument("--log-std-init", type=float, default=-0.5, help="Gaussian log-std when training from scratch")
    ap.add_argument("--critic-warmup-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--eval-seed-start", type=int, default=410000)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--w-risk", type=float, default=0.0)
    ap.add_argument("--no-observe-acceleration", action="store_true")
    ap.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE", help="ContinuousRouteConfig override (repeatable)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the latest checkpoints/step_N.zip (N > 0) in --out, if any: optimizer state, "
                         "num_timesteps (so the LR schedule) and validation history carry over; the critic warm-up is "
                         "skipped. Training env seeds restart, so a resumed run is not bit-identical to an unbroken one.")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    from creeping.route_continuous import (ContinuousRouteConfig, config_dict, continuous_policy_kwargs,
                                           make_continuous_vec_env, parse_overrides, replace)

    import run_continuous_eval as E

    overrides = {"w_risk": args.w_risk}
    if args.no_observe_acceleration:
        overrides["observe_acceleration"] = False
    overrides.update(parse_overrides(args.cfg))
    cfg = replace(ContinuousRouteConfig(), **overrides)
    out = args.out
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    env = make_continuous_vec_env(cfg, args.n_envs, seed=400000 + 1000 * args.seed)
    lr_start, lr_end = args.lr_start, args.lr_end
    init = PPO.load(args.init, device="cpu") if args.init else None
    log_std_init = float(init.policy.log_std.detach().mean()) if init else args.log_std_init
    model = PPO(
        "MlpPolicy", env, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs, gamma=args.gamma,
        gae_lambda=args.gae_lambda, clip_range=args.clip_range, target_kl=args.target_kl,
        learning_rate=lambda progress: lr_end + (lr_start - lr_end) * progress, ent_coef=args.ent_coef,
        policy_kwargs=continuous_policy_kwargs(cfg, log_std_init), seed=args.seed, device="cpu", verbose=1,
    )
    if init:
        from creeping.pomdp_policy import load_mdp_into

        widened = load_mdp_into(model, args.init)  # exact copy; POMDP inputs (if any) get zero-initialised weights
        if widened:
            print("transferred with zero-initialised new inputs:", widened, flush=True)

    meta = dict(vars(args), init=str(args.init), out=str(out), overrides=overrides, config=config_dict(cfg))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    rows = []
    best = {"key": None}

    def evaluate_checkpoint(tag: str, path: Path):
        _, s = E.run(f"val_{tag}", out / "val", range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes),
                     model=path, workers=args.eval_workers, cfg_overrides=overrides)
        row = dict(tag=tag, timesteps=0 if tag == "0" else model.num_timesteps, success=s["success_rate"], collision=s["collided_rate"],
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
    ck = sorted((int(p.stem.split("_")[1]), p) for p in (out / "checkpoints").glob("step_*.zip")) if args.resume else []
    ck = [c for c in ck if c[0] > 0]
    if ck:
        steps_done, path = ck[-1]
        model = PPO.load(path, env=env, device="cpu",
                         custom_objects={"learning_rate": lambda progress: lr_end + (lr_start - lr_end) * progress})
        if (out / "validation.csv").exists():
            rows.extend(r for r in pd.read_csv(out / "validation.csv").to_dict("records")
                        if str(r["tag"]) != "final" and int(r["timesteps"]) <= steps_done)
            pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)
        if (out / "best.json").exists():
            b = json.loads((out / "best.json").read_text(encoding="utf-8"))
            best["key"] = (b["success"], -b["collision"])
        meta["resumed_from"] = str(path)
        print(f"resumed from {path.name} (num_timesteps {model.num_timesteps}); {len(rows)} validation rows kept", flush=True)
        cb = Checkpoint()
        cb.next = (model.num_timesteps // args.eval_every + 1) * args.eval_every
        model.learn(total_timesteps=max(args.timesteps - model.num_timesteps, 1), callback=cb, progress_bar=False,
                    reset_num_timesteps=False)
        model.save(out / "final.zip")
        evaluate_checkpoint("final", out / "final.zip")
        meta["wall_time_s_after_resume"] = time.time() - start
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        env.close()
        print("done", out, flush=True)
        return
    if args.critic_warmup_steps > 0:
        # Value-function-only warm-up on this run's reward: freeze actor head, log-std and shared features.
        frozen = [p for n, p in model.policy.named_parameters()
                  if not (n.startswith("mlp_extractor.value_net") or n.startswith("value_net"))]
        for p in frozen:
            p.requires_grad_(False)
        print(f"critic warm-up: {args.critic_warmup_steps} steps, {len(frozen)} actor tensors frozen", flush=True)
        model.learn(total_timesteps=args.critic_warmup_steps, progress_bar=False)
        for p in frozen:
            p.requires_grad_(True)
        meta["critic_warmup_done_s"] = time.time() - start
    path0 = out / "checkpoints" / "step_0.zip"
    model.save(path0)
    evaluate_checkpoint("0", path0)
    model.learn(total_timesteps=args.timesteps, callback=Checkpoint(), progress_bar=False, reset_num_timesteps=True)
    model.save(out / "final.zip")
    evaluate_checkpoint("final", out / "final.zip")
    meta["wall_time_s"] = time.time() - start
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    env.close()
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
