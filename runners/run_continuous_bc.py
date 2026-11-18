"""Behaviour cloning of the continuous scripted teacher, in dense traffic, as the PPO start.

1. Collect teacher episodes (dense 12 / 0.5 / 22 s, all simulator fixes, no shield). In a
   fraction of the episodes the executed action is perturbed with temporally correlated noise
   (Ornstein-Uhlenbeck) while the label stays the teacher's action, so the dataset covers
   recovery from the policy's own mistakes, not only the teacher's states.
2. Fit the PPO actor mean to the teacher action (MSE) with the Gaussian log-std fixed at
   ``--log-std``, and warm up the critic on the discounted returns of the collected episodes
   (same reward and gamma as PPO), so the first PPO updates do not erase the cloned behaviour.
Saves an SB3 PPO zip loadable by run_continuous_ppo.py and a metadata JSON.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np


def _collect(job):
    seeds, noisy_flags, gamma, noise_sigma, overrides = job
    from creeping.route_continuous import ContinuousCreepingTeacher, ContinuousRouteConfig, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **overrides)
    env = make_continuous_env(cfg)
    teacher = ContinuousCreepingTeacher(cfg)
    obs_l, act_l, ret_l, stats = [], [], [], []
    for seed, noisy in zip(seeds, noisy_flags):
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=int(seed))
        done, rewards, ou = False, [], 0.0
        info = {}
        while not done:
            label = teacher.action(env)
            executed = label.copy()
            if noisy:
                ou = 0.8 * ou + noise_sigma * rng.normal()
                executed = np.clip(label + ou, -1.0, 1.0).astype(np.float32)
            obs_l.append(obs)
            act_l.append(label)
            obs, r, done, _, info = env.step(executed)
            rewards.append(r)
        g, returns = 0.0, []
        for r in reversed(rewards):
            g = r + gamma * g
            returns.append(g)
        ret_l.extend(reversed(returns))
        stats.append(dict(seed=int(seed), noisy=bool(noisy), success=bool(info["arrived"] and not info["crashed"]),
                          collided=bool(info["crashed"]), steps=len(rewards)))
    env.close()
    return np.asarray(obs_l, np.float32), np.asarray(act_l, np.float32), np.asarray(ret_l, np.float32), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seed-start", type=int, default=420000)
    ap.add_argument("--noisy-fraction", type=float, default=0.5)
    ap.add_argument("--noise-sigma", type=float, default=0.15, help="OU innovation std in normalised action units")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-std", type=float, default=-1.0)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--cfg", action="append", default=[], metavar="KEY=VALUE",
                    help="ContinuousRouteConfig override, e.g. teacher_mode=stopgo (repeatable)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from creeping.route_continuous import parse_overrides

    overrides = parse_overrides(args.cfg)
    t0 = time.time()

    data_path = args.out / "bc_dataset.npz"
    if data_path.exists():
        data = np.load(data_path)
        obs, act, ret = data["obs"], data["act"], data["ret"]
        print("loaded dataset", obs.shape, flush=True)
    else:
        rng = np.random.default_rng(args.train_seed)
        seeds = list(range(args.seed_start, args.seed_start + args.episodes))
        noisy = list(rng.random(len(seeds)) < args.noisy_fraction)
        jobs = [(seeds[i::args.workers], noisy[i::args.workers], args.gamma, args.noise_sigma, overrides) for i in range(args.workers)]
        with mp.get_context("spawn").Pool(args.workers) as pool:
            parts = pool.map(_collect, jobs)
        obs = np.concatenate([p[0] for p in parts])
        act = np.concatenate([p[1] for p in parts])
        ret = np.concatenate([p[2] for p in parts])
        stats = [s for p in parts for s in p[3]]
        np.savez_compressed(data_path, obs=obs, act=act, ret=ret)
        import pandas as pd

        pd.DataFrame(stats).to_csv(args.out / "bc_collection_episodes.csv", index=False)
        print(f"collected {len(stats)} episodes, {len(obs)} samples in {time.time() - t0:.0f} s", flush=True)

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from creeping.route_continuous import ContinuousRouteConfig, config_dict, continuous_policy_kwargs, make_continuous_env, replace

    cfg = replace(ContinuousRouteConfig(), **overrides)
    torch.manual_seed(args.train_seed)
    venv = DummyVecEnv([lambda: make_continuous_env(cfg, seed=args.seed_start)])
    model = PPO("MlpPolicy", venv, policy_kwargs=continuous_policy_kwargs(cfg, args.log_std), gamma=args.gamma,
                device="cpu", seed=args.train_seed)
    policy = model.policy
    params = [p for n, p in policy.named_parameters() if n != "log_std"]
    opt = torch.optim.Adam(params, lr=args.lr)
    obs_t = torch.as_tensor(obs)
    act_t = torch.as_tensor(act).reshape(-1, 1)
    ret_t = torch.as_tensor(ret).reshape(-1, 1)
    n = len(obs_t)
    idx = np.arange(n)
    rng = np.random.default_rng(args.train_seed)
    val = rng.choice(n, size=max(1, n // 10), replace=False)
    train = np.setdiff1d(idx, val)
    history = []
    for epoch in range(args.epochs):
        rng.shuffle(train)
        policy.train()
        for start in range(0, len(train), args.batch_size):
            b = train[start:start + args.batch_size]
            features = policy.extract_features(obs_t[b], policy.pi_features_extractor)
            latent_pi, latent_vf = policy.mlp_extractor(features)
            mean = policy.action_net(latent_pi)
            value = policy.value_net(latent_vf)
            loss = torch.nn.functional.mse_loss(mean, act_t[b]) + args.value_weight * torch.nn.functional.mse_loss(value, ret_t[b]) / 100.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        with torch.no_grad():
            features = policy.extract_features(obs_t[val], policy.pi_features_extractor)
            latent_pi, latent_vf = policy.mlp_extractor(features)
            a_mse = torch.nn.functional.mse_loss(policy.action_net(latent_pi), act_t[val]).item()
            v_mse = torch.nn.functional.mse_loss(policy.value_net(latent_vf), ret_t[val]).item()
        history.append(dict(epoch=epoch, val_action_mse=a_mse, val_value_mse=v_mse))
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d} val action MSE {a_mse:.4f} (accel RMSE {np.sqrt(a_mse) * 4.5:.2f} m/s2) "
                  f"value MSE {v_mse:.1f}", flush=True)
    with torch.no_grad():
        policy.log_std.fill_(args.log_std)
    model.save(args.out / "bc_policy.zip")
    meta = dict(vars(args), out=str(args.out), samples=int(n), history=history, wall_time_s=time.time() - t0,
                config=config_dict(cfg))
    (args.out / "bc_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("saved", args.out / "bc_policy.zip", flush=True)


if __name__ == "__main__":
    main()
