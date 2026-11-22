"""Trace gate+clear new-collision seeds step by step: ego s, v, gate fires, nearby vehicles."""
import sys
sys.path.insert(0, r"C:\Users\aha173\OneDrive - American University of Beirut\VIP - AGV - ND - Ahmad Assaad 1\agv_Unstructured_Labs\research\creeping\experiments\pomdp_v2")


def main():
    import numpy as np
    import probe_information as PI  # noqa (paths)
    import zero_shot_tokens as Z
    from stable_baselines3 import PPO
    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    seeds = [int(s) for s in sys.argv[1:]] or [570046, 570111, 570264]
    cfg = replace(ContinuousRouteConfig(), **Z.ARMS["full_gate_clear"])
    env = make_continuous_env(cfg)
    pol = PPO.load(str(PI.INIT), device="cpu")
    w = env
    while not hasattr(w, "_pomdp"):
        w = w.env
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        u = env.unwrapped
        cz = w._pomdp.cz
        print(f"=== seed {seed}  s_entry {cz.s_entry:.1f} s_exit {cz.s_exit:.1f}")
        done, k = False, 0
        g0 = c0 = 0
        while not done:
            a, _ = pol.predict(obs, deterministic=True)
            ego = u.vehicle
            s, v = P.ego_route_s(env), float(ego.speed)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            g, c = w.commit_gate_active, w.commit_clear_active
            near = []
            for o in u.road.vehicles:
                if o is ego:
                    continue
                d = np.linalg.norm(np.asarray(o.position) - np.asarray(ego.position))
                if d < 35:
                    near.append(f"{o.lane_index[0]}>{o.lane_index[1]} d{d:.0f} v{o.speed:.1f}")
            if s > cz.s_entry - 12 or done:
                print(f"t{k*0.2:5.1f} s-entry {s-cz.s_entry:6.2f} v {v:4.2f} pol {float(np.ravel(a)[0]):+.2f}"
                      f"{' GATE' if g > g0 else ''}{' CLR' if c > c0 else ''} | " + "; ".join(near[:4]))
            g0, c0, k = g, c, k + 1
            if s > cz.s_exit + 3 and not done:
                break
        print("crashed", bool(u.vehicle.crashed))


if __name__ == "__main__":
    main()
