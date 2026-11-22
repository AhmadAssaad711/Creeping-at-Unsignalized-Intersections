"""For each collision seed of an arm: partner and ego kinematics in the 2 s before impact."""
import sys
sys.path.insert(0, r"C:\Users\aha173\OneDrive - American University of Beirut\VIP - AGV - ND - Ahmad Assaad 1\agv_Unstructured_Labs\research\creeping\experiments\pomdp_v2")


def main():
    import numpy as np
    import pandas as pd
    import probe_information as PI  # noqa
    import zero_shot_tokens as Z
    from stable_baselines3 import PPO
    from creeping import pomdp as P
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env, replace

    arm = sys.argv[1]
    ep = pd.read_csv(rf"C:\Users\aha173\agv-artifacts\pomdp_v2\zero_shot_tokens_gate\{arm}_episodes.csv")
    seeds = ep.loc[ep.collided, "seed"].astype(int).tolist()
    cfg = replace(ContinuousRouteConfig(), **Z.ARMS[arm])
    env = make_continuous_env(cfg)
    pol = PPO.load(str(PI.INIT), device="cpu")
    w = env
    while not hasattr(w, "_pomdp"):
        w = w.env
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        u = env.unwrapped
        cz = w._pomdp.cz
        hist, done = [], False
        while not done:
            a, _ = pol.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
            ego = u.vehicle
            hist.append((P.ego_route_s(env) - cz.s_entry, float(ego.speed),
                         {id(o): (float(o.speed), o.lane_index) for o in u.road.vehicles if o is not ego}))
        ego = u.vehicle
        if not ego.crashed:
            print(seed, "no crash on replay"); continue
        # partner: crashed vehicle nearest to the ego
        cands = [o for o in u.road.vehicles if o is not ego and getattr(o, "crashed", False)]
        if not cands:
            cands = [o for o in u.road.vehicles if o is not ego]
        o = min(cands, key=lambda o: np.linalg.norm(np.asarray(o.position) - np.asarray(ego.position)))
        sp = [h[2][id(o)][0] for h in hist[-11:] if id(o) in h[2]]
        es = [h[1] for h in hist[-11:]]
        # last speeds are post-impact; use the step before impact
        rows.append(dict(seed=seed, lane=f"{o.lane_index[0]}>{o.lane_index[1]}", p_v_2s=sp[0] if sp else np.nan,
                         p_v_imp=sp[-2] if len(sp) > 1 else np.nan, p_vmin=min(sp[:-1]) if len(sp) > 1 else np.nan,
                         e_v_2s=es[0], e_v_imp=es[-2], e_s=hist[-1][0],
                         origin=str(o.route[0][0]) if getattr(o, "route", None) else "",
                         cz_len=cz.s_exit - cz.s_entry,
                         ego_in_cz=bool(-0.0 <= hist[-1][0] <= cz.s_exit - cz.s_entry),
                         rear=bool(abs(((o.heading - ego.heading + np.pi) % (2 * np.pi)) - np.pi) < 0.5)))
    df = pd.DataFrame(rows)
    df["p_class"] = np.select([df.p_v_imp < 0.5, df.p_v_imp < df.p_v_2s - 1.0], ["stopped", "braking"], "moving")
    df["e_class"] = np.select([df.e_v_imp < 0.5, df.e_v_imp < df.e_v_2s - 0.5], ["stopped", "braking"], "moving")
    print(df.round(2).to_string())
    print(pd.crosstab(df.p_class, df.e_class, margins=True))
    print(pd.crosstab(df.origin, df.ego_in_cz, margins=True))
    df.to_csv(rf"C:\Users\aha173\agv-artifacts\pomdp_v2\zero_shot_tokens_gate\partner_kin_{arm}.csv", index=False)


if __name__ == "__main__":
    main()
