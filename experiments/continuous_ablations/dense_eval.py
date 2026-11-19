"""Quick denser-traffic check: creeping teacher vs teacher + RL (C1 seed 1 final: creeping BC -> PPO with the
creeping reward). 100 fresh episodes per level (seeds 440000-440099, never used before), fixes8, no shield.
Levels: benchmark 12/0.5 (reference), denser 16/0.7, very dense 20/0.9, heaviest 30/1.0 (mean NPCs on the map in the first 10 s: 11.5 / 13.4 / 15.3 / 18.3); 22 s limit throughout."""
import json, sys
from pathlib import Path
sys.path.insert(0, "C:/Users/aha173/OneDrive - American University of Beirut/VIP - AGV - ND - Ahmad Assaad 1/agv_Unstructured_Labs/research/creeping/runners")
import run_continuous_eval as E
D = Path("C:/Users/aha173/agv-artifacts/continuous/dense")
RL = "C:/Users/aha173/agv-artifacts/continuous/ablations/C1_creepBC_creepR_seed1/final.zip"
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    for lvl, (iv, sp) in {"12_05": (12, 0.5), "16_07": (16, 0.7), "20_09": (20, 0.9), "30_10": (30, 1.0)}.items():
        ov = {"initial_vehicle_count": iv, "spawn_probability": sp}
        for name, model, teacher in [("teacher", None, True), ("teacher_rl_C1s1", RL, False)]:
            _, s = E.run(f"{name}_{lvl}", D, range(440000, 440000 + n), model=model, teacher=teacher, workers=6, cfg_overrides=ov)
            print("DENSE", lvl, name, json.dumps({k: s[k] for k in ("success_rate", "collided_rate", "timeout_rate", "collided_ci95",
                  "mean_time_to_arrive_s", "mean_creep_zone_mean_speed", "mean_ego_stopped_time_s", "mean_rms_jerk", "mean_traffic_delay_s", "mean_social_crashes")}), flush=True)
