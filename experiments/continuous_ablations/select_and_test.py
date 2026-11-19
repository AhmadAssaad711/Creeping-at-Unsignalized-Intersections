"""Selection + test for one finished ablation run (same protocol as final/):
top-3 checkpoints by 20-episode validation -> 100-episode re-validation (410020-410119) -> best -> 250-episode test
(201000-201049 + 430000-430199). Usage: python select_and_test.py RUN_DIR_NAME [--workers N]"""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "C:/Users/aha173/OneDrive - American University of Beirut/VIP - AGV - ND - Ahmad Assaad 1/agv_Unstructured_Labs/research/creeping/runners")
import run_continuous_eval as E

A = Path("C:/Users/aha173/agv-artifacts/continuous/ablations")
if __name__ == "__main__":
    run = sys.argv[1]; workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    d = A / run; out = d / "selection"; out.mkdir(exist_ok=True)
    ov = {k: v for k, v in json.loads((d / "meta.json").read_text())["overrides"].items()
          if k in ("observe_acceleration",)}  # only observation-changing overrides matter for evaluation
    # final.zip is saved before the final validation row is appended: wait for that row (else tags parse as floats)
    import time
    for _ in range(360):
        v = pd.read_csv(d / "validation.csv", dtype={"tag": str})
        if (v.tag == "final").any():
            break
        time.sleep(10)
    else:
        raise SystemExit(f"{run}: no final validation row after 1 h")
    v = v[v.tag != "0"]
    top = v.assign(nc=-v.collision).sort_values(["success", "nc", "timesteps"], ascending=[False, False, True]).head(3)
    rows = []
    for _, r in top.iterrows():
        ck = d / ("final.zip" if str(r.tag) == "final" else f"checkpoints/step_{r.tag}.zip")
        _, s = E.run(f"reval_{r.tag}", out, range(410020, 410120), model=ck, workers=workers, cfg_overrides=ov)
        rows.append(dict(run=run, tag=str(r.tag), timesteps=int(r.timesteps), ckpt=str(ck), val20_success=r.success, val20_collision=r.collision,
                         success=s["success_rate"], collision=s["collided_rate"], timeout=s["timeout_rate"], time_to_arrive=s["mean_time_to_arrive_s"]))
        pd.DataFrame(rows).to_csv(out / "revalidation.csv", index=False); print("REVAL", rows[-1], flush=True)
    df = pd.DataFrame(rows)
    best = df.assign(nc=-df.collision).sort_values(["success", "nc"], ascending=False).iloc[0]
    (out / "selected.json").write_text(json.dumps(best.drop("nc").to_dict(), indent=2, default=str))
    seeds = list(range(201000, 201050)) + list(range(430000, 430200))
    _, s = E.run(f"test_{best.tag}", out, seeds, model=best.ckpt, workers=workers, cfg_overrides=ov)
    print("TEST", run, best.tag, json.dumps({k: s[k] for k in s if k not in ("config",)}, default=str), flush=True)
