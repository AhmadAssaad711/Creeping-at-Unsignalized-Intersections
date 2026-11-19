"""Reference validation (410000-410049) of the stop-or-go teacher and its behaviour-cloned policy."""
import sys
from pathlib import Path
sys.path.insert(0, "C:/Users/aha173/OneDrive - American University of Beirut/VIP - AGV - ND - Ahmad Assaad 1/agv_Unstructured_Labs/research/creeping/runners")
import run_continuous_eval as E
C = Path("C:/Users/aha173/agv-artifacts/continuous")
if __name__ == "__main__":
    for name, kw in [("teacher_stopgo_val", dict(teacher=True, cfg_overrides={"teacher_mode": "stopgo"})),
                     ("bc_stopgo_val", dict(model=C / "bc_stopgo/bc_policy.zip"))]:
        _, s = E.run(name, C / "eval", range(410000, 410050), workers=14, **kw)
        print(name, s["success_rate"], s["collided_rate"], s["timeout_rate"], flush=True)
