# Continuous MDP ablation queue (provenance copy)

Exact copies of the scripts that run the continuous left-turn ablations on the development laptop
(`C:/Users/aha173/agv-artifacts/continuous/`). Kept here as a record of how each run was made. Their
paths are absolute paths on that laptop: edit the variables at the top before running them elsewhere.
Design and results: `research/creeping/reports/continuous_left_turn_methods_and_results.md`, section 6.

| file | role |
|---|---|
| `launch.sh` | queue v1: C1, C3, C5 (2 seeds each) |
| `launch2.sh` | queue v2: everything else in the table below, 2 seeds each (300k PPO steps; 500k from scratch), up to 3 trainings at a time. It starts selection + test automatically when any run finishes. |
| `start_noWarm_s0.sh` | C1 without critic warm-up, seed 0, started outside the queue |
| `select_and_test.py` | top 3 checkpoints by 20-episode validation -> 100-episode re-validation (410020-410119) -> 250-episode test (201000-201049 + 430000-430199). It waits for the final validation row (fixed 2026-11-19: before the fix, tags were read as floats when selection started early). |
| `dense_eval.py` | denser-traffic check (teacher vs C1 seed 1), seeds 440000-440099 |
| `eval_stopgo.py` | evaluation of the stop-or-go teacher / BC control |

Queue (start x reward x warm-up):

| run | start | reward | warm-up |
|---|---|---|---|
| C1 | creeping BC | base + creep | yes |
| C1_noWarm | creeping BC | base + creep | no |
| C2 | stop-or-go BC | base | – |
| C3 | stop-or-go BC | base + creep | yes |
| C3_noWarm | stop-or-go BC | base + creep | no |
| C4 | scratch | base | – |
| C5 | scratch | base + creep | – |
| C6 | creeping BC | creep without the TTC conflict term | yes |
| A1-A4 | creeping BC | creep minus progress / time / comfort; terminal-only | yes |
| B1-B2 | creeping BC | creep with collision penalty 25 / 100 | yes |

Inputs the queue needs: `inputs/bc/bc_policy.zip` (creeping BC) and `inputs/bc_stopgo/bc_policy.zip`
(stop-or-go BC), with their `bc_meta.json`. Both were produced by `runners/run_continuous_bc.py` from 300
teacher episodes (seeds 420000-420299). The BC datasets (about 5 MB each) stay on the laptop.
