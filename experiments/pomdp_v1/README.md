# POMDP v1 full study (corner occlusion, D vs E)

Everything needed to run the study on any machine with the shared Python environment. Design,
validation and pilot results: `research/creeping/reports/pomdp_v1_corner_occlusion.md`.

**Question.** Does an explicit belief over hidden traffic improve creep / wait / commit decisions?
**Main comparison.** D vs E: PPO fine-tunes of the same MDP checkpoint (C1 seed 1) under the same
occlusion and traffic. D receives visibility features (2 values); E receives the same plus the belief
grid (84 values). Nothing else differs.

## Contents

| file | role |
|---|---|
| `run_study.py` | driver: train, select + test, frozen controls, summary tables, plots |
| `inputs/c1_seed1_final.zip` | MDP checkpoint every run starts from (C1: creeping BC start, base + creeping reward, 300k PPO steps, seed 1; 91.2 / 2.8 / 6.0 % success / collision / timeout on the MDP test seeds) |
| `inputs/approach_model.npz`, `.json` | belief motion model and priors for approach o1, fitted on training seeds 400000-400199 (`runners/fit_approach_prior.py`) |
| `layout_sweep.py` | why layout L2 uses a 35 m sensor range (writes `layout_sweep.csv`, not versioned) |

SHA-256: `c1_seed1_final.zip` 3acbb1f5...58423, `approach_model.npz` 77a1b631...d504.

## Layouts

| layout | building | actor sensor range | o1 visible at the commitment pose | why |
|---|---|---|---|---|
| L1 | corner, setback 3 m | 60 m (as the MDP) | 48 m | pilot layout; creeping reveals o1 before commitment |
| L2 | corner, setback 3 m | **35 m** | 23 m | at commitment, traffic beyond the visible part can still reach the CZ while the ego crosses |

L2 reasoning (`layout_sweep.csv`):
- At the commitment pose the ego's sensor is at the edge of o1's lane. A building can therefore hide
  o1 there only if it stands on the road; every off-road setback gives the same visibility.
- The sensor range is what limits visibility at commitment.
- The frozen policy needs a median 3.4 s to clear the CZ after committing. A car at 8-9 m/s covers
  27-31 m in that time, more than the 23 m visible with a 35 m sensor.

`sensor_range` affects only the actor observation (detections, belief update, observed TTCs). The
reward, termination and simulator still use `perception_distance = 60 m`; the tests check that
rewards and trajectories are identical.

## Protocol (fixed in `run_study.py`)

- **Training** (per layout x arm x seed):
  - start from `inputs/c1_seed1_final.zip`;
  - 15,360 critic warm-up steps, then 100k PPO steps (6 envs x 512 steps, MDP PPO settings);
  - reward: base + creeping (`w_creep=1`);
  - training env seeds 400000 + 1000 x seed;
  - checkpoints every 25k steps, each validated on 20 episodes (seeds 410000-410019).
- **Selection**: top 3 checkpoints by validation (success, then collisions, then earlier) ->
  100-episode re-validation (410020-410119) -> best -> 250-episode test (201000-201049 +
  430000-430199, the MDP test seeds). Each policy is evaluated with its own observation.
- **Frozen controls** (C1 s1, no training), on the same test seeds:
  - A: MDP observation;
  - B: clear view, deployable features;
  - C: occluded, deployable features.

  B and C are run per layout.
- **Metrics**:
  - success / collision / timeout with Wilson 95% CIs;
  - time to arrive, creep-zone speed, stopped time, jerk;
  - commitment: time, speed and visible distance at the first step the ego cannot stop before the
    CZ at 6 m/s²;
  - whether the collision partner was detected at commitment;
  - belief Brier score in occluded cells against the constant base rate, plus a calibration table.
- **Primary analysis**: D vs E per layout, as arm means over seeds plus exact McNemar tests on
  paired test episodes (same seeds), per seed and pooled.

## Run it

```bash
# 1. environment: from the repository root (once per machine)
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. smoke test (about 5-10 min, tiny budgets, separate output folder)
cd research/creeping/experiments/pomdp_v1
python run_study.py all --quick --seeds 0 --out ../../../../../agv-artifacts/pomdp_study_smoke

# 3. full study: 2 layouts x 2 arms x 3 seeds = 12 trainings, then selection, controls, summary, plots
python run_study.py all --jobs 4 --workers 4
```

- `--jobs`: parallel trainings. Each uses 7 processes (6 environments + learner), so use about the
  number of physical cores / 2.
- `--workers`: evaluation processes.
- Steps can also be run one at a time:

  ```bash
  python run_study.py train --jobs 4
  python run_study.py select --workers 4
  python run_study.py controls --workers 4
  python run_study.py summarize
  python run_study.py plots
  ```

  Every step skips work that is already done, so an interrupted run can simply be restarted.
- To run L2 first: `--layouts L2`.
- To add seeds later: `--seeds 3 4`. Summarise with the full seed list.

Default output folder: `<folder containing the repository>/agv-artifacts/pomdp_study` (change with
`--out`):

```
runs/<layout>_<arm>_seed<k>/       training (checkpoints, validation.csv, meta.json) + selection/ (re-validation, test)
runs/<layout>_<arm>_seed<k>.log    training log
controls/                          A, B, C per layout
summary/per_run.csv                one row per tested policy
summary/arm_means.csv              mean / min / max over seeds per layout and arm
summary/paired_D_vs_E.csv          McNemar per seed and pooled; paired time-to-arrive difference
summary/scenes_*.png, calibration_*.png
study_config.json                  the exact settings used
```

To bring results back, copy `summary/`, `controls/*_summary.json` and `runs/*/selection/` (small). The
checkpoints are only needed for videos or further fine-tuning.

## Compute

On the development laptop (8 cores), the pilot (2 trainings of this size) took 3.3 h while 4 other
trainings were running. Selection and test of one run takes 550 episodes; each control takes 250.
On a free 8-core machine with `--jobs 4`, expect roughly one working day for the full study. This is
a rough estimate, not a measurement.

## Pilot (training seed 0, L1, pilot seeds 470000-470199)

| run | success % | collision % | timeout % |
|---|---|---|---|
| C frozen, occluded | 87.5 | 3.5 | 9.0 |
| D final | 92.5 | 3.5 | 4.0 |
| E final | 89.5 | 1.5 | 9.0 |

E has more timeouts than D (paired p = 0.021). The collision difference is not significant
(p = 0.22), and the 25k checkpoints show no difference. In L1 every collision partner was visible
at commitment, which motivates L2.
