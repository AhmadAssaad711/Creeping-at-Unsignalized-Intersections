# Publication figures

Each figure has its scripts in `scripts/`. Large data stays in `~/agv-artifacts/` (paths below).

| figure | what it shows | data | scripts |
|---|---|---|---|
| `fig_mdp_speed_profiles_mean.png` | MDP policies on one plot: mean speed (thick line) +- 1 SD (band) against position relative to the stop line and against time. C5 s0 (scratch + creeping reward), C4 s0 / s1 (scratch + base reward: rush / freeze), C1 s1 (creeping BC + creeping reward), C2 s0 (stop-or-go BC + base reward). 50 test seeds 201000-201049, selected checkpoints. | `agv-artifacts/continuous/profiles_mdp/profiles.csv` | `mdp_speed_rollouts.py`, then `plot_mdp_speed_profiles_mean.py` |
| `fig_mdp_speed_profiles_episodes.png` | The same 5 policies, one panel each, every episode drawn and coloured by outcome (x = impact). | same | `plot_mdp_speed_profiles_episodes.py` |

Notes
- The first rollout (2026-11-26) recorded the distance travelled inside the intersection as 0, because the
  ego position array was aliased. The plot scripts rebuild it by integrating speed (0.2 s steps). The
  rollout script is fixed for reruns, and the rebuild is then skipped.
- One training seed per policy; the means mix successes, collisions and timeouts. On the time axis a
  point is drawn only while at least 25 of 50 episodes are running.
