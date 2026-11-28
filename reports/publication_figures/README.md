# Publication figures

Each figure has its scripts in `scripts/`. Large data stays in `~/agv-artifacts/` (paths below).

| figure | what it shows | data | scripts |
|---|---|---|---|
| `fig_mdp_speed_profiles_mean.png` | MDP policies on one plot: mean speed (thick line) +- 1 SD (band) against position relative to the stop line and against time. C5 s0 (scratch + creeping reward), C4 s0 / s1 (scratch + base reward: rush / freeze), C1 s1 (creeping BC + creeping reward), C2 s0 (stop-or-go BC + base reward). 50 test seeds 201000-201049, selected checkpoints. | `agv-artifacts/continuous/profiles_mdp/profiles.csv` | `mdp_speed_rollouts.py`, then `plot_mdp_speed_profiles_mean.py` |
| `fig_mdp_speed_profiles_episodes.png` | The same 5 policies, one panel each, every episode drawn and coloured by outcome (x = impact). | same | `plot_mdp_speed_profiles_episodes.py` |
| `fig_occlusion_speed_profiles.png` | No building vs realistic occlusion (mutual line of sight + 1.5 s NPC reaction), same 50 seeds 580000-580049. Mean speed +- 1 SD against position relative to the conflict-zone entry, with the mean commitment point. MDP-trained C5 s0, C1 s1, C4 s0 (left) vs POMDP-trained FS_creep s0/s1, FS_base s0 (right; trained under the old occlusion, p_detect 0.7). | `agv-artifacts/pomdp_v2/info_profiles/profiles.csv` | `occlusion_speed_rollouts.py`, then `plot_occlusion_speed_profiles.py` (drops route-position glitch steps, see pomdp_v2 report) |
| `fig_mdp_terms_speed_profiles.png` | The creeping-term table as speed profiles (MDP, scratch, section 10): one panel per arm (no creeping terms C4, full creeping reward C5, minus band / too-fast / needless-stop / TTC conflict K1-K4), one line per training seed (mean +- 1 SD over 50 test seeds 201000-201049), coloured by the pre-registered seed mode. Creep band and creep zone shaded. Arms fill in as the queue tests them; rerun both scripts. | `agv-artifacts/continuous/profiles_terms/<run>.csv` | `mdp_terms_rollouts.py` (skips runs already rolled out), then `plot_mdp_terms_profiles.py` |

Notes
- The first rollout (2026-11-26) recorded the distance travelled inside the intersection as 0, because the
  ego position array was aliased. The plot scripts rebuild it by integrating speed (0.2 s steps). The
  rollout script is fixed for reruns, and the rebuild is then skipped.
- One training seed per policy; the means mix successes, collisions and timeouts. On the time axis a
  point is drawn only while at least 25 of 50 episodes are running.
