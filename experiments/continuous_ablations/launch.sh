#!/usr/bin/env bash
# Reward / creeping ablations of the continuous formulation (dense 12 / 0.5 / 22 s, fixes8, no shield).
# Priority order (3 runs at a time): creeping-reward runs first, then their controls, then the
# paper-completeness reward ablations. Seeds 0 and 1 for every variant (training env seeds 400000 + 1000*seed).
set -u
V="C:/Users/aha173/.venvs/agv/Scripts/python.exe"
R="C:/Users/aha173/OneDrive - American University of Beirut/VIP - AGV - ND - Ahmad Assaad 1/agv_Unstructured_Labs/research/creeping"
C="C:/Users/aha173/agv-artifacts/continuous"; A="$C/ablations"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$R/src;$R/runners"
cd "$R/runners"
WARM="--critic-warmup-steps 15360"            # 5 PPO iterations of value-only training on the run's own reward
CREEP="--cfg w_creep=1"
# name | timesteps | args
declare -A T=( [C1_creepBC_creepR]=300000 [C3_stopgoBC_creepR]=300000 [C5_scratch_creepR]=500000
               [C2_stopgoBC_baseR]=300000 [C4_scratch_baseR]=500000 [C6_creepBC_creepR_noTTC]=300000
               [A1_noProgress]=300000 [A2_noTime]=300000 [A3_noComfort]=300000 [A4_terminalOnly]=300000
               [B1_collision25]=300000 [B2_collision100]=300000 )
declare -A ARGS=(
  [C1_creepBC_creepR]="--init $C/bc/bc_policy.zip $CREEP $WARM"
  [C3_stopgoBC_creepR]="--init $C/bc_stopgo/bc_policy.zip $CREEP $WARM"
  [C5_scratch_creepR]="$CREEP --lr-start 3e-4"
  [C2_stopgoBC_baseR]="--init $C/bc_stopgo/bc_policy.zip"
  [C4_scratch_baseR]="--lr-start 3e-4"
  [C6_creepBC_creepR_noTTC]="--init $C/bc/bc_policy.zip $CREEP --cfg creep_conflict_bonus=0 --cfg creep_conflict_penalty=0 $WARM"
  [A1_noProgress]="--init $C/bc/bc_policy.zip $CREEP --cfg w_progress=0 $WARM"
  [A2_noTime]="--init $C/bc/bc_policy.zip $CREEP --cfg w_time=0 $WARM"
  [A3_noComfort]="--init $C/bc/bc_policy.zip $CREEP --cfg w_accel=0 --cfg w_jerk=0 $WARM"
  [A4_terminalOnly]="--init $C/bc/bc_policy.zip --cfg w_progress=0 --cfg w_time=0 --cfg w_accel=0 --cfg w_jerk=0 $WARM"
  [B1_collision25]="--init $C/bc/bc_policy.zip $CREEP --cfg collision_penalty=25 $WARM"
  [B2_collision100]="--init $C/bc/bc_policy.zip $CREEP --cfg collision_penalty=100 $WARM"
)
ORDER=(C1_creepBC_creepR C3_stopgoBC_creepR C5_scratch_creepR C2_stopgoBC_baseR C4_scratch_baseR C6_creepBC_creepR_noTTC
       A1_noProgress A2_noTime A3_noComfort A4_terminalOnly B1_collision25 B2_collision100)

# 0. stop-or-go teacher BC (same collection seeds 420000-420299 and protocol as the creeping BC) + reference evals
if [ ! -f "$C/bc_stopgo/bc_policy.zip" ]; then
  "$V" run_continuous_bc.py --out "$C/bc_stopgo" --workers 14 --cfg teacher_mode=stopgo > "$A/bc_stopgo.log" 2>&1
  OMP_NUM_THREADS=1 "$V" "$A/eval_stopgo.py" > "$A/bc_stopgo_eval.log" 2>&1
fi

run_one() { local name=$1 seed=$2; local out="$A/${name}_seed$seed"
  [ -f "$out/final.zip" ] && return
  "$V" run_continuous_ppo.py --out "$out" --seed $seed --timesteps ${T[$name]} --n-envs 6 --n-steps 512 \
    --eval-every 50000 --eval-episodes 20 --eval-workers 3 ${ARGS[$name]} > "$A/${name}_seed$seed.log" 2>&1
}
running=0
for name in "${ORDER[@]}"; do for seed in 0 1; do
  run_one "$name" "$seed" &
  running=$((running + 1))
  if [ $running -ge 3 ]; then wait -n; running=$((running - 1)); fi
done; done
wait
echo "all ablations finished"
