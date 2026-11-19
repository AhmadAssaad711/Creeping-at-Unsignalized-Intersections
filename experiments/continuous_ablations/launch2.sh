#!/usr/bin/env bash
# Queue v2 (replaces launch.sh's loop from 2026-11-18 15:20; runs it had started keep running).
# Adds C1/C3 without the critic warm-up right after the creeping runs, then the remaining ablations.
# Keeps 3 trainings at a time; a training counts as running if its dir exists, has no final.zip and its log
# changed in the last 15 min. Finished runs get select_and_test.py (one at a time).
set -u
V="C:/Users/aha173/.venvs/agv/Scripts/python.exe"
R="C:/Users/aha173/OneDrive - American University of Beirut/VIP - AGV - ND - Ahmad Assaad 1/agv_Unstructured_Labs/research/creeping"
C="C:/Users/aha173/agv-artifacts/continuous"; A="$C/ablations"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$R/src;$R/runners"
WARM="--critic-warmup-steps 15360"; CREEP="--cfg w_creep=1"
declare -A T=( [C1_creepBC_creepR_noWarm]=300000 [C3_stopgoBC_creepR_noWarm]=300000
               [C2_stopgoBC_baseR]=300000 [C4_scratch_baseR]=500000 [C6_creepBC_creepR_noTTC]=300000
               [A1_noProgress]=300000 [A2_noTime]=300000 [A3_noComfort]=300000 [A4_terminalOnly]=300000
               [B1_collision25]=300000 [B2_collision100]=300000 )
declare -A ARGS=(
  [C1_creepBC_creepR_noWarm]="--init $C/bc/bc_policy.zip $CREEP"
  [C3_stopgoBC_creepR_noWarm]="--init $C/bc_stopgo/bc_policy.zip $CREEP"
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
ORDER=(C1_creepBC_creepR_noWarm C3_stopgoBC_creepR_noWarm C2_stopgoBC_baseR C4_scratch_baseR C6_creepBC_creepR_noTTC
       A1_noProgress A2_noTime A3_noComfort A4_terminalOnly B1_collision25 B2_collision100)
PENDING=(); for n in "${ORDER[@]}"; do for s in 0 1; do PENDING+=("${n}_seed$s"); done; done
declare -A NAMEOF; for n in "${ORDER[@]}"; do for s in 0 1; do NAMEOF[${n}_seed$s]="$n $s"; done; done

n_running() { local c=0 d; for d in "$A"/*_seed[0-9]/; do d=${d%/}
  [ -f "$d/final.zip" ] && continue; [ -n "$(find "$d.log" -mmin -15 2>/dev/null)" ] && c=$((c + 1)); done; echo $c; }
select_pid=""
next_select() { local d r; for d in "$A"/*_seed[0-9]/; do d=${d%/}; r=$(basename "$d")
  [ -f "$d/final.zip" ] && [ ! -f "$A/${r}_select.log" ] && { echo "$r"; return; }; done; }

i=0
while :; do
  if [ -z "$select_pid" ] || ! kill -0 "$select_pid" 2>/dev/null; then
    r=$(next_select); if [ -n "$r" ]; then
      (cd "$A" && OMP_NUM_THREADS=1 "$V" select_and_test.py "$r" --workers 4 > "$A/${r}_select.log" 2>&1) & select_pid=$!
      echo "$(date +%T) select+test $r"; fi; fi
  while [ $i -lt ${#PENDING[@]} ] && [ -d "$A/${PENDING[$i]}" ]; do i=$((i + 1)); done   # started elsewhere
  if [ $i -lt ${#PENDING[@]} ] && [ "$(n_running)" -lt 3 ]; then
    read name seed <<< "${NAMEOF[${PENDING[$i]}]}"; out="$A/${name}_seed$seed"; mkdir -p "$out"
    (cd "$R/runners" && "$V" run_continuous_ppo.py --out "$out" --seed $seed --timesteps ${T[$name]} --n-envs 6 --n-steps 512 \
      --eval-every 50000 --eval-episodes 20 --eval-workers 3 ${ARGS[$name]} > "$A/${name}_seed$seed.log" 2>&1) &
    echo "$(date +%T) start ${name}_seed$seed"; i=$((i + 1)); sleep 120; continue
  fi
  [ $i -ge ${#PENDING[@]} ] && [ "$(n_running)" -eq 0 ] && [ -z "$(next_select)" ] && ! kill -0 "${select_pid:-0}" 2>/dev/null && break
  sleep 60
done
echo "queue v2 finished"
