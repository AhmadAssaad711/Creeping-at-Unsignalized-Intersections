#!/usr/bin/env bash
# MDP section 10 (pre-registered 2026-11-26): creeping reward from scratch, 5 seeds, and term ablations K1-K4.
# 3 runs at a time; each run = training (retried if it crashes at start-up), then select_and_test.py. Launched at below-normal CPU priority (inherited by
# every child), so the running POMDP 3.23 queue keeps the CPU. HIGHWAY_ENV_FAST=1: behaviour-preserving simulator
# fast paths (verified bit-identical before launch).
set -u
V="C:/Users/aha173/.venvs/agv/Scripts/python.exe"
R="C:/Users/aha173/OneDrive - American University of Beirut/VIP - AGV - ND - Ahmad Assaad 1/agv_Unstructured_Labs/research/creeping"
A="C:/Users/aha173/agv-artifacts/continuous/ablations"
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$R/src;$R/runners" HIGHWAY_ENV_FAST=1
JOBS=3
declare -A ARGS=(
  [C4_scratch_baseR]="--lr-start 3e-4"
  [C5_scratch_creepR]="--cfg w_creep=1 --lr-start 3e-4"
  [K1_scratch_creepR_noBand]="--cfg w_creep=1 --cfg creep_band_bonus=0 --lr-start 3e-4"
  [K2_scratch_creepR_noFast]="--cfg w_creep=1 --cfg creep_fast_penalty=0 --lr-start 3e-4"
  [K3_scratch_creepR_noIdle]="--cfg w_creep=1 --cfg creep_idle_penalty=0 --lr-start 3e-4"
  [K4_scratch_creepR_noConflict]="--cfg w_creep=1 --cfg creep_conflict_bonus=0 --cfg creep_conflict_penalty=0 --lr-start 3e-4"
)
# primary pairs first, then the term ablations seed by seed
ORDER=(C5_scratch_creepR:1 C4_scratch_baseR:2 C5_scratch_creepR:2 C4_scratch_baseR:3 C5_scratch_creepR:3
       C4_scratch_baseR:4 C5_scratch_creepR:4)
for s in 0 1 2 3 4; do for k in K1_scratch_creepR_noBand K2_scratch_creepR_noFast K3_scratch_creepR_noIdle K4_scratch_creepR_noConflict; do
  ORDER+=("$k:$s"); done; done

run_one() {
  local name=$1 seed=$2 out="$A/${1}_seed$2"
  if [ -f "$out/selection/selected.json" ] && ls "$out"/selection/test_*_summary.json >/dev/null 2>&1; then
    echo "$(date '+%F %T') skip ${name}_seed$seed (tested)"; return; fi
  local try rc
  for try in 1 2 3; do
    [ -f "$out/final.zip" ] && break
    # a crash before the first validation row (seen: OLEAUT32 access violation at start-up) is retried from scratch
    [ -f "$out/validation.csv" ] && [ "$try" -gt 1 ] && break
    rm -rf "$out"; mkdir -p "$out"; echo "$(date '+%F %T') start ${name}_seed$seed (try $try)"
    (cd "$R/runners" && "$V" run_continuous_ppo.py --out "$out" --seed "$seed" --timesteps 500000 --n-envs 6 --n-steps 512 \
      --eval-every 50000 --eval-episodes 20 --eval-workers 3 ${ARGS[$name]} > "$A/${name}_seed$seed.log" 2>&1)
    rc=$?
    echo "$(date '+%F %T') trained ${name}_seed$seed rc=$rc"
    [ -f "$out/validation.csv" ] || sleep 30
  done
  if [ ! -f "$out/final.zip" ]; then echo "$(date '+%F %T') FAILED ${name}_seed$seed (no final.zip)"; return; fi
  (cd "$A" && "$V" select_and_test.py "${name}_seed$seed" --workers 3 > "$A/${name}_seed${seed}_select.log" 2>&1)
  echo "$(date '+%F %T') tested ${name}_seed$seed: $(grep '^TEST' "$A/${name}_seed${seed}_select.log" | tail -1 | cut -c1-160)"
}

for item in "${ORDER[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  run_one "${item%%:*}" "${item##*:}" &
  sleep 90
done
wait
echo "SCRATCH TERMS DONE"
