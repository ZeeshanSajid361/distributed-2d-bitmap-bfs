#!/bin/bash
# =============================================================================
# validate_large.sh — correctness on LARGE graphs at many thread counts.
# Every run has validation ON: Graph500 rules + every BFS depth must equal the
# distance from an independent sequential BFS (exact same answer as plain BFS).
#   Part A: R-MAT scale 20 (1,048,576 V, 15.7 M E), 1x1 grid, OMP 1/2/4/8/16
#   Part B: R-MAT scale 20, grids 1x2 2x2 2x4 4x4 (16 cores), every variant
#   Part C: R-MAT scale 22 (4,194,304 V, ~64 M E), 1x1x16 and 2x2x4
#   (real SNAP graphs: tests/validate_snap.sh)
# Usage: bash tests/validate_large.sh [roots]
# =============================================================================
cd "$(dirname "$0")/.."
make -s all || exit 1
ROOTS=${1:-8}
pass=0; fail=0
check() {   # check <label> <np> <threads> <cmd...>
  local label=$1 np=$2 th=$3; shift 3
  local out res
  if [ "$np" == "0" ]; then out=$(OMP_NUM_THREADS=1 "$@" 2>&1)
  else out=$(OMP_NUM_THREADS=$th mpirun -n $np "$@" 2>&1); fi
  res=$(echo "$out" | grep -m1 "Validate" | sed 's/.*: //')
  if [[ "$res" == "PASS=$ROOTS FAIL=0" ]]; then pass=$((pass+1)); s=OK; else fail=$((fail+1)); s=FAILED; fi
  printf "%-7s %-48s %s\n" "$s" "$label" "$res"
  [ "$s" == FAILED ] && echo "$out" | tail -8
}
ALL=("p16_csr_mpi" "p16_base_mpi" "p16_base_mpi --bu-allreduce --csr --no-reorder" "p16_opt_hybrid --nonblocking" "p16_opt_hybrid --simd" "p16_opt_hybrid --sparse"
     "p16_opt_hybrid --adaptive" "p16_opt_hybrid --density-gate" "p16_opt_hybrid --dedup" "p16_opt_hybrid --all"
     "p16_opt_hybrid --all --reorder-plain" "p16_opt_hybrid --all --shuffle")

echo "=== A: scale 20, 1x1 grid, thread sweep ==="
check "seq_bfs scale20" 0 1 ./seq_bfs --mode rmat --scale 20 --roots $ROOTS
for T in 1 2 4 8 16; do
  check "p16_base_mpi 1x1 T=$T" 1 $T ./p16_base_mpi --grid 1x1 --scale 20 --roots $ROOTS
  check "p16_opt_hybrid --all 1x1 T=$T" 1 $T ./p16_opt_hybrid --grid 1x1 --scale 20 --roots $ROOTS --all
done
echo "=== B: scale 20, grid sweep, every variant ==="
for GT in "1x2:8" "2x2:4" "2x4:2" "4x4:1"; do
  g=${GT%:*}; T=${GT#*:}; NP=$(( ${g%x*} * ${g#*x} ))
  for v in "${ALL[@]}"; do check "$v $g T=$T" $NP $T ./$v --grid $g --scale 20 --roots $ROOTS; done
done
echo "=== C: scale 22 ==="
check "seq_bfs scale22" 0 1 ./seq_bfs --mode rmat --scale 22 --roots $ROOTS
check "p16_base_mpi 1x1 T=16 s22" 1 16 ./p16_base_mpi --grid 1x1 --scale 22 --roots $ROOTS
check "p16_opt_hybrid --all 1x1 T=16 s22" 1 16 ./p16_opt_hybrid --grid 1x1 --scale 22 --roots $ROOTS --all
check "p16_base_mpi 2x2 T=4 s22" 4 4 ./p16_base_mpi --grid 2x2 --scale 22 --roots $ROOTS
check "p16_opt_hybrid --all 2x2 T=4 s22" 4 4 ./p16_opt_hybrid --grid 2x2 --scale 22 --roots $ROOTS --all
echo "============================================================"
echo " LARGE VALIDATION: $pass passed, $fail failed"
[ $fail -eq 0 ]
