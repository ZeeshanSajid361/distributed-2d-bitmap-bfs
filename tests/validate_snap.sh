#!/bin/bash
# validate_snap.sh — exact-answer validation on real SNAP graphs in data/snap/
# (download: see README §8). Every run: Graph500 rules + depth == plain BFS.
cd "$(dirname "$0")/.."
ROOTS=${1:-8}; pass=0; fail=0
for f in data/snap/*.txt; do
  n=$(basename $f)
  for spec in "0:1:seq_bfs --mode snap" "1:4:p16_base_mpi --grid 1x1" "4:2:p16_base_mpi --grid 2x2" \
              "1:4:p16_opt_hybrid --grid 1x1 --all" "4:2:p16_opt_hybrid --grid 2x2 --all" "8:1:p16_opt_hybrid --grid 2x4 --all" "4:2:p16_opt_hybrid --grid 2x2 --all --shuffle"; do
    np=${spec%%:*}; r=${spec#*:}; th=${r%%:*}; cmd=${r#*:}
    if [ $np == 0 ]; then out=$(./$cmd --graph $f --roots $ROOTS 2>&1)
    else out=$(OMP_NUM_THREADS=$th mpirun -n $np ./$cmd --graph $f --roots $ROOTS 2>&1); fi
    res=$(echo "$out" | grep -m1 Validate | sed 's/.*: //'); vm=$(echo "$out" | grep -m1 -oE "Vertices : [0-9]+  Edges: [0-9]+|V=[0-9]+ E=[0-9]+")
    [[ "$res" == "PASS=$ROOTS FAIL=0" ]] && { pass=$((pass+1)); s=OK; } || { fail=$((fail+1)); s=FAILED; }
    printf "%-7s %-26s %-40s %s  [%s]\n" $s "$n" "$cmd (np=$np,T=$th)" "$res" "$vm"
  done
done
echo " SNAP VALIDATION: $pass passed, $fail failed"; [ $fail -eq 0 ]
