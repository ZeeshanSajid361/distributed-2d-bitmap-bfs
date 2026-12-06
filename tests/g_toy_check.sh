#!/bin/bash
# =============================================================================
# g_toy_check.sh — Hand-verifiable G_toy test for ALL executables
# CS-3006 PDC Project | Section D | ITZ16_D_16
# G_toy (data/test/g_toy.txt): 12 vertices, 18 edges, components
# {0..8}, {9,10} and isolated vertex 11. Expected levels from root 0:
#   L0 {0}  L1 {1,2,3,4}  L2 {5,6,7}  L3 {8}  unreached {9,10,11}
# Every distributed run is checked by the validator (Graph500 rules + exact
# depth equality with the sequential BFS) on all 11 non-isolated roots.
# =============================================================================
cd "$(dirname "$0")/.."
make -s all || exit 1
./seq_bfs --help >/dev/null || exit 1
echo "--- [1] seq_bfs: printed levels/parents for roots 0, 8, 9 ---"
./seq_bfs --mode toy --verbose || exit 1
for v in "p16_csr_mpi" "p16_base_mpi" "p16_opt_hybrid --all"; do
  for grid in 1x1 2x2 2x4; do
    R=${grid%x*}; C=${grid#*x}
    printf "%-26s grid %-4s : " "$v" "$grid"
    OMP_NUM_THREADS=2 mpirun -n $((R*C)) ./$v --grid $grid --graph data/test/g_toy.txt --roots 12 | grep Validate
  done
done
