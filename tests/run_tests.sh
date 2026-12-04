#!/bin/bash
# =============================================================================
# run_tests.sh — Correctness test matrix (real runs, strict checking)
# CS-3006 PDC Project | Section D | ITZ16_D_16
#
# For every (graph, grid, executable/flag-set) combination this runs the BFS
# from several roots and requires the built-in validator to report FAIL=0 and
# PASS=<number of roots>. The validator checks the 5 Graph500 rules AND that
# every BFS depth equals the distance from an independent sequential BFS.
#
# Graphs:  G_toy (hand-checkable), 5-component graph + isolated vertices,
#          road-like 300x211 lattice (high diameter, |V| not a multiple of 256),
#          Kronecker R-MAT scale 14.
# Grids :  1x1 1x2 2x1 2x2 2x4 4x2 3x3 4x4 (square AND non-square)
# Usage :  bash tests/run_tests.sh [quick]
# =============================================================================
cd "$(dirname "$0")/.."
make -s all || exit 1
[ -f data/test/road_small.txt ] || python3 scripts/gen_test_graphs.py 300 211 road_small.txt >/dev/null

GRIDS="1x1 1x2 2x1 2x2 2x4 4x2 3x3 4x4"
[ "$1" == "quick" ] && GRIDS="1x1 2x2 2x4"
GRIDS=${TEST_GRIDS:-$GRIDS}      # override, e.g. TEST_GRIDS="1x1 1x2 2x2" on small CI runners
THREADS=${TEST_THREADS:-2}
VARIANTS=("p16_csr_mpi" "p16_base_mpi"
          "p16_base_mpi --bu-allreduce --csr --no-reorder --no-hublb"
          "p16_opt_hybrid --simd" "p16_opt_hybrid --nonblocking --chunks 3"
          "p16_opt_hybrid --adaptive" "p16_opt_hybrid --density-gate" "p16_opt_hybrid --dedup"
          "p16_opt_hybrid --sparse" "p16_opt_hybrid --all" "p16_opt_hybrid --all --reorder-plain"
          "p16_base_mpi --shuffle")
GRAPHS=("--graph data/test/g_toy.txt|12"
        "--graph data/test/multi_comp.txt|16"
        "--graph data/test/road_small.txt|8"
        "--scale 14|16")

pass=0; fail=0
echo "--- seq_bfs oracle ---"
./seq_bfs --mode toy | grep -q "ALL PASS" && { echo "  G_toy table check: PASS"; pass=$((pass+1)); } \
                                         || { echo "  G_toy table check: FAIL"; fail=$((fail+1)); }
for gspec in "${GRAPHS[@]}"; do
    garg=${gspec%|*}; nroots=${gspec#*|}
    echo "--- graph: $garg ---"
    for grid in $GRIDS; do
        R=${grid%x*}; C=${grid#*x}; NP=$((R*C))
        for v in "${VARIANTS[@]}"; do
            out=$(OMP_NUM_THREADS=$THREADS timeout 300 mpirun -n $NP ./$v --grid $grid $garg --roots $nroots 2>&1)
            res=$(echo "$out" | grep "Validate" | sed 's/ *Validate *: //')
            want="PASS=$nroots FAIL=0"
            # G_toy has 11 non-isolated vertices -> at most 11 roots
            [[ "$garg" == *g_toy* ]] && want="PASS=11 FAIL=0"
            if [ "$res" == "$want" ]; then pass=$((pass+1))
            else fail=$((fail+1)); echo "  FAIL grid=$grid $v -> '$res'"; echo "$out" | tail -5; fi
        done
    done
    echo "  done ($pass passed, $fail failed so far)"
done
echo "============================================================"
echo " TOTAL: $pass configurations passed, $fail failed"
echo "============================================================"
[ $fail -eq 0 ]
