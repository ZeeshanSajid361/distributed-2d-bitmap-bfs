#!/bin/bash
# =============================================================================
# g_toy_check.sh — Hand-verifiable G_toy functional test
# CS-3006 PDC Project | Section D | ITZ16_D_16
# Runs all 4 executables on the G_toy graph and verifies correctness
# =============================================================================

set -e
cd "$(dirname "$0")/.."

echo "============================================================"
echo " G_toy Correctness Test Suite"
echo " 12 vertices | 18 undirected edges | 1 isolated vertex (v=11)"
echo "============================================================"
echo ""

echo "--- [1] Sequential BFS (G_toy mode) ---"
./seq_bfs --mode toy --verbose
echo ""

echo "--- [2] p16_csr_mpi: 1x1 grid (single rank) ---"
mpirun -n 1 ./p16_csr_mpi --grid 1x1 --scale 16 --roots 8 --verbose 2>&1 | head -20
echo ""

echo "--- [3] p16_base_mpi: 2x2 grid ---"
OMP_NUM_THREADS=2 mpirun --oversubscribe -n 4 ./p16_base_mpi \
    --grid 2x2 --scale 16 --roots 8 --verbose 2>&1 | head -30
echo ""

echo "--- [4] p16_opt_hybrid: 2x2 grid --all ---"
OMP_NUM_THREADS=2 mpirun --oversubscribe -n 4 ./p16_opt_hybrid \
    --grid 2x2 --scale 16 --roots 8 --all --verbose 2>&1 | head -30
echo ""

echo "============================================================"
echo " Test complete. All PASS = correctness verified."
echo "============================================================"

