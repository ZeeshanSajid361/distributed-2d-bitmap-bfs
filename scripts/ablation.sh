#!/bin/bash
# =============================================================================
# ablation.sh — Ablation study: test each extension independently
# CS-3006 PDC Project | Section D | ITZ16_D_16
# =============================================================================

set -e
cd "$(dirname "$0")/.."

SCALE=18
GRID="2x2"
NP=4
THREADS=7
ROOTS=32

echo "=== Ablation Study: Scale=$SCALE Grid=$GRID Threads=$THREADS ==="
echo ""

echo "--- [1] Baseline (no extensions) ---"
OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
    --grid $GRID --scale $SCALE --roots $ROOTS --no-validate

echo ""
echo "--- [2] +nonblocking only ---"
OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
    --grid $GRID --scale $SCALE --roots $ROOTS --nonblocking --no-validate

echo ""
echo "--- [3] +simd only ---"
OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
    --grid $GRID --scale $SCALE --roots $ROOTS --simd --no-validate

echo ""
echo "--- [4] +adaptive only ---"
OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
    --grid $GRID --scale $SCALE --roots $ROOTS --adaptive --no-validate

echo ""
echo "--- [5] +density-gate only ---"
OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
    --grid $GRID --scale $SCALE --roots $ROOTS --density-gate --no-validate

echo ""
echo "--- [6] All extensions ---"
OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
    --grid $GRID --scale $SCALE --roots $ROOTS --all --no-validate

echo ""
echo "=== Ablation on road network (if available) ==="
ROAD="graphs/snap/roadNet-CA.txt"
if [ -f "$ROAD" ]; then
    echo "--- Adaptive vs Static on roadNet-CA ---"
    echo "[Static Beamer]"
    OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
        --grid $GRID --graph "$ROAD" --roots 16 --no-validate
    echo "[Adaptive Controller]"
    OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
        --grid $GRID --graph "$ROAD" --roots 16 --adaptive --no-validate
fi

echo ""
echo "=== Ablation complete ==="

