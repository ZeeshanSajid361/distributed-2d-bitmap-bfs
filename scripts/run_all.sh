#!/bin/bash
# =============================================================================
# run_all.sh — Full benchmark suite for all 4 variants across all 8 graphs
# CS-3006 PDC Project | Section D | ITZ16_D_16
# Usage: bash scripts/run_all.sh
# =============================================================================

set -e
cd "$(dirname "$0")/.."

RESULTS_DIR="results"
mkdir -p "$RESULTS_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG="$RESULTS_DIR/bench_${TIMESTAMP}.log"

echo "======================================================" | tee -a "$LOG"
echo " PDC Final Benchmark — $(date)"                        | tee -a "$LOG"
echo " CPU: $(grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs)" | tee -a "$LOG"
echo " Cores: $(nproc) logical"                              | tee -a "$LOG"
echo "======================================================" | tee -a "$LOG"

# ---- Kronecker R-MAT graphs ----
for SCALE in 16 18 20; do
    echo "" | tee -a "$LOG"
    echo "--- Kronecker Scale=$SCALE ---" | tee -a "$LOG"

    # Sequential baseline
    echo "[seq_bfs]" | tee -a "$LOG"
    ./seq_bfs --mode rmat --scale $SCALE --roots 32 --no-validate 2>&1 | tee -a "$LOG"

    # 2-D MPI variants (2x2 grid, 7 OMP threads each)
    for GRID in "1x1" "2x2" "4x4"; do
        R=$(echo $GRID | cut -dx -f1)
        C=$(echo $GRID | cut -dx -f2)
        NP=$((R * C))
        THREADS=$((28 / NP))
        THREADS=$((THREADS < 1 ? 1 : THREADS))

        echo "" | tee -a "$LOG"
        echo "[p16_csr_mpi Grid=${GRID}]" | tee -a "$LOG"
        OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_csr_mpi \
            --grid $GRID --scale $SCALE --roots 32 --no-validate 2>&1 | tee -a "$LOG"

        echo "[p16_base_mpi Grid=${GRID}]" | tee -a "$LOG"
        OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_base_mpi \
            --grid $GRID --scale $SCALE --roots 32 --no-validate 2>&1 | tee -a "$LOG"

        echo "[p16_opt_hybrid Grid=${GRID} --all]" | tee -a "$LOG"
        OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
            --grid $GRID --scale $SCALE --roots 32 --all --no-validate 2>&1 | tee -a "$LOG"
    done
done

# ---- SNAP real-world graphs (if downloaded) ----
for SNAP_GRAPH in "roadNet-PA.txt" "roadNet-CA.txt" "com-amazon.ungraph.txt"; do
    FPATH="graphs/snap/$SNAP_GRAPH"
    if [ -f "$FPATH" ]; then
        echo "" | tee -a "$LOG"
        echo "--- SNAP: $SNAP_GRAPH ---" | tee -a "$LOG"

        ./seq_bfs --mode snap --graph "$FPATH" --roots 32 --no-validate 2>&1 | tee -a "$LOG"

        for GRID in "1x1" "2x2"; do
            R=$(echo $GRID | cut -dx -f1)
            C=$(echo $GRID | cut -dx -f2)
            NP=$((R*C))
            THREADS=$((28 / NP))

            OMP_NUM_THREADS=$THREADS mpirun -n $NP ./p16_opt_hybrid \
                --grid $GRID --graph "$FPATH" --roots 32 --all --no-validate 2>&1 | tee -a "$LOG"
        done
    else
        echo "[SKIP] $FPATH not found — download from https://snap.stanford.edu/data/" | tee -a "$LOG"
    fi
done

echo "" | tee -a "$LOG"
echo "======================================================" | tee -a "$LOG"
echo " Benchmark complete. Results: $LOG"                    | tee -a "$LOG"
echo "======================================================" | tee -a "$LOG"

