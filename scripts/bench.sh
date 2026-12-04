#!/bin/bash
# =============================================================================
# bench.sh — every performance number in the report comes from this script.
# CS-3006 PDC Project | Section D | ITZ16_D_16
#
#   E1 thread scaling   1x1 grid, OMP 1..16, seq / base / opt --all  -> S(P), E(P)
#   E2 rank scaling     16 cores split as RxC ranks x T threads (csr/base/opt)
#   E3 strong scaling   P = 1,2,4,8,16 MPI ranks x 1 thread            -> S(P), E(P)
#   E4 weak scaling     2^17 vertices per rank: scale 17+log2(P), P = 1..16
#   E5 ablation         2x2 x 4: base switches off, each extension on, all on
#   E6 graph suite      the 8 proposal graphs: seq / base / opt --all, 2x2 x 4
#   E7 memory audit     4x4 grid (proposal Table 6): Bitmap-CSR vs CSR index,
#                       DST/SRC(Orig) overhead, reorder on/off
#   E8 phase breakdown  --profile: compute / overlapped / exposed comm / wait
#   E9 overlap          blocking vs non-blocking ring, shared memory vs forced
#                       network (TCP loopback) transport
#   E10 shuffle         random vertex permutation of real graphs before
#                       partitioning (load balance of contiguous 2-D blocks)
#
# E5 and E9 compare small differences: they run REPS (default 3) interleaved
# repetitions; make_plots.py / build_slides.py report the median of them.
# Usage:  bash scripts/bench.sh [E1 E2 ...]      (default: all)
#         SCALE=20 ROOTS=32 bash scripts/bench.sh E5
# Output: results/final/E*.csv (one row per run) + results/final/logs/*.log
# Timed region = BFS only (Graph500 kernel 2); --no-validate (correctness is
# covered by tests/). Each row = median / mean / harmonic-mean TEPS over ROOTS
# shared, seeded, non-isolated roots.
# =============================================================================
cd "$(dirname "$0")/.."
SCALE=${SCALE:-20}; ROOTS=${ROOTS:-32}; REPS=${REPS:-3}
OUT=results/final; LOG=$OUT/logs; mkdir -p $LOG
make -s all || exit 1
EXPS=${*:-E1 E2 E3 E4 E5 E6 E7 E8 E9 E10}
HDR="experiment,variant,grid,threads,graph,median_s,mean_s,harm_teps,comp_ms,ovl_ms,comm_ms,wait_ms,mem_mib,index_mib,csr_index_mib,orig_mib,levels"
{
  echo "date: $(date -Is)"; lscpu | grep -E "Model name|^CPU\(s\)|Core|Thread|L3"
  free -g | head -2; g++ --version | head -1; mpirun --version | head -2
} > $OUT/system.txt

# run <exp> <variant> <np> <threads> <graph-label> <cmd...>   (np=0: no mpirun)
run() {
  local ex=$1 tag=$2 np=$3 th=$4 gl=$5; shift 5
  local log=$LOG/${ex}_${tag}_${gl}${REP:+_r$REP}.log
  if [ "$np" == "0" ]; then OMP_NUM_THREADS=1 "$@" > $log 2>&1
  else OMP_NUM_THREADS=$th mpirun -n $np "$@" > $log 2>&1; fi
  local med mean teps ph mem idx lv grid
  med=$(grep -m1 "Median time" $log | awk '{print $(NF-1)}')
  mean=$(grep -m1 "Mean time" $log | awk '{print $(NF-1)}')
  teps=$(grep -m1 "Harm. TEPS" $log | awk '{print $NF}')
  # "Phases : comp A ms  overlap B ms  exposed comm C ms  wait D ms"
  ph=$(grep -m1 "Phases" $log | sed -E 's/.*comp ([0-9.]+) ms +overlap ([0-9.]+) ms +exposed comm ([0-9.]+) ms +wait ([0-9.]+) ms.*/\1,\2,\3,\4/')
  [[ "$ph" == *Phases* || -z "$ph" ]] && ph=",,,"
  # "Mem/rank : M MiB max = index I + cols C + orig-IDs O + bitmaps B"
  mem=$(grep -m1 "Mem/rank" $log | sed -E 's/.*: ([0-9.]+) MiB.*orig-IDs ([0-9.]+).*/\1 \2/')
  local memv=${mem% *} origv=${mem#* }
  [ -z "$mem" ] && { memv=""; origv=""; }
  # "Index sum : I MiB (CSR would need J MiB)"
  idx=$(grep -m1 "Index sum" $log | sed -E 's/.*: ([0-9.]+) MiB \(CSR would need ([0-9.]+) MiB.*/\1,\2/')
  [ -z "$idx" ] && idx=","
  lv=$(grep -m1 "Levels" $log | sed -E 's/.*TD=([0-9]+) BU=([0-9]+) sparse=([0-9]+).*/TD\1|BU\2|SP\3/')
  grid=$(echo "$@" | grep -o -- "--grid [0-9x]*" | awk '{print $2}')
  [ -z "$med" ] && echo "  !! $ex $tag $gl produced no result, see $log" >&2
  echo "$ex,$tag,${grid:-seq},$th,$gl,$med,$mean,$teps,$ph,$memv,$idx,$origv,$lv" | tee -a $OUT/$ex.csv
}
start() { echo "$HDR" > $OUT/$1.csv; echo "=== $1: $2 ==="; }
want() { [[ " $EXPS " == *" $1 "* ]]; }

RMAT="--scale $SCALE"; GL="rmat$SCALE"
BASE=./p16_base_mpi; OPT=./p16_opt_hybrid

if want E1; then start E1 "thread scaling, 1x1 grid"
  run E1 seq 0 1 $GL ./seq_bfs --mode rmat $RMAT --roots $ROOTS --no-validate
  for T in 1 2 4 8 16; do
    run E1 base_t$T 1 $T $GL $BASE --grid 1x1 $RMAT --roots $ROOTS --no-validate
    run E1 opt_t$T  1 $T $GL $OPT  --grid 1x1 $RMAT --roots $ROOTS --all --no-validate
  done
fi

if want E2; then start E2 "16 cores as R x C ranks x T threads"
  for GT in "1x1:16" "1x2:8" "2x1:8" "2x2:4" "2x4:2" "4x2:2" "4x4:1"; do
    g=${GT%:*}; T=${GT#*:}; NP=$(( ${g%x*} * ${g#*x} ))
    run E2 csr_$g  $NP 1  $GL ./p16_csr_mpi --grid $g $RMAT --roots $ROOTS --no-validate
    run E2 base_$g $NP $T $GL $BASE --grid $g $RMAT --roots $ROOTS --no-validate
    run E2 opt_$g  $NP $T $GL $OPT  --grid $g $RMAT --roots $ROOTS --all --no-validate
  done
fi

if want E3; then start E3 "strong scaling over MPI ranks (1 thread each)"
  run E3 seq 0 1 $GL ./seq_bfs --mode rmat $RMAT --roots $ROOTS --no-validate
  for g in 1x1 1x2 2x2 2x4 4x4; do NP=$(( ${g%x*} * ${g#*x} ))
    run E3 base_p$NP $NP 1 $GL $BASE --grid $g $RMAT --roots $ROOTS --no-validate
    run E3 opt_p$NP  $NP 1 $GL $OPT  --grid $g $RMAT --roots $ROOTS --all --no-validate
  done
fi

if want E4; then start E4 "weak scaling, 2^17 vertices per rank"
  s=17
  for g in 1x1 1x2 2x2 2x4 4x4; do NP=$(( ${g%x*} * ${g#*x} ))
    run E4 base_p$NP $NP 1 rmat$s $BASE --grid $g --scale $s --roots $ROOTS --no-validate
    run E4 opt_p$NP  $NP 1 rmat$s $OPT  --grid $g --scale $s --roots $ROOTS --all --no-validate
    s=$((s+1))
  done
fi

if want E5; then start E5 "ablation, 2x2 x 4 threads, $REPS interleaved repetitions"
  for REP in $(seq $REPS); do
  for V in "base|$BASE" "base_no-reorder|$BASE --no-reorder" "base_reorder-plain|$BASE --reorder-plain" "base_no-hublb|$BASE --no-hublb" \
           "base_bu-allreduce|$BASE --bu-allreduce" "base_csr|$BASE --csr" \
           "nonblocking|$OPT --nonblocking" "simd|$OPT --simd" "adaptive|$OPT --adaptive" \
           "density-gate|$OPT --density-gate" "dedup|$OPT --dedup" "sparse|$OPT --sparse" \
           "all|$OPT --all" "all_no-reorder|$OPT --all --no-reorder"; do
    tag=${V%%|*}; cmd=${V#*|}
    run E5 $tag 4 4 $GL $cmd --grid 2x2 $RMAT --roots $ROOTS --no-validate
  done; done; unset REP
fi

# graph suite: label|args (SNAP files are skipped when not downloaded)
SUITE=("rmat16|--scale 16" "rmat18|--scale 18" "rmat20|--scale 20"
       "amazon|--graph data/snap/com-amazon.ungraph.txt" "webgoogle|--graph data/snap/web-Google.txt"
       "livejournal|--graph data/snap/com-lj.ungraph.txt" "roadPA|--graph data/snap/roadNet-PA.txt"
       "roadCA|--graph data/snap/roadNet-CA.txt")
have() { [[ "$1" != --graph* ]] || [ -f "${1#--graph }" ]; }

if want E6; then start E6 "8-graph suite, 2x2 x 4 threads"
  for S in "${SUITE[@]}"; do gl=${S%%|*}; ga=${S#*|}; have "$ga" || { echo "  (skip $gl: not downloaded)"; continue; }
    if [[ "$ga" == --scale* ]]; then run E6 seq 0 1 $gl ./seq_bfs --mode rmat $ga --roots $ROOTS --no-validate
    else run E6 seq 0 1 $gl ./seq_bfs --mode snap $ga --roots $ROOTS --no-validate; fi
    run E6 base 4 4 $gl $BASE --grid 2x2 $ga --roots $ROOTS --no-validate
    run E6 opt_all 4 4 $gl $OPT --grid 2x2 $ga --roots $ROOTS --all --no-validate
    run E6 opt_all_1x1 1 16 $gl $OPT --grid 1x1 $ga --roots $ROOTS --all --no-validate
  done
fi

if want E7; then start E7 "memory audit, 4x4 grid"
  for S in "${SUITE[@]}"; do gl=${S%%|*}; ga=${S#*|}; have "$ga" || continue
    run E7 bcsr      16 1 $gl $BASE --grid 4x4 $ga --roots 4 --no-validate
    run E7 csr       16 1 $gl $BASE --grid 4x4 $ga --roots 4 --no-validate --csr
    run E7 gate      16 1 $gl $OPT  --grid 4x4 $ga --roots 4 --no-validate --density-gate
    run E7 noreorder 16 1 $gl $BASE --grid 4x4 $ga --roots 4 --no-validate --no-reorder
  done
fi

if want E8; then start E8 "phase breakdown (--profile)"
  for S in "rmat20|--scale 20" "livejournal|--graph data/snap/com-lj.ungraph.txt" "roadCA|--graph data/snap/roadNet-CA.txt"; do
    gl=${S%%|*}; ga=${S#*|}; have "$ga" || continue
    for GT in "2x2:4" "4x4:1"; do g=${GT%:*}; T=${GT#*:}; NP=$(( ${g%x*} * ${g#*x} ))
      run E8 base_$g    $NP $T $gl $BASE --grid $g $ga --roots $ROOTS --no-validate --profile
      run E8 opt_all_$g $NP $T $gl $OPT  --grid $g $ga --roots $ROOTS --no-validate --profile --all
    done
  done
fi

if want E9; then start E9 "communication overlap: shared memory vs TCP loopback, $REPS repetitions"
  for REP in $(seq $REPS); do
  # MPIR_CVAR_NOLOCAL=1 makes MPICH skip its shared-memory path, so every
  # message goes through UCX restricted to TCP (UCX_TLS=tcp): real latency
  # and bandwidth limits, i.e. something for the non-blocking ring to hide.
  for TR in shm net; do
    for g in 1x4 2x2 4x4; do NP=$(( ${g%x*} * ${g#*x} )); T=$((16 / NP))
      for V in "blocking|" "nonblocking|--nonblocking" "nonblocking_k8|--nonblocking --chunks 8"; do
        tag=${V%%|*}; fl=${V#*|}
        if [ $TR == net ]; then
          MPIR_CVAR_NOLOCAL=1 UCX_TLS=tcp,self UCX_NET_DEVICES=lo \
            run E9 ${tag}_${TR}_$g $NP $T $GL $OPT --grid $g $RMAT --roots $ROOTS --no-validate --profile --simd --dedup --adaptive $fl
        else
          run E9 ${tag}_${TR}_$g $NP $T $GL $OPT --grid $g $RMAT --roots $ROOTS --no-validate --profile --simd --dedup --adaptive $fl
        fi
      done
    done
  done
  done; unset REP
fi

if want E10; then start E10 "random vertex permutation (--shuffle) of real graphs, --profile"
  for S in "livejournal|--graph data/snap/com-lj.ungraph.txt" "webgoogle|--graph data/snap/web-Google.txt" \
           "amazon|--graph data/snap/com-amazon.ungraph.txt" "roadCA|--graph data/snap/roadNet-CA.txt" "rmat20|--scale 20"; do
    gl=${S%%|*}; ga=${S#*|}; have "$ga" || continue
    for GT in "2x2:4" "4x4:1"; do g=${GT%:*}; T=${GT#*:}; NP=$(( ${g%x*} * ${g#*x} ))
      for V in "base|$BASE" "base_shuffle|$BASE --shuffle" "opt_all|$OPT --all" "opt_all_shuffle|$OPT --all --shuffle"; do
        tag=${V%%|*}; cmd=${V#*|}
        run E10 ${tag}_$g $NP $T $gl $cmd --grid $g $ga --roots $ROOTS --no-validate --profile
      done
    done
  done
fi
echo "done: $OUT/E*.csv"
