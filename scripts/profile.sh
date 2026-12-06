#!/bin/bash
# =============================================================================
# profile.sh — baseline profiling with Linux perf + the inputs of the Roofline.
# CS-3006 PDC Project | Section D | ITZ16_D_16
#
#   P1 STREAM triad            sustainable memory bandwidth, 1..20 threads
#   P2 perf record  seq_bfs    hot functions + hot source lines (top-down, hybrid)
#   P3 perf stat    seq_bfs    cycles / instructions / cache misses of the BFS only
#   P4 perf record  p16_csr_mpi (4x4)  where the 1-D-style MPI baseline spends time
#   P5 PMPI timing  p16_csr_mpi (4x4)  seconds inside each MPI call (mpiP-style)
#   P6 perf stat    p16_base_mpi / p16_opt_hybrid --all (1x1 x 16 threads)
#   -> results/final/profile/*.txt and results/final/profile/roofline.csv
#
# Needs perf (Debian/Kali: apt install linux-perf) and, as a normal user,
#     sudo sysctl kernel.perf_event_paranoid=1 kernel.kptr_restrict=0
# "BFS only" counters: every perf stat is run twice, with 1 root and with
# 1+N roots; the difference removes graph generation / setup, so it is the
# cost of N BFS traversals. DRAM bytes = LLC misses x 64 B (a lower bound:
# prefetches and write-backs are not counted).
# Usage: bash scripts/profile.sh          (about 6 minutes, plugged in)
# =============================================================================
cd "$(dirname "$0")/.."
OUT=results/final/profile; mkdir -p $OUT
SCALE=${SCALE:-20}; N=${N:-256}; PCORE=${PCORE:-0}
T=$(mktemp -d); trap 'rm -rf $T' EXIT

command -v perf >/dev/null || { echo "perf not found (apt install linux-perf)"; exit 1; }
[ "$(cat /proc/sys/kernel/perf_event_paranoid)" -le 1 ] || {
  echo "run: sudo sysctl kernel.perf_event_paranoid=1 kernel.kptr_restrict=0"; exit 1; }

# Same -O3 flags as the Makefile, plus debug info and frame pointers so perf
# can name source lines. Built in a temp dir: the real binaries are untouched.
F="-std=c++17 -O3 -g -fno-omit-frame-pointer -march=native -fopenmp -Isrc/include"
g++    $F -o $T/seq_bfs     src/seq_bfs.cpp       || exit 1
mpicxx $F -o $T/p16_csr_mpi src/p16_csr_mpi.cpp   || exit 1
mpicc -O2 -shared -fPIC -o $T/libpmpitime.so scripts/pmpi_time.c || exit 1
gcc -O3 -march=native -fopenmp -o $T/stream_triad scripts/stream_triad.c || exit 1
make -s p16_base_mpi p16_opt_hybrid || exit 1

# Hybrid Intel CPUs (P + E cores) expose two PMUs: count both.
if [ -d /sys/devices/cpu_core ]; then PMUS="cpu_core cpu_atom"; else PMUS="cpu"; fi
ev(){ local s=""; for p in $PMUS; do for e in "$@"; do s="$s,$p/$e/"; done; done; echo ${s#,}; }
REC_EV=$(ev cycles)
STAT_EV=$(ev cycles instructions cache-references cache-misses L1-dcache-loads L1-dcache-load-misses)

{ echo "# host: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) logical CPUs"
  echo "# power: AC=$(cat /sys/class/power_supply/*/online 2>/dev/null | head -1)  date: $(date -I)"
  echo "# scale=$SCALE  N=$N roots for perf stat  P-core used for 1-thread runs: $PCORE"; } > $OUT/env.txt

echo "[P1] STREAM triad"
for t in 1 8 16 20; do OMP_NUM_THREADS=$t OMP_PROC_BIND=spread $T/stream_triad; done | tee $OUT/stream.txt

echo "[P2] perf record seq_bfs (1 thread, pinned to P-core $PCORE)"
for m in td hy; do a=""; [ $m = td ] && a="--top-down"
  OMP_NUM_THREADS=1 taskset -c $PCORE perf record -q -e cpu_core/cycles/ -F 4000 -o $T/seq_$m.data \
      $T/seq_bfs --mode rmat --scale $SCALE --roots $N $a --no-validate > $T/rec_$m.txt 2>&1 ||
  OMP_NUM_THREADS=1 taskset -c $PCORE perf record -q -e cycles -F 4000 -o $T/seq_$m.data \
      $T/seq_bfs --mode rmat --scale $SCALE --roots $N $a --no-validate > $T/rec_$m.txt 2>&1
  fn=seq_bfs_top_down; [ $m = hy ] && fn=seq_hybrid_bfs
  { echo "### seq_bfs $a  scale $SCALE  $N roots  -- functions (% of all cycles)"
    perf report -i $T/seq_$m.data --no-children --stdio --sort symbol -g none 2>/dev/null |
      grep -E '^ +[0-9]' | sed -E 's/\(.*//; s/ +- +- *$//; s/ +$//' | head -8
    echo "### hot source lines inside $fn (% of all cycles)"
    perf report -i $T/seq_$m.data --no-children --stdio --sort srcline -g none \
      --symbol-filter=$fn 2>/dev/null | grep -E '^ +[0-9]' | sed -E 's/ {3,}/  /g' | head -10
  } > $OUT/seq_${m}_perf_report.txt
  cat $OUT/seq_${m}_perf_report.txt
done

echo "[P3] perf stat seq_bfs (BFS only = run(1+N roots) - run(1 root))"
for m in td hy; do a=""; [ $m = td ] && a="--top-down"
  for r in 1 $((N+1)); do
    OMP_NUM_THREADS=1 taskset -c $PCORE perf stat -x, -e $STAT_EV -o $OUT/stat_seq_${m}_$r.csv \
      $T/seq_bfs --mode rmat --scale $SCALE --roots $r $a --no-validate > $OUT/run_seq_${m}_$r.txt 2>&1
  done
done

echo "[P4] perf record p16_csr_mpi 4x4 (16 ranks x 1 thread)"
OMP_NUM_THREADS=1 perf record -q -e $REC_EV -F 2000 -o $T/csr.data -- \
  mpirun -n 16 $T/p16_csr_mpi --grid 4x4 --scale $SCALE --roots 64 --no-validate > $T/rec_csr.txt 2>&1
{ echo "### p16_csr_mpi 4x4 scale $SCALE, 64 roots -- by library (% of cycles, per PMU)"
  perf report -i $T/csr.data --no-children --stdio --sort dso -g none 2>/dev/null |
    grep -E '^ +[0-9]|^# Samples' | sed -E 's/ {3,}/  /g' | awk '/Samples/{n=0} {if(n++<8)print}'
  echo "### top symbols"
  perf report -i $T/csr.data --no-children --stdio --sort dso,sym -g none 2>/dev/null |
    grep -E '^ +[0-9]' | sed -E 's/\(.*//; s/ {3,}/  /g' | head -10
  echo "### hot source lines inside DistBFS_CSR::run"
  perf report -i $T/csr.data --no-children --stdio --sort srcline -g none --symbol-filter=run \
    2>/dev/null | grep -E '^ +[0-9]' | sed -E 's/ {3,}/  /g' | head -8
} > $OUT/csr_perf_report.txt
cat $OUT/csr_perf_report.txt

echo "[P5] PMPI time inside each MPI call, p16_csr_mpi 4x4"
for i in 1 2; do
  OMP_NUM_THREADS=1 mpirun -n 16 -genv LD_PRELOAD $T/libpmpitime.so \
    $T/p16_csr_mpi --grid 4x4 --scale $SCALE --roots 64 --no-validate 2>&1 |
    grep -E 'Roots|Median|Mean|PMPI'
done | tee $OUT/csr_pmpi.txt

echo "[P6] perf stat p16_base_mpi / p16_opt_hybrid --all, 1x1 x 16 threads"
NP=$((N/2))
for v in base opt; do b=./p16_base_mpi; [ $v = opt ] && b="./p16_opt_hybrid --all"
  for r in 1 $((NP+1)); do
    OMP_NUM_THREADS=16 perf stat -x, -e $STAT_EV -o $OUT/stat_${v}_$r.csv \
      $b --grid 1x1 --scale $SCALE --roots $r --no-validate > $OUT/run_${v}_$r.txt 2>&1
  done
done

python3 scripts/profile_summary.py $OUT $N $NP | tee $OUT/summary.txt
