#!/bin/bash
# =============================================================================
# demo.sh — live demo, one step at a time (see DEMO_GUIDE.txt for what to say)
# CS-3006 PDC Project | Section D | ITZ16_D_16
#
#   bash scripts/demo.sh            all steps, pauses (Enter) between them
#   bash scripts/demo.sh 3 5        only steps 3 and 5
#   NOPAUSE=1 bash scripts/demo.sh  no pauses (rehearsal / timing)
#   make demo        make demo-quick (steps 0-5)        make demo STEPS="2 3"
#
#   0 check machine     1 build            2 G_toy (hand-checkable)
#   3 baseline vs parallel, same input, correctness
#   4 real graph (SNAP Amazon)             5 profiling (perf + PMPI)
#   6 thread scaling                       7 correctness test matrix
#   8 open figures, report and slides
# Every command is printed before it runs, so the audience sees what runs.
# =============================================================================
cd "$(dirname "$0")/.."
B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; C=$'\e[36m'; N=$'\e[0m'
STEPS=${*:-${STEPS:-0 1 2 3 4 5 6 7 8}}
T0=$SECONDS

run()   { echo "${C}\$ $*${N}"; eval "$@"; }
title() { echo; echo "${B}${G}==================== STEP $1: $2 ====================${N}"; S0=$SECONDS; }
done_() { echo "${Y}[step took $((SECONDS - S0)) s]${N}"; }
pause() { [ -n "$NOPAUSE" ] && return; read -r -p "${B}-- press Enter for the next step --${N}" _; }
pick()  { grep -E "Median time|Harm. TEPS|Validate|Mem/rank" ; }

step0() { title 0 "Check the machine"
  run "lscpu | grep -E 'Model name|^CPU\(s\)|Core\(s\) per socket'"
  run "echo AC power: \$(cat /sys/class/power_supply/*/online 2>/dev/null | head -1)   '(1 = plugged in)'"
  run "echo MPICH \$(mpirun --version | grep -m1 Version | tr -s ' '); g++ --version | head -1"
  run "echo perf allowed: \$(cat /proc/sys/kernel/perf_event_paranoid)   '(must be <= 1 for step 5)'"
  done_; }

step1() { title 1 "Build all four programs from source"
  run "make clean"
  run "make all"
  run "ls -l seq_bfs p16_csr_mpi p16_base_mpi p16_opt_hybrid"
  done_; }

step2() { title 2 "Hand-checkable graph G_toy (12 vertices, 18 edges)"
  echo "Expected from root 0:  L0 {0}  L1 {1,2,3,4}  L2 {5,6,7}  L3 {8}  unreached {9,10,11}"
  run "cat data/test/g_toy.txt | head -20"
  run "./seq_bfs --mode toy --verbose | head -40"
  run "OMP_NUM_THREADS=2 mpirun -n 4 ./p16_base_mpi   --grid 2x2 --graph data/test/g_toy.txt --roots 12 | grep Validate"
  run "OMP_NUM_THREADS=2 mpirun -n 4 ./p16_opt_hybrid --grid 2x2 --graph data/test/g_toy.txt --roots 12 --all | grep Validate"
  done_; }

step3() { title 3 "Baseline vs parallel on the SAME input (R-MAT scale 20, 16 roots, validated)"
  echo "Same graph and roots for all four; Validate = 5 Graph500 rules + depth equal to sequential BFS"
  run "./seq_bfs --mode rmat --scale 20 --roots 16 | pick"
  run "OMP_NUM_THREADS=1 mpirun -n 16 ./p16_csr_mpi    --grid 4x4 --scale 20 --roots 16 | pick"
  run "OMP_NUM_THREADS=4 mpirun -n 4  ./p16_base_mpi   --grid 2x2 --scale 20 --roots 16 | pick"
  run "OMP_NUM_THREADS=4 mpirun -n 4  ./p16_opt_hybrid --grid 2x2 --scale 20 --roots 16 --all | pick"
  done_; }

step4() { title 4 "Real graph: SNAP com-Amazon (335 K vertices, 926 K edges)"
  if [ -f data/snap/com-amazon.ungraph.txt ]; then
    run "./seq_bfs --mode snap --graph data/snap/com-amazon.ungraph.txt --roots 16 | pick"
    run "OMP_NUM_THREADS=16 mpirun -n 1 ./p16_opt_hybrid --grid 1x1 --graph data/snap/com-amazon.ungraph.txt --roots 16 --all | pick"
  else
    echo "data/snap/com-amazon.ungraph.txt not found (SNAP data is not in the ZIP; see README §5) -> skipped"
  fi
  done_; }

step5() { title 5 "Profiling: perf hotspots (baseline) + time inside MPI"
  if command -v perf >/dev/null && [ "$(cat /proc/sys/kernel/perf_event_paranoid)" -le 1 ]; then
    D=$(mktemp -d)
    run "g++ -std=c++17 -O3 -g -fno-omit-frame-pointer -march=native -fopenmp -Isrc/include -o $D/seq_bfs src/seq_bfs.cpp"
    run "OMP_NUM_THREADS=1 taskset -c 0 perf record -q -e cpu_core/cycles/ -o $D/p.data $D/seq_bfs --mode rmat --scale 18 --roots 256 --top-down --no-validate | grep Median"
    echo "-- hot functions --"
    run "perf report -i $D/p.data --no-children --stdio --sort symbol -g none 2>/dev/null | grep -E '^ +[0-9]' | sed -E 's/\(.*//' | head -4"
    echo "-- hot source lines inside the BFS (seq_bfs.cpp:36-38 = inner neighbour loop) --"
    run "perf report -i $D/p.data --no-children --stdio --sort srcline -g none --symbol-filter=seq_bfs_top_down 2>/dev/null | grep -E '^ +[0-9]' | head -5"
    run "sed -n 36,38p src/seq_bfs.cpp"
    echo "-- p16_csr_mpi: seconds inside each MPI call (PMPI interposer) --"
    run "mpicc -O2 -shared -fPIC -o $D/libpmpitime.so scripts/pmpi_time.c"
    run "OMP_NUM_THREADS=1 mpirun -n 16 -genv LD_PRELOAD $D/libpmpitime.so ./p16_csr_mpi --grid 4x4 --scale 20 --roots 32 --no-validate 2>&1 | grep -E 'Mean|PMPI'"
    echo "   -> divide by (Mean time x 32 roots): the parent_cand Allreduce (p16_csr_mpi.cpp:218) is ~2/3 of all time"
    run "sed -n 217,219p src/p16_csr_mpi.cpp"
    rm -rf "$D"
  else
    echo "perf is blocked. Run:  sudo sysctl kernel.perf_event_paranoid=1 kernel.kptr_restrict=0"
    echo "Showing the saved full profile instead (make profile):"
  fi
  run "cat results/final/profile/summary.txt"
  done_; }

step6() { title 6 "Thread scaling: p16_opt_hybrid --all, 1 rank, R-MAT 20"
  run "./seq_bfs --mode rmat --scale 20 --roots 16 --no-validate | grep Median"
  for t in 1 2 4 8 16; do
    run "OMP_NUM_THREADS=$t mpirun -n 1 ./p16_opt_hybrid --grid 1x1 --scale 20 --roots 16 --all --no-validate | grep -E 'Median|Harm'"
  done
  done_; }

step7() { title 7 "Correctness matrix: 4 graphs x 3 grids x 12 variants"
  run "bash tests/run_tests.sh quick 2>&1 | tail -6"
  done_; }

step8() { title 8 "Open the figures, report and slides"
  run "ls report/fig/"
  for f in report/fig/roofline.png report/fig/graph_suite.png report/report.pdf slides/final_slides.pdf; do
    run "xdg-open $f >/dev/null 2>&1 &"
  done
  done_; }

for s in $STEPS; do
  declare -F step$s >/dev/null || { echo "no step $s (0-8)"; continue; }
  step$s
  [ "$s" != "${STEPS##* }" ] && pause
done
echo; echo "${B}${G}Demo finished: $((SECONDS - T0)) s total.${N}"
