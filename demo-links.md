# Demo instructions (live demo / viva)

No hosted demo; the demo is run live from this folder.
Step-by-step guide with timings and talking points: [DEMO_GUIDE.txt](DEMO_GUIDE.txt).

```bash
make demo          # whole demo, steps 0-8, pauses between steps (~4.5 min of running)
make demo-quick    # steps 0-5: build, G_toy, baseline vs parallel, profiling (~2 min)
```

Individual commands:

```bash
make all                                   # build 4 executables
./seq_bfs --mode toy --verbose             # hand-checkable G_toy: levels + parents
bash tests/g_toy_check.sh                  # G_toy on every executable, 3 grids
bash tests/run_tests.sh quick              # correctness matrix (~1 min)
OMP_NUM_THREADS=4 mpirun -n 4 ./p16_base_mpi   --grid 2x2 --scale 20
OMP_NUM_THREADS=4 mpirun -n 4 ./p16_opt_hybrid --grid 2x2 --scale 20 --all --profile
SCALE=20 ROOTS=32 bash scripts/bench.sh E5   # ablation: each feature on/off
```
Repository: https://github.com/ZeeshanSajid361/distributed-2d-bitmap-bfs
