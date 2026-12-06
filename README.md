# distributed-2d-bitmap-bfs

[![CI](https://github.com/ZeeshanSajid361/distributed-2d-bitmap-bfs/actions/workflows/ci.yml/badge.svg)](https://github.com/ZeeshanSajid361/distributed-2d-bitmap-bfs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Distributed 2-D Bitmap-CSR hybrid BFS in C++17 with MPI + OpenMP + AVX2.** It is a
from-scratch implementation of Paper 16, Ueno, Suzumura, Maruyama, Fujisawa &
Matsuoka, *"Efficient Breadth-First Search on Massively Parallel and
Distributed-Memory Machines"*, Data Sci. Eng. 2(1):22–35, 2017
([doi:10.1007/s41019-016-0024-y](https://doi.org/10.1007/s41019-016-0024-y)). On top
of it we add five switchable extensions: a non-blocking MPI-3 ring, AVX2 bitmap
kernels, adaptive direction control with a density gate, top-down
deduplication, and a sparse frontier.

**CS-3006 Parallel & Distributed Computing · Fall 2026 · Section D · Group ITZ16_D_16**

| Member | Roll No | Ownership |
|---|---|---|
| Irtaza Kazmi | 23i-6001 | R-MAT generator, SNAP loader, MPI grid / communicators, distribution, Alltoallv, ring, Ext 1 non-blocking ring |
| Zeeshan Sajid | 23i-0779 | Bitmap-CSR, degree reordering + SRC/DST(Orig), density gate, Ext 2 AVX2 kernels, memory audit |
| Taha Yousuf | 23i-0744 | OpenMP kernels + hub load balancing, Ext 3 adaptive controller, validator, tests, benchmarks |

📄 [Report](report/report.pdf) · 📊 [Slides, 7](slides/final_slides.pptx) ([PDF](slides/final_slides.pdf)) · [backup deck, 14](slides/backup_slides_full.pdf) ·
🧭 [Design](docs/DESIGN.md) · 🔄 [MPI Ring (Ext 1)](docs/MPI_RING_DESIGN.md) · ✅ [Testing](docs/TESTING.md) · 📋 [Proposal compliance](docs/PROPOSAL_COMPLIANCE.md) · 📝 [Changelog](CHANGELOG.md)

---

## Results at a glance

All numbers come from one 16-core laptop (i7-13850HX, MPICH 5.0.2). Each is the median over 32 roots, and every run was validated.
They are reproduced by `make bench`; raw CSVs are in [`results/final/`](results/final/).

| Graph (levels/BFS) | sequential | Paper 16 base, 2×2 ranks × 4 thr | opt `--all`, 2×2 × 4 | opt `--all`, 1×1 × 16 |
|---|---|---|---|---|
| R-MAT 20, 1 M V / 15.7 M E (6.6) | 18.7 ms | 7.82 ms | 6.19 ms | **5.49 ms (3.4×)** |
| Amazon (34) | 18.1 ms | 7.99 ms | 5.48 ms | **3.64 ms (5.0×)** |
| LiveJournal, 4 M V / 35 M E (15) | 72.7 ms | 72.6 ms | 48.7 ms | **29.3 ms (2.5×)** |
| roadNet-CA (638) | 63.7 ms | 136.7 ms | 64.6 ms | 64.1 ms (1.0×) |

* **Best extension:** the AVX2 kernels, 1.43× over the base on R-MAT 20 (E5). With `--all` the gain is 1.29×.
* **Bitmap-CSR** shrinks the row index by 42–51 % on R-MAT and by 68 % on road graphs (E7).
* **`--shuffle`** cuts LiveJournal imbalance wait 3–5× and is 13–23 % faster (E10).
* **Road networks** need about 640 levels per BFS. Their per-level synchronisation, not bandwidth, sets the floor (report §6.8).
* **Non-blocking overlap** gives nothing over shared memory. With forced TCP it saves 8 % (report §6.7).
* **Profiling (perf):** BFS is memory-bound. IPC is below 1, and the best run reaches 59 % of the STREAM bandwidth roof. In the naive `p16_csr_mpi`, 63–65 % of the time is one `MPI_Allreduce` of n ints per level (`p16_csr_mpi.cpp:218`), which Paper 16's 2-D communication removes (report §6.9–6.10).

![Speed-up over sequential BFS on eight graphs](report/fig/graph_suite.png)

## 1. Requirements

| | Tested with |
|---|---|
| OS | Linux x86-64 (Kali, kernel 7.2; CI: Ubuntu 22.04) |
| Compiler | GCC 16.2 (`g++`, `mpicxx`), C++17 |
| MPI | MPICH 5.0.2 (Hydra). OpenMPI ≥ 4 also works |
| CPU | AVX2 + POPCNT for the SIMD kernels; a scalar fallback is built without AVX2 |
| Python 3 (optional) | `matplotlib` for plots, `markdown` + `weasyprint` for the report PDF |

Ubuntu/Debian: `sudo apt install g++ make mpich libmpich-dev`.

## 2. Build

```bash
make            # seq_bfs  p16_csr_mpi  p16_base_mpi  p16_opt_hybrid
make help       # every target
make ARCH_FLAGS=-march=x86-64   # scalar build (no AVX2)
```

## 3. Executables

| Executable | What it is |
|---|---|
| `seq_bfs` | Sequential oracle and **T_serial** (top-down + direction-optimizing BFS) |
| `p16_csr_mpi` | Naive 2-D baseline: plain CSR, 1 thread per rank, world `Allreduce` of the frontier bitmap and parent array every level |
| `p16_base_mpi` | **Paper 16 core**: Bitmap-CSR (§4.1), degree reordering + SRC/DST(Orig) (§4.2), one `Alltoallv` per top-down level (§4.3), bottom-up ring rotation (§4.4), OpenMP with hub edge-range balancing (§4.5), Beamer α = 15 / β = 18 |
| `p16_opt_hybrid` | The same engine plus the extensions below. **With no flags it is the base** |

| `p16_opt_hybrid` flag | Extension |
|---|---|
| `--nonblocking [--chunks K]` | Ext 1: ring split into K chunks (default 4 → 4C sub-steps), `Isend/Irecv`, double buffering |
| `--simd` | Ext 2: AVX2 Kernel A (256-row candidate test, one `vptest`) + Kernel B (8-wide `vpgatherdd` probe) |
| `--adaptive` | Ext 3a: direction switch on non-isolated counts, guarded by frontier growth or density |
| `--density-gate` | Ext 3b: Bitmap-CSR vs CSR per rank (break-even row density 93.75 %) |
| `--dedup` | Ext 4: atomic claim bitmap, so each vertex is queued once per level |
| `--sparse` | Ext 5: thin levels exchange vertex IDs instead of n-bit bitmaps |
| `--all` | everything |

Common flags: `--grid RxC` (R·C = `mpirun -n`), `--scale S` (R-MAT, edgefactor 16)
or `--graph FILE`, `--roots N` (default 32), `--threads T`, `--no-validate`,
`--verbose`, `--profile` (imbalance timer), `--shuffle` (random vertex
permutation before partitioning; helps community-structured graphs such as LiveJournal). Paper 16 features can be switched
off for ablation: `--no-reorder`, `--reorder-plain`, `--no-hublb`, `--bu-allreduce`, `--csr`.

## 4. Run

Live demo: `make demo` (steps with pauses; guide and timings in [DEMO_GUIDE.txt](DEMO_GUIDE.txt)).

```bash
./seq_bfs --mode toy --verbose                       # 12-vertex G_toy: levels + parents
./seq_bfs --mode rmat --scale 20

OMP_NUM_THREADS=4 mpirun -n 4 ./p16_base_mpi   --grid 2x2 --scale 20
OMP_NUM_THREADS=4 mpirun -n 4 ./p16_opt_hybrid --grid 2x2 --scale 20 --all --profile
OMP_NUM_THREADS=2 mpirun -n 8 ./p16_opt_hybrid --grid 2x4 --graph data/snap/roadNet-CA.txt --all
```

Keep ranks × threads ≤ physical cores.

### Example output (real run)

`OMP_NUM_THREADS=4 mpirun -n 4 ./p16_opt_hybrid --grid 2x2 --scale 20 --all`
(on AC power; this is the median run of E5, [`results/final/logs/E5_all_rmat20_r3.log`](results/final/logs/E5_all_rmat20_r3.log)):

```text
[p16_opt_hybrid] grid=2x2 threads=4 V=1048576 E=15701600 (R-MAT scale 20)
  config: bottom-up=ring reorder=dealt hub-lb=on storage=density-gate ext=[nonblocking][simd][adaptive][density-gate][dedup][sparse]

=== p16_opt_hybrid results ===
  Grid       : 2x2 x 4 threads
  Roots      : 32
  Median time: 0.006077 s
  Mean time  : 0.006540 s
  Harm. TEPS : 2.401e+09
  Compute %  : 66.6%
  Overlap %  : 1.3% (non-blocking post/progress)
  Comm %     : 32.2% (exposed)
  Imbalance %: 0.0% (use --profile)
  Phases     : comp 2.334 ms  overlap 0.044 ms  exposed comm 1.127 ms  wait 0.000 ms (per root, max rank)
  Levels     : TD=127 BU=86 sparse=110 (all roots)
  Mem/rank   : 66.30 MiB max = index 1.17 + cols 30.25 + orig-IDs 30.25 + bitmaps 4.62
  Index sum  : 4.67 MiB (CSR would need 8.00 MiB); 4/4 ranks Bitmap-CSR, max row density 52.4%
  Setup      : 5.05 s (generate/load + reorder + distribute, untimed)
```

Benchmarks pass `--no-validate` to save time. A normal run validates every root and
ends with `Validate   : PASS=32 FAIL=0`.

* **Median time**: BFS only (barrier → levels → parents on rank 0), median over roots.
* **Harm. TEPS**: Graph500 harmonic mean (edges in the traversed component / time).
* **Phases**: max over ranks. *Overlap* = non-blocking post/progress calls, *exposed comm* =
  blocked in collectives or `Wait`, *wait* = load imbalance (with `--profile`).
* **Validate**: Graph500 rules + every depth equals an independent sequential BFS.

## 5. Input graphs

* **R-MAT** (`--scale S`): Graph500 Kronecker, A = .57, B = C = .19, D = .05,
  edgefactor 16, random vertex permutation, self-loops and duplicates removed, seed 42.
* **Edge lists** (`--graph FILE`): `u v` per line. `#`/`%` lines are comments. SNAP
  files load unchanged, with sparse IDs compacted. A `# vertices N` header keeps
  IDs as given (for trailing isolated vertices). Edges are symmetrised.
* `data/test/` holds the committed test graphs. `python3 scripts/gen_test_graphs.py`
  regenerates the generated ones.
* SNAP graphs for the 8-graph suite (≈ 750 MB unpacked, not in git):

```bash
cd data/snap
for u in data/roadNet-PA.txt.gz data/roadNet-CA.txt.gz data/web-Google.txt.gz \
         data/bigdata/communities/com-amazon.ungraph.txt.gz \
         data/bigdata/communities/com-lj.ungraph.txt.gz; do
  curl -fLO https://snap.stanford.edu/$u; done
gunzip *.gz
```

## 6. Tests

```bash
make toy             # G_toy against the hand-derived level table
make test            # quick matrix (CI): 3 grids x 12 variants x 4 graphs
make test-full       # 8 grids incl. non-square: 385 runs
make validate        # scale 20/22, threads 1-16, grids up to 4x4, every variant
make validate-snap   # all SNAP graphs in data/snap/
```

Latest results (final binaries, logs in [`results/final/`](results/final/)):

| Suite | Runs | Result |
|---|---|---|
| Correctness matrix (`tests.log`) | 385 | **385 PASS** |
| Large graphs, scale 20/22, 1–16 threads, 4 grids × 12 variants (`validate_large.log`) | 64 | **64 PASS** |
| Real SNAP graphs incl. LiveJournal and roadNet-CA (`validate_snap.log`) | 35 | **35 PASS** |

Every run checks every root: the Graph500 rules plus an exact depth match against a sequential BFS.

See [docs/TESTING.md](docs/TESTING.md) for what each check covers.

## 7. Benchmarks

```bash
make bench                         # E1-E10 -> results/final/E*.csv + results/final/logs/
SCALE=20 ROOTS=32 bash scripts/bench.sh E5 E9   # selected experiments
make plots                         # report/fig/*.png
make report                        # report/report.pdf
make profile                       # perf hotspots + STREAM + Roofline -> results/final/profile/
```

`make profile` needs `perf` and, as a normal user, `sudo sysctl kernel.perf_event_paranoid=1 kernel.kptr_restrict=0`.
It writes `perf report` hot functions and source lines, BFS-only `perf stat` counters, the MPI-time split of `p16_csr_mpi` and `roofline.csv`.

| Exp | Question |
|---|---|
| E1 | thread scaling on one rank: speedup S(T) and efficiency vs `seq_bfs` |
| E2 | the same 16 cores as R×C ranks × T threads |
| E3 / E4 | strong scaling over P = 1…16 ranks (S(P), E(P)) / weak scaling, 2^17 vertices per rank |
| E5 | ablation: each Paper 16 feature off, each extension on |
| E6 | 8-graph suite (R-MAT 16/18/20, Amazon, web-Google, LiveJournal, roadNet-PA/CA) |
| E7 | memory audit on a 4×4 grid: Bitmap-CSR vs CSR, cost of SRC/DST(Orig) |
| E8 | phase breakdown: compute / overlapped / exposed communication / imbalance |
| E9 | does overlap help? shared memory vs forced TCP transport |
| profile | `perf record`/`stat` hotspots of `seq_bfs` and `p16_csr_mpi`, STREAM bandwidth, Roofline |

## 8. Repository layout

```
src/                 4 executables (thin mains) + include/ (engine, see docs/DESIGN.md)
tests/               correctness matrix, large-graph and SNAP validation, G_toy check
scripts/             bench.sh, profile.sh (+ pmpi_time.c, stream_triad.c, profile_summary.py),
                     make_plots.py, md2pdf.py, gen_test_graphs.py, update_slides.py
data/test/           test graphs        data/snap/   downloaded SNAP graphs (git-ignored)
results/final/       E*.csv, logs/, profile/ (perf + Roofline), tests.log, validate_*.log, system.txt
report/  slides/     report (md + pdf + fig/), 7-slide talk + 14-slide backup (pptx + pdf)
docs/                DESIGN.md, MPI_RING_DESIGN.md, TESTING.md, PROPOSAL_COMPLIANCE.md
```

## 9. Attribution and AI disclosure

All code was written by the group. The following were consulted as references
only: the Graph500 specification and reference code (R-MAT parameters,
validation rules), `suzumura/graph500` (Paper 16 authors, Apache-2.0), and
`sbeamer/gapbs` (BSD). The datasets come from SNAP (snap.stanford.edu). AI
assistants (Claude) were used for literature synthesis, code review, debugging
and editing (report, References section). Every number in this repository comes from our own runs
on an Intel i7-13850HX (8P + 12E cores, 16 GB RAM, 15.3 GiB usable).

Released under the [MIT License](LICENSE).
