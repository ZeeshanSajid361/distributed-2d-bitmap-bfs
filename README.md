# Distributed 2-D Bitmap-CSR BFS (`distributed-2d-bitmap-bfs`)

> **From-scratch C++17 / MPI + OpenMP + AVX2 implementation** of Ueno et al. (2017) *"Efficient Breadth-First Search on Massively Parallel and Distributed-Memory Machines"* with non-blocking MPI-3 overlap, AVX2 gather frontier probing, and adaptive direction control.

**CS-3006: Parallel and Distributed Computing | Fall 2026 | Section D | Group ITZ16_D_16**

| Member | Roll No | Role |
|---|---|---|
| Irtaza Kazmi | 23i-6001 | MPI Systems Lead (Non-blocking MPI-3 `MPI_Iallreduce` pipeline) |
| Zeeshan Sajid | 23i-0779 | Data Structures & AVX2 SIMD Lead (`_mm256_i32gather_epi32` bitmap probe) |
| Taha Yousuf | 23i-0744 | OpenMP, Adaptive Direction Control & Graph500 Validation Lead |

**Base Paper:** K. Ueno, T. Suzumura, N. Maruyama, K. Sato, S. Matsuoka, *"Efficient Breadth-First Search on Massively Parallel and Distributed-Memory Machines,"* *Data Science and Engineering*, Vol. 2, No. 1, pp. 22–35, 2017. DOI: `10.1007/s41019-016-0024-y`

---

## Dependencies

- **GCC ≥ 11** with C++17, AVX2, OpenMP (`g++`, `mpicxx`)
- **MPICH 5+** or **OpenMPI 4+** (`mpirun`)
- CPU with **AVX2 + popcnt** (confirmed: Intel Core i7-13850HX)
- Linux, 8–16 GB RAM (Scale 20 requires ~160 MB/rank on 4×4 grid)

```bash
# Check your environment
grep -o 'avx2' /proc/cpuinfo | head -1   # should print: avx2
mpicxx --version                           # should show GCC ≥ 11
mpirun -n 4 hostname                       # should run without error
```

---

## Compilation

```bash
git clone https://github.com/ZeeshanSajid361/distributed-2d-bitmap-bfs.git
cd distributed-2d-bitmap-bfs

# Build everything
make all

# Build individual targets
make seq_bfs
make p16_csr_mpi
make p16_base_mpi
make p16_opt_hybrid

# Clean
make clean
```

---

## Executables

| Executable | Description |
|---|---|
| `seq_bfs` | Sequential CSR + Hybrid BFS (correctness oracle, serial baseline T_serial) |
| `p16_csr_mpi` | 2-D block-cyclic MPI+OpenMP BFS over standard CSR |
| `p16_base_mpi` | Paper 16 core: Bitmap-CSR, degree reordering, Alltoallv, OpenMP edge-range |
| `p16_opt_hybrid` | Proposed engine: + Non-blocking MPI-3, AVX2 SIMD, Adaptive direction control |

---

## Execution Instructions

### Sequential baseline
```bash
# G_toy hand-verifiable test (12 vertices)
./seq_bfs --mode toy --verbose

# R-MAT Kronecker graph Scale=20
./seq_bfs --mode rmat --scale 20 --roots 32

# SNAP real-world graph
./seq_bfs --mode snap --graph graphs/snap/roadNet-CA.txt --roots 32
```

### Distributed MPI variants
```bash
# Grid format: RxC (e.g. 2x2 = 4 ranks, 4x4 = 16 ranks)
# OMP_NUM_THREADS × NP ≤ available logical cores (28 on i7-13850HX)

# Recommended: 2x2 grid, 7 OMP threads (28 total)
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_csr_mpi \
    --grid 2x2 --scale 18 --roots 32

OMP_NUM_THREADS=7 mpirun -n 4 ./p16_base_mpi \
    --grid 2x2 --scale 18 --roots 32

# Optimized engine — all extensions
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid \
    --grid 2x2 --scale 20 --roots 32 \
    --nonblocking --simd --adaptive --density-gate

# Or use --all shortcut
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid \
    --grid 2x2 --scale 20 --roots 32 --all

# 4x4 grid (16 ranks, 1 OMP thread each)
OMP_NUM_THREADS=1 mpirun -n 16 ./p16_opt_hybrid \
    --grid 4x4 --scale 20 --roots 32 --all

# SNAP road network (topology-adaptive extension)
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid \
    --grid 2x2 --graph graphs/snap/roadNet-CA.txt \
    --roots 32 --adaptive --density-gate
```

### Extension flags (p16_opt_hybrid only)
| Flag | Extension | Owner |
|---|---|---|
| `--nonblocking` | Double-buffered non-blocking MPI-3 ring | Irtaza |
| `--simd` | AVX2 256-bit bitmap filter + 8-wide frontier probe | Zeeshan |
| `--adaptive` | Online topology-adaptive direction controller | Taha |
| `--density-gate` | Density-gated Bitmap-CSR storage selector | Taha |
| `--all` | All four extensions combined | All |

---

## Input Format

### Edge list (for `--mode snap` or `--graph`)
```
# comment lines start with #
<u> <v>
<u> <v>
...
```
One undirected edge per line, 0-indexed vertices, whitespace-separated.

### R-MAT (auto-generated)
```bash
./seq_bfs --mode rmat --scale 16   # |V|=65536, |E|=1M
./seq_bfs --mode rmat --scale 18   # |V|=262144, |E|=4.2M
./seq_bfs --mode rmat --scale 20   # |V|=1M, |E|=16.8M
```

---

## Expected Output

```
[p16_opt_hybrid] Grid=2x2 Threads=7 V=1048576 E=8388608
  Extensions: [nonblocking] [AVX2-SIMD] [adaptive] [density-gate]

=== p16_opt_hybrid Results ===
  Grid       : 2x2
  Threads    : 7
  Roots      : 32
  Avg time   : 0.234567 s
  Harm. TEPS : 7.123e+08
  Compute %  : 72.3%
  Comm %     : 27.7%
  Mem/rank   : 42 MiB (Bitmap-CSR)
  Validate   : PASS=32 FAIL=0
```

---

## Running the Full Benchmark Suite

```bash
# Full benchmark: all variants, all graphs
bash scripts/run_all.sh

# Ablation study: individual extensions
bash scripts/ablation.sh

# G_toy correctness tests
bash tests/g_toy_check.sh

# Or via make
make toy    # sequential G_toy test
make test   # all 4 executables quick test
make bench  # full benchmark suite
```

---

## SNAP Dataset Download

```bash
cd graphs/snap
wget https://snap.stanford.edu/data/roadNet-CA.txt.gz && gunzip roadNet-CA.txt.gz
wget https://snap.stanford.edu/data/roadNet-PA.txt.gz && gunzip roadNet-PA.txt.gz
wget https://snap.stanford.edu/data/com-amazon.ungraph.txt.gz && gunzip com-amazon.ungraph.txt.gz
wget https://snap.stanford.edu/data/web-Google.txt.gz && gunzip web-Google.txt.gz
```

---

## Validation Protocol

Every BFS result is validated against the **Graph500 5-Rule Validator** (`src/include/graph500_validator.hpp`):

1. `parent[source] == source`
2. Every tree edge `(parent[v], v)` exists in the input graph
3. BFS levels of all tree edges differ by exactly 1
4. Every graph edge `(u,v)` has `|level[u] - level[v]| ≤ 1` or both unreachable
5. BFS tree spans the entire reachable connected component

Sequential `seq_bfs` serves as the ground-truth oracle.

---

## Benchmark Highlights (Intel i7-13850HX, MPICH 5.0.2, GCC 16.2)

All configurations below passed the **Graph500 5-rule validator** (`FAIL=0`):

| Variant | Grid | Scale | Avg Time (s) | Harm. TEPS | Mem/rank | Validation |
|---|---|---|---|---|---|---|
| `p16_csr_mpi` | 2×2 | 20 | 0.0626 | 4.414e+08 | 27 MiB | `PASS=16 FAIL=0` |
| `p16_base_mpi` | 2×2 | 20 | 0.0618 | 4.473e+08 | 32 MiB | `PASS=16 FAIL=0` |
| `p16_opt_hybrid` (`--nonblocking`) | 2×2 | 20 | 0.0623 | 4.439e+08 | 33 MiB | `PASS=16 FAIL=0` |
| `p16_opt_hybrid` (`--all`) | 2×2 | 22 | 0.3129 | 3.691e+08 | 137 MiB | `PASS=8 FAIL=0` |
| `p16_opt_hybrid` (`--all`) | 4×4 | 18 | 0.0121 | **5.392e+08** | 2 MiB | `PASS=8 FAIL=0` |

See [`report/report.pdf`](report/report.pdf) for full ablation results and [`slides/final_slides.pptx`](slides/final_slides.pptx) for the presentation deck.

---

## Project Structure

```
distributed-2d-bitmap-bfs/
├── src/
│   ├── seq_bfs.cpp                  Phase 1: Sequential oracle
│   ├── p16_csr_mpi.cpp              Phase 2: 2-D standard-CSR MPI baseline
│   ├── p16_base_mpi.cpp             Phase 3: Paper 16 core (Bitmap-CSR)
│   ├── p16_opt_hybrid.cpp           Phase 4: Hybrid MPI-3 + AVX2 + Adaptive
│   └── include/
│       ├── graph2d.hpp              CSR graph + R-MAT generator + 2-D grid
│       ├── bitmap_csr.hpp           Bitmap-CSR format + density gate + reorder
│       ├── avx2_bitmap.hpp          AVX2 SIMD kernels (scalar fallback)
│       └── graph500_validator.hpp   5-rule BFS validator
├── graphs/
│   └── snap/                        Directory for SNAP real-world datasets
├── scripts/
│   ├── run_all.sh                   Full benchmark suite
│   └── ablation.sh                  Per-extension ablation study
├── tests/
│   └── g_toy_check.sh               Functional correctness suite
├── results/                         Saved Scale 18 / 20 / 22 benchmark logs
├── report/
│   ├── report.md                    Technical report (Markdown)
│   └── report.pdf                   Technical report (PDF)
├── slides/
│   ├── final_slides.md              Presentation slides (Markdown)
│   └── final_slides.pptx            Presentation slides (PowerPoint)
├── IMPLEMENTATION_PLAN.md           Phased implementation plan
├── Makefile
└── README.md
```

---

## References

- Ueno et al. (2017). "Efficient Breadth-First Search..." DOI: 10.1007/s41019-016-0024-y *(Selected Base Paper)*
- Beamer et al. (2013). "Direction-Optimizing BFS." SC'13.
- Official Graph500 spec: https://github.com/graph500/graph500
- GAP Benchmark Suite: https://github.com/sbeamer/gapbs
- SNAP Datasets: https://snap.stanford.edu/data/

---

*All timing measurements are from our own runs on our test machine. No published timing numbers were copied or fabricated. AI tools were used for literature synthesis and editorial structuring only; all three members have independently read and verified the implementation.*

