# Proposal compliance ledger

Every deliverable promised in the Milestone-2 proposal (`Proposal.pdf`), where it is
implemented, and how it is verified. "Deviation" rows say plainly where the
implementation differs from the proposal wording, and why.

Legend: ✅ done as proposed · ⚠️ done, with a stated deviation · ❌ excluded in proposal §2.1

## 1. Infrastructure (Phase 1, owner: Irtaza Kazmi)

| # | Promised | Status | Where | Verified by |
|---|---|---|---|---|
| 1.1 | **Kronecker R-MAT generator**: A=.57 B=C=.19 D=.05, edgefactor 16, random vertex permutation, self-loops removed | ✅ | `graph2d.hpp::generate_rmat` (Graph500 per-level noise, OpenMP, seed 42); `CSRGraph::build` drops self-loops + duplicates | every test/benchmark on `--scale`; validator rule 1 (no self-loops in tree), E6 |
| 1.2 | **SNAP loader**, unweighted, symmetrised to undirected | ✅ | `graph2d.hpp::CSRGraph::load_snap` (fast `fread` parser, `#`/`%` comments, sparse IDs compacted to 0..k−1, `# vertices N` header keeps IDs) + `build` symmetrises | `tests/validate_snap.sh` on 5 SNAP graphs (exact depths vs plain BFS) |
| 1.3 | **2-D partitioner over an R×C grid**, owner ranks P(i,j), local row/column indices | ⚠️ | `dist_common.hpp::MPIGrid`, `distribute_blocks` | 8 grids incl. non-square (1x2 2x1 2x4 4x2 3x3 4x4) in `tests/run_tests.sh` |
| | *Deviation*: blocks are contiguous (2-D block / checkerboard, as in Yoo et al. 2005), not wrapped cyclically. Row blocks are rounded to 256 vertices so every block and ring segment is AVX2-aligned. Load balance comes from a random vertex permutation, which is what a cyclic wrap provides: R-MAT is generated permuted, and `--shuffle` permutes loaded graphs (E10: LiveJournal imbalance wait 32.8 → 7.0 ms at 4×4). Hub edge-range splitting (2.8) balances threads inside a rank. | | | |
| 1.4 | **Row / column communicators** via `MPI_Comm_split` | ✅ | `MPIGrid` constructor: `row_comm` (C ranks), `col_comm` (R ranks) | all MPI tests |
| 1.5 | **True distributed memory** (each rank holds only its block) | ✅ | rank 0 builds the graph and sends each rank its `A[r][c]` block; parents gathered on rank 0 only | per-rank memory reported (`Mem/rank`), E7 |
| 1.6 | Sequential oracle / T_serial | ✅ | `src/seq_bfs.cpp` (top-down + direction-optimizing) | G_toy hand-checked table (`make toy`) |

## 2. Paper 16 core (Phase 2, `p16_base_mpi`)

| # | Promised | Status | Where | Verified by |
|---|---|---|---|---|
| 2.1 | Standard-CSR 2-D baseline | ✅ | `src/p16_csr_mpi.cpp` (naive: world Allreduce of bitmap + parent array) | test matrix, E2 |
| 2.2 | **Bitmap-CSR** (§4.1): row bitmap + 64-bit prefix + row starts of non-empty rows, O(1) popcount lookup | ✅ | `bitmap_csr.hpp` | `--csr` vs default give identical trees; memory E7 |
| 2.3 | **Degree reordering in row blocks + SRC/DST(Orig)** (§4.2) | ✅ | `graph2d.hpp::degree_order_in_blocks`, `relabel`; `LocalBlock::rows_orig/cols_orig` | parents are original IDs (validator runs on the original graph); ablation `--no-reorder` (E5), overhead E7 |
| 2.4 | **Top-down: one batched `MPI_Alltoallv` per level** to the row owner (§4.3) | ✅ | `bfs2d.hpp::top_down_level` (counts via `MPI_Alltoall`, pairs via `MPI_Alltoallv` on `col_comm`) | test matrix on non-square grids |
| 2.5 | **2-D frontier exchange**: row-slice reduce + **column `MPI_Allgatherv`** | ✅ | `dist_common.hpp::exchange_frontier_2d` | all MPI tests |
| 2.6 | **Bottom-up "Rotate Completed" ring**, C sub-steps (§4.4) | ✅ | `bfs2d.hpp::bottom_up_level` (blocking `MPI_Sendrecv` left/right on `row_comm`, then one world `MPI_Allgatherv` of finished segments) | test matrix; ablation `--bu-allreduce` (E5) |
| 2.7 | **Batched bottom-up parent updates** (O(C) sendrecv → one O(1) collective) | ⚠️ | parents found in bottom-up stay with the rank that found them; one `MPI_Reduce(MAX)` on `row_comm` + `MPI_Gatherv` per BFS (`gather_parents_root`) | validator: every parent is a real edge, depths exact |
| | *Deviation*: Paper 16 sends the deferred parent updates with one `Alltoallv` **per level**. Parents are never read during the traversal, so we defer them further: **one collective per BFS instead of one per level**. Same batching idea, strictly less traffic. | | | |
| 2.8 | **Hybrid OpenMP top-down with edge-range load balancing** of hubs (§4.5) | ✅ | rows ≥ 1000 edges split into 512-edge tasks, `schedule(dynamic)` | ablation `--no-hublb` (E5) |
| 2.9 | Direction optimisation, Beamer α=15, β=18 | ✅ | `BFS2D::decide`: TD→BU when m_f > m_u/α (edges), BU→TD when n_f < n/β | level counts printed; E1–E6 |

## 3. Our extensions (Phase 3, `p16_opt_hybrid`)

| # | Promised | Status | Where | Verified by |
|---|---|---|---|---|
| 3.1 | **Ext 1 (Irtaza)**: non-blocking MPI-3 ring, double buffering, C sub-steps split into 4C (K=4 chunks) | ✅ | `bottom_up_level` non-blocking branch: `Isend/Irecv`, two ring buffers, `--chunks K` (default 4) | tests; E5, E9 (shared memory vs forced TCP) |
| 3.2 | **Ext 2 (Zeeshan)**: AVX2 256-bit zero-skipping + scalar fallback | ✅ | `avx2_bitmap.hpp`: Kernel A (256-row candidate test, one `vptest`), Kernel B (8-wide `vpgatherdd` probe) | CI builds and tests both `-march=native` and `-march=x86-64` (scalar); E5 |
| 3.3 | **Ext 3a (Taha)**: adaptive direction controller | ✅ | `decide` with `--adaptive` (non-isolated counts, growth > 1.5 or density > 2 % guard) | tests; E5 |
| 3.4 | **Ext 3b**: per-rank density gate Bitmap-CSR ↔ CSR (ρ* = 93.75 %) | ✅ | `BitmapCSR::build(mode=0)` | E7 (LiveJournal / road graphs) |
| 3.5 | Extra (found while profiling): **Ext 4 top-down dedup**, **Ext 5 sparse frontier** | ✅ (not in proposal) | `claimed` bitmap; ID-list exchange when |frontier|·64 ≤ n | tests; E5, E6 road graphs |

## 4. Validation and evaluation (Phase 4, owner: Taha Yousuf)

| # | Promised | Status | Where | Verified by |
|---|---|---|---|---|
| 4.1 | **Graph500 5-rule validator** | ✅ (+ rule 6: exact depth = independent BFS) | `graph500_validator.hpp` | runs on every root unless `--no-validate` |
| 4.2 | **G_toy** hand-checked graph | ✅ | `data/test/g_toy.txt`, `seq_bfs --mode toy` | expected levels table |
| 4.3 | **8-graph suite** (R-MAT 16/18/20, Amazon, web-Google, LiveJournal, roadNet-PA, roadNet-CA) | ✅ | `scripts/bench.sh` E6 | `results/final/E6.csv` |
| 4.4 | **32–64 random non-zero-degree roots**, shared by all executables | ✅ | `pick_roots` (seeded), default `--roots 32` | |
| 4.5 | Timing: BFS kernel only between `MPI_Barrier`s, untimed I/O/construction/validation | ✅ | `driver.hpp` | |
| 4.6 | **Median time, harmonic-mean TEPS** | ✅ | `RunStats` | every log |
| 4.7 | **Speedup S(P) = T_serial / T(P) and efficiency E(P) = S/P**, P ∈ {1,2,4,8,16} ranks/threads | ✅ | E1 (threads), E3 (ranks) → `report/fig/thread_scaling.png`, `strong_weak_scaling.png`, report tables | |
| 4.8 | **Strong and weak scaling** | ✅ | E3 strong, E4 weak (2^17 vertices per rank) | |
| 4.9 | **Ablation** of every extension | ✅ | E5 (+ Paper 16 features switched off one at a time) | |
| 4.10 | **Per-rank memory audit** incl. DST(Orig) overhead; CSR vs Bitmap-CSR | ✅ | `Mem/rank`, `Index sum` lines; E7 | `report/fig/memory.png` |
| 4.11 | **Four diagnostic phases** (compute, overlapped comm, exposed comm, barrier/imbalance) | ✅ | `PhaseTimes` + `--profile`; E8 | `report/fig/phases.png` |
| 4.12 | Extra (course rubric D2/D4): **perf hotspot profiling** of the baselines and a **measured Roofline** | ✅ (not in proposal) | `scripts/profile.sh`: `perf record`/`report --sort srcline`, BFS-only `perf stat`, PMPI timing, STREAM | `results/final/profile/`; report §6.9–6.10, `report/fig/roofline.png` |

## 5. Packaging (Phase 5)

| # | Promised | Status | Where |
|---|---|---|---|
| 5.1 | `README.md` (build, run, dependencies, expected output) | ✅ | `README.md` |
| 5.2 | 5–6 page report | ✅ | `report/report.pdf` |
| 5.3 | Final slides | ✅ | `slides/final_slides.pptx` (+ PDF): 7-slide talk (guide: 5–7); `slides/backup_slides_full.*`: 14-slide backup for questions |
| 5.4 | Demo | ✅ | `demo-links.md` |
| 5.5 | `PDC_D_<GroupName>.zip` (code, README, report, slides, demo) | ✅ | built with `git archive`, no binaries or downloaded data |

## 6. Excluded on purpose (proposal §2.1)

| Item | Why |
|---|---|
| K Computer 6-D Tofu mapping / hardware rDMA | ❌ proprietary hardware |
| Scale 37–40 runs, Graph500 kernel 3 (SSSP) | ❌ needs a supercomputer; out of scope |
| SC24 forest pruning / multilevel bitmaps | ❌ later work, not part of Paper 16 |
