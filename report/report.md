# Distributed 2-D Bitmap-CSR Hybrid BFS: Paper 16 on Commodity Hardware, with Non-Blocking MPI-3, AVX2 Kernels and Adaptive Control

**CS-3006 Parallel & Distributed Computing · Fall 2026 · Section D · Group ITZ16_D_16 (Paper 16)**
Irtaza Kazmi (23i-6001) · Zeeshan Sajid (23i-0779) · Taha Yousuf (23i-0744) · Code: github.com/ZeeshanSajid361/distributed-2d-bitmap-bfs

**Base paper.** K. Ueno, T. Suzumura, N. Maruyama, K. Fujisawa, S. Matsuoka, "Efficient Breadth-First Search on Massively Parallel and Distributed-Memory Machines", *Data Science and Engineering* 2(1):22–35, 2017.

## 1. Problem and paper

Breadth-first search (BFS) from a root *s* computes a parent array π that encodes a shortest-path tree. It is Graph500 kernel 2, measured in traversed edges per second (TEPS). Distributed BFS is not limited by arithmetic. Its limits are irregular memory access, extreme degree skew (R-MAT hubs) and communication.

Paper 16 runs Beamer's direction-optimizing BFS on all 82,944 nodes of the K computer. Top-down expands the frontier; bottom-up lets each unvisited vertex search for a frontier parent. Its techniques:

- **§4.1 Bitmap-CSR.** A 2-D R×C partition, where each local block keeps row starts only for non-empty rows, plus a row bitmap and a prefix count (O(1) lookup with `popcount`).
- **§4.2 Degree reordering** inside row blocks, with SRC/DST(Orig) arrays so parents come out in original IDs.
- **§4.3 One `Alltoallv` per top-down level.**
- **§4.4 Bottom-up "rotate completed" ring** along each grid row.
- **§4.5 OpenMP edge-range load balancing** of hubs.

The paper relies on the K computer's multi-channel Tofu network for overlap, uses scalar kernels, and evaluates only Kronecker graphs. These three gaps define our extensions.

## 2. What we built

All four executables are from scratch in C++17 with MPI-3, OpenMP and AVX2 (about 2,000 lines):

- `seq_bfs`: the sequential oracle and T_serial.
- `p16_csr_mpi`: a naive 2-D baseline that all-reduces the whole frontier and parent array every level.
- `p16_base_mpi`: **all five Paper 16 techniques above**.
- `p16_opt_hybrid`: the same engine plus switchable extensions. With no flags it *is* the base, so every ablation changes exactly one thing.

The infrastructure includes:

- a Graph500 R-MAT generator (A=.57, B=C=.19, edgefactor 16, random permutation, self-loops and duplicates removed);
- a SNAP loader that symmetrises edges and compacts IDs;
- true distributed memory: rank 0 sends each rank only its block;
- a validator, four-phase timers and a per-rank memory audit.

Our extensions:

| Flag | Owner | Idea |
|---|---|---|
| `--nonblocking` (Ext 1) | Irtaza | The ring segment is split into K=4 chunks (4C sub-steps). Each chunk is `MPI_Isend`-ed as soon as it is scanned; the next sub-step is pre-posted with `MPI_Irecv` into a second buffer (double buffering). |
| `--simd` (Ext 2) | Zeeshan | **Kernel A** tests 256 rows for candidates with one `vptest` of `rows & ~(completed \| found)`. **Kernel B** probes 8 neighbours per `vpgatherdd` for rows of degree ≥ 16. A scalar fallback is built without AVX2. |
| `--adaptive` (Ext 3a) | Taha | Beamer's switch uses non-isolated counts, and enters bottom-up only while the frontier grows (×1.5) or is dense (> 2 %). |
| `--density-gate` (Ext 3b) | Taha | Each rank uses Bitmap-CSR only if its row density ρ < ρ\* = 1 − 2/32 = 93.75 %, otherwise CSR. |
| `--dedup` (Ext 4) | — | An atomic per-level claim bitmap: a hub level no longer queues the same vertex once per frontier neighbour. |
| `--sparse` (Ext 5) | — | Levels with \|F\|·64 ≤ n exchange vertex IDs instead of n-bit bitmaps. |

Excluded, as stated in the proposal (§2.1): Tofu/RDMA mapping, scale ≥ 30 and kernel 3 (no supercomputer), and SC24 pruning.

## 3. Design

**Partition.** Rank (r,c) of the R×C grid owns block A[r][c]: edges (u,v) with u in row block r and v in column block c. `MPI_Comm_split` builds `row_comm` (C ranks) and `col_comm` (R ranks). Row blocks are rounded to **256 vertices**, so every block and ring segment starts on a 32-byte boundary of the global bitmaps. These slices are therefore valid MPI buffers *and* aligned AVX2 operands. Each rank keeps three global n-bit bitmaps (`completed`, `frontier`, `next`) and the parents of its rows.

**Reordering.** Inside each row block, vertices are sorted by decreasing degree, so neighbour lists list hubs first and bottom-up probes stop early. A plain sort would put every hub in the first ring segment and leave the ring unbalanced (§6.3), so the sorted vertices are dealt round-robin over the C segments. This is the block-cyclic layout named in our proposal.

**Top-down level (§4.3, §4.5).**

1. The frontier rows of my block become tasks; rows with ≥ 1000 edges are split into 512-edge ranges.
2. OpenMP threads queue (v, π) for the owner of v's row block in my grid column.
3. **One `MPI_Alltoallv` on `col_comm`** delivers the pairs.
4. The owners claim v with an atomic OR.
5. The frontier is rebuilt with a row-slice reduction (`row_comm`) plus **`MPI_Allgatherv` on `col_comm`**.

**Bottom-up level (§4.4).** The C ranks of a grid row share rows but hold different column slices. The row block is cut into C segments. In sub-step s, rank c scans segment (c+s) mod C for unvisited rows with a frontier neighbour, sends that segment's `found` bits left and receives the next one from the right. After C sub-steps every segment has met every slice, and one world `MPI_Allgatherv` assembles the frontier. Parents stay with the rank that found them; one `MPI_Reduce(MAX)` per BFS collects them. Paper 16 sends them with one `Alltoallv` *per level*; parents are never read during the search, so we defer them to the end.

**Direction (Beamer).** Switch to bottom-up when the frontier's edges m_f exceed m_u/α (unexplored edges, α = 15), and back when n_f < n/β (β = 18). The edge test needs one 8-byte `Allreduce` per level. An earlier vertex-count approximation stayed top-down on a 5,600-vertex hub frontier and cost 13 ms on that level instead of 2.5 ms.

**Theoretical analysis.**

- **Work.** Sequential top-down BFS is Θ(n + m): every vertex is dequeued once and each of the 2m directed edges is examined once. Each examination is one *dependent random read* of `parent[v]`, with no arithmetic, so BFS has essentially zero flops. Its cost is memory traffic. Per edge it streams 4 B of `col_idx` and touches one 64 B line of `parent`, between 8 and 68 B. That gives an arithmetic intensity of **0.015–0.125 edges/byte**, far left of any compute ridge: BFS is memory-bound by construction (measured: 0.032, §6.10). Direction optimisation keeps Θ(n + m) in the worst case. Bottom-up stops at the first frontier parent, so it examines far fewer edges (measured: 3.5× fewer instructions, 5.9× less DRAM traffic, §6.9).
- **Communication.** `p16_csr_mpi` all-reduces an n-int parent array and an n-bit frontier over all P ranks at *every* level: Θ(n) words per rank per level, the same for any P. More ranks therefore cannot reduce it. Paper 16's 2-D layout instead sends only discovered (v, π) pairs inside a grid column (Θ(m_f/P) words) and n/C-bit frontier slices along the row ring and column gathers. That is **Θ(n/R + n/C) = Θ(n/√P) bits per rank per level** on a square grid, and the parents are gathered once per BFS.
- **Memory.** Each rank stores Θ(m/P) edges plus three n-bit bitmaps; Bitmap-CSR cuts the row index from Θ(n/R) to the non-empty rows (§6.5).
- **Parallel limits.** Amdahl's law bounds speedup by the serial fraction. For BFS the shared resource is memory bandwidth, and the Roofline (§6.10) gives the real ceiling: bandwidth roof × intensity.

## 4. Correctness

Validation is on by default (untimed, rank 0, every root). It checks the five Graph500 rules on the *original* graph, plus **rule 6: every depth equals an independent sequential BFS, and unreachable vertices have π = −1**. Parents may legally differ between valid trees; depths may not.

| Suite | Content | Result |
|---|---|---|
| `make toy` | 12-vertex G_toy: levels {0} \| {1,2,3,4} \| {5,6,7} \| {8}, {9,10,11} unreached | matches the hand-derived table |
| `tests/run_tests.sh` | 4 graphs (G_toy; 5 components + isolated vertices; 300×211 lattice; R-MAT 14) × 8 grids (1×1 1×2 2×1 2×2 2×4 4×2 3×3 4×4) × 12 variants | **385 / 385 PASS** |
| `tests/validate_large.sh` | R-MAT 20 (1 M vertices, 15.7 M edges) at 1–16 threads and 4 grids × 12 variants; R-MAT 22 (4 M vertices, 64 M edges) | **64 / 64 PASS** |
| `tests/validate_snap.sh` | 5 SNAP graphs (Amazon, web-Google, LiveJournal 4 M/35 M, roadNet-PA, roadNet-CA) × 7 configurations | **35 / 35 PASS** |

Non-square grids, 3×3 (uneven segments) and `--chunks 3` (uneven chunks) are in the matrix on purpose. Earlier versions failed exactly there (Appendix A). CI repeats the quick matrix and the scalar build on every push.

## 5. Setup

**Hardware.** Intel i7-13850HX: 8 performance + 12 efficiency cores (28 threads), 30 MB L3, AVX2; 16 GB RAM (15.3 GiB usable); one node.

**Software.** Linux 7.2, GCC 16.2 `-O3 -march=native`, MPICH 5.0.2 (ch4:ucx, shared memory).

**Method.** All executables share 32 seeded non-isolated roots. We report the **median** kernel time: barrier, then BFS, then parents on rank 0, taking the slowest rank. Construction and validation are excluded. TEPS is the Graph500 harmonic mean. Profiling uses Linux `perf` 7.2 (record, report, stat) and a PMPI interposer; bandwidth is a STREAM triad (`make profile`, §6.9–6.10). S(P) = T_seq / T(P) with T_seq from `seq_bfs` (direction-optimizing), and E(P) = S(P)/P. Ranks × threads ≤ 16. Every number is reproduced by `make bench` (E1–E10) and stored in `results/final/`.

## 6. Results

### 6.1 One rank, more threads (E1)

![](fig/thread_scaling.png)

On R-MAT 20 (1 M vertices, 15.7 M edges) the sequential direction-optimizing BFS takes **18.7 ms**.

- **Paper 16 base:** scales from 21.2 ms on 1 thread to **6.3 ms on 16 threads** (2.96×).
- **`--all`:** already beats the sequential code on one thread (14.5 ms). It peaks at **4.87 ms on 8 threads: 3.84× and 2.9 GTEPS**.
- **Why it stops at 8:** the CPU has only 8 fast P-cores; threads 9–16 run on E-cores and share the same memory bandwidth, and BFS is memory-bound.

### 6.2 Ranks vs threads on 16 cores (E2), strong and weak scaling (E3, E4)

![](fig/rank_scaling.png)

**Paper 16's 2-D communication matters.** At every grid the base is **3.4–7.2× faster than the naive 2-D baseline**, which all-reduces the full frontier and parent array over all ranks each level (4×4: 72.6 ms naive vs 11.0 ms base vs 8.2 ms `--all`).

**On one node, threads beat ranks.** The phase timers show why: compute stays flat while exposed communication grows. For `--all`, compute is about 2.3 ms on every grid, while communication grows from 0.15 ms (1×1) to 2.5 ms (4×4). Ranks exchange messages through memory they could have shared directly.

The best layouts are 1×1×16 (4.1 ms) and 2×1×8 (4.4 ms). With C = 1 there is no ring, and the bottom-up needs no row communication at all.

![](fig/strong_weak_scaling.png)

**Strong scaling (1 thread per rank).** Compute drops from 10.8 to 2.5 ms (`--all`) as P grows from 1 to 16, but exposed communication rises from 0.09 to 2.6 ms. So S(P) peaks at **P = 8: 2.3× over sequential** and falls at P = 16, where communication equals compute. Efficiency E(P) falls from 1.28 (P = 1, super-linear because our single-rank engine already beats the sequential code) to 0.11 at P = 16.

**Weak scaling (2^17 vertices per rank, scale 17→21).** Total throughput rises from 1.0 to 2.1 GTEPS at P = 4, then flattens. All ranks share one memory system, so adding ranks adds work without adding bandwidth. On a cluster each node brings its own memory, which is where Paper 16's weak scaling comes from.

### 6.3 Ablation (E5, 2×2 ranks × 4 threads, median of 3 interleaved runs)

![](fig/ablation.png)

Times are medians of 3 interleaved runs (spread about ±3 %). The base takes 7.86 ms.

**Paper 16 features (switched off one at a time):**

- **Degree reordering, dealt over ring segments, helps 9 %** (8.59 ms without it).
- **A plain sort is worse than no reordering** (9.04 ms). Exposed communication rises from 1.5 to 3.5 ms, because every hub lands in the first ring segment and ranks wait on each other in the synchronous ring. This is why we deal the sorted vertices.
- **The ring beats a row `Allreduce` by 7 %** (8.45 ms).
- **Bitmap-CSR is 7 % slower than plain CSR** here: each row lookup costs a popcount. It is a *memory* optimisation (§6.5), not a speed one.
- **Hub edge-range splitting is within noise** on this graph.

**Our extensions:**

- **AVX2 is the big win on R-MAT: 1.43×.** Kernel A skips 256 finished rows per `vptest`, which halves bottom-up compute (4.5 → 2.6 ms).
- **Adaptive, dedup, sparse, non-blocking and the density gate are neutral here** (0.98–1.05×). Each one targets a different case:
  - **Adaptive and dedup** were 3.6× and 2× in our first engine. They were compensating for a wrong vertex-count switching rule that kept hub levels top-down. With Beamer's edge test, hub levels go bottom-up and there is little left to fix.
  - **Sparse** pays on road graphs (2×, §6.8).
  - **The density gate** pays in memory (§6.5).
  - **Non-blocking** pays only with real network latency (§6.7).
- **All extensions: 6.08 ms, 1.29×.** Without reordering it is 5.51 ms (1.43×): once compute is this small, the parent remap that reordering needs (an n-element scatter on rank 0) costs more than reordering saves.

### 6.4 Eight graphs (E6)

![](fig/graph_suite.png)

| Graph | \|V\| | \|E\| | levels/BFS | seq (ms) | base 2×2×4 | opt 2×2×4 | opt 1×1×16 |
|---|---|---|---|---|---|---|---|
| R-MAT 16 / 18 / 20 | 65 k / 262 k / 1.05 M | 0.9 / 3.8 / 15.7 M | 6.0 / 6.3 / 6.6 | 1.09 / 4.88 / 18.7 | 0.80 / 2.17 / 7.82 | 0.67 / 1.79 / 6.19 | 0.58 / 1.13 / 5.49 |
| Amazon | 335 k | 0.93 M | 34 | 18.1 | 7.99 | 5.48 | **3.64** (5.0×) |
| web-Google | 876 k | 4.3 M | 16 | 25.8 | 13.5 | 10.7 | 9.10 |
| LiveJournal | 4.0 M | 34.7 M | 15 | 72.7 | 72.6 | 48.7 | **29.3** (2.5×) |
| roadNet-PA | 1.09 M | 1.5 M | 635 | 38.1 | 91.9 | 44.2 | 41.0 |
| roadNet-CA | 1.97 M | 2.8 M | 638 | 63.7 | 136.7 | 64.6 | 64.1 |

- **Small-diameter graphs (6–34 levels) gain 1.9–5×.** This holds for real graphs that Paper 16 never tested.
- **Road networks need about 635 levels per BFS.** The base is 2.1–2.4× slower than sequential; `--sparse` brings them level with it.

### 6.5 Memory (E7, 4×4 grid)

![](fig/memory.png)

**Bitmap-CSR shrinks the row index** by 42–51 % on R-MAT and by 68 % on road networks, whose 2-D blocks are almost empty.

**The density gate works as predicted.** The *diagonal* blocks of road networks and LiveJournal are 100 % dense (vertex locality), so the gate switches those ranks to CSR:

- roadNet-CA: 4 of 16 ranks;
- LiveJournal: 1 of 16;
- the result is a smaller index than all-Bitmap-CSR (roadNet-CA 8.99 vs 9.45 MiB);
- R-MAT stays fully on Bitmap-CSR.

**The cost of §4.2 is large.** DST(Orig) duplicates every column ID, so per-rank memory grows by **68–96 %** (R-MAT 20: 9.6 → 18.4 MiB per rank). Paper 16 does not quantify this; our proposal promised to.

### 6.6 Where the time goes (E8)

![](fig/phases.png)

On R-MAT, compute is 47–70 % of the time. On **LiveJournal**, 28–35 % of the time is **barrier wait, i.e. load imbalance**. Real graphs keep their ID locality (communities), so contiguous 2-D blocks receive very different work. R-MAT hides this because its vertices are randomly permuted.

**Fix: random vertex permutation (`--shuffle`, E10).** Graph500 permutes vertex IDs, and our proposal named block-cyclic distribution, for exactly this reason. We relabel loaded graphs randomly before partitioning (untimed, then reorder as usual).

![](fig/shuffle.png)

- **LiveJournal:** imbalance wait falls 3–5× (opt 4×4: 32.8 → 7.0 ms), and total time falls **13–23 %** (opt 4×4: 92 → 71 ms; base 2×2: 76 → 66 ms).
- **web-Google and Amazon:** already balanced, so the effect is neutral.
- **roadNet-CA:** IDs are geographic, so neighbours sit in nearby cache lines; shuffling removes that locality and compute rises 30 %.
- **R-MAT:** already permuted, so there is nothing to gain; shuffling only makes the final parent remap a random scatter (+0.6–1.3 ms).

So the permutation is a per-graph choice. We keep it opt-in.

### 6.7 Why overlap shows no gain on one machine (E9)

![](fig/overlap.png)

**What overlap can and cannot do.** Overlap hides communication *behind* computation. It saves at most the communication time it hides, and only if transfers progress while the cores compute. Three facts limit it on one machine:

1. **The ring carries little data.** A BFS has only 2–3 bottom-up levels. Each level sends C−1 ring messages of n/(R·C) bits, about 8–32 KB here.
2. **On shared memory a "message" is a memory copy taking microseconds.** Posting `Isend/Irecv` and polling with `Testall` costs about as much as it hides (0.04–0.16 ms of overlapped-call time).
3. **Most exposed communication is not in the ring.** It is in the top-down `Alltoallv` and the frontier collectives, which Ext 1 does not touch.

**Test with real latency (E9).** We forced MPICH to route every message through TCP (`MPIR_CVAR_NOLOCAL=1`, `UCX_TLS=tcp`, loopback interface). Communication then roughly doubles (1×4: 0.96 → 1.93 ms exposed), and every run is 30–45 % slower. Results by grid:

| Grid | Transport | Blocking ring | Non-blocking (K = 4) | Effect |
|---|---|---|---|---|
| 1×4 | shared memory | 9.56 ms | 9.47 ms | none (within noise) |
| 1×4 | TCP | 13.75 ms | **12.62 ms** | exposed ring comm 1.93 → 1.44 ms (−25 %), total **−8 %** |
| 2×2 | shared memory / TCP | 6.26 / 8.24 ms | 6.12 / 8.44 ms | neutral (short ring, C = 2) |
| 4×4 | shared memory | 8.4–10.9 ms | 8.6–11.0 ms | bimodal: OS placement of 16 ranks on P/E cores outweighs any effect |

1×4 is the grid with the longest ring (C = 4) and the most ring data, and there the overlap pays as soon as messages have real latency. With 4–8 chunks the extra calls cost 0.2–0.8 ms, so a short ring (2×2) gains nothing.

On a cluster, ring messages cross the network every level, and Paper 16's own 4C-substep pipelining exists for exactly this case. That is where Ext 1 is designed to help, and one machine cannot show it.

### 6.8 Why road networks are slow

Bulk-synchronous BFS pays a fixed cost every level, whatever the frontier size:

- an `Alltoall` + `Alltoallv`;
- a frontier exchange;
- one `Allreduce` for the direction test;
- bitmap updates.

R-MAT needs about 7 levels with frontiers of hundreds of thousands of vertices, so the cost is amortised. roadNet-CA needs **638 levels with a few hundred vertices each**, so the fixed cost dominates. The sequential BFS has no per-level synchronisation at all.

`--sparse` replaces the n-bit frontier exchange with a vertex-ID list on thin levels. That halves the time (roadNet-CA 136.7 → 64.6 ms), but the remaining ~640 synchronisations are inherent to level-synchronous BFS. Beating sequential here needs fewer synchronisations (asynchronous or level-coalescing BFS), which is outside Paper 16's design. The paper evaluates only Kronecker graphs.

### 6.9 Baseline profiling with perf: hotspots

`make profile` (`scripts/profile.sh`) builds the baselines with the same `-O3` flags plus `-g -fno-omit-frame-pointer`. It runs `perf record` and `perf report --sort srcline` on R-MAT 20. For counters it runs `perf stat` twice, with 1 root and with 257 roots, and takes the difference, so the counts cover the BFS only and not graph generation. The 1-thread runs are pinned to one P-core. Raw output is in `results/final/profile/`.

**`seq_bfs` (top-down, 116 ms per BFS):**

- `seq_bfs_top_down` takes 62 % of all cycles; graph generation takes the rest.
- **98 % of the function's samples are the 3-line neighbour loop, `seq_bfs.cpp:36–38`:**
    - line 37 (`v = col_idx[i]`): 30.7 %;
    - the `std::vector` reads inlined into these lines (`stl_vector.h:1254`: `row_ptr`, `col_idx`, `parent`): 18.7 %;
    - the loop bound on line 36: 9.4 %;
    - the `parent[v] < 0` test on line 38: 1.6 %.
- Sampling skid charges a load's stall to the next instruction, so the cost of the `parent[v]` misses shows up on lines 37–38 and the inlined reads.
- Counters: **IPC 0.90** (a P-core can retire 4–6 per cycle), 23.8 % LLC miss rate, 21.9 instructions and 32 B of DRAM traffic per edge.
- So the core spends most cycles waiting for random `parent[v]` loads.

**`seq_bfs` hybrid (24.7 ms):**

- The hot lines move to the top-down `parent[v]` check (`seq_bfs.cpp:92`) and to `bitmap_test`/`bitmap_set` (`avx2_bitmap.hpp:13–14`) in the bottom-up loop (lines 103–107).
- Instructions per edge fall 3.5× (21.9 → 6.3) and DRAM traffic falls 5.9× (484 → 82 MB per BFS). Beamer's switch removes work rather than speeding it up.

**`p16_csr_mpi` (4×4, 16 ranks, about 100 ms per BFS):**

- On the P-cores only **4 %** of cycles are in the program. 71 % are in the kernel (`entry_SYSCALL_64`, `__schedule`, `_copy_to_iter`), 13 % in `libmpich` and 6 % in `libc` `sched_yield`: ranks spin and copy inside MPI collectives.
- A PMPI interposer (`scripts/pmpi_time.c`, the same technique mpiP uses) times every MPI call. **63–65 % of BFS time is the `MPI_Allreduce` of the n-int `parent_cand` array at `p16_csr_mpi.cpp:218`**. Another 13–15 % is the frontier-bitmap `Allreduce` (line 214) and 8–9 % the final gather, so **85–89 % of the time is communication**.

This is exactly the Θ(n)-per-level traffic of §3. It is what Paper 16's design removes: one column `Alltoallv` of discovered pairs, a row ring of bitmap slices, and parents once per BFS. That is why `p16_base_mpi` is 3.4–7.2× faster than `p16_csr_mpi` on the same grids (E2).

### 6.10 Roofline and hardware limits

![](fig/roofline.png)

**Roof.** A STREAM triad gives the memory bandwidth: **15.3 GB/s on one core and 37.8 GB/s peak** (16 threads). Bandwidth grows only 2.5× from 1 to 16 threads. The roof for a code is that bandwidth × its measured intensity (traversed edges per DRAM byte, from `perf stat` LLC misses × 64 B).

| Code (R-MAT 20) | Edges / DRAM byte | Roof (GTEPS) | Measured (GTEPS) | % of roof | IPC |
|---|---|---|---|---|---|
| seq top-down, 1 core | 0.032 | 0.50 | 0.13 | 27 % | 0.90 |
| seq hybrid, 1 core | 0.191 | 2.92 | 0.60 | 20 % | 0.91 |
| `p16_base_mpi` 1×1 × 16 | 0.080 | 3.03 | 1.24 | 41 % | 0.74 |
| `p16_opt_hybrid --all` 1×1 × 16 | 0.089 | 3.35 | 1.96 | 59 % | 0.78 |

**Interpretation:**

- **All points sit under the bandwidth roof, and IPC is below 1.** Compute is not the limit; memory is.
- **One thread is latency-bound, not bandwidth-bound.** It uses only 3–4 GB/s of its 15.3 GB/s, because each `parent[v]` miss must return before the next dependent load issues.
- **Threads add memory-level parallelism.** They overlap misses until the shared memory system fills: 16 threads move 15.5 GB/s (base) and 22.2 GB/s (`--all`), 41–59 % of the roof.
- **The extensions use the bandwidth better.** `--all` raises intensity by only 11 %, but achieved bandwidth by 43 % (41 → 59 % of the roof).
- **Amdahl / Karp–Flatt.** On E1 the base reaches S(16) = 3.34 over its own 1-thread run. The Karp–Flatt serial fraction e = (1/S − 1/p)/(1 − 1/p) is 0.25, which Amdahl would read as a 4× cap. But e *falls* as p grows (0.67 at p = 2, 0.25 at p = 16), so this is not a fixed serial fraction. It is the bandwidth ceiling plus slower E-cores, as the Roofline shows.
- **What would help.** Higher speed needs either fewer bytes per edge (compression and better locality: Bitmap-CSR, reordering) or more bandwidth. Adding nodes adds both, which is Paper 16's setting.

## 7. Conclusion

We built every Paper 16 technique (§4.1–4.5) on commodity MPI + OpenMP with true distributed memory, and proved it exact on 484 configurations against a plain BFS.

**Extensions:**

- They make BFS up to **3.8× faster than a tuned sequential BFS** on one node (2.9 GTEPS).
- On real graphs they reach up to **5.0×**.

**Paper 16's 2-D communication** beats a naive 2-D scheme 3.4–7.2×.

**Measured limits:**

- BFS is memory-bound: perf shows IPC < 1, and the best run reaches 59 % of the STREAM bandwidth roof (§6.10).
- Overlap needs a real network to pay.
- Real graphs need a vertex permutation for load balance.
- High-diameter graphs need fewer synchronisations, not faster ones.

Multi-node runs are the natural next step: there the ring overlap, the 2-D partition and weak scaling all have something to gain.

## References

1. K. Ueno, T. Suzumura, N. Maruyama, K. Fujisawa, S. Matsuoka. Efficient Breadth-First Search on Massively Parallel and Distributed-Memory Machines. *Data Sci. Eng.* 2(1):22–35, 2017.
2. S. Beamer, K. Asanović, D. Patterson. Direction-Optimizing Breadth-First Search. SC'12.
3. S. Beamer, A. Buluç, K. Asanović, D. Patterson. Distributed-Memory BFS Revisited: Enabling Bottom-Up Search. IPDPSW'13.
4. A. Yoo et al. A Scalable Distributed Parallel BFS Algorithm on BlueGene/L. SC'05.
5. Graph500 specification v3.0 (graph500.org): R-MAT parameters and validation rules.
6. J. Leskovec, A. Krevl. SNAP Datasets: Stanford Large Network Dataset Collection, 2014.
7. suzumura/graph500 (Paper 16 code, Apache-2.0) and sbeamer/gapbs (BSD), consulted only; no code copied.

**Tools and AI disclosure.** We used GCC 16.2, MPICH 5.0.2, Python, matplotlib and WeasyPrint. AI assistants (Claude) were used for literature synthesis, code review, debugging help and editing. All measurements are our own (`make bench`). Every member reviewed and can explain the code.

**Contributions.**

- **Irtaza:** R-MAT generator, SNAP loader, MPI grid and communicators, distribution, Alltoallv, ring, Ext 1.
- **Zeeshan:** Bitmap-CSR, reordering and SRC/DST(Orig), density gate, Ext 2, memory audit.
- **Taha:** OpenMP kernels and hub balancing, Ext 3a, validator, tests and benchmarks.

<div class="appendix"></div>

## Appendix A. Bugs found by testing, and lessons

The exact-depth validator on non-square grids found these:

1. The top-down `Alltoallv` destination was correct only on square grids.
2. OpenMP races on shared bitmap words.
3. An adaptive controller that locked into one direction.
4. `--all` silently skipping SIMD.
5. A "non-blocking" exchange that sent 5× the data.
6. TEPS and root-selection errors.

Profiling with the phase timers found:

- **Beamer's test must count edges, not vertices.** The vertex test stayed top-down on hub frontiers; the edge test made the base 3× faster.
- **The parent remap must not allocate.** A fresh 4 MB array per BFS cost about a millisecond in page faults.
- **Degree reordering must be dealt over the ring segments**, not plainly sorted.

Every earlier number was withdrawn and re-measured after these fixes.
