# Design

How the 2-D hybrid BFS works, and where each piece of Paper 16 (Ueno et al., 2017)
and each of our extensions lives in the code.

## 1. Executables and code map

```
seq_bfs          sequential oracle + T_serial        src/seq_bfs.cpp
p16_csr_mpi      naive 2-D CSR baseline              src/p16_csr_mpi.cpp
p16_base_mpi     Paper 16 core                       src/p16_base_mpi.cpp   ─┐ thin mains:
p16_opt_hybrid   Paper 16 core + extensions          src/p16_opt_hybrid.cpp ─┘ bfs2d_main()

src/include/
  driver.hpp            CLI, graph setup, reorder, distribution, timing loop, report
  bfs2d.hpp             the engine: BFS2D (top-down, bottom-up ring, direction choice)
  dist_common.hpp       MPIGrid, block distribution, 2-D frontier exchange, parent gather
  bitmap_csr.hpp        Bitmap-CSR block + density gate
  avx2_bitmap.hpp       bitmap helpers, AVX2 Kernel A / B (+ scalar fallback)
  graph2d.hpp           CSRGraph, SNAP loader, R-MAT generator, reordering, roots, stats
  graph500_validator.hpp  Graph500 rules 1-5 + exact-depth rule 6
```

`p16_base_mpi` and `p16_opt_hybrid` run the **same engine**; with no flags
`p16_opt_hybrid` is the base. Every extension is an independent switch, so an
ablation changes exactly one thing.

## 2. Setup (untimed)

1. **Rank 0 builds the graph**: `generate_rmat` (Graph500 R-MAT, A=.57 B=C=.19,
   edgefactor 16, per-level noise, random vertex permutation) or `load_snap`.
   `CSRGraph::build` removes self-loops and duplicates and symmetrises.
2. **Degree reordering (Paper 16 §4.2)**: inside every row block, vertices are
   relabelled by decreasing degree (`degree_order_in_blocks`, `relabel`). The
   arrays SRC(Orig) (`rows_orig`) and DST(Orig) (`cols_orig`) keep the original
   IDs, so parent *values* are written as original IDs directly. Only the array
   *index* is mapped back once, after the gather on rank 0.
   **Dealt over ring segments:** a plain sort puts every hub in the first ring
   segment, so in each synchronous ring sub-step one rank holds all the
   low-degree (expensive) rows. We therefore deal the sorted vertices
   round-robin over the C segments. Each segment then gets the same degree mix,
   hubs first. On R-MAT 20 this is faster than a plain sort on every grid we
   measured (e.g. 2×2: 9.3 vs 10.1 ms; 1×4: 16.0 vs 19.9 ms).
   `--reorder-plain` keeps the plain sort for comparison. `--shuffle` first applies a
   random permutation (seeded), the equivalent of a cyclic distribution, so that
   community-structured graphs do not put whole communities on one rank (E10).
3. **Distribution**: rank 0 cuts the adjacency matrix into R×C blocks and sends
   each rank only its block `A[r][c]` (`distribute_blocks`). No rank except 0 ever
   sees the whole graph. Rank 0 keeps it only to validate.
4. Each rank builds its local matrix as **Bitmap-CSR (§4.1)**: a 1-bit-per-row
   bitmap, a 64-bit prefix count per bitmap word, and row starts for non-empty
   rows only. Row lookup is O(1): `prefix[r/64] + popcount(bitmap[r/64] & mask)`.

### Partitioning

```
             column block 0   column block 1   ...  (C blocks, contiguous)
row block 0   rank (0,0)       rank (0,1)
row block 1   rank (1,0)       rank (1,1)
   ...        (R blocks of 256-aligned size)
```

* rank = row·C + col; `row_comm` = my grid row (C ranks), `col_comm` = my grid column (R ranks).
* Rank (r,c) stores the edges (u,v) with u in row block r and v in column block c.
* Row blocks are multiples of 256 vertices, so each block and each ring segment
  starts on a 32-byte boundary of the global bitmaps. This makes them valid MPI
  buffers and aligned AVX2 operands.

## 3. One BFS (timed: barrier → levels → parents on rank 0)

Every rank holds three global n-bit bitmaps (`completed`, `frontier`, `next`).
Each level is one of:

### Top-down (§4.3, §4.5)
1. Collect my frontier rows: the sparse list if valid, otherwise a ctz walk of my
   row block.
2. Build tasks. Rows with ≥ 1000 edges are split into 512-edge ranges
   (**edge-range load balancing**), then OpenMP `schedule(dynamic)` takes over.
3. For each unvisited neighbour v, queue (v, parent) for the rank owning v's row
   block in my grid column.
4. Send everything with **one `MPI_Alltoallv` on `col_comm`**.
5. Owners apply the received pairs. An atomic OR on `next` lets exactly one
   thread claim v.
6. Exchange the frontier: OR the row slice over `row_comm`, then
   **`MPI_Allgatherv` on `col_comm`**. With `--sparse`, a thin level sends vertex
   IDs instead.

### Bottom-up: "rotate completed" ring (§4.4)
The C ranks of a grid row share the same rows but hold different column slices.
The row block is cut into C segments. In sub-step s, rank c scans segment
(c+s) mod C for unvisited rows with a frontier neighbour in its slice. It passes
the segment's `found` bits left and receives the next segment from the right.
After C sub-steps every segment has met every column slice. Each rank then holds
one finished segment, and one world `MPI_Allgatherv` builds the next frontier.

* base: blocking `MPI_Sendrecv`.
* **Ext 1** (`--nonblocking`): each segment is split into K chunks (4C sub-steps
  for K = 4, as proposed). Chunk j is sent with `MPI_Isend` as soon as it is
  scanned, the next sub-step is pre-posted with `MPI_Irecv` into a second buffer
  (double buffering), and scanning waits only for the chunk it needs.

Parents found in bottom-up stay on the rank that found them. Ranks of a grid row
find disjoint vertices, because the ring passes `found` along. One
`MPI_Reduce(MAX)` on `row_comm` plus a `Gatherv` per BFS collects them. Paper 16
batches these updates into one `Alltoallv` per level; we need no traffic at all
until the end.

### Direction choice
Beamer et al., as used by Paper 16: switch top-down → bottom-up when
m_f > m_u / α (edges incident to the frontier vs edges still unexplored, α = 15).
Switch back when n_f < n / β (β = 18). m_f costs one 8-byte `MPI_Allreduce` per level.

**Ext 3a** (`--adaptive`) adds two changes. It counts only non-isolated vertices
(about 40 % of an R-MAT graph is isolated). It also enters bottom-up only while
the frontier grows (×1.5) or is already dense (> 2 %), and returns once the
frontier is small *and* shrinking.

## 4. Extensions

| Flag | Idea | Effect it targets |
|---|---|---|
| `--nonblocking` | chunked, double-buffered Isend/Irecv ring | hides ring transfer behind scanning |
| `--simd` | Kernel A: `m & ~(completed \| found)` on 256 rows with one `vptest`; Kernel B: 8-wide `vpgatherdd` frontier probe for rows of degree ≥ 16 | bottom-up instruction count |
| `--adaptive` | guarded direction switch on non-isolated counts | fewer wasted bottom-up levels |
| `--density-gate` | Bitmap-CSR only if row density < 93.75 % (else CSR) | memory on dense blocks |
| `--dedup` | atomic per-level claim bitmap | stops hubs queuing the same v many times |
| `--sparse` | ID-list exchange when \|frontier\|·64 ≤ n | road graphs: thousands of thin levels |

## 5. Measurement

* Timed region: `MPI_Barrier` → BFS → parents on rank 0. Untimed: generation,
  loading, reordering, distribution, validation.
* The 32 roots come from one seeded sampler (non-isolated vertices), the same in
  every executable.
* TEPS = undirected edges in the traversed component / time, harmonic mean over
  roots (Graph500).
* Phases (max over ranks): compute, overlapped comm (non-blocking post/progress),
  exposed comm (blocked in collectives / Wait), and imbalance wait (barrier
  before each exchange, with `--profile` only).
* Memory per rank: matrix index, column IDs, orig-ID arrays, bitmaps. The plain
  CSR index is reported beside it for the audit.
