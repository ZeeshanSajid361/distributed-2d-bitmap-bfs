# 2-D MPI Grid & Non-Blocking Ring Pipeline Design (Ext 1)

**Owner:** Irtaza Kazmi (`23i-6001`) — MPI Systems & Ext 1 Lead  
**Files:** `src/include/dist_common.hpp`, `src/include/bfs2d.hpp`, `src/p16_csr_mpi.cpp`, `src/p16_opt_hybrid.cpp`

---

## 1. 2-D Process Grid & Alignment (`MPIGrid`)

The `R x C` logical process grid maps `MPI_COMM_WORLD` rank `r` to `(row = r / C, col = r % C)` and creates two orthogonal communicators via `MPI_Comm_split`:

- **`row_comm`** (size `C`, ordered by `col`): Used for top-down `MPI_Alltoallv` parent/edge exchanges and bottom-up ring rotation of completed/next-frontier segments.
- **`col_comm`** (size `R`, ordered by `row`): Used for `MPI_Allgatherv` to assemble the column's active frontier slice.

Row blocks are padded to `ROW_ALIGN = 256` vertices (4 x `uint64_t` words = 32 bytes), ensuring every ring segment and local bitmap slice is simultaneously a valid MPI buffer and a 32-byte aligned AVX2 operand.

---

## 2. Distributed Block Loading (`distribute_blocks`)

Only rank 0 reads SNAP edge lists or generates Kronecker R-MAT graphs via `CSRGraph`. `distribute_blocks()` scatters each `(row, col)` submatrix `A[row][col]` (edges `(u, v)` with `u` in row block `row` and `v` in column block `col`) to its owning rank, along with `rows_orig` (`SRC(Orig)`) and `cols_orig` (`DST(Orig)`) when degree reordering is enabled.

---

## 3. Ext 1: Chunked Double-Buffered Non-Blocking Ring (`--nonblocking`)

In the baseline bottom-up step (`bfs2d.hpp`), each rank rotates its row segment around `row_comm` in `C - 1` blocking `MPI_Sendrecv` calls.

With `--nonblocking` (default `K = 4` chunks via `--chunks K`), each segment of `segw` words is partitioned into `K` aligned sub-chunks (`sub` words, multiple of 4):

1. Before scanning sub-step `s`, `MPI_Waitall` drains `sprev` (previous sends from `ring[cur ^ 1]`) and pre-posts `K` `MPI_Irecv` requests (`rnext`) from the right neighbor `(col + 1) % C` into `ring[cur ^ 1]`.
2. For each chunk `j = 0 .. K - 1`:
   - `MPI_Wait` ensures chunk `j` of the current sub-step has arrived from the right neighbor (`rcur[j]`).
   - `bu_range()` scans local rows against chunk `j` in `ring[cur]`.
   - `MPI_Isend` immediately dispatches chunk `j` to the left neighbor `(col - 1 + C) % C`, and `MPI_Testall` drives progress on `rnext`.
3. After all `C` sub-steps, a single `MPI_Allgatherv` on `MPI_COMM_WORLD` gathers the updated `next` frontier bitmaps across all ranks.
