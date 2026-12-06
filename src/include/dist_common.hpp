// =============================================================================
// dist_common.hpp — 2-D process grid, block distribution, frontier exchange
// CS-3006 PDC Project | Section D | ITZ16_D_16
//
// Decomposition (Paper 16 §3, 2-D partitioning):
//   * R x C grid, rank = row*C + col; row_comm = my grid row (C ranks, ordered
//     by col), col_comm = my grid column (R ranks, ordered by row).
//   * Block A[r][c] = edges (u,v), u in ROW block r, v in COLUMN block c.
//   * Row blocks are multiples of 256 vertices -> every row block (and every
//     ring segment) starts on a 32-byte boundary of the global bitmaps, so
//     slices are valid MPI buffers AND aligned AVX2 operands.
//   * Global bitmaps are padded to PW = ceil(n/256)*4 words.
//
// Memory: only rank 0 ever holds the whole graph (to generate/load it and to
// validate). Every rank receives ONLY its block (distribute_blocks), so the
// per-rank memory reported is real distributed-memory usage.
// =============================================================================
#pragma once
#include <mpi.h>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include "graph2d.hpp"

static constexpr int ROW_ALIGN = 256;          // vertices = 4 x uint64 = one AVX2 register

inline int pad_words(int n) { return ((n + ROW_ALIGN - 1) / ROW_ALIGN) * (ROW_ALIGN / 64); }

struct MPIGrid {
    int R, C, P, rank, row, col;
    MPI_Comm row_comm, col_comm;

    MPIGrid(int R_, int C_) : R(R_), C(C_) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &P);
        if (R < 1 || C < 1 || P != R * C) {
            if (rank == 0) std::cerr << "[ERROR] --grid " << R << "x" << C << " needs "
                                     << R * C << " MPI ranks, got " << P << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        row = rank / C; col = rank % C;
        // Split world into row communicators (ordered by col for ring/Alltoallv)
        // and column communicators (ordered by row for frontier Allgatherv).
        MPI_Comm_split(MPI_COMM_WORLD, row, col, &row_comm);
        MPI_Comm_split(MPI_COMM_WORLD, col, row, &col_comm);
    }
    void free_comms() { MPI_Comm_free(&row_comm); MPI_Comm_free(&col_comm); }

    // ---- row blocks (aligned) ----
    static int row_blk(int n, int R) {
        int b = (n + R - 1) / R;
        return ((b + ROW_ALIGN - 1) / ROW_ALIGN) * ROW_ALIGN;
    }
    int row_block_of(int v, int n) const { return std::min(v / row_blk(n, R), R - 1); }
    int row_start_of(int r, int n) const { return std::min(n, r * row_blk(n, R)); }
    int row_size_of(int r, int n)  const { return std::max(0, std::min(row_blk(n, R), n - row_start_of(r, n))); }
    // ---- column blocks ----
    int col_blk(int n) const { return (n + C - 1) / C; }
    int col_start_of(int c, int n) const { return std::min(n, c * col_blk(n)); }
    int col_size_of(int c, int n)  const { return std::max(0, std::min(col_blk(n), n - col_start_of(c, n))); }
    // ---- ring segments of a row block (bottom-up rotation, Paper 16 §4.4) ----
    // A row block is cut into C segments of seg_words(r) words (multiple of 4).
    int local_words_of(int r, int n) const { return pad_words(row_size_of(r, n)); }
    int seg_words_of(int r, int n) const {
        int lw = local_words_of(r, n);
        return std::max(4, ((lw + C - 1) / C + 3) / 4 * 4);
    }
};

// ---------------------------------------------------------------------------
// The local 2-D block as received from rank 0.
// ---------------------------------------------------------------------------
struct LocalBlock {
    int n = 0, n_rows = 0, row_start = 0, n_cols = 0, col_start = 0;
    long long n_active = 0;              // global number of non-isolated vertices
    std::vector<int> row_deg;            // local degree of each local row
    std::vector<int> cols;               // neighbour IDs, row by row
    std::vector<int> cols_orig;          // DST(Orig) (only with reordering)
    std::vector<int> rows_orig;          // SRC(Orig) (only with reordering)
};

// rank 0: G is the (possibly relabeled) graph, orig_of maps relabeled -> original
// ID (empty = no reordering). Every rank returns its own block.
inline void distribute_blocks(const MPIGrid& g, const CSRGraph* G,
                              const std::vector<int>* orig_of, LocalBlock& out)
{
    int n = (g.rank == 0) ? G->n : 0;
    long long act = 0;
    if (g.rank == 0) for (int v = 0; v < n; v++) act += G->degree[v] > 0;
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&act, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    int with_orig = (g.rank == 0 && orig_of && !orig_of->empty()) ? 1 : 0;
    MPI_Bcast(&with_orig, 1, MPI_INT, 0, MPI_COMM_WORLD);

    out.n = n; out.n_active = act;
    out.n_rows = g.row_size_of(g.row, n); out.row_start = g.row_start_of(g.row, n);
    out.n_cols = g.col_size_of(g.col, n); out.col_start = g.col_start_of(g.col, n);

    if (g.rank == 0) {
        for (int p = g.P - 1; p >= 0; p--) {          // rank 0's own block last (kept)
            int r = p / g.C, c = p % g.C;
            int rs = g.row_start_of(r, n), nr = g.row_size_of(r, n);
            int cs = g.col_start_of(c, n), ce = cs + g.col_size_of(c, n);
            std::vector<int> deg(nr), cols, co, ro;
            for (int lu = 0; lu < nr; lu++) {
                int u = rs + lu, d = 0;
                for (int k = G->row_ptr[u]; k < G->row_ptr[u + 1]; k++) {
                    int v = G->col_idx[k];
                    if (v >= cs && v < ce) { cols.push_back(v); if (with_orig) co.push_back((*orig_of)[v]); d++; }
                }
                deg[lu] = d;
            }
            if (with_orig) { ro.resize(nr); for (int lu = 0; lu < nr; lu++) ro[lu] = (*orig_of)[rs + lu]; }
            if (p == 0) {
                out.row_deg = std::move(deg); out.cols = std::move(cols);
                out.cols_orig = std::move(co); out.rows_orig = std::move(ro);
            } else {
                long long ne = (long long)cols.size();
                MPI_Send(&ne, 1, MPI_LONG_LONG, p, 1, MPI_COMM_WORLD);
                MPI_Send(deg.data(), nr, MPI_INT, p, 2, MPI_COMM_WORLD);
                MPI_Send(cols.data(), (int)ne, MPI_INT, p, 3, MPI_COMM_WORLD);
                if (with_orig) {
                    MPI_Send(co.data(), (int)ne, MPI_INT, p, 4, MPI_COMM_WORLD);
                    MPI_Send(ro.data(), nr, MPI_INT, p, 5, MPI_COMM_WORLD);
                }
            }
        }
    } else {
        long long ne;
        MPI_Recv(&ne, 1, MPI_LONG_LONG, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        out.row_deg.resize(out.n_rows); out.cols.resize(ne);
        MPI_Recv(out.row_deg.data(), out.n_rows, MPI_INT, 0, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(out.cols.data(), (int)ne, MPI_INT, 0, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (with_orig) {
            out.cols_orig.resize(ne); out.rows_orig.resize(out.n_rows);
            MPI_Recv(out.cols_orig.data(), (int)ne, MPI_INT, 0, 4, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(out.rows_orig.data(), out.n_rows, MPI_INT, 0, 5, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
}

// ---------------------------------------------------------------------------
// 2-D frontier exchange: `next` (PW words) has bits only in my row block.
//   1. OR my row-block slice across my grid row   (C ranks, n/R bits)
//   2. gather the R row-block slices along my column (R ranks)
// ---------------------------------------------------------------------------
inline void exchange_frontier_2d(const MPIGrid& g, int n, uint64_t* next)
{
    int w0 = g.row_start_of(g.row, n) / 64, nw = g.local_words_of(g.row, n);
    if (g.C > 1 && nw > 0)
        MPI_Allreduce(MPI_IN_PLACE, next + w0, nw, MPI_UINT64_T, MPI_BOR, g.row_comm);
    if (g.R > 1) {
        std::vector<int> cnt(g.R), dsp(g.R);
        for (int r = 0; r < g.R; r++) { dsp[r] = g.row_start_of(r, n) / 64; cnt[r] = g.local_words_of(r, n); }
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, next, cnt.data(), dsp.data(),
                       MPI_UINT64_T, g.col_comm);
    }
}

// ---------------------------------------------------------------------------
// Collect the parent array on rank 0 (indexed by ORIGINAL vertex ID) into
// `out`. parent_local values are already original IDs. Ranks of one grid row
// may hold different valid parents; MAX picks one deterministically.
// `rowp`, `all` and `out` are caller-owned and reused across BFS runs, so the
// timed region never pays first-touch page faults for fresh n-int arrays.
// ---------------------------------------------------------------------------
inline void gather_parents_root(const MPIGrid& g, int n, const std::vector<int>& parent_local,
                                const std::vector<int>& orig_of_root, std::vector<int>& rowp,
                                std::vector<int>& all, std::vector<int>& out)
{
    int nr = (int)parent_local.size();
    rowp.resize(g.col == 0 ? nr : 0);
    MPI_Reduce(parent_local.data(), g.col == 0 ? rowp.data() : nullptr, nr, MPI_INT, MPI_MAX, 0, g.row_comm);
    std::vector<int> cnt(g.P, 0), dsp(g.P, 0);
    for (int r = 0; r < g.R; r++) { cnt[r * g.C] = g.row_size_of(r, n); dsp[r * g.C] = g.row_start_of(r, n); }
    bool remap = g.rank == 0 && !orig_of_root.empty();
    std::vector<int>& dst = remap ? all : out;
    dst.resize(g.rank == 0 ? n : 0);
    MPI_Gatherv(g.col == 0 ? rowp.data() : nullptr, g.col == 0 ? nr : 0, MPI_INT,
                dst.data(), cnt.data(), dsp.data(), MPI_INT, 0, MPI_COMM_WORLD);
    if (!remap) return;
    // relabelled -> original index (scattered writes: parallel, timed region)
    out.resize(n);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) out[orig_of_root[i]] = all[i];
}

// Aligned, zeroed buffer of `words` uint64 (+ slack for 256-bit loads).
inline uint64_t* alloc_bits(size_t words) {
    size_t bytes = ((words * 8 + 31) / 32) * 32 + 64;
    uint64_t* p = (uint64_t*)std::aligned_alloc(32, bytes);
    std::memset(p, 0, bytes);
    return p;
}
