// =============================================================================
// p16_csr_mpi.cpp  –  Baseline 1a: 2-D Distributed Standard-CSR Hybrid BFS
// CS-3006 PDC Project | Section D | ITZ16_D_16
// Phase 2 | Owner: Irtaza Kazmi (MPI skeleton), Zeeshan validates memory
//
// 2-D block-cyclic partitioned MPI+OpenMP direction-optimizing BFS.
// Uses standard CSR (no Bitmap-CSR optimization yet).
// Establishes the communication skeleton for p16_base_mpi.
// =============================================================================
#include "include/graph2d.hpp"
#include "include/avx2_bitmap.hpp"
#include "include/graph500_validator.hpp"

#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <cstdlib>

// ---------------------------------------------------------------------------
// MPIGrid: MPI-aware 2-D processor grid
// ---------------------------------------------------------------------------
struct MPIGrid {
    int R, C, P;
    int rank, row, col;
    MPI_Comm world, row_comm, col_comm;

    MPIGrid(int R_, int C_) : R(R_), C(C_), P(R_*C_) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &P);
        if (P != R * C) {
            if (rank == 0)
                std::cerr << "[ERROR] Grid " << R << "x" << C
                          << " requires " << R*C << " ranks, got " << P << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        row  = rank / C;
        col  = rank % C;
        world = MPI_COMM_WORLD;
        // Create row communicator (all ranks with same row index)
        MPI_Comm_split(MPI_COMM_WORLD, row, col, &row_comm);
        // Create col communicator (all ranks with same col index)
        MPI_Comm_split(MPI_COMM_WORLD, col, row, &col_comm);
    }

    void free_comms() {
        MPI_Comm_free(&row_comm);
        MPI_Comm_free(&col_comm);
    }
    ~MPIGrid() {} // comms freed explicitly via free_comms() before MPI_Finalize

    // Global vertex → owner row-block rank index (which row of grid owns v)
    int row_block_of(int v, int n) const {
        int blk = (n + R - 1) / R;
        return std::min(v / blk, R - 1);
    }
    // Global vertex → owner col-block rank index
    int col_block_of(int v, int n) const {
        int blk = (n + C - 1) / C;
        return std::min(v / blk, C - 1);
    }
    // Owner rank of edge (u,v) in 2-D block-cyclic
    int edge_owner(int u, int v, int n) const {
        return row_block_of(u, n) * C + col_block_of(v, n);
    }
    // Global vertex → local index within this rank's row-block
    int local_row(int v, int n) const {
        int blk = (n + R - 1) / R;
        return v - row_block_of(v, n) * blk;
    }
    int local_col(int v, int n) const {
        int blk = (n + C - 1) / C;
        return v - col_block_of(v, n) * blk;
    }
    int row_blk_start(int n) const { return row * ((n + R - 1) / R); }
    int col_blk_start(int n) const { return col * ((n + C - 1) / C); }
    int row_blk_size(int n)  const {
        int blk = (n + R - 1) / R;
        int start = row * blk;
        return std::min(blk, n - start);
    }
    int col_blk_size(int n) const {
        int blk = (n + C - 1) / C;
        int start = col * blk;
        return std::min(blk, n - start);
    }
};

// ---------------------------------------------------------------------------
// LocalSubmatrix: CSR submatrix owned by this rank
// Rows = row-block vertices, Cols = column-block vertices (global col IDs stored)
// ---------------------------------------------------------------------------
struct LocalSubmatrix {
    int n_rows, n_cols;
    std::vector<int> row_ptr;    // size n_rows+1
    std::vector<int> col_idx;    // global destination vertex IDs

    void build(const MPIGrid& grid, const CSRGraph& g) {
        int n = g.n;
        n_rows = grid.row_blk_size(n);
        n_cols = grid.col_blk_size(n);
        int row_start = grid.row_blk_start(n);
        int col_start = grid.col_blk_start(n);
        int col_end   = col_start + n_cols;

        row_ptr.assign(n_rows + 1, 0);
        // Count edges in this rank's submatrix
        for (int lu = 0; lu < n_rows; lu++) {
            int u = row_start + lu;
            for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++) {
                int v = g.col_idx[i];
                if (v >= col_start && v < col_end)
                    row_ptr[lu + 1]++;
            }
        }
        // Prefix sum
        for (int i = 0; i < n_rows; i++) row_ptr[i+1] += row_ptr[i];
        col_idx.resize(row_ptr[n_rows]);

        // Fill edges (store global col vertex IDs)
        std::vector<int> pos(n_rows, 0);
        for (int lu = 0; lu < n_rows; lu++) {
            int u = row_start + lu;
            for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++) {
                int v = g.col_idx[i];
                if (v >= col_start && v < col_end)
                    col_idx[row_ptr[lu] + pos[lu]++] = v;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Distributed Hybrid BFS
// ---------------------------------------------------------------------------
struct DistBFS_CSR {
    const MPIGrid&      grid;
    const LocalSubmatrix& sub;
    int n;                        // global vertex count
    int n_rows, n_cols;
    int row_start, col_start;

    // parent_local: row-block local (size n_rows), parent for vertices I own by row
    std::vector<int> parent_local;   // size n_rows
    // parent_global_col: col-block local (size n), top-down parent candidates
    //   rank (r,c) records parent(v)=u whenever it discovers v via edge u->v in col-block c
    std::vector<int> parent_cand;    // size n, one slot per global vertex

    // Bitmaps (global size, every rank stores full bitmap for communication)
    int n_bmp_words;
    std::vector<uint64_t> frontier_bmp;   // global frontier
    std::vector<uint64_t> next_bmp;       // next frontier (local contributions)
    std::vector<uint64_t> visited_bmp;    // globally visited

    DistBFS_CSR(const MPIGrid& g_, const LocalSubmatrix& s_, int n_)
        : grid(g_), sub(s_), n(n_),
          n_rows(s_.n_rows), n_cols(s_.n_cols)
    {
        row_start  = grid.row_blk_start(n);
        col_start  = grid.col_blk_start(n);
        n_bmp_words = bitmap_words(n);

        parent_local.assign(n_rows, -1);
        parent_cand.assign(n, -1);
        frontier_bmp.assign(n_bmp_words, 0ULL);
        next_bmp.assign(n_bmp_words, 0ULL);
        visited_bmp.assign(n_bmp_words, 0ULL);
    }

    // Run BFS from global source vertex
    std::vector<int> run(int source) {
        // Reset
        parent_local.assign(n_rows, -1);
        parent_cand.assign(n, -1);
        bitmap_zero(frontier_bmp.data(), n_bmp_words);
        bitmap_zero(visited_bmp.data(), n_bmp_words);

        // Initialize source
        bitmap_set(frontier_bmp.data(), source);
        bitmap_set(visited_bmp.data(), source);
        // source's parent is itself
        parent_cand[source] = source;
        if (source >= row_start && source < row_start + n_rows)
            parent_local[source - row_start] = source;

        int frontier_size = 1;
        int undiscovered  = n - 1;
        bool bottom_up    = false;
        const int ALPHA = 15, BETA = 18;

        while (frontier_size > 0) {
            bitmap_zero(next_bmp.data(), n_bmp_words);

            // Decide direction
            if (!bottom_up && frontier_size > undiscovered / ALPHA) bottom_up = true;
            if (bottom_up  && frontier_size < n / BETA)             bottom_up = false;

            if (!bottom_up) {
                _top_down_step();
            } else {
                _bottom_up_step();
            }

            // --- Global OR-reduce next_bmp across all ranks ---
            MPI_Allreduce(MPI_IN_PLACE, next_bmp.data(), n_bmp_words,
                          MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD);

            // --- Global MAX-reduce parent_cand so all ranks agree on parent assignments ---
            MPI_Allreduce(MPI_IN_PLACE, parent_cand.data(), n,
                          MPI_INT, MPI_MAX, MPI_COMM_WORLD);

            // Remove already-visited from next
            for (int w = 0; w < n_bmp_words; w++)
                next_bmp[w] &= ~visited_bmp[w];

            // After frontier is settled, update parent_local for my row-block vertices
            for (int lv = 0; lv < n_rows; lv++) {
                int v = row_start + lv;
                if (parent_local[lv] < 0 && parent_cand[v] >= 0)
                    parent_local[lv] = parent_cand[v];
            }

            // Count next frontier size (next_bmp is globally OR-reduced, same everywhere)
            long long next_size = bitmap_popcount(next_bmp.data(), n_bmp_words);

            // Update visited
            for (int w = 0; w < n_bmp_words; w++)
                visited_bmp[w] |= next_bmp[w];

            undiscovered  -= next_size;
            frontier_size  = (int)next_size;
            std::swap(frontier_bmp, next_bmp);
        }

        // --- Gather full parent array (robust Allgatherv on WORLD) ---
        // parent_local is already row-reduced (each rank owns its row-block)
        // Step 1: row-reduce to reconcile any remaining differences across cols
        std::vector<int> row_parent(n_rows);
        MPI_Allreduce(parent_local.data(), row_parent.data(), n_rows,
                      MPI_INT, MPI_MAX, grid.row_comm);

        // Step 2: Allgatherv on WORLD — only col=0 ranks send their row-blocks
        int block = (n + grid.R - 1) / grid.R;
        std::vector<int> world_counts(grid.P, 0), world_displs(grid.P+1, 0);
        for (int r = 0; r < grid.R; r++) {
            world_counts[r * grid.C] = std::min(block, n - r * block);
        }
        for (int r = 0; r < grid.P; r++) world_displs[r+1] = world_displs[r] + world_counts[r];

        int my_count = (grid.col == 0) ? n_rows : 0;
        std::vector<int> global_parent(n, -1);
        MPI_Allgatherv(my_count > 0 ? row_parent.data() : nullptr,
                       my_count, MPI_INT,
                       global_parent.data(), world_counts.data(), world_displs.data(),
                       MPI_INT, MPI_COMM_WORLD);
        return global_parent;
    }

private:
    void _top_down_step() {
        // For each frontier vertex u in my row-block: scan edges to col-block c
        // Record parent candidate for newly-discovered v
        for (int lu = 0; lu < n_rows; lu++) {
            int u = row_start + lu;
            if (!bitmap_test(frontier_bmp.data(), u)) continue;
            for (int i = sub.row_ptr[lu]; i < sub.row_ptr[lu+1]; i++) {
                int v = sub.col_idx[i];
                if (!bitmap_test(visited_bmp.data(), v) &&
                    !bitmap_test(next_bmp.data(), v)) {
                    bitmap_set(next_bmp.data(), v);
                    // Record parent candidate; will be globally max-reduced
                    if (parent_cand[v] < 0)
                        parent_cand[v] = u;
                }
            }
        }
    }

    void _bottom_up_step() {
        // For each unvisited vertex v in my row-block: check col-block neighbors
        for (int lv = 0; lv < n_rows; lv++) {
            int v = row_start + lv;
            if (bitmap_test(visited_bmp.data(), v)) continue;
            for (int i = sub.row_ptr[lv]; i < sub.row_ptr[lv+1]; i++) {
                int u = sub.col_idx[i];
                if (bitmap_test(frontier_bmp.data(), u)) {
                    bitmap_set(next_bmp.data(), v);
                    if (parent_cand[v] < 0) parent_cand[v] = u;
                    break;
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // --- Parse args ---
    int  R = 2, C = 2, scale = 16, edgefactor = 16, n_roots = 32;
    bool validate    = true;
    bool verbose     = false;
    std::string graph_file = "";
    std::string graph_type = "rmat"; // rmat | snap | edgelist

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        
        if (a == "--grid" && i+1 < argc) {
            std::string g = argv[++i];
            auto xp = g.find('x');
            R = std::stoi(g.substr(0, xp)); C = std::stoi(g.substr(xp+1));
        }
        else if (a == "--scale"  && i+1 < argc) scale      = std::stoi(argv[++i]);
        else if (a == "--graph"  && i+1 < argc) { graph_file = argv[++i]; graph_type = "snap"; }
        else if (a == "--roots"  && i+1 < argc) n_roots    = std::stoi(argv[++i]);
        else if (a == "--no-validate")           validate   = false;
        else if (a == "--verbose")               verbose    = true;
    }

    // --- Build graph (rank 0 generates, then broadcasts) ---
    int n_global = 0;
    std::vector<int> bcast_row_ptr, bcast_col_idx;

    if (world_rank == 0) {
        CSRGraph g;
        if (graph_type == "snap") {
            std::cout << "[p16_csr_mpi] Loading SNAP: " << graph_file << "\n";
            g.load_snap(graph_file);
        } else {
            std::cout << "[p16_csr_mpi] Generating R-MAT Scale=" << scale
                      << " ef=" << edgefactor << " Grid=" << R << "x" << C << "\n";
            g = generate_rmat(scale, edgefactor);
        }
        n_global = g.n;
        bcast_row_ptr = g.row_ptr;
        bcast_col_idx = g.col_idx;
        std::cout << "  Vertices=" << g.n << " Edges=" << g.m << "\n";
        std::cout << "  Ranks=" << world_size << " Grid=" << R << "x" << C << "\n\n";
    }

    // Broadcast graph
    MPI_Bcast(&n_global, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int row_ptr_sz = n_global + 1, col_idx_sz = 0;
    if (world_rank != 0) bcast_row_ptr.resize(row_ptr_sz);
    MPI_Bcast(bcast_row_ptr.data(), row_ptr_sz, MPI_INT, 0, MPI_COMM_WORLD);
    col_idx_sz = bcast_row_ptr[n_global];
    if (world_rank != 0) bcast_col_idx.resize(col_idx_sz);
    MPI_Bcast(bcast_col_idx.data(), col_idx_sz, MPI_INT, 0, MPI_COMM_WORLD);

    // Reconstruct local CSRGraph
    CSRGraph g_global;
    g_global.n       = n_global;
    g_global.row_ptr = bcast_row_ptr;
    g_global.col_idx = bcast_col_idx;
    g_global.m       = col_idx_sz / 2;
    g_global.degree.resize(n_global);
    for (int v = 0; v < n_global; v++)
        g_global.degree[v] = g_global.row_ptr[v+1] - g_global.row_ptr[v];

    // --- Setup grid and local submatrix ---
    MPIGrid     grid(R, C);
    LocalSubmatrix sub;
    sub.build(grid, g_global);

    if (verbose && world_rank == 0)
        std::cout << "[Grid] Rank " << grid.rank << " (" << grid.row << "," << grid.col << ")"
                  << " rows=" << sub.n_rows << " cols=" << sub.n_cols
                  << " local_edges=" << sub.row_ptr[sub.n_rows] << "\n";

    // --- Select BFS roots ---
    std::vector<int> roots;
    if (world_rank == 0) {
        std::mt19937 rng(1234);
        for (int v = 0; v < n_global && (int)roots.size() < n_roots; v++)
            if (g_global.degree[v] > 0) roots.push_back(v);
        if ((int)roots.size() > n_roots) roots.resize(n_roots);
        std::shuffle(roots.begin(), roots.end(), rng);
    }
    int n_roots_actual = (int)roots.size();
    MPI_Bcast(&n_roots_actual, 1, MPI_INT, 0, MPI_COMM_WORLD);
    roots.resize(n_roots_actual);
    MPI_Bcast(roots.data(), n_roots_actual, MPI_INT, 0, MPI_COMM_WORLD);

    // --- Run BFS ---
    DistBFS_CSR bfs(grid, sub, n_global);
    double total_time = 0.0;
    int passed = 0, failed = 0;

    for (int ri = 0; ri < (int)roots.size(); ri++) {
        int root = roots[ri];
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        auto parent = bfs.run(root);
        double t1 = MPI_Wtime();
        double elapsed = t1 - t0;
        total_time += elapsed;

        if (validate && world_rank == 0) {
            bool ok = validate_bfs_tree(g_global, parent, root, verbose);
            if (ok) passed++; else failed++;
            if (verbose || (ri < 3))
                std::cout << "[root=" << std::setw(6) << root << "] "
                          << std::fixed << std::setprecision(6) << elapsed << "s "
                          << (ok ? "PASS" : "FAIL") << "\n";
        }
    }

    if (world_rank == 0) {
        double harm_teps = (double)n_roots_actual
                         / total_time
                         * (double)(g_global.m * 2);
        std::cout << "\n=== p16_csr_mpi Results ===\n";
        std::cout << "  Grid       : " << R << "x" << C << "\n";
        std::cout << "  Roots      : " << n_roots_actual << "\n";
        std::cout << "  Total time : " << std::fixed << std::setprecision(4) << total_time << " s\n";
        std::cout << "  Avg time   : " << total_time / n_roots_actual << " s\n";
        std::cout << "  Harm. TEPS : " << std::scientific << std::setprecision(3) << harm_teps << "\n";
        if (validate)
            std::cout << "  Validate   : PASS=" << passed << " FAIL=" << failed << "\n";
        // Per-rank memory
        long long local_mem = (long long)(sub.row_ptr.size() + sub.col_idx.size()) * 4;
        std::cout << "  Local CSR  : " << local_mem / 1024 / 1024 << " MiB/rank (approx)\n";
    }

    grid.free_comms();
    MPI_Finalize();
    return 0;
}

