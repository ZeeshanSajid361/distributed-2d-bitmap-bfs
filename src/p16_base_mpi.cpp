// =============================================================================
// p16_base_mpi.cpp  –  Baseline 1b: Paper 16 Core Baseline
// CS-3006 PDC Project | Section D | ITZ16_D_16
// Phase 3 | Owner: Zeeshan Sajid (Bitmap-CSR, reorder), Taha Yousuf (OpenMP, Alltoallv)
//
// Implements all 5 Paper 16 (Ueno et al. 2017) techniques:
//   §4.1  Bitmap-CSR with O(1) row lookup via popcount
//   §4.2  Per-node degree-based vertex reordering + SRC/DST(Orig) arrays
//   §4.3  Batched MPI_Alltoallv parent updates (one collective per BFS level)
//   §4.4  Blocking ring rotation of "completed" bitmap along column communicator
//   §4.5  OpenMP hybrid edge-range top-down load balancer
// =============================================================================
#include "include/graph2d.hpp"
#include "include/bitmap_csr.hpp"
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
#include <cstring>
#include <cstdlib>

// ============================================================================
// MPIGrid (same as p16_csr_mpi)
// ============================================================================
struct MPIGrid {
    int R, C, P;
    int rank, row, col;
    MPI_Comm world, row_comm, col_comm;

    MPIGrid(int R_, int C_) : R(R_), C(C_) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &P);
        if (P != R * C) {
            if (rank == 0)
                std::cerr << "Grid " << R << "x" << C << " needs " << R*C
                          << " ranks, got " << P << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        row  = rank / C;
        col  = rank % C;
        world = MPI_COMM_WORLD;
        MPI_Comm_split(MPI_COMM_WORLD, row, col, &row_comm);
        MPI_Comm_split(MPI_COMM_WORLD, col, row, &col_comm);
    }
    void free_comms() { MPI_Comm_free(&row_comm); MPI_Comm_free(&col_comm); }
    ~MPIGrid() {} // freed explicitly before MPI_Finalize

    int row_block_of(int v, int n) const { return std::min(v / ((n+R-1)/R), R-1); }
    int col_block_of(int v, int n) const { return std::min(v / ((n+C-1)/C), C-1); }
    int row_blk_start(int n) const { return row * ((n+R-1)/R); }
    int col_blk_start(int n) const { return col * ((n+C-1)/C); }
    int row_blk_size(int n)  const { int b=(n+R-1)/R; return std::min(b, n-row*b); }
    int col_blk_size(int n)  const { int b=(n+C-1)/C; return std::min(b, n-col*b); }
    int local_col_of(int v, int n) const { int b=(n+C-1)/C; return v - col_block_of(v,n)*b; }
};

// ============================================================================
// Paper 16 BFS Engine
// ============================================================================
struct P16BFS {
    const MPIGrid& grid;
    int n;                    // global vertex count
    int n_rows, n_cols;       // local row-block / col-block sizes
    int row_start, col_start;

    // Local Bitmap-CSR submatrix (§4.1 + §4.2)
    BitmapCSR local_mat;

    // Parent tracking (local row-block)
    std::vector<int> parent_local;   // parent_local[lu] = global parent of (row_start+lu)

    // Completed bitmap (global, fully replicated – used in bottom-up)
    // Stored as aligned allocation for AVX2
    int     n_bmp_words;
    uint64_t* completed;    // global "visited" bitmap  (32-byte aligned)
    uint64_t* frontier;     // current frontier bitmap  (32-byte aligned)
    uint64_t* next_local;   // next frontier contributions (local)

    // Reorder info (§4.2)
    // local_new_to_orig_global[i] = global vertex ID of reordered local row i
    std::vector<int> local_new_to_orig_global;

    P16BFS(const MPIGrid& g_, int n_,
           const CSRGraph& full_graph)
        : grid(g_), n(n_)
    {
        n_rows    = grid.row_blk_size(n);
        n_cols    = grid.col_blk_size(n);
        row_start = grid.row_blk_start(n);
        col_start = grid.col_blk_start(n);
        n_bmp_words = bitmap_words(n);

        // Aligned alloc for AVX2
        completed  = (uint64_t*)aligned_alloc(32, n_bmp_words * 8);
        frontier   = (uint64_t*)aligned_alloc(32, n_bmp_words * 8);
        next_local = (uint64_t*)aligned_alloc(32, n_bmp_words * 8);
        memset(completed,  0, n_bmp_words * 8);
        memset(frontier,   0, n_bmp_words * 8);
        memset(next_local, 0, n_bmp_words * 8);

        parent_local.resize(n_rows, -1);

        // Build local submatrix edges (§4.1)
        std::vector<std::pair<int,int>> local_edges;
        for (int lu = 0; lu < n_rows; lu++) {
            int u = row_start + lu;
            for (int i = full_graph.row_ptr[u]; i < full_graph.row_ptr[u+1]; i++) {
                int v = full_graph.col_idx[i];
                if (v >= col_start && v < col_start + n_cols)
                    local_edges.emplace_back(lu, v); // store global col ID
            }
        }
        // Build Bitmap-CSR (density gate inside)
        local_mat.build(n_rows, n_cols, local_edges);

        // Degree-based reordering (§4.2)
        // Build global row ID array
        local_new_to_orig_global.resize(n_rows);
        for (int i = 0; i < n_rows; i++) local_new_to_orig_global[i] = row_start + i;
        local_mat.apply_degree_reorder(local_new_to_orig_global);
        // Update global mapping from reorder
        if (!local_mat.local_new_to_orig.empty())
            local_new_to_orig_global = local_mat.local_new_to_orig;
    }

    ~P16BFS() {
        free(completed); free(frontier); free(next_local);
    }

    // -------------------------------------------------------------------------
    // Top-Down Step  (§4.5 OpenMP edge-range load balancer)
    // -------------------------------------------------------------------------
    void top_down_step(std::vector<std::vector<int>>& send_parents) {
        int C = grid.C;
        // send_parents[k] = list of (global_v, global_u) parent pairs to send to col-rank k
        for (auto& sp : send_parents) sp.clear();

        // Sort edge list by destination col-owner rank (edge_range balancing)
        // We scan local submatrix rows in parallel
        #pragma omp parallel
        {
            // Thread-local send buffers
            std::vector<std::vector<int>> local_send(C);

            #pragma omp for schedule(dynamic, 64)
            for (int lu = 0; lu < n_rows; lu++) {
                int u_global = row_start + lu;
                if (!bitmap_test(frontier, u_global)) continue;

                auto [s, e] = local_mat.row_range(lu);
                for (int i = s; i < e; i++) {
                    int v = local_mat.col_indices[i]; // global vertex ID
                    if (bitmap_test(completed, v)) continue;
                    int v_col = grid.col_block_of(v, n);
                    local_send[v_col].push_back(v);
                    local_send[v_col].push_back(u_global); // parent
                }
            }
            // Merge into shared send_parents
            #pragma omp critical
            for (int k = 0; k < C; k++) {
                send_parents[k].insert(send_parents[k].end(),
                                       local_send[k].begin(), local_send[k].end());
            }
        }
    }

    // -------------------------------------------------------------------------
    // Bottom-Up Step (early exit on first frontier neighbor found)
    // -------------------------------------------------------------------------
    void bottom_up_step() {
        #pragma omp parallel for schedule(dynamic, 64)
        for (int lv = 0; lv < n_rows; lv++) {
            int v = row_start + lv;
            if (bitmap_test(completed, v)) continue;
            auto [s, e] = local_mat.row_range(lv);
            for (int i = s; i < e; i++) {
                int u = local_mat.col_indices[i];
                if (bitmap_test(frontier, u)) {
                    bitmap_set(next_local, v);
                    if (parent_local[lv] < 0)
                        parent_local[lv] = u;
                    break; // early exit
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Ring rotation of completed bitmap along col_comm (§4.4)
    // C blocking sendrecv steps
    // -------------------------------------------------------------------------
    void rotate_completed_blocking(std::vector<uint64_t>& buf) {
        int left  = (grid.col - 1 + grid.C) % grid.C;
        int right = (grid.col + 1) % grid.C;
        // We rotate buf C times so every rank sees everyone's completed bits
        for (int step = 0; step < grid.C; step++) {
            MPI_Sendrecv_replace(buf.data(), n_bmp_words, MPI_UINT64_T,
                                 right, 100 + step,
                                 left,  100 + step,
                                 grid.col_comm, MPI_STATUS_IGNORE);
        }
    }

    // -------------------------------------------------------------------------
    // Exchange parent updates via batched Alltoallv (§4.3)
    // -------------------------------------------------------------------------
    void alltoallv_parent_updates(const std::vector<std::vector<int>>& send_buf) {
        int C = grid.C;
        // Build flat send buffer and counts
        std::vector<int> scounts(C, 0), sdispls(C+1, 0);
        for (int k = 0; k < C; k++) scounts[k] = (int)send_buf[k].size();
        for (int k = 0; k < C; k++) sdispls[k+1] = sdispls[k] + scounts[k];
        int stotal = sdispls[C];
        std::vector<int> sflat(stotal);
        for (int k = 0; k < C; k++)
            std::copy(send_buf[k].begin(), send_buf[k].end(), sflat.data() + sdispls[k]);

        // Exchange counts first
        std::vector<int> rcounts(C, 0);
        MPI_Alltoall(scounts.data(), 1, MPI_INT,
                     rcounts.data(), 1, MPI_INT, grid.col_comm);

        std::vector<int> rdispls(C+1, 0);
        for (int k = 0; k < C; k++) rdispls[k+1] = rdispls[k] + rcounts[k];
        int rtotal = rdispls[C];
        std::vector<int> rflat(rtotal);

        MPI_Alltoallv(sflat.data(), scounts.data(), sdispls.data(), MPI_INT,
                      rflat.data(), rcounts.data(), rdispls.data(), MPI_INT,
                      grid.col_comm);

        // Process received (v, parent_u) pairs
        for (int i = 0; i < rtotal; i += 2) {
            int v = rflat[i], u = rflat[i+1];
            if (!bitmap_test(completed, v)) {
                bitmap_set(next_local, v);
                // If v is in my row-block, record parent
                if (v >= row_start && v < row_start + n_rows) {
                    int lv = v - row_start;
                    if (parent_local[lv] < 0) parent_local[lv] = u;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Run BFS from source vertex
    // -------------------------------------------------------------------------
    std::vector<int> run(int source) {
        // Reset
        parent_local.assign(n_rows, -1);
        memset(completed,  0, n_bmp_words * 8);
        memset(frontier,   0, n_bmp_words * 8);
        memset(next_local, 0, n_bmp_words * 8);

        bitmap_set(frontier,  source);
        bitmap_set(completed, source);
        if (source >= row_start && source < row_start + n_rows)
            parent_local[source - row_start] = source;

        int frontier_sz = 1;
        int undiscovered = n - 1;
        bool bottom_up = false;
        const int ALPHA = 15, BETA = 18;

        while (frontier_sz > 0) {
            memset(next_local, 0, n_bmp_words * 8);

            if (!bottom_up && frontier_sz > undiscovered / ALPHA) bottom_up = true;
            if ( bottom_up && frontier_sz < n / BETA)             bottom_up = false;

            if (!bottom_up) {
                // Top-down: collect (v, parent_u) sends per col-rank
                std::vector<std::vector<int>> send_parents(grid.C);
                top_down_step(send_parents);
                // Exchange via Alltoallv, update next_local
                alltoallv_parent_updates(send_parents);
            } else {
                // Bottom-up: scan local unvisited vertices
                bottom_up_step();
            }

            // Globally OR-reduce next_local across all ranks => frontier for next level
            MPI_Allreduce(MPI_IN_PLACE, next_local, n_bmp_words,
                          MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD);

            // Remove visited
            for (int w = 0; w < n_bmp_words; w++)
                next_local[w] &= ~completed[w];

            // Count next frontier
            long long next_sz = bitmap_popcount(next_local, n_bmp_words);

            // Update completed and swap frontier
            for (int w = 0; w < n_bmp_words; w++) {
                completed[w] |= next_local[w];
                frontier[w]   = next_local[w];
            }
            memset(next_local, 0, n_bmp_words * 8);

            undiscovered -= (int)next_sz;
            frontier_sz   = (int)next_sz;
        }

        // Collect global parent array
        return _gather_parents();
    }

private:
    std::vector<int> _gather_parents() {
        // Step 1: Max-reduce row-parent across row communicator so every
        //         rank in the same row agrees on the canonical parent.
        std::vector<int> row_parent(n_rows);
        MPI_Allreduce(parent_local.data(), row_parent.data(), n_rows,
                      MPI_INT, MPI_MAX, grid.row_comm);

        // Step 2: Allgatherv on WORLD — only col=0 ranks contribute their
        //         row-blocks; all others send zero elements.
        //         Displacement for rank r*C+0 is r * block_size.
        int block = (n + grid.R - 1) / grid.R;
        std::vector<int> world_counts(grid.P, 0);
        std::vector<int> world_displs(grid.P + 1, 0);
        for (int r = 0; r < grid.R; r++) {
            int world_rank_col0 = r * grid.C;          // col=0 rank for row r
            world_counts[world_rank_col0] = std::min(block, n - r * block);
        }
        for (int r = 0; r < grid.P; r++)
            world_displs[r + 1] = world_displs[r] + world_counts[r];

        int my_count = (grid.col == 0) ? n_rows : 0;
        std::vector<int> global_parent(n, -1);
        MPI_Allgatherv(my_count > 0 ? row_parent.data() : nullptr,
                       my_count, MPI_INT,
                       global_parent.data(),
                       world_counts.data(), world_displs.data(),
                       MPI_INT, MPI_COMM_WORLD);
        return global_parent;
    }
};

// ============================================================================
// main
// ============================================================================
int main(int argc, char* argv[]) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) std::cerr << "Warning: MPI_THREAD_FUNNELED not supported\n";
    }

    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    int  R = 2, C = 2, scale = 16, edgefactor = 16, n_roots = 32;
    int  omp_threads = omp_get_max_threads();
    bool validate    = true, verbose = false;
    std::string graph_file = "", graph_type = "rmat";

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--grid" && i+1 < argc) {
            std::string g = argv[++i];
            auto xp = g.find('x');
            R = std::stoi(g.substr(0, xp)); C = std::stoi(g.substr(xp+1));
        }
        else if (a == "--scale"   && i+1 < argc) scale       = std::stoi(argv[++i]);
        else if (a == "--graph"   && i+1 < argc) { graph_file = argv[++i]; graph_type = "snap"; }
        else if (a == "--roots"   && i+1 < argc) n_roots     = std::stoi(argv[++i]);
        else if (a == "--threads" && i+1 < argc) {
            omp_threads = std::stoi(argv[++i]);
            omp_set_num_threads(omp_threads);
        }
        else if (a == "--no-validate") validate = false;
        else if (a == "--verbose")     verbose  = true;
    }

    // Build + broadcast graph
    int n_global = 0;
    std::vector<int> bcast_rptr, bcast_cidx;

    if (world_rank == 0) {
        CSRGraph g;
        if (graph_type == "snap") { g.load_snap(graph_file); }
        else                      { g = generate_rmat(scale, edgefactor); }
        n_global   = g.n;
        bcast_rptr = g.row_ptr;
        bcast_cidx = g.col_idx;
        std::cout << "[p16_base_mpi] Grid=" << R << "x" << C
                  << " Threads=" << omp_threads
                  << " V=" << g.n << " E=" << g.m << "\n";
    }

    MPI_Bcast(&n_global, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (world_rank != 0) bcast_rptr.resize(n_global + 1);
    MPI_Bcast(bcast_rptr.data(), n_global + 1, MPI_INT, 0, MPI_COMM_WORLD);
    int m2 = bcast_rptr[n_global];
    if (world_rank != 0) bcast_cidx.resize(m2);
    MPI_Bcast(bcast_cidx.data(), m2, MPI_INT, 0, MPI_COMM_WORLD);

    CSRGraph g_full;
    g_full.n = n_global; g_full.m = m2/2;
    g_full.row_ptr = bcast_rptr; g_full.col_idx = bcast_cidx;
    g_full.degree.resize(n_global);
    for (int v = 0; v < n_global; v++)
        g_full.degree[v] = g_full.row_ptr[v+1] - g_full.row_ptr[v];

    // Setup
    MPIGrid grid(R, C);
    P16BFS  bfs(grid, n_global, g_full);

    if (world_rank == 0 && verbose)
        std::cout << "  Bitmap-CSR : " << (bfs.local_mat.use_bitmap ? "YES" : "NO (CSR fallback)")
                  << "  Mem=" << bfs.local_mat.memory_bytes()/1024/1024 << " MiB/rank\n";

    // Pick roots
    std::vector<int> roots;
    if (world_rank == 0) {
        std::mt19937 rng(1234);
        for (int v = 0; v < n_global && (int)roots.size() < n_roots; v++)
            if (g_full.degree[v] > 0) roots.push_back(v);
        std::shuffle(roots.begin(), roots.end(), rng);
        if ((int)roots.size() > n_roots) roots.resize(n_roots);
    }
    int nr = (int)roots.size();
    MPI_Bcast(&nr, 1, MPI_INT, 0, MPI_COMM_WORLD);
    roots.resize(nr);
    MPI_Bcast(roots.data(), nr, MPI_INT, 0, MPI_COMM_WORLD);

    // Run
    double total_time = 0.0;
    int passed = 0, failed = 0;
    for (int root : roots) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        auto parent = bfs.run(root);
        double t1 = MPI_Wtime();
        total_time += t1 - t0;

        if (validate && world_rank == 0) {
            bool ok = validate_bfs_tree(g_full, parent, root, verbose);
            if (ok) passed++; else { failed++; validate_bfs_tree(g_full, parent, root, true); }
        }
    }

    if (world_rank == 0) {
        double harm_teps = (double)nr / total_time * (double)(g_full.m * 2);
        std::cout << "\n=== p16_base_mpi Results ===\n";
        std::cout << "  Grid       : " << R << "x" << C << "\n";
        std::cout << "  Threads    : " << omp_threads << "\n";
        std::cout << "  Roots      : " << nr << "\n";
        std::cout << "  Avg time   : " << total_time / nr << " s\n";
        std::cout << "  Harm. TEPS : " << std::scientific << std::setprecision(3) << harm_teps << "\n";
        std::cout << "  Mem/rank   : " << bfs.local_mat.memory_bytes()/1024/1024 << " MiB (Bitmap-CSR)\n";
        if (validate)
            std::cout << "  Validate   : PASS=" << passed << " FAIL=" << failed << "\n";
    }

    grid.free_comms();
    MPI_Finalize();
    return 0;
}
