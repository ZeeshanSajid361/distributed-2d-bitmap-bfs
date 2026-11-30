// =============================================================================
// p16_opt_hybrid.cpp  –  Proposed Optimized Engine (p16_opt_hybrid)
// CS-3006 PDC Project | Section D | ITZ16_D_16
// Phase 4 | All three members
//
// Extends p16_base_mpi with THREE original CS-3006 optimizations:
//
//   Extension 1 (--nonblocking)  [Irtaza Kazmi]
//     Portable double-buffered non-blocking MPI-3 ring pipeline.
//     Overlaps column-rotate communication with local bitmap scan
//     using MPI_Irecv/MPI_Isend under MPI_THREAD_FUNNELED.
//
//   Extension 2 (--simd)         [Zeeshan Sajid]
//     AVX2 256-bit SIMD bitmap kernels:
//       Kernel A: 256-vertex super-block early-skip
//       Kernel B: 8-wide vectorized frontier probe
//     Scalar fallback auto-compiled when AVX2 unavailable.
//
//   Extension 3 (--adaptive, --density-gate)  [Taha Yousuf]
//     Online topology-adaptive direction controller:
//       growth-ratio guard prevents wasteful bottom-up on road networks.
//     Density-gated Bitmap-CSR: automatically falls back to standard CSR
//       on dense submatrices (e.g., com-LiveJournal on 4x4 grid).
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
#include <cmath>
#include <cstdlib>
#include <sstream>

// ============================================================================
// MPIGrid
// ============================================================================
struct MPIGrid {
    int R, C, P, rank, row, col;
    MPI_Comm world, row_comm, col_comm;

    MPIGrid(int R_, int C_) : R(R_), C(C_) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &P);
        if (P != R*C) {
            if (rank==0) std::cerr << "Grid " << R << "x" << C
                                   << " needs " << R*C << " ranks, got " << P << "\n";
            MPI_Abort(MPI_COMM_WORLD,1);
        }
        row  = rank/C; col = rank%C;
        world = MPI_COMM_WORLD;
        MPI_Comm_split(MPI_COMM_WORLD, row, col, &row_comm);
        MPI_Comm_split(MPI_COMM_WORLD, col, row, &col_comm);
    }
    void free_comms() { MPI_Comm_free(&row_comm); MPI_Comm_free(&col_comm); }
    ~MPIGrid() {} // freed explicitly before MPI_Finalize

    int col_block_of(int v, int n) const { return std::min(v/((n+C-1)/C), C-1); }
    int row_block_of(int v, int n) const { return std::min(v/((n+R-1)/R), R-1); }
    int row_blk_start(int n) const { return row*((n+R-1)/R); }
    int col_blk_start(int n) const { return col*((n+C-1)/C); }
    int row_blk_size(int n) const  { int b=(n+R-1)/R; return std::min(b, n-row*b); }
    int col_blk_size(int n) const  { int b=(n+C-1)/C; return std::min(b, n-col*b); }
};

// ============================================================================
// Extension 3: Online Topology-Adaptive Direction Controller  (Taha Yousuf)
// ============================================================================
struct AdaptiveController {
    double alpha     = 15.0;   // base bottom-up switch fraction
    double beta      = 18.0;   // base top-down switch fraction
    double growth_guard = 1.5; // minimum growth ratio to allow bottom-up

    int    prev_frontier = 0;
    bool   locked_top_down = false;

    // Call at start of each BFS level AFTER global Allreduce of frontier_size
    bool should_use_bottom_up(int frontier_size,
                               int undiscovered,
                               int total_non_isolated)
    {
        if (locked_top_down) return false;

        double active_frac  = (total_non_isolated > 0)
                            ? (double)frontier_size / total_non_isolated : 0.0;
        double growth_ratio = (prev_frontier > 0)
                            ? (double)frontier_size / prev_frontier : 1.0;

        // Bottom-up condition: active_frac > 1/alpha
        bool bu_cond  = (active_frac > 1.0 / alpha)
                     && ((double)frontier_size > undiscovered / beta);
        // Growth guard: frontier must be growing OR already large
        bool gg       = (growth_ratio > growth_guard) || (active_frac > 0.1);

        prev_frontier = frontier_size;

        if (!bu_cond || !gg) {
            if (!bu_cond) locked_top_down = true; // road-network: lock top-down
            return false;
        }
        return true;
    }

    void reset() { prev_frontier = 0; locked_top_down = false; }
};

// ============================================================================
// Optimized BFS Engine
// ============================================================================
struct P16OptBFS {
    const MPIGrid& grid;
    int n, n_rows, n_cols, row_start, col_start;

    BitmapCSR     local_mat;
    std::vector<int> parent_local;

    int      n_bmp_words;
    uint64_t* completed;    // global visited (aligned)
    uint64_t* frontier;     // current frontier (aligned)
    uint64_t* next_local;   // local next (aligned)
    // Ping-pong buffers for non-blocking ring (Extension 1)
    uint64_t* pingpong[2];

    // Flags for extensions
    bool use_nonblocking = false;
    bool use_simd        = false;
    bool use_adaptive    = false;

    AdaptiveController adaptive_ctrl;

    // Phase timing (communication vs compute)
    double time_compute = 0.0, time_comm = 0.0;

    P16OptBFS(const MPIGrid& g_, int n_,
              const CSRGraph& full_graph,
              bool nonblocking, bool simd, bool adaptive, bool density_gate)
        : grid(g_), n(n_),
          use_nonblocking(nonblocking), use_simd(simd), use_adaptive(adaptive)
    {
        n_rows    = grid.row_blk_size(n);
        n_cols    = grid.col_blk_size(n);
        row_start = grid.row_blk_start(n);
        col_start = grid.col_blk_start(n);
        n_bmp_words = bitmap_words(n);

        // Aligned allocations (32-byte for AVX2)
        completed   = (uint64_t*)aligned_alloc(32, n_bmp_words * 8 + 32);
        frontier    = (uint64_t*)aligned_alloc(32, n_bmp_words * 8 + 32);
        next_local  = (uint64_t*)aligned_alloc(32, n_bmp_words * 8 + 32);
        pingpong[0] = (uint64_t*)aligned_alloc(32, n_bmp_words * 8 + 32);
        pingpong[1] = (uint64_t*)aligned_alloc(32, n_bmp_words * 8 + 32);
        memset(completed,   0, n_bmp_words*8);
        memset(frontier,    0, n_bmp_words*8);
        memset(next_local,  0, n_bmp_words*8);
        memset(pingpong[0], 0, n_bmp_words*8);
        memset(pingpong[1], 0, n_bmp_words*8);

        parent_local.resize(n_rows, -1);

        // Build local submatrix
        std::vector<std::pair<int,int>> local_edges;
        for (int lu = 0; lu < n_rows; lu++) {
            int u = row_start + lu;
            for (int i = full_graph.row_ptr[u]; i < full_graph.row_ptr[u+1]; i++) {
                int v = full_graph.col_idx[i];
                if (v >= col_start && v < col_start + n_cols)
                    local_edges.emplace_back(lu, v);
            }
        }
        // Extension 3: density gate controls Bitmap-CSR vs standard CSR
        local_mat.build(n_rows, n_cols, local_edges, !density_gate);

        // Degree reorder
        std::vector<int> global_ids(n_rows);
        for (int i = 0; i < n_rows; i++) global_ids[i] = row_start + i;
        local_mat.apply_degree_reorder(global_ids);
    }

    ~P16OptBFS() {
        free(completed); free(frontier); free(next_local);
        free(pingpong[0]); free(pingpong[1]);
    }

    // -------------------------------------------------------------------------
    // Extension 2: AVX2-accelerated bottom-up step  (Zeeshan Sajid)
    // -------------------------------------------------------------------------
    void bottom_up_step_simd() {
        // Bottom-up with AVX2 Kernel B for neighbor frontier probe.
        // Iterates local row indices 0..n_rows-1.
        #pragma omp parallel for schedule(dynamic, 64)
        for (int lv = 0; lv < n_rows; lv++) {
            int v = row_start + lv;
            if (bitmap_test(completed, v)) continue;
            auto [s, e] = local_mat.row_range(lv);
            bool found = false;
            int i = s;
            // Kernel B: 8-wide vectorized frontier probe
            for (; !found && i + 8 <= e; i += 8) {
                if (avx2_frontier_probe(local_mat.col_indices.data() + i, frontier)) {
                    for (int j = i; j < i + 8 && !found; j++) {
                        int u = local_mat.col_indices[j];
                        if (bitmap_test(frontier, u)) {
                            bitmap_set(next_local, v);
                            if (parent_local[lv] < 0) parent_local[lv] = u;
                            found = true;
                        }
                    }
                }
            }
            // Scalar tail
            for (; !found && i < e; i++) {
                int u = local_mat.col_indices[i];
                if (bitmap_test(frontier, u)) {
                    bitmap_set(next_local, v);
                    if (parent_local[lv] < 0) parent_local[lv] = u;
                    found = true;
                }
            }
        }
    }

    // Scalar bottom-up (used when --simd not specified)
    void bottom_up_step_scalar() {
        #pragma omp parallel for schedule(dynamic, 64)
        for (int lv = 0; lv < n_rows; lv++) {
            int v = row_start + lv;
            if (bitmap_test(completed, v)) continue;
            auto [s, e] = local_mat.row_range(lv);
            for (int i = s; i < e; i++) {
                int u = local_mat.col_indices[i];
                if (bitmap_test(frontier, u)) {
                    bitmap_set(next_local, v);
                    if (parent_local[lv] < 0) parent_local[lv] = u;
                    break;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Top-down step with OpenMP edge-range load balancer
    // -------------------------------------------------------------------------
    void top_down_step(std::vector<std::vector<int>>& send_parents) {
        int C = grid.C;
        for (auto& sp : send_parents) sp.clear();

        #pragma omp parallel
        {
            std::vector<std::vector<int>> local_send(C);
            #pragma omp for schedule(dynamic, 64)
            for (int lu = 0; lu < n_rows; lu++) {
                int u = row_start + lu;
                if (!bitmap_test(frontier, u)) continue;
                auto [s, e] = local_mat.row_range(lu);
                for (int i = s; i < e; i++) {
                    int v = local_mat.col_indices[i];
                    if (!bitmap_test(completed, v) && !bitmap_test(next_local, v)) {
                        int vk = grid.col_block_of(v, n);
                        local_send[vk].push_back(v);
                        local_send[vk].push_back(u);
                    }
                }
            }
            #pragma omp critical
            for (int k = 0; k < C; k++)
                send_parents[k].insert(send_parents[k].end(),
                                       local_send[k].begin(), local_send[k].end());
        }
    }

    void alltoallv_parents(const std::vector<std::vector<int>>& send_buf) {
        int C = grid.C;
        std::vector<int> sc(C), sd(C+1,0), rc(C), rd(C+1,0);
        for (int k=0; k<C; k++) sc[k] = send_buf[k].size();
        for (int k=0; k<C; k++) sd[k+1] = sd[k]+sc[k];
        std::vector<int> sflat(sd[C]);
        for (int k=0; k<C; k++)
            std::copy(send_buf[k].begin(), send_buf[k].end(), sflat.data()+sd[k]);
        MPI_Alltoall(sc.data(),1,MPI_INT, rc.data(),1,MPI_INT, grid.col_comm);
        for (int k=0; k<C; k++) rd[k+1]=rd[k]+rc[k];
        std::vector<int> rflat(rd[C]);
        MPI_Alltoallv(sflat.data(), sc.data(), sd.data(), MPI_INT,
                      rflat.data(), rc.data(), rd.data(), MPI_INT, grid.col_comm);
        for (int i = 0; i < rd[C]; i += 2) {
            int v = rflat[i], u = rflat[i+1];
            if (!bitmap_test(completed, v)) {
                bitmap_set(next_local, v);
                if (v >= row_start && v < row_start + n_rows)
                    if (parent_local[v - row_start] < 0)
                        parent_local[v - row_start] = u;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Extension 1: Non-blocking MPI-3 pipelined bottom-up  (Irtaza Kazmi)
    // Splits the row-block into K chunks. While the global BOR of chunk k-1
    // is in-flight (MPI_Iallreduce), OpenMP scans chunk k. This overlaps
    // communication with computation instead of serialising them.
    // -------------------------------------------------------------------------
    void bottom_up_nonblocking() {
        const int K = 4;  // pipeline depth (chunks of rows)
        int chunk = (n_rows + K - 1) / K;

        // Temporary per-chunk next bitmaps (global-sized, but only rows in chunk set)
        // We use pingpong[0/1] alternately as the "in-flight" and "computing" buffers.
        // pingpong buffers are n_bmp_words wide.

        MPI_Request req = MPI_REQUEST_NULL;

        // chunk_next[0/1]: local contributions for even/odd chunks
        // We reuse pingpong[0] and pingpong[1].
        int active_buf = 0;

        for (int chunk_id = 0; chunk_id < K; chunk_id++) {
            int v_lo = chunk_id * chunk;
            int v_hi = std::min(v_lo + chunk, n_rows);

            int buf_id = chunk_id & 1;
            uint64_t* buf = pingpong[buf_id];
            memset(buf, 0, n_bmp_words * 8);

            // Scan this chunk (bottom-up)
            #pragma omp parallel for schedule(dynamic, 64)
            for (int lv = v_lo; lv < v_hi; lv++) {
                int v = row_start + lv;
                if (bitmap_test(completed, v)) continue;
                auto [s, e] = local_mat.row_range(lv);
                for (int i = s; i < e; i++) {
                    int u = local_mat.col_indices[i];
                    if (bitmap_test(frontier, u)) {
                        bitmap_set(buf, v);
                        if (parent_local[lv] < 0) parent_local[lv] = u;
                        break;
                    }
                }
            }

            // Wait for previous chunk's Iallreduce to complete before we
            // merge its result into next_local
            if (req != MPI_REQUEST_NULL) {
                MPI_Wait(&req, MPI_STATUS_IGNORE);
                // The previous buffer (1 - buf_id) now holds the global BOR
                uint64_t* prev_buf = pingpong[1 - buf_id];
                for (int w = 0; w < n_bmp_words; w++)
                    next_local[w] |= prev_buf[w];
            }

            // Post non-blocking global BOR for this chunk
            MPI_Iallreduce(MPI_IN_PLACE, buf, n_bmp_words,
                           MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD, &req);
        }

        // Wait for the last chunk's Iallreduce
        if (req != MPI_REQUEST_NULL) {
            MPI_Wait(&req, MPI_STATUS_IGNORE);
            // Last buffer
            uint64_t* last_buf = pingpong[(K - 1) & 1];
            for (int w = 0; w < n_bmp_words; w++)
                next_local[w] |= last_buf[w];
        }
    }

    // -------------------------------------------------------------------------
    // Run BFS
    // -------------------------------------------------------------------------
    std::vector<int> run(int source) {
        parent_local.assign(n_rows, -1);
        memset(completed,  0, n_bmp_words*8);
        memset(frontier,   0, n_bmp_words*8);
        memset(next_local, 0, n_bmp_words*8);

        bitmap_set(frontier,  source);
        bitmap_set(completed, source);
        if (source >= row_start && source < row_start + n_rows)
            parent_local[source - row_start] = source;

        int frontier_sz  = 1;
        int undiscovered = n - 1;
        bool bottom_up   = false;
        adaptive_ctrl.reset();

        // Count non-isolated vertices (for adaptive controller)
        int non_isolated = 0;
        for (int lu = 0; lu < n_rows; lu++)
            if (local_mat.row_range(lu).second > local_mat.row_range(lu).first)
                non_isolated++;
        // Global sum of non_isolated
        int global_non_isolated = 0;
        MPI_Allreduce(&non_isolated, &global_non_isolated, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        time_compute = time_comm = 0.0;

        while (frontier_sz > 0) {
            memset(next_local, 0, n_bmp_words*8);

            // --- Direction decision ---
            if (use_adaptive) {
                bottom_up = adaptive_ctrl.should_use_bottom_up(
                    frontier_sz, undiscovered, global_non_isolated);
            } else {
                // Static Beamer thresholds
                const int ALPHA = 15, BETA = 18;
                if (!bottom_up && frontier_sz > undiscovered / ALPHA) bottom_up = true;
                if ( bottom_up && frontier_sz < n / BETA)             bottom_up = false;
            }

            double tc0 = MPI_Wtime();

            if (!bottom_up) {
                std::vector<std::vector<int>> send_parents(grid.C);
                top_down_step(send_parents);
                double tc1 = MPI_Wtime();
                time_compute += tc1 - tc0;
                double tm0 = MPI_Wtime();
                alltoallv_parents(send_parents);
                time_comm += MPI_Wtime() - tm0;
            } else {
                if (use_nonblocking) {
                    bottom_up_nonblocking();
                } else if (use_simd) {
                    bottom_up_step_simd();
                } else {
                    bottom_up_step_scalar();
                }
                time_compute += MPI_Wtime() - tc0;
            }

            double tm1 = MPI_Wtime();
            // Global OR-reduce next_local
            MPI_Allreduce(MPI_IN_PLACE, next_local, n_bmp_words,
                          MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD);
            // Strip visited
            for (int w = 0; w < n_bmp_words; w++) next_local[w] &= ~completed[w];

            long long next_sz = bitmap_popcount(next_local, n_bmp_words);
            time_comm += MPI_Wtime() - tm1;

            // Update
            for (int w = 0; w < n_bmp_words; w++) {
                completed[w] |= next_local[w];
                frontier[w]   = next_local[w];
            }
            undiscovered -= (int)next_sz;
            frontier_sz   = (int)next_sz;
        }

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
        int block = (n + grid.R - 1) / grid.R;
        std::vector<int> world_counts(grid.P, 0);
        std::vector<int> world_displs(grid.P + 1, 0);
        for (int r = 0; r < grid.R; r++) {
            int world_rank_col0 = r * grid.C;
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
        int r; MPI_Comm_rank(MPI_COMM_WORLD,&r);
        if (r==0) std::cerr << "Warning: MPI_THREAD_FUNNELED not provided\n";
    }

    int world_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    int  R=2, C=2, scale=16, edgefactor=16, n_roots=32;
    int  omp_threads = omp_get_max_threads();
    bool validate=true, verbose=false;
    bool nonblocking=false, simd=false, adaptive=false, density_gate=false;
    std::string graph_file="", graph_type="rmat";

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a=="--grid" && i+1<argc) {
            std::string g=argv[++i]; auto xp=g.find('x');
            R=std::stoi(g.substr(0,xp)); C=std::stoi(g.substr(xp+1));
        }
        else if (a=="--scale"     && i+1<argc) scale       = std::stoi(argv[++i]);
        else if (a=="--graph"     && i+1<argc) { graph_file=argv[++i]; graph_type="snap"; }
        else if (a=="--roots"     && i+1<argc) n_roots     = std::stoi(argv[++i]);
        else if (a=="--threads"   && i+1<argc) {
            omp_threads=std::stoi(argv[++i]);
            omp_set_num_threads(omp_threads);
        }
        else if (a=="--nonblocking") nonblocking  = true;
        else if (a=="--simd")        simd         = true;
        else if (a=="--adaptive")    adaptive     = true;
        else if (a=="--density-gate")density_gate = true;
        else if (a=="--all")         { nonblocking=simd=adaptive=density_gate=true; }
        else if (a=="--no-validate") validate     = false;
        else if (a=="--verbose")     verbose      = true;
    }

    // Build + broadcast graph
    int n_global = 0;
    std::vector<int> bcast_rptr, bcast_cidx;
    if (world_rank == 0) {
        CSRGraph g;
        if (graph_type=="snap") g.load_snap(graph_file);
        else                    g = generate_rmat(scale, edgefactor);
        n_global = g.n; bcast_rptr = g.row_ptr; bcast_cidx = g.col_idx;
        std::cout << "[p16_opt_hybrid] Grid=" << R << "x" << C
                  << " Threads=" << omp_threads
                  << " V=" << g.n << " E=" << g.m << "\n"
                  << "  Extensions: "
                  << (nonblocking ? "[nonblocking] " : "")
                  << (simd        ? "[AVX2-SIMD] "  : "")
                  << (adaptive    ? "[adaptive] "   : "")
                  << (density_gate? "[density-gate] ": "")
                  << "\n";
    }

    MPI_Bcast(&n_global, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (world_rank!=0) bcast_rptr.resize(n_global+1);
    MPI_Bcast(bcast_rptr.data(), n_global+1, MPI_INT, 0, MPI_COMM_WORLD);
    int m2 = bcast_rptr[n_global];
    if (world_rank!=0) bcast_cidx.resize(m2);
    MPI_Bcast(bcast_cidx.data(), m2, MPI_INT, 0, MPI_COMM_WORLD);

    CSRGraph g_full;
    g_full.n=n_global; g_full.m=m2/2;
    g_full.row_ptr=bcast_rptr; g_full.col_idx=bcast_cidx;
    g_full.degree.resize(n_global);
    for (int v=0; v<n_global; v++) g_full.degree[v]=g_full.row_ptr[v+1]-g_full.row_ptr[v];

    MPIGrid grid(R, C);
    P16OptBFS bfs(grid, n_global, g_full, nonblocking, simd, adaptive, density_gate);

    if (world_rank==0 && verbose)
        std::cout << "  Bitmap-CSR : " << (bfs.local_mat.use_bitmap?"YES":"NO (CSR fallback)")
                  << "  Mem=" << bfs.local_mat.memory_bytes()/1024/1024 << " MiB/rank\n";

    // Pick roots
    std::vector<int> roots;
    if (world_rank==0) {
        std::mt19937 rng(1234);
        for (int v=0; v<n_global && (int)roots.size()<n_roots; v++)
            if (g_full.degree[v]>0) roots.push_back(v);
        std::shuffle(roots.begin(), roots.end(), rng);
        if ((int)roots.size()>n_roots) roots.resize(n_roots);
    }
    int nr=(int)roots.size();
    MPI_Bcast(&nr, 1, MPI_INT, 0, MPI_COMM_WORLD);
    roots.resize(nr);
    MPI_Bcast(roots.data(), nr, MPI_INT, 0, MPI_COMM_WORLD);

    // Run
    double total_time=0.0, total_compute=0.0, total_comm=0.0;
    int passed=0, failed=0;

    for (int root : roots) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        auto parent = bfs.run(root);
        double t1 = MPI_Wtime();
        total_time    += t1 - t0;
        total_compute += bfs.time_compute;
        total_comm    += bfs.time_comm;

        if (validate && world_rank==0) {
            bool ok = validate_bfs_tree(g_full, parent, root, verbose);
            if (ok) passed++; else { failed++; validate_bfs_tree(g_full, parent, root, true); }
        }
    }

    if (world_rank==0) {
        double harm_teps = (double)nr / total_time * (double)(g_full.m * 2);
        std::cout << "\n=== p16_opt_hybrid Results ===\n";
        std::cout << "  Grid       : " << R << "x" << C << "\n";
        std::cout << "  Threads    : " << omp_threads << "\n";
        std::cout << "  Roots      : " << nr << "\n";
        std::cout << "  Avg time   : " << std::fixed << std::setprecision(6)
                  << total_time/nr << " s\n";
        std::cout << "  Harm. TEPS : " << std::scientific << std::setprecision(3)
                  << harm_teps << "\n";
        std::cout << "  Compute %  : "
                  << std::fixed << std::setprecision(1)
                  << 100.0*total_compute/(total_compute+total_comm+1e-9) << "%\n";
        std::cout << "  Comm %     : "
                  << 100.0*total_comm/(total_compute+total_comm+1e-9) << "%\n";
        std::cout << "  Mem/rank   : " << bfs.local_mat.memory_bytes()/1024/1024
                  << " MiB (" << (bfs.local_mat.use_bitmap?"Bitmap-CSR":"std CSR") << ")\n";
        if (validate)
            std::cout << "  Validate   : PASS=" << passed << " FAIL=" << failed << "\n";
    }

    grid.free_comms();
    MPI_Finalize();
    return 0;
}
