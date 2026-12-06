// =============================================================================
// bfs2d.hpp — 2-D distributed direction-optimizing BFS engine
// CS-3006 PDC Project | Section D | ITZ16_D_16
//
// One engine, two configurations:
//   p16_base_mpi   : Paper 16 settings (EngineOpts defaults)
//   p16_opt_hybrid : same engine + our extensions switched on by flags
// so "opt with no flags" is the baseline by construction.
//
// Per BFS level (rank (r,c) of an R x C grid, owns block A[r][c]):
//
//  TOP-DOWN  (Paper 16 §4.3, §4.5)
//    tasks   = frontier rows of my block; rows with >= hub_threshold local
//              edges are split into 512-edge ranges (edge-range load balance)
//    OpenMP  : for (u,v) in tasks, v not completed -> queue (v, parent) for
//              the rank of my column that owns v's row block (thread-local
//              buffers, merged once)
//    MPI     : Alltoall(counts) + ONE Alltoallv on col_comm
//    receive : v in my row block: set next[v], parent[v]
//    frontier: row Allreduce(BOR) + column Allgatherv          (dense)
//              or Allgatherv of the new vertex IDs              (--sparse)
//
//  BOTTOM-UP (Paper 16 §4.4 "rotate", Beamer et al. 2013)
//    my row block is cut into C segments. In sub-step s (s = 0..C-1) I scan
//    segment k = (c+s) mod C: every unvisited, non-empty row that no earlier
//    rank of my grid row has already settled looks for a frontier neighbour
//    in my block (early exit). The segment's "found" bitmap then moves to
//    my left neighbour (MPI_Sendrecv, blocking), so each vertex is settled
//    by at most ONE rank and later ranks skip it.
//    --nonblocking: each segment is cut into K chunks; chunk j is sent with
//    MPI_Isend as soon as it is scanned while chunk j+1 is being scanned,
//    and the next sub-step's chunks are pre-posted with MPI_Irecv into a
//    second buffer (double buffering, MPI_THREAD_FUNNELED: MPI only from the
//    master thread, outside parallel regions).
//    After C sub-steps every rank holds one finished segment; one
//    MPI_Allgatherv on MPI_COMM_WORLD rebuilds the global next frontier.
// =============================================================================
#pragma once
#include <mpi.h>
#include <omp.h>
#include <vector>
#include <algorithm>
#include <cstring>
#include "dist_common.hpp"
#include "bitmap_csr.hpp"
#include "avx2_bitmap.hpp"

struct EngineOpts {
    bool ring         = true;   // Paper 16 bottom-up rotation (false: row Allreduce, ablation)
    bool nonblocking  = false;  // Ext 1: pipelined Isend/Irecv ring
    int  nb_chunks    = 4;      //        chunks per segment
    bool simd         = false;  // Ext 2: AVX2 Kernel A + Kernel B
    bool adaptive     = false;  // Ext 3a: guarded direction switching
    int  storage      = 2;      // 0 = density gate (Ext 3b), 1 = CSR, 2 = Bitmap-CSR (paper)
    bool dedup        = false;  // Ext 4: atomic claim bitmap for top-down pairs
    bool sparse       = false;  // Ext 5: sparse frontier exchange for thin levels
    bool hub_lb       = true;   // Paper 16 §4.5 edge-range load balancing
    int  hub_threshold = 1000;
    bool profile      = false;  // barrier before each exchange to measure imbalance
};

struct PhaseTimes {
    // Paper 16 Fig. 21 / proposal §5 phases:
    //   comp = local compute, ovl = overlapped comm (non-blocking post/progress
    //   calls issued while scans continue), comm = exposed comm (time blocked
    //   in collectives / Wait), wait = barrier / load-imbalance (--profile)
    double comp = 0, ovl = 0, comm = 0, wait = 0;
    long long lv_td = 0, lv_bu = 0, lv_sparse = 0;
    void reset() { *this = PhaseTimes(); }
};

class BFS2D {
public:
    PhaseTimes pt;

    BFS2D(const MPIGrid& g, LocalBlock&& b, const EngineOpts& o) : grid(g), opt(o) {
        n = b.n; n_rows = b.n_rows; row_start = b.row_start; n_active = b.n_active;
        PW = pad_words(n);
        gw0 = row_start / 64;
        nlw = grid.local_words_of(grid.row, n);
        segw = grid.seg_words_of(grid.row, n);
        use_orig = !b.cols_orig.empty();
        rows_orig = std::move(b.rows_orig);
        mat.build(n_rows, b.row_deg, std::move(b.cols), std::move(b.cols_orig), opt.storage);

        completed = alloc_bits(PW); frontier = alloc_bits(PW); next = alloc_bits(PW);
        claimed = opt.dedup ? alloc_bits(PW) : nullptr;
        rowmask = alloc_bits(nlw);
        for (int r = 0; r < n_rows; r++) if (b.row_deg[r] > 0) rowmask[r >> 6] |= 1ULL << (r & 63);
        ring[0] = alloc_bits(segw); ring[1] = alloc_bits(segw);
        long long my_e = (long long)mat.col.size();               // 2m = sum of all blocks
        MPI_Allreduce(&my_e, &m_total, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

        // World Allgatherv layout of the final ring segments
        ring_cnt.assign(grid.P, 0); ring_dsp.assign(grid.P, 0);
        for (int p = 0; p < grid.P; p++) {
            int r = p / grid.C, c = p % grid.C, kf = (c + grid.C - 1) % grid.C;
            int sw = grid.seg_words_of(r, n), lw = grid.local_words_of(r, n), lo = kf * sw;
            int cnt = std::max(0, std::min(sw, lw - lo));
            ring_cnt[p] = cnt;
            ring_dsp[p] = cnt ? grid.row_start_of(r, n) / 64 + lo : 0;
        }
    }
    ~BFS2D() {
        std::free(completed); std::free(frontier); std::free(next); std::free(rowmask);
        if (claimed) std::free(claimed);
        std::free(ring[0]); std::free(ring[1]);
    }

    // Returns the parent array (original IDs) on rank 0, empty elsewhere.
    // The reference stays valid until the next run().
    const std::vector<int>& run(int root, int root_orig, const std::vector<int>& orig_of_root) {
        pt.reset();
        parent_local.assign(n_rows, -1);
        std::memset(completed, 0, PW * 8); std::memset(frontier, 0, PW * 8); std::memset(next, 0, PW * 8);
        bitmap_set(completed, root); bitmap_set(frontier, root);
        if (mine(root)) parent_local[root - row_start] = root_orig;
        fl.assign(1, root); fl_valid = true;

        long long f = 1, undisc = n - 1, undisc_act = n_active - 1, prev = 0;
        long long mf = frontier_edges(), mu = m_total - mf;   // Beamer edge counts
        bool bu = false;
        while (f > 0) {
            bu = decide(bu, f, prev, undisc, undisc_act, mf, mu);
            prev = f;
#ifdef BFS_TRACE
            double tt = MPI_Wtime();
#endif
            long long cnt = bu ? bottom_up_level() : top_down_level();
#ifdef BFS_TRACE
            if (grid.rank == 0) fprintf(stderr, "  %s f=%lld -> %lld  %.3f ms\n", bu ? "BU" : "TD", f, cnt, 1e3 * (MPI_Wtime() - tt));
#endif
            (bu ? pt.lv_bu : pt.lv_td)++;
            undisc -= cnt; undisc_act -= cnt; f = cnt;
            if (f > 0) { mf = frontier_edges(); mu -= mf; }
        }
        gather_parents_root(grid, n, parent_local, orig_of_root, g_rowp, g_all, g_out);
        return g_out;
    }

    // ---- reporting ----
    const BitmapCSR& matrix() const { return mat; }
    size_t bitmap_bytes() const {
        return (size_t)PW * 8 * (3 + (claimed ? 1 : 0)) + (size_t)nlw * 8 + (size_t)segw * 16
             + (size_t)n_rows * 4 * (1 + (use_orig ? 1 : 0));
    }

private:
    const MPIGrid& grid;
    EngineOpts opt;
    int n, n_rows, row_start, PW, gw0, nlw, segw;
    long long n_active, m_total = 0;
    bool use_orig;
    BitmapCSR mat;
    std::vector<int> rows_orig, parent_local, fl;
    std::vector<int> g_rowp, g_all, g_out;          // reused parent-gather buffers
    bool fl_valid = false;
    uint64_t *completed, *frontier, *next, *claimed, *rowmask, *ring[2];
    std::vector<int> ring_cnt, ring_dsp;

    bool mine(int v) const { return v >= row_start && v < row_start + n_rows; }
    int  row_parent_id(int lu) const { return use_orig ? rows_orig[lu] : row_start + lu; }
    int  col_parent_id(int i)  const { return use_orig ? mat.col_orig[i] : mat.col[i]; }
    void barrier_if_profiling() {
        if (!opt.profile) return;
        double t = MPI_Wtime(); MPI_Barrier(MPI_COMM_WORLD); pt.wait += MPI_Wtime() - t;
    }

    // ---- m_f: edges incident to the current frontier (global, 1 Allreduce) ----
    // Each rank sums the lengths of its frontier rows; the P blocks partition
    // the edges, so the world sum is the frontier's total degree.
    long long frontier_edges() {
        long long e = 0;
        if (fl_valid) { for (int v : fl) if (mine(v)) { auto [a, b] = mat.row_range(v - row_start); e += b - a; } }
        else {
            #pragma omp parallel for reduction(+:e) schedule(static)
            for (int w = 0; w < nlw; w++) {
                uint64_t x = frontier[gw0 + w];
                while (x) { auto [a, b] = mat.row_range(w * 64 + __builtin_ctzll(x)); e += b - a; x &= x - 1; }
            }
        }
        double t = MPI_Wtime();
        MPI_Allreduce(MPI_IN_PLACE, &e, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        pt.comm += MPI_Wtime() - t;
        return e;
    }

    // ---- direction choice: identical on every rank ----
    // Beamer et al.: top-down -> bottom-up when m_f > m_u / alpha (edges),
    //                bottom-up -> top-down when n_f < n / beta  (vertices).
    bool decide(bool bu, long long f, long long prev, long long undisc, long long undisc_act,
                long long mf, long long mu) {
        const double ALPHA = 15, BETA = 18;
        (void)undisc; (void)undisc_act;
        if (!opt.adaptive) {
            if (!bu) return mf > mu / ALPHA;
            return !(f < n / BETA);
        }
        // Ext 3a: switch to bottom-up only while the frontier grows (g > 1.5)
        // or is already dense (phi > 2 % of NON-ISOLATED vertices); go back
        // once it is small (vs non-isolated count) AND shrinking. Isolated
        // vertices never join a frontier, so counting them (n) delays the
        // return to top-down on graphs with many of them (R-MAT: ~40 %).
        double g = prev > 0 ? (double)f / prev : 1e30;
        double phi = n_active > 0 ? (double)f / n_active : 0;
        if (!bu) return mf > mu / ALPHA && (g > 1.5 || phi > 0.02);
        return !(f < n_active / BETA && g < 1.0);
    }

    // ---- frontier update after a dense exchange: returns |new frontier| ----
    long long update_dense() {
        long long cnt = 0;
        #pragma omp parallel for reduction(+:cnt) schedule(static)
        for (int w = 0; w < PW; w++) {
            uint64_t x = next[w] & ~completed[w];
            completed[w] |= x; frontier[w] = x; next[w] = 0;
            cnt += __builtin_popcountll(x);
        }
        fl_valid = false;
        return cnt;
    }

    // ======================= TOP-DOWN =======================
    long long top_down_level() {
        double t0 = MPI_Wtime();
        const int R = grid.R;
        // 1. frontier rows of my block
        std::vector<int> rows;
        if (fl_valid) { for (int v : fl) if (mine(v)) rows.push_back(v - row_start); }
        else for (int w = 0; w < nlw; w++) {
            uint64_t x = frontier[gw0 + w];
            while (x) { rows.push_back(w * 64 + __builtin_ctzll(x)); x &= x - 1; }
        }
        // 2. tasks (edge-range load balancing for hubs, Paper 16 §4.5)
        struct Task { int lu, s, e; };
        std::vector<Task> tasks; tasks.reserve(rows.size());
        for (int lu : rows) {
            auto [s, e] = mat.row_range(lu);
            if (e <= s) continue;
            if (opt.hub_lb && e - s >= opt.hub_threshold)
                for (int a = s; a < e; a += 512) tasks.push_back({lu, a, std::min(e, a + 512)});
            else tasks.push_back({lu, s, e});
        }
        // 3. expand (OpenMP, thread-local per-destination buffers)
        std::vector<std::vector<int>> send(R);
        #pragma omp parallel
        {
            std::vector<std::vector<int>> loc(R);
            #pragma omp for schedule(dynamic, 16) nowait
            for (size_t t = 0; t < tasks.size(); t++) {
                const Task& T = tasks[t];
                int pu = row_parent_id(T.lu);
                for (int i = T.s; i < T.e; i++) {
                    int v = mat.col[i];
                    if (bitmap_test(completed, v)) continue;
                    if (claimed) {                                       // Ext 4: dedup
                        uint64_t bit = 1ULL << (v & 63);
                        if (claimed[v >> 6] & bit) continue;
                        if (__atomic_fetch_or(&claimed[v >> 6], bit, __ATOMIC_RELAXED) & bit) continue;
                    }
                    int d = grid.row_block_of(v, n);
                    loc[d].push_back(v); loc[d].push_back(pu);
                }
            }
            #pragma omp critical
            for (int k = 0; k < R; k++) send[k].insert(send[k].end(), loc[k].begin(), loc[k].end());
        }
        if (claimed) for (auto& s : send) for (size_t i = 0; i < s.size(); i += 2) claimed[s[i] >> 6] = 0;
        double t1 = MPI_Wtime(); pt.comp += t1 - t0;

        // 4. ONE Alltoallv along my grid column (Paper 16 §4.3)
        barrier_if_profiling();
        double t2 = MPI_Wtime();
        std::vector<int> sc(R), sd(R + 1, 0), rc(R), rd(R + 1, 0);
        for (int k = 0; k < R; k++) { sc[k] = (int)send[k].size(); sd[k + 1] = sd[k] + sc[k]; }
        std::vector<int> sflat(sd[R]);
        for (int k = 0; k < R; k++) std::copy(send[k].begin(), send[k].end(), sflat.begin() + sd[k]);
        MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, grid.col_comm);
        for (int k = 0; k < R; k++) rd[k + 1] = rd[k] + rc[k];
        std::vector<int> rflat(rd[R]);
        MPI_Alltoallv(sflat.data(), sc.data(), sd.data(), MPI_INT,
                      rflat.data(), rc.data(), rd.data(), MPI_INT, grid.col_comm);
        double t3 = MPI_Wtime(); pt.comm += t3 - t2;

        // 5. apply received (v, parent): v is in my row block
        //    (parallel: the thread whose atomic OR sets the bit owns v)
        std::vector<int> mynew;
        const int npairs = rd[R] / 2;
        #pragma omp parallel if (npairs > 4096)
        {
            std::vector<int> loc;
            #pragma omp for schedule(static) nowait
            for (int k = 0; k < npairs; k++) {
                int v = rflat[2 * k];
                if (bitmap_test(completed, v)) continue;
                uint64_t bit = 1ULL << (v & 63);
                if (next[v >> 6] & bit) continue;
                if (__atomic_fetch_or(&next[v >> 6], bit, __ATOMIC_RELAXED) & bit) continue;
                parent_local[v - row_start] = rflat[2 * k + 1];
                loc.push_back(v);
            }
            #pragma omp critical
            mynew.insert(mynew.end(), loc.begin(), loc.end());
        }
        double t4 = MPI_Wtime(); pt.comp += t4 - t3;

        // 6. frontier exchange
        long long cnt;
        if (opt.sparse) {
            int my = (int)mynew.size();
            std::vector<int> cnts(grid.P), dsp(grid.P + 1, 0);
            MPI_Allgather(&my, 1, MPI_INT, cnts.data(), 1, MPI_INT, MPI_COMM_WORLD);
            for (int p = 0; p < grid.P; p++) dsp[p + 1] = dsp[p] + cnts[p];
            if ((long long)dsp[grid.P] * 64 <= n) {                 // thin level: send IDs
                std::vector<int> all(dsp[grid.P]);
                MPI_Allgatherv(mynew.data(), my, MPI_INT, all.data(), cnts.data(), dsp.data(),
                               MPI_INT, MPI_COMM_WORLD);
                double t5 = MPI_Wtime(); pt.comm += t5 - t4;
                for (int v : mynew) bitmap_clear(next, v);
                if (fl_valid) for (int v : fl) bitmap_clear(frontier, v);
                else std::memset(frontier, 0, PW * 8);
                fl.clear();
                for (int v : all)
                    if (!bitmap_test(completed, v)) { bitmap_set(completed, v); bitmap_set(frontier, v); fl.push_back(v); }
                fl_valid = true;
                pt.lv_sparse++;
                pt.comp += MPI_Wtime() - t5;
                return (long long)fl.size();
            }
            pt.comm += MPI_Wtime() - t4;
        }
        barrier_if_profiling();
        double t6 = MPI_Wtime();
        exchange_frontier_2d(grid, n, next);
        double t7 = MPI_Wtime(); pt.comm += t7 - t6;
        cnt = update_dense();
        pt.comp += MPI_Wtime() - t7;
        return cnt;
    }

    // ======================= BOTTOM-UP =======================
    // index of a frontier neighbour of local row lv, or -1
    inline int probe(int lv) const {
        auto [s, e] = mat.row_range(lv);
        const int* c = mat.col.data();
        int i = s;
        if (opt.simd && e - s >= 16)                                   // Kernel B
            for (; i + 8 <= e; i += 8) if (kernelB_probe8(c + i, frontier)) break;
        for (; i < e; i++) if (bitmap_test(frontier, c[i])) return i;
        return -1;
    }

    // Scan local words [wlo, whi); found[w - fw0] holds rows already settled
    // (by earlier ring ranks) and receives the rows settled now.
    void bu_range(int wlo, int whi, uint64_t* found, int fw0) {
        if (whi <= wlo) return;
        if (opt.simd) {
            #pragma omp parallel for schedule(dynamic, 4)
            for (int b = wlo; b < whi; b += 4) {                       // Kernel A
                if (!kernelA_has_candidates(completed + gw0 + b, rowmask + b, found + (b - fw0))) continue;
                for (int w = b; w < b + 4; w++) {
                    uint64_t cand = rowmask[w] & ~(completed[gw0 + w] | found[w - fw0]);
                    while (cand) {
                        int lv = w * 64 + __builtin_ctzll(cand); cand &= cand - 1;
                        int i = probe(lv);
                        if (i >= 0) { found[w - fw0] |= 1ULL << (lv & 63); parent_local[lv] = col_parent_id(i); }
                    }
                }
            }
        } else {
            int lo = wlo * 64, hi = std::min(n_rows, whi * 64);
            #pragma omp parallel for schedule(dynamic, 256)
            for (int lv = lo; lv < hi; lv++) {
                if (bitmap_test(completed, row_start + lv)) continue;
                uint64_t* fw = found + ((lv >> 6) - fw0);
                if ((*fw >> (lv & 63)) & 1ULL) continue;
                int i = probe(lv);
                if (i >= 0) { __atomic_fetch_or(fw, 1ULL << (lv & 63), __ATOMIC_RELAXED); parent_local[lv] = col_parent_id(i); }
            }
        }
    }

    long long bottom_up_level() {
        if (!opt.ring) {                                                // ablation: Allreduce variant
            double t0 = MPI_Wtime();
            bu_range(0, nlw, next + gw0, 0);
            double t1 = MPI_Wtime(); pt.comp += t1 - t0;
            barrier_if_profiling();
            double t2 = MPI_Wtime();
            exchange_frontier_2d(grid, n, next);
            double t3 = MPI_Wtime(); pt.comm += t3 - t2;
            long long c = update_dense(); pt.comp += MPI_Wtime() - t3;
            return c;
        }
        const int C = grid.C, c = grid.col;
        const int left = (c + C - 1) % C, right = (c + 1) % C;
        std::memset(ring[0], 0, segw * 8);
        int cur = 0;
        if (!opt.nonblocking) {
            for (int s = 0; s < C; s++) {
                int lo = ((c + s) % C) * segw;
                double t0 = MPI_Wtime();
                bu_range(lo, std::min(nlw, lo + segw), ring[cur], lo);
                double t1 = MPI_Wtime(); pt.comp += t1 - t0;
                if (s < C - 1) {
                    MPI_Sendrecv(ring[cur], segw, MPI_UINT64_T, left, s,
                                 ring[cur ^ 1], segw, MPI_UINT64_T, right, s,
                                 grid.row_comm, MPI_STATUS_IGNORE);
                    cur ^= 1;
                    pt.comm += MPI_Wtime() - t1;
                }
            }
        } else {
            // Ext 1 (--nonblocking): split each ring segment into K chunks (aligned
            // to 4 words = 256 vertices) so chunk j of step s overlaps with
            // pre-posted MPI_Irecv (rnext) and non-blocking MPI_Isend (scur).
            const int K = std::max(1, opt.nb_chunks);
            const int sub = std::max(4, ((segw + K - 1) / K + 3) / 4 * 4);
            std::vector<MPI_Request> rcur(K, MPI_REQUEST_NULL), rnext(K, MPI_REQUEST_NULL),
                                     sprev(K, MPI_REQUEST_NULL), scur(K, MPI_REQUEST_NULL);
            for (int s = 0; s < C; s++) {
                bool more = s < C - 1;
                int lo = ((c + s) % C) * segw;
                double tm = MPI_Wtime();
                if (more) {
                    // buffer cur^1 was the send buffer of step s-1: drain before reuse
                    MPI_Waitall(K, sprev.data(), MPI_STATUSES_IGNORE);
                    double tp = MPI_Wtime(); pt.comm += tp - tm; tm = tp;
                    for (int j = 0; j < K; j++) {
                        int a = std::min(segw, j * sub), b = std::min(segw, (j + 1) * sub);
                        MPI_Irecv(ring[cur ^ 1] + a, b - a, MPI_UINT64_T, right, s * K + j,
                                  grid.row_comm, &rnext[j]);
                    }
                }
                pt.ovl += MPI_Wtime() - tm;
                for (int j = 0; j < K; j++) {
                    int a = std::min(segw, j * sub), b = std::min(segw, (j + 1) * sub);
                    double tw = MPI_Wtime();
                    if (s > 0) MPI_Wait(&rcur[j], MPI_STATUS_IGNORE);   // chunk j from right
                    double t0 = MPI_Wtime(); pt.comm += t0 - tw;
                    bu_range(lo + a, std::min(nlw, lo + b), ring[cur], lo);
                    double t1 = MPI_Wtime(); pt.comp += t1 - t0;
                    if (more) {
                        MPI_Isend(ring[cur] + a, b - a, MPI_UINT64_T, left, s * K + j,
                                  grid.row_comm, &scur[j]);
                        int fl; MPI_Testall(K, rnext.data(), &fl, MPI_STATUSES_IGNORE);   // progress
                    }
                    pt.ovl += MPI_Wtime() - t1;
                }
                if (more) { std::swap(rcur, rnext); std::swap(sprev, scur); cur ^= 1; }
            }
            double tw = MPI_Wtime();
            MPI_Waitall(K, sprev.data(), MPI_STATUSES_IGNORE);
            pt.comm += MPI_Wtime() - tw;
        }
        // my finished segment -> global position; one world Allgatherv
        int kf = (c + C - 1) % C;
        int cnt = ring_cnt[grid.rank];
        if (cnt) std::memcpy(next + gw0 + kf * segw, ring[cur], (size_t)cnt * 8);
        barrier_if_profiling();
        double t2 = MPI_Wtime();
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, next, ring_cnt.data(), ring_dsp.data(),
                       MPI_UINT64_T, MPI_COMM_WORLD);
        double t3 = MPI_Wtime(); pt.comm += t3 - t2;
        long long r = update_dense(); pt.comp += MPI_Wtime() - t3;
        return r;
    }
};
