// =============================================================================
// driver.hpp — command line, graph setup, timing loop and report shared by
//              p16_base_mpi and p16_opt_hybrid.
// CS-3006 PDC Project | Section D | ITZ16_D_16
//
// Timed region per root (Graph500 kernel 2):
//   MPI_Barrier -> BFS levels -> parent array gathered on rank 0 (orig IDs)
// Not timed: graph generation/loading, reordering, distribution, validation.
// =============================================================================
#pragma once
#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <iomanip>
#include <string>
#include "graph2d.hpp"
#include "dist_common.hpp"
#include "bfs2d.hpp"
#include "graph500_validator.hpp"

inline void print_usage(const char* name, bool is_opt) {
    std::cout << "usage: mpirun -n R*C ./" << name << " --grid RxC [--scale S | --graph FILE] [options]\n"
              << "  --scale S          R-MAT 2^S vertices (default 16)   --edgefactor E (default 16)\n"
              << "  --graph FILE       edge list / SNAP file\n"
              << "  --roots N          BFS roots (default 32)             --threads T (OpenMP)\n"
              << "  --no-validate      skip the (untimed) validator       --verbose  per-root lines\n"
              << "  --profile          barrier before each exchange (measures load imbalance)\n"
              << "  --no-reorder       disable Paper 16 degree reordering\n"
              << "  --reorder-plain    sort by degree without dealing over ring segments\n"
              << "  --shuffle          random vertex permutation before partitioning (untimed)\n"
              << "  --no-hublb         disable edge-range load balancing of hub rows\n"
              << "  --bu-allreduce     bottom-up via row Allreduce instead of the ring rotation\n"
              << "  --csr              plain CSR blocks instead of Bitmap-CSR\n";
    if (is_opt)
        std::cout << "  --nonblocking      Ext 1  pipelined Isend/Irecv ring  (--chunks K, default 4)\n"
                  << "  --simd             Ext 2  AVX2 Kernel A (256-row skip) + Kernel B (8-wide gather)\n"
                  << "  --adaptive         Ext 3a guarded direction switching\n"
                  << "  --density-gate     Ext 3b per-rank Bitmap-CSR / CSR choice\n"
                  << "  --dedup            Ext 4  duplicate-free top-down (atomic claim bitmap)\n"
                  << "  --sparse           Ext 5  sparse frontier exchange on thin levels\n"
                  << "  --all              all extensions\n";
}

inline int bfs2d_main(int argc, char** argv, const char* name, bool is_opt) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (provided < MPI_THREAD_FUNNELED && rank == 0) std::cerr << "warning: MPI_THREAD_FUNNELED not provided\n";

    int R = 1, C = 1, scale = 16, ef = 16, n_roots = 32;
    bool validate = true, verbose = false, reorder = true, deal = true, shuffle = false;
    std::string graph_file;
    EngineOpts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](void) -> std::string {
            if (i + 1 >= argc) { if (rank == 0) std::cerr << a << " needs a value\n"; MPI_Abort(MPI_COMM_WORLD, 1); }
            return argv[++i];
        };
        bool ext = true;
        if      (a == "--grid")        { std::string g = need(); auto x = g.find('x');
                                         R = std::stoi(g.substr(0, x)); C = std::stoi(g.substr(x + 1)); ext = false; }
        else if (a == "--scale")       { scale = std::stoi(need()); ext = false; }
        else if (a == "--edgefactor")  { ef = std::stoi(need()); ext = false; }
        else if (a == "--graph")       { graph_file = need(); ext = false; }
        else if (a == "--roots")       { n_roots = std::stoi(need()); ext = false; }
        else if (a == "--threads")     { omp_set_num_threads(std::stoi(need())); ext = false; }
        else if (a == "--no-validate") { validate = false; ext = false; }
        else if (a == "--verbose")     { verbose = true; ext = false; }
        else if (a == "--profile")     { o.profile = true; ext = false; }
        else if (a == "--no-reorder")  { reorder = false; ext = false; }
        else if (a == "--reorder-plain") { deal = false; ext = false; }
        else if (a == "--shuffle")     { shuffle = true; ext = false; }
        else if (a == "--no-hublb")    { o.hub_lb = false; ext = false; }
        else if (a == "--bu-allreduce"){ o.ring = false; ext = false; }
        else if (a == "--csr")         { o.storage = 1; ext = false; }
        else if (a == "--help" || a == "-h") { if (rank == 0) print_usage(name, is_opt); MPI_Finalize(); return 0; }
        else if (a == "--nonblocking") o.nonblocking = true;
        else if (a == "--chunks")      o.nb_chunks = std::stoi(need());
        else if (a == "--simd")        o.simd = true;
        else if (a == "--adaptive")    o.adaptive = true;
        else if (a == "--density-gate") o.storage = 0;
        else if (a == "--dedup")       o.dedup = true;
        else if (a == "--sparse")      o.sparse = true;
        else if (a == "--all")         { o.nonblocking = o.simd = o.adaptive = o.dedup = o.sparse = true; o.storage = 0; }
        else { if (rank == 0) { std::cerr << "unknown option " << a << "\n"; print_usage(name, is_opt); }
               MPI_Abort(MPI_COMM_WORLD, 1); }
        if (ext && !is_opt) {
            if (rank == 0) std::cerr << a << " is an extension of p16_opt_hybrid, not available in " << name << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    MPIGrid grid(R, C);
    CSRGraph G;                              // full graph: rank 0 only
    double t_setup = MPI_Wtime();
    if (rank == 0) {
        if (!graph_file.empty()) G.load_snap(graph_file); else G = generate_rmat(scale, ef);
        std::cout << "[" << name << "] grid=" << R << "x" << C << " threads=" << omp_get_max_threads()
                  << " V=" << G.n << " E=" << G.m
                  << (graph_file.empty() ? " (R-MAT scale " + std::to_string(scale) + ")" : " (" + graph_file + ")") << "\n";
        std::cout << "  config: bottom-up=" << (o.ring ? "ring" : "row-allreduce")
                  << " reorder=" << (reorder ? (deal ? "dealt" : "plain") : "off")
                  << (shuffle ? " shuffle=on" : "") << " hub-lb=" << (o.hub_lb ? "on" : "off")
                  << " storage=" << (o.storage == 2 ? "Bitmap-CSR" : o.storage == 1 ? "CSR" : "density-gate");
        if (is_opt) std::cout << " ext=" << (o.nonblocking ? "[nonblocking]" : "") << (o.simd ? "[simd]" : "")
                              << (o.adaptive ? "[adaptive]" : "") << (o.storage == 0 ? "[density-gate]" : "")
                              << (o.dedup ? "[dedup]" : "") << (o.sparse ? "[sparse]" : "");
        std::cout << "\n";
    }

    // Optional random permutation, then Paper 16 §4.2 degree reordering inside
    // row blocks + SRC/DST(Orig). Both are one relabelling (untimed).
    std::vector<int> new_of, orig_of;
    LocalBlock blk;
    const bool relab = reorder || shuffle;
    if (relab) {
        CSRGraph G2;
        if (rank == 0) {
            int n = G.n;
            if (shuffle) shuffled_order(n, orig_of);
            if (reorder) {
                // deal over ring segments (all row blocks but the last have the same size)
                int seg = (deal && C > 1) ? grid.seg_words_of(0, n) * 64 : 0;
                degree_order_in_blocks(G, MPIGrid::row_blk(n, R), new_of, orig_of, seg, shuffle);
            } else {
                new_of.resize(n);
                for (int i = 0; i < n; i++) new_of[orig_of[i]] = i;
            }
            G2 = relabel(G, new_of, orig_of);
        }
        distribute_blocks(grid, rank == 0 ? &G2 : nullptr, &orig_of, blk);
    } else {
        distribute_blocks(grid, rank == 0 ? &G : nullptr, nullptr, blk);
    }

    std::vector<int> roots, roots_new;
    if (rank == 0) {
        roots = pick_roots(G, n_roots);
        for (int r : roots) roots_new.push_back(relab ? new_of[r] : r);
    }
    int nr = (int)roots.size();
    MPI_Bcast(&nr, 1, MPI_INT, 0, MPI_COMM_WORLD);
    roots.resize(nr); roots_new.resize(nr);
    MPI_Bcast(roots.data(), nr, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(roots_new.data(), nr, MPI_INT, 0, MPI_COMM_WORLD);

    BFS2D bfs(grid, std::move(blk), o);
    t_setup = MPI_Wtime() - t_setup;

    RunStats st;
    PhaseTimes sum;
    int passed = 0, failed = 0;
    for (int k = 0; k < nr; k++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        const std::vector<int>& parent = bfs.run(roots_new[k], roots[k], orig_of);
        double el = MPI_Wtime() - t0, el_max;
        MPI_Allreduce(&el, &el_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        sum.comp += bfs.pt.comp; sum.ovl += bfs.pt.ovl; sum.comm += bfs.pt.comm; sum.wait += bfs.pt.wait;
        sum.lv_td += bfs.pt.lv_td; sum.lv_bu += bfs.pt.lv_bu; sum.lv_sparse += bfs.pt.lv_sparse;
        if (rank == 0) {
            st.add(el_max, traversed_edges(G, parent));
            bool ok = true;
            if (validate) {
                ok = validate_bfs_tree(G, parent, roots[k], false);
                if (ok) passed++; else { failed++; validate_bfs_tree(G, parent, roots[k], true); }
            }
            if (verbose) std::cout << "  root " << std::setw(8) << roots[k] << "  " << std::fixed
                                   << std::setprecision(6) << el_max << " s  levels TD/BU="
                                   << bfs.pt.lv_td << "/" << bfs.pt.lv_bu << (validate ? (ok ? "  PASS" : "  FAIL") : "") << "\n";
        }
    }

    // ---- report (phase times: max over ranks of the per-rank totals) ----
    double ph[4] = {sum.comp, sum.comm, sum.wait, sum.ovl}, phm[4];
    MPI_Reduce(ph, phm, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const BitmapCSR& M = bfs.matrix();
    double mem[6] = {(double)M.index_bytes(), (double)M.col_bytes(), (double)M.orig_bytes(),
                     (double)bfs.bitmap_bytes(), (double)M.csr_index_bytes(), (double)M.use_bitmap}, memx[6], mems[6];
    MPI_Reduce(mem, memx, 6, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(mem, mems, 6, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double dens = M.row_density, densmax;
    MPI_Reduce(&dens, &densmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        const double MiB = 1048576.0;
        double tot = phm[0] + phm[1] + phm[2] + phm[3] + 1e-12;
        std::cout << "\n=== " << name << " results ===\n" << std::fixed
                  << "  Grid       : " << R << "x" << C << " x " << omp_get_max_threads() << " threads\n"
                  << "  Roots      : " << nr << "\n" << std::setprecision(6)
                  << "  Median time: " << st.median_time() << " s\n"
                  << "  Mean time  : " << st.mean_time() << " s\n"
                  << std::scientific << std::setprecision(3)
                  << "  Harm. TEPS : " << st.harmonic_teps() << "\n" << std::fixed << std::setprecision(1)
                  << "  Compute %  : " << 100 * phm[0] / tot << "%\n"
                  << "  Overlap %  : " << 100 * phm[3] / tot << "% (non-blocking post/progress)\n"
                  << "  Comm %     : " << 100 * phm[1] / tot << "% (exposed)\n"
                  << "  Imbalance %: " << 100 * phm[2] / tot << "%" << (o.profile ? "" : " (use --profile)") << "\n"
                  << "  Phases     : comp " << std::setprecision(3) << 1e3 * phm[0] / nr << " ms  overlap "
                  << 1e3 * phm[3] / nr << " ms  exposed comm "
                  << 1e3 * phm[1] / nr << " ms  wait " << 1e3 * phm[2] / nr << " ms (per root, max rank)\n"
                  << "  Levels     : TD=" << sum.lv_td << " BU=" << sum.lv_bu << " sparse=" << sum.lv_sparse << " (all roots)\n"
                  << std::setprecision(2)
                  << "  Mem/rank   : " << (memx[0] + memx[1] + memx[2] + memx[3]) / MiB << " MiB max = index "
                  << memx[0] / MiB << " + cols " << memx[1] / MiB << " + orig-IDs " << memx[2] / MiB
                  << " + bitmaps " << memx[3] / MiB << "\n"
                  << "  Index sum  : " << mems[0] / MiB << " MiB (CSR would need " << mems[4] / MiB
                  << " MiB); " << (int)mems[5] << "/" << grid.P << " ranks Bitmap-CSR, max row density "
                  << std::setprecision(1) << 100 * densmax << "%\n"
                  << "  Setup      : " << std::setprecision(2) << t_setup << " s (generate/load + reorder + distribute, untimed)\n";
        if (validate) std::cout << "  Validate   : PASS=" << passed << " FAIL=" << failed << "\n";
    }
    grid.free_comms();
    MPI_Finalize();
    return (validate && failed) ? 2 : 0;
}
