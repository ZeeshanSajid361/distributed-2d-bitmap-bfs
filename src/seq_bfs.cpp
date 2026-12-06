// =============================================================================
// seq_bfs.cpp  –  Baseline 0: Sequential CSR + Hybrid BFS
// CS-3006 PDC Project | Section D | ITZ16_D_16
// Phase 1 | Owner: Irtaza Kazmi (validation), Zeeshan Sajid (data structures)
//
// This is the correctness oracle. All parallel variants are validated against
// this. Also contains R-MAT generator and G_toy hand-verifiable test.
// =============================================================================
#include "include/graph2d.hpp"
#include "include/avx2_bitmap.hpp"
#include "include/graph500_validator.hpp"

#include <iostream>
#include <vector>
#include <queue>
#include <chrono>
#include <cstring>
#include <string>
#include <cassert>
#include <iomanip>
#include <cstdlib>
#include <climits>

// ---------------------------------------------------------------------------
// Sequential Top-Down BFS
// Returns parent array: parent[v]=u means u discovered v
// parent[source]=source, parent[unreachable]=-1
// ---------------------------------------------------------------------------
std::vector<int> seq_bfs_top_down(const CSRGraph& g, int source) {
    std::vector<int> parent(g.n, -1);
    parent[source] = source;
    std::queue<int> frontier;
    frontier.push(source);
    while (!frontier.empty()) {
        int u = frontier.front(); frontier.pop();
        for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++) {
            int v = g.col_idx[i];
            if (parent[v] < 0) {
                parent[v] = u;
                frontier.push(v);
            }
        }
    }
    return parent;
}

// ---------------------------------------------------------------------------
// Sequential Hybrid BFS (Beamer 2013 direction-optimizing)
// alpha: bottom-up switch threshold  (default 15)
// beta:  back to top-down threshold  (default 18)
// ---------------------------------------------------------------------------
std::vector<int> seq_hybrid_bfs(const CSRGraph& g, int source,
                                  int alpha = 15, int beta = 18)   // same as MPI variants
{
    int n = g.n;
    std::vector<int> parent(n, -1);
    parent[source] = source;

    // Frontier and next-frontier as bitmaps for bottom-up
    int n_words = bitmap_words(n);
    std::vector<uint64_t> frontier_bmp(n_words, 0ULL);
    std::vector<uint64_t> next_bmp(n_words, 0ULL);
    std::vector<uint64_t> visited_bmp(n_words, 0ULL);

    bitmap_set(frontier_bmp.data(), source);
    bitmap_set(visited_bmp.data(), source);

    int frontier_size    = 1;
    int undiscovered     = n - 1;
    bool use_bottom_up   = false;

    while (frontier_size > 0) {
        bitmap_zero(next_bmp.data(), n_words);
        int next_size = 0;

        // Decide direction
        // Switch to bottom-up: frontier_size > undiscovered / alpha
        // Switch back to top-down: frontier_size < n / beta
        if (!use_bottom_up && frontier_size > undiscovered / alpha)
            use_bottom_up = true;
        else if (use_bottom_up && frontier_size < n / beta)
            use_bottom_up = false;

        if (!use_bottom_up) {
            // ---- Top-Down (walk set bits of the frontier, skip empty words) ----
            for (int w = 0; w < n_words; w++) {
              uint64_t fw = frontier_bmp[w];
              while (fw) {
                int u = w * 64 + __builtin_ctzll(fw); fw &= fw - 1;
                for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++) {
                    int v = g.col_idx[i];
                    if (parent[v] < 0) {
                        parent[v] = u;
                        bitmap_set(next_bmp.data(), v);
                        bitmap_set(visited_bmp.data(), v);
                        next_size++;
                    }
                }
              }
            }
        } else {
            // ---- Bottom-Up ----
            for (int v = 0; v < n; v++) {
                if (parent[v] >= 0) continue; // already visited
                for (int i = g.row_ptr[v]; i < g.row_ptr[v+1]; i++) {
                    int u = g.col_idx[i];
                    if (bitmap_test(frontier_bmp.data(), u)) {
                        parent[v] = u;
                        bitmap_set(next_bmp.data(), v);
                        bitmap_set(visited_bmp.data(), v);
                        next_size++;
                        break; // early exit — only need ONE frontier neighbor
                    }
                }
            }
        }

        undiscovered   -= next_size;
        frontier_size   = next_size;
        std::swap(frontier_bmp, next_bmp);
    }
    return parent;
}

// ---------------------------------------------------------------------------
// Compute TEPS (Traversed Edges Per Second)
// ---------------------------------------------------------------------------
double compute_teps(const CSRGraph& g, const std::vector<int>& parent,
                    double elapsed_sec)
{
    long long edges_traversed = 0;
    for (int v = 0; v < g.n; v++)
        if (parent[v] >= 0)
            edges_traversed += g.row_ptr[v+1] - g.row_ptr[v];
    return (double)edges_traversed / elapsed_sec;
}

// ---------------------------------------------------------------------------
// Print BFS levels (for small graphs / debugging)
// ---------------------------------------------------------------------------
void print_bfs_levels(const std::vector<int>& parent, int source, int n,
                       const std::string& label = "")
{
    std::vector<int> level(n, -1);
    level[source] = 0;
    std::queue<int> q;
    q.push(source);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        for (int v = 0; v < n; v++) {
            if (parent[v] == u && level[v] < 0) {
                level[v] = level[u] + 1;
                q.push(v);
            }
        }
    }
    if (!label.empty()) std::cout << label << ":\n";
    for (int v = 0; v < n; v++) {
        std::cout << "  v=" << std::setw(3) << v
                  << "  level=" << std::setw(3) << level[v]
                  << "  parent=" << std::setw(3) << parent[v] << "\n";
    }
}

// ---------------------------------------------------------------------------
// G_toy: hand-verifiable 12-vertex, 18-edge test graph
// ---------------------------------------------------------------------------
CSRGraph build_g_toy() {
    std::vector<std::pair<int,int>> edges = {
        {0,1},{0,2},{0,3},{0,4},
        {1,2},{1,5},
        {2,3},{2,5},{2,6},
        {3,4},{3,6},
        {4,7},
        {5,6},{5,8},
        {6,7},{6,8},
        {7,8},
        {9,10}
        // vertex 11 is isolated (zero-degree)
    };
    CSRGraph g;
    g.build(12, edges);
    return g;
}

// ---------------------------------------------------------------------------
// Run benchmark: BFS from the SAME random roots the MPI variants use
// (pick_roots), Graph500 TEPS (edges in traversed component / time),
// harmonic-mean TEPS and median time.
// ---------------------------------------------------------------------------
void run_benchmark(const CSRGraph& g, int n_roots, bool hybrid,
                   const std::string& name, bool validate_all)
{
    std::vector<int> roots = pick_roots(g, n_roots);
    RunStats st;
    int passed = 0, failed = 0;

    for (int root : roots) {
        auto t0 = std::chrono::steady_clock::now();
        auto parent = hybrid ? seq_hybrid_bfs(g, root) : seq_bfs_top_down(g, root);
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();
        st.add(elapsed, traversed_edges(g, parent));
        if (validate_all) {
            bool ok = validate_bfs_tree(g, parent, root, false);
            if (ok) passed++; else { failed++; validate_bfs_tree(g, parent, root, true); }
        }
    }

    std::cout << "=== " << name << " ===\n";
    std::cout << "  Vertices : " << g.n << "  Edges: " << g.m << "\n";
    std::cout << "  Roots    : " << roots.size() << "\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "  Median time: " << st.median_time() << " s\n";
    std::cout << "  Mean time  : " << st.mean_time() << " s\n";
    std::cout << "  Harm. TEPS : " << std::scientific << std::setprecision(3) << st.harmonic_teps() << "\n";
    if (validate_all)
        std::cout << "  Validate   : PASS=" << passed << " FAIL=" << failed << "\n";
    std::cout << std::fixed << "\n";
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    std::string mode      = "toy";      // toy | rmat | snap | bench
    std::string filename  = "";
    int  scale            = 16;
    int  edgefactor       = 16;
    int  n_roots          = 32;
    bool hybrid           = true;
    bool validate         = true;
    bool verbose          = false;

    // Parse arguments
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if      (arg == "--mode"      && i+1 < argc) mode       = argv[++i];
        else if (arg == "--graph"     && i+1 < argc) filename   = argv[++i];
        else if (arg == "--scale"     && i+1 < argc) scale      = std::stoi(argv[++i]);
        else if (arg == "--edgefactor"&& i+1 < argc) edgefactor = std::stoi(argv[++i]);
        else if (arg == "--roots"     && i+1 < argc) n_roots    = std::stoi(argv[++i]);
        else if (arg == "--top-down")                hybrid      = false;
        else if (arg == "--no-validate")             validate    = false;
        else if (arg == "--verbose")                 verbose     = true;
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: seq_bfs [--mode toy|rmat|snap|bench] [--graph <file>]\n"
                      << "               [--scale S] [--edgefactor E] [--roots R]\n"
                      << "               [--top-down] [--no-validate] [--verbose]\n";
            return 0;
        }
    }

    if (mode == "toy") {
        // ---- G_toy hand-verifiable test ----
        std::cout << "============================================================\n";
        std::cout << " G_toy: 12 vertices, 18 edges, 1 isolated vertex (v=11)\n";
        std::cout << "============================================================\n";
        CSRGraph g = build_g_toy();

        // Test from root=0
        std::cout << "\n--- Top-Down BFS from root=0 ---\n";
        auto parent0 = seq_bfs_top_down(g, 0);
        if (verbose) print_bfs_levels(parent0, 0, g.n);
        bool ok0 = validate_bfs_tree(g, parent0, 0, true);

        // Test from root=8
        std::cout << "\n--- Top-Down BFS from root=8 ---\n";
        auto parent8 = seq_bfs_top_down(g, 8);
        if (verbose) print_bfs_levels(parent8, 8, g.n);
        bool ok8 = validate_bfs_tree(g, parent8, 8, true);

        // Test from root=9 (disconnected component)
        std::cout << "\n--- Top-Down BFS from root=9 (disconnected) ---\n";
        auto parent9 = seq_bfs_top_down(g, 9);
        if (verbose) print_bfs_levels(parent9, 9, g.n);
        bool ok9 = validate_bfs_tree(g, parent9, 9, true);

        // Hybrid BFS test
        std::cout << "\n--- Hybrid BFS from root=0 ---\n";
        auto hparent0 = seq_hybrid_bfs(g, 0);
        bool hok0 = validate_bfs_tree(g, hparent0, 0, true);

        std::cout << "\n============================================================\n";
        std::cout << " G_toy Summary: "
                  << (ok0 && ok8 && ok9 && hok0 ? "ALL PASS ✓" : "SOME FAILED ✗") << "\n";
        std::cout << "============================================================\n\n";

    } else if (mode == "rmat") {
        // ---- Kronecker R-MAT benchmark ----
        std::cout << "Generating R-MAT graph Scale=" << scale
                  << " edgefactor=" << edgefactor << " ...\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        CSRGraph g = generate_rmat(scale, edgefactor);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::cout << "Generated in "
                  << std::fixed << std::setprecision(3)
                  << std::chrono::duration<double>(t1-t0).count() << "s\n\n";

        std::string name = hybrid ? "Hybrid BFS (Scale " + std::to_string(scale) + ")"
                                  : "Top-Down BFS (Scale " + std::to_string(scale) + ")";
        run_benchmark(g, n_roots, hybrid, name, validate);

    } else if (mode == "snap") {
        // ---- SNAP dataset ----
        if (filename.empty()) { std::cerr << "Need --graph <file>\n"; return 1; }
        std::cout << "Loading SNAP: " << filename << " ...\n";
        CSRGraph g;
        g.load_snap(filename);
        std::cout << "Loaded: " << g.n << " vertices, " << g.m << " edges\n\n";
        std::string name = hybrid ? "Hybrid BFS (" + filename + ")"
                                  : "Top-Down BFS (" + filename + ")";
        run_benchmark(g, n_roots, hybrid, name, validate);

    } else if (mode == "bench") {
        // ---- Full benchmark suite (all scales) ----
        std::cout << "=== Full Sequential Benchmark Suite ===\n\n";
        for (int s : {16, 18, 20}) {
            std::cout << "Generating Scale " << s << " ...\n";
            CSRGraph g = generate_rmat(s, 16);
            std::string name = "Hybrid BFS Scale " + std::to_string(s);
            run_benchmark(g, 32, true, name, validate);
        }
    }

    return 0;
}
