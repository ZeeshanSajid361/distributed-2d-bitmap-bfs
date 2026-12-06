// =============================================================================
// graph2d.hpp — undirected CSR graph, loaders, R-MAT generator, degree
//               relabeling, root selection and Graph500 statistics.
// CS-3006 PDC Project | Section D | ITZ16_D_16
// =============================================================================
#pragma once
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <random>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <iostream>
#ifdef _OPENMP
#include <omp.h>
#endif

// ---------------------------------------------------------------------------
// CSRGraph — undirected graph, both directions stored, no self-loops,
// no duplicate edges.  m = number of undirected edges.
// ---------------------------------------------------------------------------
struct CSRGraph {
    int n = 0;
    long long m = 0;
    std::vector<int> row_ptr;   // n+1   (2m < 2^31 for every graph we use)
    std::vector<int> col_idx;   // 2m
    std::vector<int> degree;    // n

    int deg(int v) const { return row_ptr[v + 1] - row_ptr[v]; }

    // Build from an edge list: drops self-loops and duplicates, symmetrises.
    // Undirected edges are canonicalized as (min(u,v) << 32) | max(u,v) so a
    // single sort+unique removes both duplicate and reverse edges before CSR fill.
    void build(int num_vertices, std::vector<std::pair<int,int>>& edges) {
        n = num_vertices;
        std::vector<uint64_t> keys;
        keys.reserve(edges.size());
        for (auto& [u, v] : edges) {
            if (u == v) continue;
            int a = std::min(u, v), b = std::max(u, v);
            keys.push_back(((uint64_t)(uint32_t)a << 32) | (uint32_t)b);
        }
        std::vector<std::pair<int,int>>().swap(edges);          // free early
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        m = (long long)keys.size();
        degree.assign(n, 0);
        for (uint64_t k : keys) { degree[k >> 32]++; degree[k & 0xffffffffu]++; }
        row_ptr.assign(n + 1, 0);
        for (int i = 0; i < n; i++) row_ptr[i + 1] = row_ptr[i] + degree[i];
        col_idx.resize(row_ptr[n]);
        std::vector<int> pos(row_ptr.begin(), row_ptr.end() - 1);
        for (uint64_t k : keys) {
            int u = (int)(k >> 32), v = (int)(k & 0xffffffffu);
            col_idx[pos[u]++] = v;
            col_idx[pos[v]++] = u;
        }
    }

    // SNAP / plain edge list: "u v" per line, '#' or '%' comments.
    //  * "# vertices N" header: keep IDs as they are and force N vertices
    //    (used by G_toy to declare a trailing isolated vertex).
    //  * otherwise IDs are COMPACTED to 0..k-1 (sorted order), so |V| equals
    //    the number of vertices that actually appear (SNAP files have gaps,
    //    e.g. com-Amazon IDs go up to 548,551 for 334,863 vertices).
    void load_snap(const std::string& filename) {
        FILE* f = std::fopen(filename.c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open: " + filename);
        std::vector<std::pair<int,int>> edges;
        int declared_n = 0;
        std::vector<char> buf(1 << 22);
        std::string carry;
        size_t got;
        auto parse_line = [&](const char* s, const char* e) {
            while (s < e && (*s == ' ' || *s == '\t' || *s == '\r')) s++;
            if (s >= e) return;
            if (*s == '#' || *s == '%') {
                const char* key = "# vertices";
                if ((size_t)(e - s) > 10 && std::strncmp(s, key, 10) == 0)
                    declared_n = std::atoi(std::string(s + 10, e).c_str());
                return;
            }
            long long a = 0, b = 0; bool ha = false, hb = false;
            while (s < e && *s >= '0' && *s <= '9') { a = a * 10 + (*s++ - '0'); ha = true; }
            while (s < e && (*s == ' ' || *s == '\t' || *s == ',')) s++;
            while (s < e && *s >= '0' && *s <= '9') { b = b * 10 + (*s++ - '0'); hb = true; }
            if (ha && hb) edges.emplace_back((int)a, (int)b);
        };
        while ((got = std::fread(buf.data(), 1, buf.size(), f)) > 0) {
            const char* p = buf.data(); const char* end = p + got;
            const char* ls = p;
            for (const char* q = p; q < end; q++) {
                if (*q != '\n') continue;
                if (!carry.empty()) { carry.append(ls, q); parse_line(carry.data(), carry.data() + carry.size()); carry.clear(); }
                else parse_line(ls, q);
                ls = q + 1;
            }
            carry.append(ls, end);
        }
        if (!carry.empty()) parse_line(carry.data(), carry.data() + carry.size());
        std::fclose(f);

        int nv;
        if (declared_n > 0) {
            nv = declared_n;
            for (auto& [u, v] : edges) nv = std::max(nv, std::max(u, v) + 1);
        } else {                                   // compact IDs
            int mx = 0;
            for (auto& [u, v] : edges) mx = std::max(mx, std::max(u, v));
            std::vector<int> id(mx + 1, -1);
            for (auto& [u, v] : edges) { id[u] = 0; id[v] = 0; }
            nv = 0;
            for (int i = 0; i <= mx; i++) if (id[i] == 0) id[i] = nv++;
            for (auto& [u, v] : edges) { u = id[u]; v = id[v]; }
        }
        build(nv, edges);
    }
};

// ---------------------------------------------------------------------------
// R-MAT / Kronecker generator (Graph500 initiator A=.57 B=C=.19 D=.05).
// Per recursion level each probability is multiplied by U(0.95,1.05) and
// re-normalised (Graph500-style noise, avoids the staircase degree pattern).
// Edges are generated in fixed chunks with a per-chunk RNG, so the graph is
// identical for any thread count. Vertex IDs are randomly permuted.
// ---------------------------------------------------------------------------
inline CSRGraph generate_rmat(int scale, int edgefactor = 16, uint64_t seed = 42,
                              double A = 0.57, double B = 0.19, double C = 0.19, double D = 0.05)
{
    int n = 1 << scale;
    long long m_target = (long long)edgefactor * n;
    const long long CH = 1 << 16;
    long long n_chunks = (m_target + CH - 1) / CH;
    std::vector<std::pair<int,int>> edges(m_target);
    #pragma omp parallel for schedule(dynamic, 4)
    for (long long ch = 0; ch < n_chunks; ch++) {
        std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ULL + (uint64_t)ch);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        long long e_end = std::min(m_target, (ch + 1) * CH);
        for (long long e = ch * CH; e < e_end; e++) {
            int u = 0, v = 0;
            for (int depth = 0; depth < scale; depth++) {
                double a = A * (0.95 + 0.1 * uni(rng)), b = B * (0.95 + 0.1 * uni(rng));
                double c = C * (0.95 + 0.1 * uni(rng)), d = D * (0.95 + 0.1 * uni(rng));
                double r = uni(rng) * (a + b + c + d);
                int bit = 1 << (scale - 1 - depth);
                if      (r < a)         { }
                else if (r < a + b)     { v |= bit; }
                else if (r < a + b + c) { u |= bit; }
                else                    { u |= bit; v |= bit; }
            }
            edges[e] = {u, v};
        }
    }
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 prng(seed ^ 0x5bd1e995ULL);
    std::shuffle(perm.begin(), perm.end(), prng);
    for (auto& [u, v] : edges) { u = perm[u]; v = perm[v]; }
    CSRGraph g;
    g.build(n, edges);
    return g;
}

// ---------------------------------------------------------------------------
// Paper 16 §4.2 degree reordering. Inside every block [k*blk, (k+1)*blk) the
// vertices are renumbered by descending degree (isolated vertices last), so
// block ownership is unchanged. Returns new_of[orig] and orig_of[new].
// ---------------------------------------------------------------------------
inline void degree_order_in_blocks(const CSRGraph& g, int blk,
                                   std::vector<int>& new_of, std::vector<int>& orig_of,
                                   int seg = 0, bool keep_order = false)
{
    // Paper 16 §4.2: inside every row block, vertices are relabelled by
    // decreasing degree. With seg > 0 the sorted vertices are additionally
    // DEALT round-robin over the block's segments of `seg` vertices (the ring
    // segments of the bottom-up rotation): every segment then gets the same
    // degree mix (hubs first inside each one) instead of segment 0 holding all
    // hubs and the last segments all the low-degree work.
    // keep_order: orig_of already holds a vertex order (e.g. shuffled); sort
    // inside blocks of THAT order (stable: ties keep it).
    new_of.resize(g.n);
    if (!keep_order) { orig_of.resize(g.n); std::iota(orig_of.begin(), orig_of.end(), 0); }
    std::vector<int> tmp;
    for (int s = 0; s < g.n; s += blk) {
        int e = std::min(g.n, s + blk), len = e - s;
        std::stable_sort(orig_of.begin() + s, orig_of.begin() + e,
                         [&](int a, int b) { return g.degree[a] > g.degree[b]; });
        if (seg <= 0 || seg >= len) continue;
        int parts = (len + seg - 1) / seg;
        std::vector<int> fill(parts, 0);
        tmp.assign(orig_of.begin() + s, orig_of.begin() + e);
        int p = 0;
        for (int v : tmp) {
            while (fill[p] >= std::min(seg, len - p * seg)) p = (p + 1) % parts;
            orig_of[s + p * seg + fill[p]++] = v;
            p = (p + 1) % parts;
        }
    }
    for (int i = 0; i < g.n; i++) new_of[orig_of[i]] = i;
}

// Random vertex order (Graph500-style permutation) for loaded graphs: real
// graphs keep ID locality (communities, geography), which makes contiguous
// 2-D blocks unequal. orig_of[i] = original ID placed at position i.
inline void shuffled_order(int n, std::vector<int>& orig_of, uint64_t seed = 7) {
    orig_of.resize(n);
    std::iota(orig_of.begin(), orig_of.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(orig_of.begin(), orig_of.end(), rng);
}

// Relabel a graph: vertex v becomes new_of[v].
inline CSRGraph relabel(const CSRGraph& g, const std::vector<int>& new_of,
                        const std::vector<int>& orig_of)
{
    CSRGraph r;
    r.n = g.n; r.m = g.m;
    r.degree.resize(g.n);
    r.row_ptr.assign(g.n + 1, 0);
    for (int i = 0; i < g.n; i++) { r.degree[i] = g.degree[orig_of[i]]; r.row_ptr[i + 1] = r.row_ptr[i] + r.degree[i]; }
    r.col_idx.resize(g.col_idx.size());
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < g.n; i++) {
        int o = orig_of[i], p = r.row_ptr[i];
        for (int k = g.row_ptr[o]; k < g.row_ptr[o + 1]; k++) r.col_idx[p++] = new_of[g.col_idx[k]];
    }
    return r;
}

// ---------------------------------------------------------------------------
// Root selection shared by ALL executables (identical roots everywhere, so
// speedups are apples-to-apples): uniform over non-isolated vertices.
// ---------------------------------------------------------------------------
inline std::vector<int> pick_roots(const CSRGraph& g, int n_roots, uint64_t seed = 1234) {
    std::vector<int> cand;
    for (int v = 0; v < g.n; v++) if (g.row_ptr[v + 1] > g.row_ptr[v]) cand.push_back(v);
    std::mt19937_64 rng(seed);
    std::vector<int> roots;
    for (int i = 0; i < n_roots && !cand.empty(); i++) {
        std::uniform_int_distribution<size_t> d(0, cand.size() - 1);
        size_t j = d(rng);
        roots.push_back(cand[j]);
        cand[j] = cand.back(); cand.pop_back();
    }
    return roots;
}

// Graph500 TEPS numerator: undirected input edges inside the traversed component.
inline long long traversed_edges(const CSRGraph& g, const std::vector<int>& parent) {
    long long s = 0;
    for (int v = 0; v < g.n; v++) if (parent[v] >= 0) s += g.row_ptr[v + 1] - g.row_ptr[v];
    return s / 2;
}

// Per-root measurements -> median / mean time, Graph500 harmonic-mean TEPS.
struct RunStats {
    std::vector<double> times, teps;
    void add(double t, long long edges) { times.push_back(t); teps.push_back(edges / t); }
    double median_time() const {
        if (times.empty()) return 0;
        std::vector<double> s = times; std::sort(s.begin(), s.end());
        size_t k = s.size();
        return (k % 2) ? s[k / 2] : 0.5 * (s[k / 2 - 1] + s[k / 2]);
    }
    double mean_time() const {
        double a = 0; for (double t : times) a += t;
        return times.empty() ? 0 : a / times.size();
    }
    double harmonic_teps() const {
        double inv = 0; for (double x : teps) inv += 1.0 / x;
        return teps.empty() ? 0 : teps.size() / inv;
    }
};
