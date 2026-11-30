// =============================================================================
// graph2d.hpp  –  CSR graph + 2-D block-cyclic partitioner + SNAP/edgelist loader
// CS-3006 PDC Project | Section D | ITZ16_D_16
// =============================================================================
#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <cstdint>
#include <cassert>
#include <stdexcept>
#include <cmath>
#include <unordered_set>
#include <iostream>

// ---------------------------------------------------------------------------
// CSRGraph  –  undirected graph in Compressed Sparse Row format
// ---------------------------------------------------------------------------
struct CSRGraph {
    int  n;                        // number of vertices (0-indexed)
    long long m;                   // number of undirected edges
    std::vector<int> row_ptr;      // size n+1
    std::vector<int> col_idx;      // size 2*m  (both directions stored)
    std::vector<int> degree;       // degree[v]

    CSRGraph() : n(0), m(0) {}

    // Build from raw (u,v) edge list (u!=v, undirected)
    void build(int num_vertices, std::vector<std::pair<int,int>>& edges) {
        n = num_vertices;
        // Remove self-loops & duplicates, make undirected
        std::unordered_set<long long> seen;
        std::vector<std::pair<int,int>> clean;
        for (auto& [u, v] : edges) {
            if (u == v) continue;
            if (u > v) std::swap(u, v);
            long long key = (long long)u * n + v;
            if (seen.insert(key).second) clean.emplace_back(u, v);
        }
        m = (long long)clean.size();

        // Count degree
        degree.assign(n, 0);
        for (auto& [u, v] : clean) { degree[u]++; degree[v]++; }

        // Build row_ptr
        row_ptr.resize(n + 1, 0);
        for (int i = 0; i < n; i++) row_ptr[i+1] = row_ptr[i] + degree[i];

        // Fill col_idx
        col_idx.resize(row_ptr[n]);
        std::vector<int> pos(n, 0);
        for (auto& [u, v] : clean) {
            col_idx[row_ptr[u] + pos[u]++] = v;
            col_idx[row_ptr[v] + pos[v]++] = u;
        }
    }

    // Load from SNAP edge-list format (lines "u v", skip '#' comments)
    void load_snap(const std::string& filename) {
        std::ifstream f(filename);
        if (!f) throw std::runtime_error("Cannot open: " + filename);
        std::vector<std::pair<int,int>> edges;
        int max_v = 0;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int u, v; ss >> u >> v;
            edges.emplace_back(u, v);
            max_v = std::max(max_v, std::max(u, v));
        }
        build(max_v + 1, edges);
    }

    // Load from simple edge-list (first line: "n m", then edges)
    void load_edgelist(const std::string& filename) {
        std::ifstream f(filename);
        if (!f) throw std::runtime_error("Cannot open: " + filename);
        int nv; long long ne; f >> nv >> ne;
        std::vector<std::pair<int,int>> edges(ne);
        for (auto& [u, v] : edges) f >> u >> v;
        build(nv, edges);
    }

    int  num_vertices() const { return n; }
    long long num_edges()    const { return m; }
};

// ---------------------------------------------------------------------------
// R-MAT / Kronecker generator  (Graph500 parameters by default)
// ---------------------------------------------------------------------------
CSRGraph generate_rmat(int scale, int edgefactor = 16,
                        double A=0.57, double B=0.19,
                        double C=0.19, double D=0.05,
                        uint64_t seed = 42)
{
    int n = 1 << scale;
    long long m_target = (long long)edgefactor * n;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<std::pair<int,int>> edges;
    edges.reserve(m_target);

    for (long long e = 0; e < m_target; e++) {
        int u = 0, v = 0;
        double a = A, b = B, c = C, d = D;
        for (int depth = 0; depth < scale; depth++) {
            double r = uni(rng);
            int bit = 1 << (scale - 1 - depth);
            if      (r < a)         { /* top-left    */ }
            else if (r < a + b)     { v |= bit; }
            else if (r < a + b + c) { u |= bit; }
            else                    { u |= bit; v |= bit; }
            // Add noise to avoid degenerate distributions
            double noise = 0.5 * uni(rng) * 0.1;
            double sum = a + b + c + d;
            a = (A + noise) / sum; b = (B + noise) / sum;
            c = (C + noise) / sum; d = 1.0 - a - b - c;
        }
        edges.emplace_back(u, v);
    }

    // Random permutation of vertex IDs (Graph500 requirement)
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (auto& [u, v] : edges) { u = perm[u]; v = perm[v]; }

    CSRGraph g;
    g.build(n, edges);
    return g;
}

// Save graph as edge-list to file
void save_edgelist(const CSRGraph& g, const std::string& filename) {
    std::ofstream f(filename);
    f << g.n << " " << g.m << "\n";
    for (int u = 0; u < g.n; u++)
        for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++)
            if (g.col_idx[i] > u) f << u << " " << g.col_idx[i] << "\n";
}

// ---------------------------------------------------------------------------
// 2-D Block-Cyclic Partitioner (MPI-aware metadata only; no MPI headers here)
// ---------------------------------------------------------------------------
struct Grid2D {
    int R, C;         // processor grid dims
    int P;            // total ranks = R*C
    int rank;         // this rank's global rank
    int row, col;     // this rank's (row, col) in grid

    Grid2D() : R(1), C(1), P(1), rank(0), row(0), col(0) {}
    Grid2D(int R_, int C_, int rank_) : R(R_), C(C_), P(R_*C_), rank(rank_) {
        row = rank / C;
        col = rank % C;
    }

    // Which MPI rank owns vertex v as a ROW owner?
    int row_owner(int v, int n) const { return (v / ((n + R - 1) / R)) * C + col; }
    // Which MPI rank owns vertex v as a COL owner?
    int col_owner(int v, int n) const { return row * C + (v / ((n + C - 1) / C)); }
    // Owner of edge (u,v) in 2-D block-cyclic layout
    int edge_owner(int u, int v, int n) const {
        int r = u / ((n + R - 1) / R);
        int c = v / ((n + C - 1) / C);
        return r * C + c;
    }
    // Local row index for global vertex u on this rank's row block
    int local_row(int u, int n) const { int blk=(n+R-1)/R; return u - (u/blk)*blk + (u/blk)*blk - row*(blk); }
    // Block size for rows
    int row_block_size(int n) const { int blk=(n+R-1)/R; return (row==R-1)? n-row*blk : blk; }
    // Block size for cols
    int col_block_size(int n) const { int blk=(n+C-1)/C; return (col==C-1)? n-col*blk : blk; }
    // Global vertex from row-block local index
    int global_row_vertex(int local, int n) const { return row * ((n+R-1)/R) + local; }
    int global_col_vertex(int local, int n) const { return col * ((n+C-1)/C) + local; }
};

