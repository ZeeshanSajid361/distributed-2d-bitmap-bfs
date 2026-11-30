// =============================================================================
// graph500_validator.hpp  –  Official Graph500 5-Rule BFS Validator
// CS-3006 PDC Project | Section D | ITZ16_D_16
// =============================================================================
#pragma once
#include "graph2d.hpp"
#include <vector>
#include <queue>
#include <iostream>

// ---------------------------------------------------------------------------
// Compute BFS levels from a parent array (sequential, used for validation)
// ---------------------------------------------------------------------------
static std::vector<int> compute_levels(const std::vector<int>& parent, int source, int n) {
    std::vector<int> level(n, -1);
    level[source] = 0;
    std::queue<int> q;
    q.push(source);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        int p = parent[u];
        if (p < 0) continue;
        if (u != source && level[p] >= 0 && level[u] < 0) {
            level[u] = level[p] + 1;
            q.push(u);
        }
    }
    return level;
}

// ---------------------------------------------------------------------------
// Graph500 5-Rule BFS Validator
// parent[v] = u  means u discovered v
// parent[source] = source
// parent[unreachable] = -1
// Returns true if ALL 5 rules pass
// ---------------------------------------------------------------------------
bool validate_bfs_tree(const CSRGraph& g,
                        const std::vector<int>& parent,
                        int source,
                        bool verbose = false)
{
    int n = g.n;
    bool ok = true;

    // --- Rule 1: parent[source] == source ---
    if (parent[source] != source) {
        if (verbose) std::cerr << "[FAIL] Rule 1: parent[source] != source ("
                               << parent[source] << " vs " << source << ")\n";
        ok = false;
    }

    // Build level array from parent (BFS tree traversal)
    std::vector<int> level(n, -1);
    level[source] = 0;
    std::queue<int> q;
    q.push(source);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++) {
            int v = g.col_idx[i];
            if (level[v] < 0 && parent[v] == u) {
                level[v] = level[u] + 1;
                q.push(v);
            }
        }
    }

    // --- Rule 2: Every tree edge (parent[v], v) must exist in graph ---
    for (int v = 0; v < n; v++) {
        if (v == source || parent[v] < 0) continue;
        int u = parent[v];
        bool found = false;
        for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++) {
            if (g.col_idx[i] == v) { found = true; break; }
        }
        if (!found) {
            if (verbose) std::cerr << "[FAIL] Rule 2: tree edge (" << u << "," << v
                                   << ") does not exist in graph\n";
            ok = false;
        }
    }

    // --- Rule 3: BFS level of tree edges differs by exactly 1 ---
    for (int v = 0; v < n; v++) {
        if (v == source || parent[v] < 0) continue;
        int u = parent[v];
        if (level[u] < 0 || level[v] < 0) continue;
        if (level[v] != level[u] + 1) {
            if (verbose) std::cerr << "[FAIL] Rule 3: tree edge (" << u << "," << v
                                   << ") levels " << level[u] << " -> " << level[v]
                                   << " (diff != 1)\n";
            ok = false;
        }
    }

    // --- Rule 4: Every graph edge (u,v) has |level[u]-level[v]| <= 1 or both unreachable ---
    for (int u = 0; u < n; u++) {
        for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++) {
            int v = g.col_idx[i];
            if (level[u] < 0 && level[v] < 0) continue; // both unreachable: OK
            if (level[u] < 0 || level[v] < 0) {
                // one reachable, one not — only OK if the unreachable one has parent == -1
                // (This can happen if graph has multiple components and BFS doesn't cross)
                // Actually this IS a failure: if u is reachable and (u,v) edge exists, v must be reachable
                if (level[u] >= 0) {
                    if (verbose) std::cerr << "[FAIL] Rule 4: reachable " << u
                                           << " has edge to unreachable " << v << "\n";
                    ok = false;
                }
                continue;
            }
            int diff = std::abs(level[u] - level[v]);
            if (diff > 1) {
                if (verbose) std::cerr << "[FAIL] Rule 4: edge (" << u << "," << v
                                       << ") level diff=" << diff << " > 1\n";
                ok = false;
            }
        }
    }

    // --- Rule 5: BFS tree spans the entire reachable component ---
    // Count reachable from source via raw BFS
    std::vector<bool> visited(n, false);
    visited[source] = true;
    std::queue<int> raw;
    raw.push(source);
    int reachable_count = 1;
    while (!raw.empty()) {
        int u = raw.front(); raw.pop();
        for (int i = g.row_ptr[u]; i < g.row_ptr[u+1]; i++) {
            int v = g.col_idx[i];
            if (!visited[v]) { visited[v] = true; raw.push(v); reachable_count++; }
        }
    }
    int tree_count = 0;
    for (int v = 0; v < n; v++) if (level[v] >= 0) tree_count++;
    if (tree_count != reachable_count) {
        if (verbose) std::cerr << "[FAIL] Rule 5: BFS tree has " << tree_count
                               << " nodes but reachable component has " << reachable_count << "\n";
        ok = false;
    }

    if (verbose && ok) std::cout << "[PASS] All 5 Graph500 rules satisfied (source=" << source << ")\n";
    return ok;
}

