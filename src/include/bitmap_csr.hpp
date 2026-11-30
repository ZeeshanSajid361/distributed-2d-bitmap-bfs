// =============================================================================
// bitmap_csr.hpp  –  Bitmap-CSR sparse format with density gate + degree reorder
// CS-3006 PDC Project | Section D | ITZ16_D_16
// Paper 16 §4.1 (Bitmap-CSR) + §4.2 (Degree reordering)
// =============================================================================
#pragma once
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <cassert>

// ---------------------------------------------------------------------------
// Density Gate: Use Bitmap-CSR only when density of non-empty rows < threshold
// Break-even (8-byte row-starts, 4-byte DST): 1 - 1/64 = 98.4375%
// ---------------------------------------------------------------------------
static constexpr double BCSR_DENSITY_THRESHOLD = 1.0 - (1.0 / 64.0);

// ---------------------------------------------------------------------------
// BitmapCSR  –  per-rank local submatrix storage
// Row dimension = n_rows (locally owned rows)
// Col dimension = n_cols (locally owned cols = size of frontier bitmaps)
// ---------------------------------------------------------------------------
struct BitmapCSR {
    int n_rows = 0;        // number of local rows owned by this rank
    int n_cols = 0;        // number of local columns (global col-block size)
    bool use_bitmap = true;// true = Bitmap-CSR, false = Standard CSR fallback

    // --- Bitmap-CSR mode ---
    std::vector<uint64_t> row_bitmap;       // 1 bit per row: row_bitmap[v/64] bit (v%64)
    std::vector<uint64_t> word_prefix_sum;  // prefix popcount per 64-row word
    std::vector<int>      row_starts_sparse;// row_ptr for non-empty rows only (size: n_nonzero+1)
    std::vector<int>      col_indices;      // flat neighbor list

    // --- Standard CSR fallback mode ---
    std::vector<int>      csr_row_ptr;      // size n_rows+1
    // col_indices shared between both modes

    // --- Degree reordering info (§4.2) ---
    std::vector<int> local_new_to_orig;     // SRC(Orig): reordered_id → original global ID
    std::vector<int> local_orig_to_new;     // inverse: original local → reordered local
    std::vector<int> dst_orig;              // DST(Orig): for writing parent output

    // ----- Build from local edge list -----
    // local_edges: vector of (local_row, local_col) for edges in this rank's submatrix
    // global_col_ids: maps local_col -> global vertex ID
    void build(int nr, int nc,
               const std::vector<std::pair<int,int>>& local_edges,
               bool force_csr = false)
    {
        n_rows = nr;
        n_cols = nc;

        // Count per-row edge counts
        std::vector<int> row_degree(nr, 0);
        for (auto& [r, c] : local_edges) row_degree[r]++;

        // Count non-empty rows
        int n_nonempty = 0;
        for (int r = 0; r < nr; r++) if (row_degree[r] > 0) n_nonempty++;
        double density = (nr > 0) ? (double)n_nonempty / nr : 0.0;

        use_bitmap = (!force_csr) && (density < BCSR_DENSITY_THRESHOLD);

        if (use_bitmap) {
            _build_bitmap(nr, local_edges, row_degree, n_nonempty);
        } else {
            _build_csr(nr, local_edges, row_degree);
        }
    }

    // O(1) row range lookup for Bitmap-CSR
    // Returns {start, end} into col_indices for the given local row
    std::pair<int,int> row_range(int local_row) const {
        if (use_bitmap) {
            int word = local_row / 64;
            int bit  = local_row % 64;
            if (!((row_bitmap[word] >> bit) & 1ULL)) return {0, 0};
            uint64_t mask = (bit > 0) ? ((1ULL << bit) - 1) : 0ULL;
            int sparse_idx = (int)word_prefix_sum[word]
                           + __builtin_popcountll(row_bitmap[word] & mask);
            return {row_starts_sparse[sparse_idx], row_starts_sparse[sparse_idx+1]};
        } else {
            return {csr_row_ptr[local_row], csr_row_ptr[local_row+1]};
        }
    }

    // Memory footprint in bytes
    size_t memory_bytes() const {
        size_t b = 0;
        b += row_bitmap.size()       * 8;
        b += word_prefix_sum.size()  * 8;
        b += row_starts_sparse.size()* 4;
        b += col_indices.size()      * 4;
        b += csr_row_ptr.size()      * 4;
        b += local_new_to_orig.size()* 4;
        b += local_orig_to_new.size()* 4;
        b += dst_orig.size()         * 4;
        return b;
    }

    // Apply degree-based reordering to this local submatrix
    // After this call, row order is sorted by descending degree
    void apply_degree_reorder(const std::vector<int>& global_row_ids) {
        // Sort local rows by degree descending
        int nr = n_rows;
        std::vector<int> order(nr);
        std::iota(order.begin(), order.end(), 0);
        // Collect degree per row
        std::vector<int> deg(nr, 0);
        if (use_bitmap) {
            for (int r = 0; r < nr; r++) {
                auto [s, e] = row_range(r);
                deg[r] = e - s;
            }
        } else {
            for (int r = 0; r < nr; r++) deg[r] = csr_row_ptr[r+1] - csr_row_ptr[r];
        }
        std::sort(order.begin(), order.end(), [&](int a, int b){ return deg[a] > deg[b]; });

        // Build SRC(Orig) and inverse
        local_new_to_orig.resize(nr);
        local_orig_to_new.resize(nr);
        for (int i = 0; i < nr; i++) {
            local_new_to_orig[i] = global_row_ids[order[i]];
            local_orig_to_new[order[i]] = i;
        }
        dst_orig = local_new_to_orig; // DST(Orig) same mapping for undirected
    }

private:
    void _build_bitmap(int nr,
                       const std::vector<std::pair<int,int>>& edges,
                       const std::vector<int>& row_degree,
                       int n_nonempty)
    {
        int n_words = (nr + 63) / 64;
        row_bitmap.assign(n_words, 0ULL);
        word_prefix_sum.assign(n_words, 0ULL);
        row_starts_sparse.resize(n_nonempty + 1, 0);
        col_indices.resize(edges.size());

        // Set bitmap bits for non-empty rows
        for (int r = 0; r < nr; r++)
            if (row_degree[r] > 0)
                row_bitmap[r/64] |= (1ULL << (r % 64));

        // Build prefix sum of popcount per word
        uint64_t acc = 0;
        for (int w = 0; w < n_words; w++) {
            word_prefix_sum[w] = acc;
            acc += __builtin_popcountll(row_bitmap[w]);
        }

        // Build sparse row_starts
        int sparse_idx = 0;
        std::vector<int> row_to_sparse(nr, -1);
        row_starts_sparse[0] = 0;
        for (int r = 0; r < nr; r++) {
            if (row_degree[r] > 0) {
                row_to_sparse[r] = sparse_idx;
                row_starts_sparse[sparse_idx + 1] = row_starts_sparse[sparse_idx] + row_degree[r];
                sparse_idx++;
            }
        }

        // Fill col_indices
        std::vector<int> pos(n_nonempty, 0);
        for (auto& [r, c] : edges) {
            int si = row_to_sparse[r];
            col_indices[row_starts_sparse[si] + pos[si]++] = c;
        }
    }

    void _build_csr(int nr,
                    const std::vector<std::pair<int,int>>& edges,
                    const std::vector<int>& row_degree)
    {
        csr_row_ptr.resize(nr + 1, 0);
        for (int r = 0; r < nr; r++) csr_row_ptr[r+1] = csr_row_ptr[r] + row_degree[r];
        col_indices.resize(edges.size());
        std::vector<int> pos(nr, 0);
        for (auto& [r, c] : edges) {
            col_indices[csr_row_ptr[r] + pos[r]++] = c;
        }
    }
};

