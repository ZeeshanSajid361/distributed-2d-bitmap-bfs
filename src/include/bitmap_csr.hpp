// =============================================================================
// bitmap_csr.hpp — Paper 16 §4.1 Bitmap-CSR local block + density gate
// CS-3006 PDC Project | Section D | ITZ16_D_16
//
// Standard CSR keeps one row_ptr entry per local row, even though in a 2-D
// partition most rows of a block are empty. Bitmap-CSR keeps
//   row_bitmap  : 1 bit per local row (row has >= 1 edge in this block)
//   prefix      : 64-bit count of non-empty rows before each bitmap word
//   row_starts  : offsets for NON-EMPTY rows only
//   col         : neighbour IDs (global, possibly degree-relabeled)
//   col_orig    : optional DST(Orig) — original IDs of col (Paper 16 §4.2),
//                 so parents can be written in original IDs without a remap
// and finds a row in O(1):  idx = prefix[r/64] + popcount(bitmap[r/64] & mask).
//
// Density gate (our Extension 3b). With 4-byte row starts, per local row:
//   CSR        : 32 bits
//   Bitmap-CSR : 1 (bitmap) + 1 (64-bit prefix / 64 rows) + 32*rho bits
// so Bitmap-CSR is smaller iff rho < rho* = 1 - 2/32 = 93.75 %.
// =============================================================================
#pragma once
#include <vector>
#include <cstdint>
#include <cstddef>
#include <utility>

static constexpr double BCSR_DENSITY_THRESHOLD = 1.0 - 2.0 / 32.0;   // 93.75 %

struct BitmapCSR {
    int n_rows = 0;
    bool use_bitmap = true;
    double row_density = 0.0;                 // measured fraction of non-empty rows

    std::vector<uint64_t> row_bitmap, prefix; // Bitmap-CSR index
    std::vector<int> row_starts;              // Bitmap-CSR: non-empty rows only (+1)
    std::vector<int> row_ptr;                 // CSR fallback: n_rows+1
    std::vector<int> col;                     // neighbours
    std::vector<int> col_orig;                // DST(Orig), empty if not reordered

    // mode: 0 = density gate decides, 1 = force CSR, 2 = force Bitmap-CSR
    void build(int nr, const std::vector<int>& row_deg, std::vector<int>&& cols,
               std::vector<int>&& cols_orig, int mode)
    {
        n_rows = nr;
        int nonempty = 0;
        for (int r = 0; r < nr; r++) nonempty += row_deg[r] > 0;
        row_density = nr ? (double)nonempty / nr : 0.0;
        use_bitmap = (mode == 2) || (mode == 0 && row_density < BCSR_DENSITY_THRESHOLD);
        col = std::move(cols);
        col_orig = std::move(cols_orig);
        if (use_bitmap) {
            int words = (nr + 63) / 64;
            row_bitmap.assign(words, 0); prefix.assign(words, 0);
            row_starts.assign(nonempty + 1, 0);
            int k = 0;
            for (int r = 0; r < nr; r++)
                if (row_deg[r] > 0) {
                    row_bitmap[r >> 6] |= 1ULL << (r & 63);
                    row_starts[k + 1] = row_starts[k] + row_deg[r];
                    k++;
                }
            uint64_t acc = 0;
            for (int w = 0; w < words; w++) { prefix[w] = acc; acc += __builtin_popcountll(row_bitmap[w]); }
        } else {
            row_ptr.assign(nr + 1, 0);
            for (int r = 0; r < nr; r++) row_ptr[r + 1] = row_ptr[r] + row_deg[r];
        }
    }

    // O(1) row lookup -> [begin, end) into col
    inline std::pair<int,int> row_range(int r) const {
        if (use_bitmap) {
            uint64_t w = row_bitmap[r >> 6];
            uint64_t bit = 1ULL << (r & 63);
            if (!(w & bit)) return {0, 0};
            int k = (int)prefix[r >> 6] + __builtin_popcountll(w & (bit - 1));
            return {row_starts[k], row_starts[k + 1]};
        }
        return {row_ptr[r], row_ptr[r + 1]};
    }

    // Memory accounting (bytes)
    size_t index_bytes() const {
        return row_bitmap.size() * 8 + prefix.size() * 8 + row_starts.size() * 4 + row_ptr.size() * 4;
    }
    size_t col_bytes()  const { return col.size() * 4; }
    size_t orig_bytes() const { return col_orig.size() * 4; }
    size_t total_bytes() const { return index_bytes() + col_bytes() + orig_bytes(); }
    // What plain CSR would need for the same block (for the memory audit)
    size_t csr_index_bytes() const { return (size_t)(n_rows + 1) * 4; }
};
