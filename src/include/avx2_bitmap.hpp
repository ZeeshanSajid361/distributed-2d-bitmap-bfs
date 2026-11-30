// =============================================================================
// avx2_bitmap.hpp  –  AVX2 256-bit SIMD bitmap kernels with scalar fallback
// CS-3006 PDC Project | Section D | ITZ16_D_16
// CS-3006 Extension 2 (Zeeshan Sajid)
// =============================================================================
#pragma once
#include <cstdint>
#include <cstddef>

#ifdef __AVX2__
#include <immintrin.h>

// ---------------------------------------------------------------------------
// Kernel A: 256-Vertex Super-Block Early Skip
// Checks 4 consecutive 64-bit words (= 256 vertex bits) at once.
// Returns true if ANY unvisited candidate exists in this 256-vertex block.
// Saves: 3 vector ops vs 12 scalar ops per 256 vertices (4x fewer ops).
// REQUIRES: completed and row_bitmap must be 32-byte aligned (aligned_alloc).
// word_offset must be a multiple of 4.
// ---------------------------------------------------------------------------
inline bool avx2_block_has_candidates(const uint64_t* __restrict__ completed,
                                       const uint64_t* __restrict__ row_bitmap,
                                       int word_offset)
{
    __m256i comp = _mm256_load_si256((const __m256i*)(completed  + word_offset));
    __m256i bmap = _mm256_load_si256((const __m256i*)(row_bitmap + word_offset));
    __m256i cand = _mm256_andnot_si256(comp, bmap);   // ~comp & bmap
    return !_mm256_testz_si256(cand, cand);            // any non-zero?
}

// ---------------------------------------------------------------------------
// Kernel B: 8-Wide Vectorized Frontier Probe
// Given 8 neighbor IDs, computes their word/bit positions and gathers
// 8 frontier bitmap words simultaneously, then tests for any frontier hit.
// Returns true if ANY of the 8 neighbors is in the frontier.
// ---------------------------------------------------------------------------
inline bool avx2_frontier_probe(const int* __restrict__ neighbors,
                                 const uint64_t* __restrict__ frontier)
{
    __m256i ids   = _mm256_loadu_si256((const __m256i*)neighbors);
    // Treat frontier as array of 32-bit ints (each uint64_t = 2 × int32).
    // 32-bit word index = id >> 5  (id / 32)
    __m256i words = _mm256_srli_epi32(ids, 5);
    // bit position within 32-bit word = id & 31
    __m256i bits  = _mm256_and_si256(ids, _mm256_set1_epi32(31));
    __m256i one   = _mm256_set1_epi32(1);
    // mask = 1 << (id & 31) — always fits in 32 bits
    __m256i masks = _mm256_sllv_epi32(one, bits);
    // Gather: load 32-bit int at (const int*)frontier[words[i]], scale=4 bytes
    __m256i fetched = _mm256_i32gather_epi32((const int*)frontier, words, 4);
    __m256i hit     = _mm256_and_si256(fetched, masks);
    return !_mm256_testz_si256(hit, hit);
}

// ---------------------------------------------------------------------------
// Kernel C: Vectorized popcount across 256-bit register
// Counts set bits across a 256-bit region (4 x 64-bit words).
// ---------------------------------------------------------------------------
inline int avx2_popcount256(const uint64_t* words) {
    return __builtin_popcountll(words[0]) + __builtin_popcountll(words[1])
         + __builtin_popcountll(words[2]) + __builtin_popcountll(words[3]);
}

#else  // ---- Scalar fallback when AVX2 not available ----

inline bool avx2_block_has_candidates(const uint64_t* completed,
                                       const uint64_t* row_bitmap,
                                       int word_offset)
{
    for (int i = 0; i < 4; i++)
        if (~completed[word_offset+i] & row_bitmap[word_offset+i]) return true;
    return false;
}

inline bool avx2_frontier_probe(const int* neighbors,
                                 const uint64_t* frontier)
{
    for (int i = 0; i < 8; i++) {
        int id = neighbors[i];
        if ((frontier[id >> 6] >> (id & 63)) & 1ULL) return true;
    }
    return false;
}

inline int avx2_popcount256(const uint64_t* words) {
    return __builtin_popcountll(words[0]) + __builtin_popcountll(words[1])
         + __builtin_popcountll(words[2]) + __builtin_popcountll(words[3]);
}
#endif  // __AVX2__

// ---------------------------------------------------------------------------
// Utility: Bitmap helpers (always inline, no AVX2 required)
// ---------------------------------------------------------------------------

// Set bit for vertex v in bitmap
inline void bitmap_set(uint64_t* bitmap, int v) {
    bitmap[v >> 6] |= (1ULL << (v & 63));
}

// Test bit for vertex v in bitmap
inline bool bitmap_test(const uint64_t* bitmap, int v) {
    return (bitmap[v >> 6] >> (v & 63)) & 1ULL;
}

// Clear bit for vertex v
inline void bitmap_clear(uint64_t* bitmap, int v) {
    bitmap[v >> 6] &= ~(1ULL << (v & 63));
}

// Count set bits in bitmap of n_words 64-bit words
inline long long bitmap_popcount(const uint64_t* bitmap, int n_words) {
    long long cnt = 0;
    for (int i = 0; i < n_words; i++) cnt += __builtin_popcountll(bitmap[i]);
    return cnt;
}

// Zero-out a bitmap
inline void bitmap_zero(uint64_t* bitmap, int n_words) {
    for (int i = 0; i < n_words; i++) bitmap[i] = 0ULL;
}

// Number of 64-bit words needed for n bits
inline int bitmap_words(int n) { return (n + 63) / 64; }

