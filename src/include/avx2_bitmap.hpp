// =============================================================================
// avx2_bitmap.hpp — bitmap helpers + AVX2 kernels (Extension 2) with scalar
//                   fallbacks compiled when __AVX2__ is not defined.
// CS-3006 PDC Project | Section D | ITZ16_D_16
// =============================================================================
#pragma once
#include <cstdint>
#include <cstddef>
#ifdef __AVX2__
#include <immintrin.h>
#endif

inline void bitmap_set(uint64_t* b, int v)        { b[v >> 6] |= 1ULL << (v & 63); }
inline bool bitmap_test(const uint64_t* b, int v) { return (b[v >> 6] >> (v & 63)) & 1ULL; }
inline void bitmap_clear(uint64_t* b, int v)      { b[v >> 6] &= ~(1ULL << (v & 63)); }
inline int  bitmap_words(int n)                   { return (n + 63) / 64; }
inline void bitmap_zero(uint64_t* b, int words)   { for (int i = 0; i < words; i++) b[i] = 0; }
inline long long bitmap_popcount(const uint64_t* b, int words) {
    long long c = 0; for (int i = 0; i < words; i++) c += __builtin_popcountll(b[i]); return c;
}
// Thread-safe set (several OpenMP threads may write the same 64-bit word)
inline void bitmap_set_atomic(uint64_t* b, int v) {
    __atomic_fetch_or(&b[v >> 6], 1ULL << (v & 63), __ATOMIC_RELAXED);
}

// ---------------------------------------------------------------------------
// Kernel A — 256-row super-block test.
// Any row in the 4 words that is (non-empty) AND (not completed) AND (not yet
// found by an earlier rank of the ring)?  3 loads + 2 logic ops + 1 vptest
// replace 4 x (3 loads + 2 ops + branch) in scalar code.
// completed/rowmask must be 32-byte aligned at the given offsets.
// ---------------------------------------------------------------------------
inline bool kernelA_has_candidates(const uint64_t* completed, const uint64_t* rowmask,
                                   const uint64_t* found)
{
#ifdef __AVX2__
    __m256i c = _mm256_load_si256((const __m256i*)completed);
    __m256i m = _mm256_load_si256((const __m256i*)rowmask);
    __m256i f = _mm256_loadu_si256((const __m256i*)found);
    __m256i cand = _mm256_andnot_si256(_mm256_or_si256(c, f), m);   // m & ~(c|f)
    return !_mm256_testz_si256(cand, cand);
#else
    for (int i = 0; i < 4; i++) if (rowmask[i] & ~(completed[i] | found[i])) return true;
    return false;
#endif
}

// ---------------------------------------------------------------------------
// Kernel B — 8-wide frontier probe.
// 8 neighbour IDs -> 32-bit word index (id>>5) and mask (1<<(id&31)); gather 8
// frontier words with vpgatherdd; any hit?  The 64-bit bitmap is read as an
// array of 32-bit ints (little-endian), so bit id is bit (id&31) of int id>>5.
// ---------------------------------------------------------------------------
inline bool kernelB_probe8(const int* ids, const uint64_t* frontier)
{
#ifdef __AVX2__
    __m256i v     = _mm256_loadu_si256((const __m256i*)ids);
    __m256i words = _mm256_srli_epi32(v, 5);
    __m256i masks = _mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_and_si256(v, _mm256_set1_epi32(31)));
    __m256i got   = _mm256_i32gather_epi32((const int*)frontier, words, 4);
    __m256i hit   = _mm256_and_si256(got, masks);
    return !_mm256_testz_si256(hit, hit);
#else
    for (int i = 0; i < 8; i++) if (bitmap_test(frontier, ids[i])) return true;
    return false;
#endif
}
