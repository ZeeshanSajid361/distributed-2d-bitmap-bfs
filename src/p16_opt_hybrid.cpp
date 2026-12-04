// =============================================================================
// p16_opt_hybrid.cpp — Proposed engine: Paper 16 core + our extensions
// CS-3006 PDC Project | Section D | ITZ16_D_16
//
// Same engine as p16_base_mpi (include/bfs2d.hpp); with no flags it IS the
// baseline. Each extension is an independent switch (ablation-friendly):
//   --nonblocking  Ext 1 (Irtaza)  ring split into K chunks; MPI_Isend of chunk
//                  j overlaps the scan of chunk j+1, next sub-step pre-posted
//                  with MPI_Irecv into a second buffer (double buffering)
//   --simd         Ext 2 (Zeeshan) AVX2 Kernel A: 256-row candidate test
//                  (completed | found | empty rows) with one vptest;
//                  Kernel B: 8-wide vpgatherdd frontier probe, degree >= 16
//   --adaptive     Ext 3a (Taha)   direction switch on non-isolated counts,
//                  guarded by frontier growth (>1.5x) or density (>2 %)
//   --density-gate Ext 3b (Taha)   per-rank Bitmap-CSR vs CSR, rho* = 93.75 %
//   --dedup        Ext 4           atomic claim bitmap: each vertex is queued
//                  once per rank per top-down level
//   --sparse       Ext 5           thin levels exchange vertex IDs instead of
//                  n-bit bitmaps (per-level cost ~ |frontier|, not n)
//   --all          everything
// =============================================================================
#include "include/driver.hpp"

int main(int argc, char* argv[]) { return bfs2d_main(argc, argv, "p16_opt_hybrid", true); }
