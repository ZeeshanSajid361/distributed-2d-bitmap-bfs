// =============================================================================
// p16_base_mpi.cpp — Baseline 1b: Paper 16 core (Ueno et al., 2017)
// CS-3006 PDC Project | Section D | ITZ16_D_16
//
// Runs the shared 2-D engine (include/bfs2d.hpp) with Paper 16's settings:
//   §4.1 Bitmap-CSR blocks (popcount O(1) row lookup)
//   §4.2 degree reordering inside each row block + SRC/DST(Orig) IDs
//   §4.3 one batched MPI_Alltoallv of (vertex, parent) pairs per top-down level
//   §4.4 bottom-up "rotate": C sub-steps, blocking MPI_Sendrecv along the row
//   §4.5 OpenMP top-down with edge-range splitting of hub rows (>= 1000 edges)
//   Beamer direction switching with static alpha = 15, beta = 18
// Scalar kernels, blocking communication. Extensions: see p16_opt_hybrid.
// Ablation switches: --csr, --no-reorder, --no-hublb, --bu-allreduce.
// =============================================================================
#include "include/driver.hpp"

int main(int argc, char* argv[]) { return bfs2d_main(argc, argv, "p16_base_mpi", false); }
