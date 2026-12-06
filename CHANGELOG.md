# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] — Final submission (December 2026)

### Added
- **Shared 2-D BFS engine** (`src/include/bfs2d.hpp`, `src/include/driver.hpp`) used by both
  `p16_base_mpi` (Paper 16 settings) and `p16_opt_hybrid` (Paper 16 + extensions).
- **True distributed memory**: rank 0 builds the graph and sends each rank only its
  `A[r][c]` block (`distribute_blocks`); parents are gathered on rank 0 only.
- **Paper 16 §4.4 bottom-up ring rotation**: `C` sub-steps along the grid row with
  blocking `MPI_Sendrecv` (base) or `K`-chunk double-buffered `MPI_Isend/Irecv` (Ext 1),
  then one world `MPI_Allgatherv`.
- **Paper 16 §4.2 degree reordering** inside row blocks with SRC/DST(Orig) arrays, dealt
  round-robin over the ring segments to keep the ring balanced (`--reorder-plain` = plain sort).
- **Paper 16 §4.5 edge-range load balancing** of hub rows (≥ 1000 edges → 512-edge tasks).
- **Beamer edge-count switching** (`m_f > m_u / α`), the rule Paper 16 uses.
- **Baseline profiling and Roofline** (`make profile`, `scripts/profile.sh`): `perf record` hot
  functions and source lines of `seq_bfs` and `p16_csr_mpi`, BFS-only `perf stat` counters,
  a PMPI interposer (`scripts/pmpi_time.c`) that times each MPI call, a STREAM triad
  (`scripts/stream_triad.c`) and `results/final/profile/roofline.csv` (report §3, §6.9–6.10).
- `--shuffle`: random vertex permutation before partitioning (Graph500 practice); cuts
  LiveJournal imbalance wait 3–5× (E10). Opt-in, because it costs locality on road graphs.
- **Ext 5 sparse frontier**: thin levels exchange vertex IDs instead of n-bit bitmaps.
- **Four-phase timers** (compute / overlapped comm / exposed comm / imbalance wait) and
  per-rank memory audit (index, columns, orig-ID arrays, bitmaps; CSR equivalent).
- Ablation switches: `--no-reorder`, `--reorder-plain`, `--no-hublb`, `--bu-allreduce`, `--csr`.
- SNAP loader: compacts sparse vertex IDs; `# vertices N` header keeps IDs as given.
- Graph500-style R-MAT generator with per-level noise, OpenMP-parallel.
- Benchmark suite E1–E10 (`scripts/bench.sh`), figures (`scripts/make_plots.py`).
- Tests: 385-run correctness matrix, large-graph and SNAP validation scripts, CI workflow.
- MIT license, changelog, design and testing documentation.

### Fixed
- Direction switch now uses Beamer's edge test (m_f > m_u/α); the vertex-count
  approximation stayed top-down on hub frontiers (R-MAT 20 base: 33 → ~10 ms).
- Parent gather reuses its buffers and remaps in parallel (no first-touch page
  faults or serial scatter inside the timed region).
- Adaptive controller could lock into bottom-up; `--all` skipped SIMD.
- Non-blocking ring sent 5× the necessary volume.
- Top-down `Alltoallv` destination was wrong on non-square grids.
- OpenMP data races in the bottom-up `found` bitmap.
- TEPS now Graph500 harmonic mean over shared seeded non-isolated roots.
- Density-gate break-even threshold (93.75 % for 4-byte row starts).

## [0.2.0] — Milestone 2 (proposal)
- Sequential oracle, naive 2-D CSR baseline, first Paper 16 baseline, validator.
