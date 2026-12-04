# Testing

All tests run the real executables under `mpirun`. Nothing is mocked. A run
passes only if the built-in validator accepts **every** BFS root.

## What the validator checks (`graph500_validator.hpp`)

Rank 0 checks every root on the original, un-reordered graph:

1. The root is its own parent.
2. Every tree edge (parent[v], v) is an edge of the graph.
3. Depths of tree neighbours differ by exactly 1.
4. Every edge connects vertices whose depths differ by at most 1.
5. A vertex is reached if and only if it is in the root's component (unreachable vertices have parent −1).
6. **Exact answer:** every depth equals the distance from an independent
   sequential BFS. This is stricter than Graph500, which accepts any valid tree.

Any valid BFS tree is accepted, because parents may differ between valid trees.
Depths may not differ. So "PASS" means the result is the same as a plain BFS.

## Suites

| Command | What runs | Latest result |
|---|---|---|
| `make toy` | 12-vertex G_toy; printed levels compared with the hand-derived table | ALL PASS |
| `bash tests/g_toy_check.sh` | G_toy on every executable, 3 grids, all 11 non-isolated roots | all PASS |
| `bash tests/run_tests.sh` | **4 graphs × 8 grids × 12 variants** + G_toy table = 385 runs | **385 / 385 PASS** (`results/final/tests.log`) |
| `bash tests/run_tests.sh quick` | the same on grids 1x1, 2x2, 2x4 (CI) | |
| `bash tests/validate_large.sh` | R-MAT scale 20 (1 M vertices, 15.7 M edges): threads 1-16, grids 1x2-4x4 × every variant; scale 22 (4 M vertices) | **64 / 64 PASS** (`results/final/validate_large.log`) |
| `bash tests/validate_snap.sh` | every SNAP graph in `data/snap/` on seq, base (1x1, 2x2), opt --all (1x1, 2x2, 2x4) and opt --all --shuffle (2x2) | **35 / 35 PASS** (`results/final/validate_snap.log`) |

### Graphs in the matrix, and why each one
* **G_toy**: small enough to check by hand. It has two components and an isolated vertex.
* **multi_comp**: 5 components plus isolated vertices. It tests rule 5 and unreachable parents = −1.
* **road_small** (300×211 lattice): high diameter (hundreds of levels), and |V| is not a
  multiple of 256. It tests block padding, the ring's last segment, and the sparse frontier.
* **R-MAT scale 14**: power-law, with hubs. It tests hub splitting, dedup and bottom-up.

### Grids
`1x1 1x2 2x1 2x2 2x4 4x2 3x3 4x4`. Non-square grids catch row/column mix-ups,
since the top-down `Alltoallv` destination and the ring direction differ. 3×3
catches non-power-of-two segment sizes.

### Variants
`p16_csr_mpi`, `p16_base_mpi`, base with every Paper 16 feature switched off
(`--bu-allreduce --csr --no-reorder --no-hublb`), and each extension alone:
`--simd`, `--nonblocking --chunks 3` (uneven chunks), `--adaptive`,
`--density-gate`, `--dedup`, `--sparse`, `--all`, `--all --reorder-plain`, and
`p16_base_mpi --shuffle` (random relabelling, so parents must map back correctly).

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request. It builds with
`-Werror`, checks that `mpirun -n 4` forms one 4-rank job, runs the G_toy table
and the quick matrix, and then rebuilds with `-march=x86-64` to test the scalar
(no AVX2) fallback. The CI runner is small (2 vCPUs for a private repository), and
MPICH ranks busy-wait, so CI picks grids that fit the machine: 1×1, 1×2 and 2×1, plus
2×2 when it has ≥ 4 vCPUs. It uses 1 thread per rank. The full 8-grid matrix is run
locally (`results/final/tests.log`).
