> **Historical document.** This is the phase plan written at the start of the
> implementation (November 2026). The final design is in [DESIGN.md](DESIGN.md) and
> the proposal-by-proposal status in [PROPOSAL_COMPLIANCE.md](PROPOSAL_COMPLIANCE.md).

# PDC Final Project — Complete Implementation Plan
### Portable Non-Blocking, AVX2-Vectorized, Topology-Adaptive 2-D Hybrid BFS
**CS-3006 | Section D | Group ITZ16_D_16** — Deadline: Dec 4, 2026

---

## 🖥️ System Profile (Verified)

| Property | Value |
|---|---|
| OS | Kali Linux (Debian-based, kernel 7.2.15) |
| CPU | Intel Core i7-13850HX (13th Gen, Raptor Lake) |
| Cores | 20 physical / 28 logical (HT) |
| SIMD | ✅ AVX2, AVX_VNNI, popcnt |
| RAM | 16 GB installed (15.3 GiB usable), ~6 GB free at planning time |
| GCC | 16.2.0 (g++/mpicc/mpicxx all present) |
| MPI | MPICH 5.0.2 (Hydra PM) ✅ tested 4-rank run |
| OpenMP | Bundled with GCC ✅ |

> [!IMPORTANT]
> The environment is **fully ready** — no additional installs needed. AVX2 + popcnt are confirmed on CPU. MPI 4-rank runs successfully. Max useful MPI grid: **4×4 = 16 ranks** (or **2×8**, **1×16**) on 28 logical cores.

---

## 📋 What We're Building

Based on Paper 16 (Ueno et al., 2017) and your proposal, we will build **4 executables** from scratch in C++17:

```
src/
├── seq_bfs        ← Baseline 0: Sequential CSR + Hybrid BFS (oracle)
├── p16_csr_mpi    ← Baseline 1a: 2-D MPI+OpenMP BFS over standard CSR
├── p16_base_mpi   ← Baseline 1b: Paper 16 core (Bitmap-CSR, reorder, Alltoallv)
└── p16_opt_hybrid ← Proposed: + Non-blocking MPI-3, AVX2 SIMD, Adaptive control
```

---

## 🗂️ Project Directory Structure

```
PDC_D_ITZ16/
├── src/
│   ├── seq_bfs.cpp
│   ├── p16_csr_mpi.cpp
│   ├── p16_base_mpi.cpp
│   ├── p16_opt_hybrid.cpp
│   └── include/
│       ├── graph2d.hpp          ← 2-D block-cyclic partitioner + CSR/Bitmap-CSR
│       ├── bitmap_csr.hpp       ← Bitmap-CSR format with popcount density gate
│       ├── bfs_driver.hpp       ← BFS loop driver (top-down + bottom-up)
│       ├── avx2_bitmap.hpp      ← AVX2 SIMD intrinsics (with scalar fallback)
│       └── graph500_validator.hpp ← 5-rule validator
├── graphs/
│   ├── gen_rmat.cpp             ← Kronecker R-MAT generator
│   └── snap/                   ← SNAP dataset loader scripts
├── scripts/
│   ├── run_all.sh               ← Runs all variants, all graphs
│   ├── ablation.sh              ← Individual flag ablation
│   └── plot_results.py          ← Speedup/efficiency plots
├── tests/
│   └── g_toy_check.sh           ← Hand-verifiable 12-vertex graph test
├── report/
│   └── report.tex               ← 5-6 page technical report (LaTeX)
├── slides/
│   └── final_slides.pptx
├── Makefile
└── README.md
```

---

## 🔧 Phase 0 — Environment Setup (Do This First!)

**Time estimate: 30–60 minutes**

### Step 0.1 — Verify everything works

```bash
# Test AVX2
cat > /tmp/test_avx2.cpp << 'EOF'
#include <immintrin.h>
#include <stdio.h>
int main() {
    __m256i a = _mm256_set1_epi32(1);
    __m256i b = _mm256_set1_epi32(2);
    __m256i c = _mm256_add_epi32(a, b);
    int arr[8]; _mm256_storeu_si256((__m256i*)arr, c);
    printf("AVX2 OK: %d\n", arr[0]);
}
EOF
g++ -O3 -mavx2 /tmp/test_avx2.cpp -o /tmp/test_avx2 && /tmp/test_avx2

# Test MPI+OpenMP
cat > /tmp/test_hybrid.cpp << 'EOF'
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
int main(int argc, char** argv) {
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, nullptr);
    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    #pragma omp parallel
    { if(omp_get_thread_num()==0) printf("Rank %d, threads=%d\n", rank, omp_get_num_threads()); }
    MPI_Finalize();
}
EOF
mpicxx -O3 -fopenmp /tmp/test_hybrid.cpp -o /tmp/test_hybrid
OMP_NUM_THREADS=4 mpirun -n 4 /tmp/test_hybrid
```

### Step 0.2 — Create project directory

```bash
mkdir -p ~/Documents/PDC_D_ITZ16/{src/include,graphs/snap,scripts,tests,report,slides}
cd ~/Documents/PDC_D_ITZ16
git init
echo "*.o *.out build/" > .gitignore
```

### Step 0.3 — Download SNAP datasets

```bash
cd graphs/snap
# roadNet-CA (~30 MB)
wget https://snap.stanford.edu/data/roadNet-CA.txt.gz
# roadNet-PA (~12 MB)
wget https://snap.stanford.edu/data/roadNet-PA.txt.gz
# com-Amazon (~10 MB)
wget https://snap.stanford.edu/data/com-amazon.ungraph.txt.gz
gunzip *.gz
```

> [!NOTE]
> If SNAP is not reachable, the road networks can be generated synthetically for testing. Kronecker graphs are generated locally by our R-MAT generator.

---

## 📦 Phase 1 — Sequential Baseline (Nov 24–25)
**Owner: Irtaza Kazmi | Zeeshan validates**

### What to implement: `seq_bfs.cpp`

This is your **correctness oracle**. All parallel variants must produce BFS trees that pass against this.

#### 1.1 — CSR Graph Representation

```cpp
struct CSRGraph {
    int n_vertices;
    long long n_edges;
    std::vector<int> row_ptr;    // size n+1
    std::vector<int> col_idx;    // size 2*m (undirected, stored both ways)
    
    void load_from_edgelist(const std::vector<std::pair<int,int>>& edges);
    void load_snap(const std::string& filename);
};
```

#### 1.2 — Sequential Top-Down BFS

```cpp
std::vector<int> seq_bfs_top_down(const CSRGraph& g, int source);
// Returns parent array: parent[v] = u means u discovered v
// parent[source] = source; parent[unreachable] = -1
```

#### 1.3 — Sequential Hybrid BFS (Beamer-style)

```cpp
// Switch threshold: if |frontier| > alpha * |undiscovered| / beta => bottom-up
// Standard values: alpha=15, beta=18 (Beamer 2013)
std::vector<int> seq_hybrid_bfs(const CSRGraph& g, int source, 
                                 int alpha=15, int beta=18);
```

#### 1.4 — R-MAT Kronecker Generator

```cpp
// R-MAT parameters: A=0.57, B=0.19, C=0.19, D=0.05
// |V| = 2^scale, |E| = edgefactor * |V| (default edgefactor=16)
CSRGraph generate_rmat(int scale, int edgefactor=16, uint64_t seed=42);
```

#### 1.5 — G_toy test graph (hand-verifiable)

```
12 vertices, 18 undirected edges:
(0,1),(0,2),(0,3),(0,4),(1,2),(1,5),(2,3),(2,5),(2,6),
(3,4),(3,6),(4,7),(5,6),(5,8),(6,7),(6,8),(7,8),(9,10)
Vertex 11 = isolated (zero-degree)
```

**Expected BFS levels from root=0:**
- Level 0: {0}
- Level 1: {1,2,3,4}
- Level 2: {5,6,7}
- Level 3: {8}
- Unreachable: {9,10,11}

#### 1.6 — Graph500 5-Rule Validator

```cpp
bool validate_bfs_tree(const CSRGraph& g, 
                        const std::vector<int>& parent,
                        int source);
// Rule 1: parent[source] == source
// Rule 2: Every tree edge (parent[v],v) exists in graph
// Rule 3: BFS level diff of tree edges == exactly 1
// Rule 4: Every graph edge (u,v): |level[u]-level[v]| <= 1 or both unreachable
// Rule 5: BFS tree spans entire reachable component
```

**Deliverable check:**
```bash
# Should print PASS for all roots 0,2,8
./seq_bfs --graph g_toy --validate --roots 0,2,8
```

---

## 📦 Phase 2 — 2-D Distributed Standard CSR (Nov 25–26)
**Owner: Irtaza Kazmi | Zeeshan reviews MPI**

### What to implement: `p16_csr_mpi.cpp`

This establishes the **MPI communication skeleton** and 2-D partitioning before Bitmap-CSR adds complexity.

#### 2.1 — 2-D Block-Cyclic Partitioning

```
Processor grid: R × C (rows × cols) of MPI ranks
Rank P(i,j) = i*C + j
Vertex v owned by row-communicator: row_rank = v / (n/R)
Vertex v owned by col-communicator: col_rank = v / (n/C)

For adjacency matrix A[u][v]:
  Row block owner: P(u/block_r, *)
  Col block owner: P(*, v/block_c)
  Edge (u,v) stored at rank P(u/block_r, v/block_c)
```

```cpp
struct Grid2D {
    int R, C;              // grid dimensions
    int rank, row, col;    // this rank's position
    MPI_Comm row_comm;     // communicator along row
    MPI_Comm col_comm;     // communicator along column
    MPI_Comm world;
    
    int owner_row(int v);  // which row rank owns vertex v
    int owner_col(int v);  // which col rank owns vertex v
    int global_to_local(int v);
};
```

#### 2.2 — Distributed BFS Loop (1-D first, then extend to 2-D)

```
Each level:
  1. TOP-DOWN: Rank P(i,j) scans its local edge submatrix
     For each frontier vertex u in my rows: 
       send neighbor v to its owner rank P(owner_row(v), owner_col(v))
  2. AlltoAllv to exchange newly discovered vertices
  3. BOTTOM-UP: Rank scans its unvisited local vertices,
     checks if any frontier neighbor exists via Allgather of frontier bitmap
  4. Global termination check: MPI_Allreduce(|next_frontier| == 0)
```

#### 2.3 — MPI Grid test

```bash
mpirun -n 4 ./p16_csr_mpi --graph g_toy --grid 2x2 --validate
mpirun -n 4 ./p16_csr_mpi --graph kronecker_s16 --grid 2x2 --validate
mpirun -n 16 ./p16_csr_mpi --graph kronecker_s18 --grid 4x4 --validate
```

---

## 📦 Phase 3 — Paper 16 Core Baseline (Nov 27–29)
**Owner: Zeeshan Sajid (Bitmap-CSR, reordering) + Taha (OpenMP, Alltoallv)**

### What to implement: `p16_base_mpi.cpp`

This is the faithful Paper 16 implementation. Each of the 5 techniques below maps to a section of the paper.

#### 3.1 — Bitmap-CSR Format (Paper 16 §4.1)

```cpp
struct BitmapCSR {
    int n_local_rows;         // V/R local rows
    int n_local_cols;         // V/C local cols  
    
    // Bitmap: 1 bit per row, tells if row has any edges
    std::vector<uint64_t> row_bitmap;      // V'C/64 words
    std::vector<uint64_t> word_prefix_sum; // prefix popcount offsets
    
    // Sparse row-starts (only for non-empty rows)
    std::vector<int> row_starts_sparse;    // V'p entries (p = density)
    std::vector<int> col_indices;          // actual edge destinations
    
    // O(1) edge lookup via popcount
    std::pair<int,int> get_row_range(int local_row) const {
        int word = local_row / 64;
        int bit  = local_row % 64;
        if (!((row_bitmap[word] >> bit) & 1)) return {0, 0}; // empty row
        uint64_t mask = (1ULL << bit) - 1;
        int sparse_idx = word_prefix_sum[word] + __builtin_popcountll(row_bitmap[word] & mask);
        return {row_starts_sparse[sparse_idx], row_starts_sparse[sparse_idx+1]};
    }
    
    // Density gate: use Bitmap-CSR only if density < threshold
    static constexpr double BCSR_THRESHOLD = 1.0 - 1.0/64; // 98.4375%
    static bool should_use_bcsr(double local_density) {
        return local_density < BCSR_THRESHOLD;
    }
};
```

**Memory savings expected (4×4 grid, Scale 20):**
- Standard CSR row-starts: ~10.21 MiB/rank
- Bitmap-CSR row-starts: ~9.13 MiB/rank (≈10.6% savings)

#### 3.2 — Per-Node Degree-Based Vertex Reordering (Paper 16 §4.2)

```cpp
// Sort locally-owned vertices by descending degree
// Store original ID mappings for final BFS tree output
struct ReorderInfo {
    std::vector<int> new_to_orig;  // SRC(Orig): reordered_id → original_id
    std::vector<int> orig_to_new;  // inverse mapping
    std::vector<int> dst_orig;     // DST(Orig): for writing parent array
    
    void reorder_by_degree(CSRGraph& local_graph);
};
// Note: zero-degree (isolated) vertices are stripped and recorded separately
```

#### 3.3 — Batched MPI_Alltoallv Parent Updates (Paper 16 §4.3)

```cpp
// In bottom-up: instead of O(C) point-to-point sendrecv calls,
// batch ALL parent update messages into ONE MPI_Alltoallv per BFS level

void exchange_parent_updates_alltoallv(
    const std::vector<std::vector<int>>& send_parents, // indexed by dest rank
    std::vector<int>& recv_parents,
    MPI_Comm col_comm
);
```

#### 3.4 — Blocking Ring Rotation for Completed Bitmap (Paper 16 §4.4)

```cpp
// Rotate "completed" bitmap along column communicator
// Each step: rank P(i,j) sends to P(i, (j+1)%C), receives from P(i, (j-1+C)%C)
// Total C steps per BFS level

void rotate_completed_bitmap_blocking(
    std::vector<uint64_t>& bitmap_buf,
    int step,
    MPI_Comm col_comm
);
```

#### 3.5 — OpenMP Hybrid Edge-Range Top-Down Load Balancer (Paper 16 §4.5)

```cpp
// Sort local edge list by destination owner rank k ∈ P(i, :)
// Locate per-owner slices via binary search (edge_range)
// Parallelize buffer writes across destination ranks

#pragma omp parallel for schedule(dynamic, THRESHOLD)
for (int k = 0; k < C; k++) {
    auto [lo, hi] = edge_range[k];
    for (int e = lo; e < hi; e++) {
        int v = col_indices[e];
        // write v into send_buffer[k] (thread-safe per-k ownership)
    }
}
```

**Compile flags for Baseline 1b:**
```makefile
CXXFLAGS = -O3 -march=native -mavx2 -fopenmp -std=c++17
LDFLAGS  = -fopenmp
```

**Validation run:**
```bash
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_base_mpi \
  --graph kronecker_s18 --grid 2x2 --validate --roots 64
```

---

## 📦 Phase 4 — Three CS-3006 Extensions (Nov 30 – Dec 1)
**Owner: All three members**

### Extension 1: Portable Non-Blocking MPI-3 Ring Pipeline (Irtaza)
**Flag: `--nonblocking`**

**Problem:** Paper 16's `MPI_Sendrecv` is blocking and hardware-coupled to K-Computer's Tofu rDMA.

**Solution:** Double-buffered non-blocking ring with `MPI_Irecv`/`MPI_Isend`.

```cpp
// Split "completed" bitmap into k={2,4} sub-blocks per column rotation
// Use dual ping-pong buffers: buf_curr (computing) and buf_next (transferring)

void rotate_completed_nonblocking(
    std::vector<uint64_t> buf[2],  // ping-pong pair
    int step, int k_subdivisions,
    MPI_Comm col_comm,
    MPI_Request reqs[2]
) {
    int active = step % 2;
    int passive = 1 - active;
    
    // Post receive BEFORE send (prevents ring deadlock)
    MPI_Irecv(buf[passive].data(), ..., left_neighbor,  tag, col_comm, &reqs[0]);
    MPI_Isend(buf[active].data(),  ..., right_neighbor, tag, col_comm, &reqs[1]);
    
    // OpenMP workers scan local Bitmap-CSR rows of sub-block `step`
    #pragma omp parallel for
    for (int row = sub_block_start; row < sub_block_end; row++) {
        // bottom-up candidate filtering on buf[active]
    }
    
    MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
    // swap: buf[passive] is now the freshly received block
}
```

**Key correctness rules:**
- Always `MPI_Irecv` before `MPI_Isend`
- Use `MPI_THREAD_FUNNELED` (only master thread calls MPI)
- Use distinct tags per sub-step to avoid message matching errors
- Double-buffering ensures compute and transfer never share buffers

### Extension 2: AVX2 256-bit SIMD Bitmap Filtering (Zeeshan)
**Flag: `--simd`**

**Problem:** Paper 16 scans bitmap with scalar 64-bit words. 256-bit AVX2 registers are idle.

**Solution:** Process 256 vertices at once (4 × 64-bit words) using AVX2.

```cpp
#ifdef __AVX2__
#include <immintrin.h>

// Kernel A: 256-Vertex Super-Block Early Skip
// Load 4 consecutive 64-bit words of completed[] and row_bitmap[]
// Compute: active_candidates = ~completed & row_present
// If all zero, skip entire 256-vertex block in ONE branch

inline bool avx2_block_has_candidates(
    const uint64_t* completed,   // aligned_alloc(32, ...)
    const uint64_t* row_bitmap,
    int word_offset              // must be 4-aligned
) {
    __m256i comp = _mm256_load_si256((__m256i*)(completed + word_offset));
    __m256i bmap = _mm256_load_si256((__m256i*)(row_bitmap + word_offset));
    __m256i cand = _mm256_andnot_si256(comp, bmap);  // ~comp & bmap
    return !_mm256_testz_si256(cand, cand);           // any non-zero?
}

// Kernel B: 8-Wide Vectorized Frontier Probe
// Load 8 contiguous 32-bit neighbor IDs, compute their word/bit positions,
// gather 8 frontier bitmap words simultaneously, test for any hit

inline bool avx2_frontier_probe(
    const int* neighbors,       // 8 neighbor IDs
    const uint64_t* frontier,   // frontier bitmap
    int n_neighbors
) {
    __m256i ids   = _mm256_loadu_si256((__m256i*)neighbors);
    __m256i words = _mm256_srli_epi32(ids, 6);         // id / 64
    __m256i bits  = _mm256_sllv_epi32(_mm256_set1_epi32(1),
                                       _mm256_and_si256(ids, _mm256_set1_epi32(63))); // 1 << (id%64)
    __m256i fetched = _mm256_i32gather_epi32((int*)frontier, words, 4);
    __m256i hit     = _mm256_and_si256(fetched, bits);
    return !_mm256_testz_si256(hit, hit);
}

#else
// Scalar fallback — identical logic, just 64-bit at a time
inline bool scalar_block_has_candidates(const uint64_t* completed,
                                         const uint64_t* row_bitmap,
                                         int word_offset) {
    return (~completed[word_offset] & row_bitmap[word_offset]) != 0;
}
#endif
```

**Memory alignment requirement:**
```cpp
// All bitmap arrays MUST be 32-byte aligned for AVX2 load
uint64_t* completed = (uint64_t*)aligned_alloc(32, n_words * 8);
uint64_t* frontier  = (uint64_t*)aligned_alloc(32, n_words * 8);
```

**Expected benefit:** 4× fewer bitmap filter instructions (3 vector ops vs 12 scalar ops per 256 vertices).

### Extension 3: Online Topology-Adaptive Direction Controller + Density Gate (Taha)
**Flags: `--adaptive`, `--density-gate`**

**Problem:** Static Beamer thresholds (α=15, β=18) assume small-world graphs. On road networks (diameter 849), this triggers wasteful bottom-up scans.

**Solution:** Online controller piggybacking on the existing termination `MPI_Allreduce`.

```cpp
struct AdaptiveController {
    int prev_frontier_size = 0;
    bool locked_top_down = false;
    
    // Called at end of each BFS level k (piggybacks on termination Allreduce)
    bool should_use_bottom_up(
        int frontier_size,
        int undiscovered_size,
        int total_non_isolated,
        double growth_ratio    // |F_k| / |F_{k-1}|
    ) {
        if (locked_top_down) return false;
        
        double active_fraction = (double)frontier_size / total_non_isolated;
        bool bottom_up_condition = (active_fraction > ALPHA_ADAPTIVE)
                                 && (frontier_size > BETA_ADAPTIVE * undiscovered_size / total_non_isolated);
        bool growth_guard = (growth_ratio > 1.5) || (active_fraction > 0.1);
        
        if (!bottom_up_condition || !growth_guard) {
            locked_top_down = true;  // Lock into top-down for road networks
            return false;
        }
        return true;
    }
};

// Density-Gated Storage Selector (run once during graph construction)
bool use_bitmap_csr(int local_nonzero_rows, int local_total_rows) {
    double density = (double)local_nonzero_rows / local_total_rows;
    // Use Bitmap-CSR only if density < 96.875% (8-byte row-starts)
    return density < (1.0 - 1.0/64.0);
}
```

---

## 📦 Phase 5 — Experiments & Report (Dec 2–3)
**Owner: All members**

### 5.1 — Benchmark Suite

| Dataset | Type | \|V\| | \|E\| | Expected Mode |
|---|---|---|---|---|
| Kronecker S16 | Scale-free | 65K | 1M | Hybrid |
| Kronecker S18 | Scale-free | 262K | 4.2M | Hybrid |
| Kronecker S20 | Scale-free | 1M | 16.8M | Hybrid |
| com-Amazon | Co-purchase | 335K | 926K | Mild Hybrid |
| web-Google | Web graph | 876K | 4.3M | Hybrid |
| com-LiveJournal | Dense social | 4M | 34.7M | Hybrid+Gate |
| roadNet-PA | Road network | 1.1M | 1.5M | Top-Down Lock |
| roadNet-CA | Road network | 2M | 2.8M | Top-Down Lock |

### 5.2 — Scaling Experiments

```bash
# Strong scaling: fix graph=S20, vary MPI grid
for grid in "1x1" "1x2" "2x2" "2x4" "4x4"; do
    R=$(echo $grid | cut -dx -f1)
    C=$(echo $grid | cut -dx -f2)
    NP=$((R*C))
    OMP_NUM_THREADS=4 mpirun -n $NP ./p16_opt_hybrid \
        --graph kronecker_s20 --grid ${R}x${C} \
        --nonblocking --simd --adaptive \
        --roots 64 --output results/strong_s20_${grid}.csv
done

# Ablation: test each extension independently
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid --graph kronecker_s20 --grid 2x2 --roots 64  # all off
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid --graph kronecker_s20 --grid 2x2 --nonblocking --roots 64
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid --graph kronecker_s20 --grid 2x2 --simd --roots 64
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid --graph kronecker_s20 --grid 2x2 --adaptive --roots 64
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid --graph kronecker_s20 --grid 2x2 --nonblocking --simd --adaptive --roots 64
```

### 5.3 — Metrics to Collect

For each run, record:
- **Kernel 2 BFS time** (isolated between `MPI_Barrier` + `MPI_Wtime()`)
- **TEPS** = `2 * |E_visited| / time` (Harmonic Mean over 64 roots)
- **Speedup** S(P) = T_serial / T_parallel(P)
- **Efficiency** E(P) = S(P) / P
- **Phase breakdown**: compute time vs MPI communication time vs OpenMP barrier time
- **Per-rank memory** (Bitmap-CSR vs Standard CSR)

### 5.4 — Results Table Template

```
Variant          | Graph      | Grid | TEPS    | Speedup | Efficiency | Mem/Rank
seq_bfs          | S20        | 1×1  | baseline|   1.0×  |    100%    | X MiB
p16_csr_mpi      | S20        | 2×2  | ...     |   ...   |    ...     | ...
p16_base_mpi     | S20        | 2×2  | ...     |   ...   |    ...     | ...
p16_opt (all)    | S20        | 2×2  | ...     |   ...   |    ...     | ...
p16_opt (all)    | S20        | 4×4  | ...     |   ...   |    ...     | ...
p16_opt (all)    | roadNet-CA | 2×2  | ...     |   ...   |    ...     | ...
```

---

## 📦 Phase 6 — Final Packaging (Dec 4)

### README.md Requirements

```markdown
## Dependencies
- GCC ≥ 11 with C++17, AVX2, OpenMP
- MPICH 4+ or OpenMPI 4+

## Compilation
make all         # builds all 4 executables
make clean

## Execution
# Sequential baseline
./seq_bfs --graph graphs/kronecker_s20.el --validate

# Distributed baseline (4 MPI ranks, 7 OMP threads each = 28 cores)
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_base_mpi --graph graphs/kronecker_s20.el --grid 2x2 --validate

# Optimized engine (all extensions)
OMP_NUM_THREADS=7 mpirun -n 4 ./p16_opt_hybrid \
  --graph graphs/kronecker_s20.el --grid 2x2 \
  --nonblocking --simd --adaptive --density-gate \
  --roots 64

## Input Format
Edge list: one edge per line "u v" (0-indexed, undirected)

## Expected Output
[BFS] Root=42 | Time=0.123s | TEPS=1.23e+08 | VALID=PASS
```

### ZIP structure
```
PDC_D_ITZ16.zip
└── PDC_D_ITZ16/
    ├── src/
    ├── graphs/
    ├── scripts/
    ├── tests/
    ├── report/report.pdf
    ├── slides/final_slides.pptx
    ├── Makefile
    └── README.md
```

---

## 📅 Execution Timeline (Remaining Days)

```mermaid
flowchart LR
    A["Nov 24-25\nPhase 1\nseq_bfs\nR-MAT gen\nG_toy validator"] --> B["Nov 25-26\nPhase 2\np16_csr_mpi\n2-D MPI skeleton"]
    B --> C["Nov 27-29\nPhase 3\np16_base_mpi\nBitmap-CSR\nReorder\nAlltoallv\nOpenMP"]
    C --> D["Nov 30 - Dec 1\nPhase 4\np16_opt_hybrid\nNon-blocking MPI\nAVX2 SIMD\nAdaptive control"]
    D --> E["Dec 2-3\nPhase 5\nExperiments\nPlots\nReport\nSlides"]
    E --> F["Dec 4\nPhase 6\nFinal ZIP\nSubmission"]
```

---

## ⚙️ Makefile

```makefile
CXX     = mpicxx
CXXFLAGS = -std=c++17 -O3 -march=native -mavx2 -fopenmp -Isrc/include
LDFLAGS  = -fopenmp

TARGETS = seq_bfs p16_csr_mpi p16_base_mpi p16_opt_hybrid

all: $(TARGETS)

seq_bfs: src/seq_bfs.cpp
	g++ $(CXXFLAGS) -o $@ $<

p16_csr_mpi: src/p16_csr_mpi.cpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

p16_base_mpi: src/p16_base_mpi.cpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

p16_opt_hybrid: src/p16_opt_hybrid.cpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS) *.o
```

---

## ⚠️ Critical Technical Pitfalls to Avoid

> [!CAUTION]
> **Ring Deadlock**: Always post `MPI_Irecv` BEFORE `MPI_Isend`. Never swap this order.

> [!CAUTION]
> **AVX2 misalignment crash**: All bitmap arrays must be `aligned_alloc(32, ...)`. Using `new` or `malloc` will cause segfault on `_mm256_load_si256`.

> [!WARNING]
> **Thread safety**: Only the master (rank 0 thread 0) may call MPI under `MPI_THREAD_FUNNELED`. OpenMP workers must NOT call any MPI functions.

> [!WARNING]
> **Index space consistency**: When degree-reordering, all frontier bitmaps, completed arrays, and parent arrays must use the **reordered** IDs internally. Only translate back to original IDs at output time using SRC(Orig)/DST(Orig) arrays.

> [!NOTE]
> **Oversubscription**: For 4×4 = 16 MPI ranks on 28 logical cores, set `OMP_NUM_THREADS=1` or `OMP_NUM_THREADS=2` during performance runs. Use `--oversubscribe` only for correctness tests.

> [!TIP]
> **com-LiveJournal density gate**: This graph's local submatrix density on a 4×4 grid will be ~98.7% — above the Bitmap-CSR threshold. The density gate should automatically fall back to Standard CSR. Test that this switch fires correctly.

---

## 🧩 Team Division Summary

| Member | Phase Ownership | Testing Role |
|---|---|---|
| **Irtaza Kazmi** | Phase 1 (seq_bfs, R-MAT, graph loader, 2-D partitioner, MPI comms, Ext.1 Non-blocking MPI) | MPI correctness validation across all grid sizes |
| **Zeeshan Sajid** | Standard CSR vs Bitmap-CSR, density gate, degree reordering, Ext.2 AVX2 SIMD | Per-rank memory audits; SIMD vs scalar microbenchmarks |
| **Taha Yousuf** | OpenMP edge-range load balancer, Ext.3 Adaptive direction controller, Graph500 5-rule validator, all benchmark scripts | Ablation plots, speedup/efficiency tables, README + ZIP |
