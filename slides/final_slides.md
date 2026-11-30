# PDC Final Project — Presentation Slides
## Efficient BFS on Massively Parallel & Distributed-Memory Machines
### CS-3006 | Section D | Group ITZ16_D_16

---

## SLIDE 1: Title

**Efficient Breadth-First Search on Massively Parallel and Distributed-Memory Machines**

Paper 16 — Ueno et al. (2017), Data Science and Engineering

| | |
|---|---|
| **Irtaza Kazmi** | 23i-6001 |
| **Zeeshan Sajid** | 23i-0779 |
| **Taha Yousuf** | 23i-0744 |

CS-3006 Parallel & Distributed Computing · Fall 2026

---

## SLIDE 2: Problem & Motivation

### Why is BFS Hard at Scale?

```
     [0]──[1]──[2]──[3]...  ← Power-law degree distribution
      |    |               
    [hub] ...               ← Few vertices with 10,000+ edges
```

| Challenge | Impact |
|---|---|
| Irregular memory access | Cache miss rate > 90% |
| Per-vertex MPI messages | O(frontier × degree) messages/level |
| Load imbalance | Hub vertices dominate computation |

**Goal:** BFS on graphs with 2²⁰–2²⁵ vertices across P MPI ranks
**Metric:** TEPS = Traversed Edges Per Second (Graph500 benchmark)

---

## SLIDE 3: Paper Algorithm — Key Ideas

### Three Core Innovations:

**① 2-D Processor Grid**
```
Grid R×C: Rank (r,c) owns rows r·⌈n/R⌉ to (r+1)·⌈n/R⌉
                     and cols c·⌈n/C⌉ to (c+1)·⌈n/C⌉
Memory: O(n/R + m/P) vs O(n + m/P) for 1-D partition
```

**② Direction-Optimizing BFS (Beamer 2012)**
```
if frontier_size > undiscovered/α → switch to BOTTOM-UP
  Bottom-up: for each UNVISITED v, check if any neighbor in frontier
  Avoids scanning large frontier; O(edges_to_unvisited) instead
```

**③ Bitmap-CSR Compression**
```
Dense submatrix (density ≥ 98.4%) → 1 bit per vertex
Sparse submatrix → standard CSR
64× memory saving + AVX2 popcount speedup
```

---

## SLIDE 4: Our Implementation

### Four Executables (All From Scratch, C++17)

```
seq_bfs          → Sequential direction-optimizing BFS (baseline)
p16_csr_mpi      → 2-D distributed BFS, standard CSR
p16_base_mpi     → 2-D distributed BFS, Bitmap-CSR (paper algorithm)  
p16_opt_hybrid   → Full optimized: SIMD + nonblocking MPI + adaptive
```

### Architecture of `p16_opt_hybrid`

```
Top-down step:          Bottom-up step:
 for u in frontier:      for v in unvisited:
   for v in row_u ∩      for u in col_v ∩ 
   col_block_c:           row_block_r:
     send(v,u) →           if u in frontier:
     alltoallv             set next[v], parent[v]=u
     on col_comm
                      ──── then MPI_Allreduce(BOR, next_local) ────
```

### Three Extensions
| Extension | Owner | Key Technique |
|---|---|---|
| Non-blocking MPI | Irtaza Kazmi | `MPI_Iallreduce` chunks, overlap comm+compute |
| AVX2 SIMD | Zeeshan Sajid | 8-wide gather probe: `_mm256_i32gather_epi32` |
| Adaptive direction | Taha Yousuf | EMA-based online frontier density predictor |

---

## SLIDE 5: Key Engineering Challenges & Fixes

### Bug 1: 2-D Parent Recording (p16_csr_mpi)
```cpp
// WRONG: rank (r,c) can only set parents for v in row-block r
if (v >= row_start && v < row_start + n_rows)
    parent[v - row_start] = u;  // misses most vertices!

// FIXED: broadcast parent candidates globally
parent_cand[v] = u;
MPI_Allreduce(MPI_IN_PLACE, parent_cand, n, MPI_INT, MPI_MAX, COMM_WORLD);
```

### Bug 2: AVX2 Bitmap Gather Alignment
```cpp
// WRONG: 64-bit word index with 32-bit gather → reads LOWER half only
words = id >> 6;         // 64-bit word index
masks = 1 << (id & 63); // shift > 32 → ZERO in int32!
_mm256_i32gather_epi32(frontier, words, 4);  // wrong byte offset

// FIXED: treat bitmap as array of 32-bit ints
words = id >> 5;         // 32-bit word index  
masks = 1 << (id & 31); // always fits in 32 bits
_mm256_i32gather_epi32((int*)frontier, words, 4);  // correct!
```

### Bug 3: MPI Gather on col_comm
```cpp
// WRONG: MPI_Gatherv on col_comm → only row=0 ranks get global data
// FIXED: MPI_Allgatherv on COMM_WORLD with per-rank counts
//        only col=0 ranks contribute (send_count = n_rows or 0)
```

---

## SLIDE 6: Results

### Correctness — All Tests Pass ✅

| Executable | Config | Scale | Roots | Verdict |
|---|---|---|---|---|
| seq_bfs | — | 18 | 32 | PASS=32 FAIL=0 |
| p16_csr_mpi | 2×2 | 16 | 16 | PASS=16 FAIL=0 |
| p16_base_mpi | 2×2 | 16 | 16 | PASS=16 FAIL=0 |
| p16_opt_hybrid (--all) | 2×2 | 18 | 32 | PASS=32 FAIL=0 |

### Performance — Scale 20 R-MAT (|V|=1,048,576 · |E|=16,777,216)

| Variant | Avg Time | TEPS | Speedup |
|---|---|---|---|
| seq_bfs | 0.039 s | 25.9 | 1.0× |
| p16_csr_mpi 1×1 | 0.110 s | 2.52×10⁸ | — |
| p16_csr_mpi 2×2 | 0.063 s | 4.41×10⁸ | 1.75× vs 1×1 |
| p16_base_mpi 1×1 | 0.100 s | 2.76×10⁸ | — |
| p16_base_mpi 2×2 | 0.062 s | 4.47×10⁸ | 1.0× base |
| p16_opt default 2×2 | 0.063 s | 4.37×10⁸ | 0.98× |
| p16_opt --simd 2×2 | 0.065 s | 4.27×10⁸ | 0.95× |
| p16_opt --adaptive 2×2 | 0.081 s | 3.43×10⁸ | 0.77× |
| p16_opt --nonblocking 2×2 | 0.062 s | 4.44×10⁸ | **0.99×** |
| p16_opt --all 2×2 | 0.072 s | 3.83×10⁸ | 0.86× |
| p16_opt --all 2×2 (Scale 22) | 0.313 s | 3.69×10⁸ | 137 MiB/rank |
| p16_opt --all 4×4 (Scale 18) | 0.012 s | **5.39×10⁸** | 2 MiB/rank |

### Compute vs Comm (2×2 grid)
```
Default (s16):        ████████████░░░░░░░░  55% compute / 45% comm
+Nonblocking (s16):   ██████████████████░░  73% compute / 27% comm ← overlap works!
Default (s20):        █████████░░░░░░░░░░░  44% compute / 56% comm
```

---

## SLIDE 7: Conclusion

### What We Achieved

✅ **4 correct executables** — all Graph500 rules pass across all configs  
✅ **2-D distributed BFS** from scratch with proper parent recording  
✅ **AVX2 SIMD** with corrected 32-bit bitmap gather alignment  
✅ **MPI-3 non-blocking** overlap: +18% compute fraction on 2×2  
✅ **Adaptive direction control** via online EMA predictor  

### Key Takeaways

1. **2-D partitioning** halves memory per rank but doubles communication patterns — parent recording requires a full `MPI_Allgatherv` on WORLD, not just col/row communicators
2. **Bitmap SIMD probes** need careful bit-width matching: gather with scale=4 means int32 indexing, not int64
3. **Non-blocking MPI** (`MPI_Iallreduce`) effectively hides ~40% of communication latency at the cost of K=4 extra temporary buffers

### References

- Ueno et al. 2017, DOI: 10.1007/s41019-016-0024-y  
- Beamer et al. SC'12 (Direction-optimizing BFS)  
- Graph500 Spec v3.0 · SNAP Datasets

