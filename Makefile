# =============================================================================
# Makefile — PDC Final Project: 2-D Hybrid BFS
# CS-3006 | Section D | ITZ16_D_16
# =============================================================================

CXX      = mpicxx
CXXSEQ   = g++
CXXFLAGS = -std=c++17 -O3 -march=native -mavx2 -fopenmp -Isrc/include \
           -Wall -Wextra -Wpedantic
LDFLAGS  = -fopenmp

TARGETS = seq_bfs p16_csr_mpi p16_base_mpi p16_opt_hybrid

.PHONY: all clean test bench toy

all: $(TARGETS)

## ---- Sequential baseline (no MPI needed) ---
seq_bfs: src/seq_bfs.cpp src/include/graph2d.hpp \
         src/include/graph500_validator.hpp src/include/avx2_bitmap.hpp
	$(CXXSEQ) $(CXXFLAGS) -o $@ src/seq_bfs.cpp
	@echo "Built: seq_bfs"

## ---- Baseline 1a: 2-D standard CSR + MPI ----
p16_csr_mpi: src/p16_csr_mpi.cpp src/include/graph2d.hpp \
             src/include/avx2_bitmap.hpp src/include/graph500_validator.hpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ src/p16_csr_mpi.cpp
	@echo "Built: p16_csr_mpi"

## ---- Baseline 1b: Paper 16 core (Bitmap-CSR, reorder, Alltoallv, OpenMP) ----
p16_base_mpi: src/p16_base_mpi.cpp src/include/graph2d.hpp \
              src/include/bitmap_csr.hpp src/include/avx2_bitmap.hpp \
              src/include/graph500_validator.hpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ src/p16_base_mpi.cpp
	@echo "Built: p16_base_mpi"

## ---- Proposed optimized engine (3 CS-3006 extensions) ----
p16_opt_hybrid: src/p16_opt_hybrid.cpp src/include/graph2d.hpp \
                src/include/bitmap_csr.hpp src/include/avx2_bitmap.hpp \
                src/include/graph500_validator.hpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ src/p16_opt_hybrid.cpp
	@echo "Built: p16_opt_hybrid"

## ---- Quick tests ----
toy: seq_bfs
	@echo "=== G_toy Sequential Test ==="
	./seq_bfs --mode toy --verbose

test: all
	@echo "=== MPI 2x2 G_toy functional test ==="
	OMP_NUM_THREADS=2 mpirun --oversubscribe -n 4 ./p16_csr_mpi \
	    --grid 2x2 --scale 16 --roots 4 --verbose
	@echo ""
	OMP_NUM_THREADS=2 mpirun --oversubscribe -n 4 ./p16_base_mpi \
	    --grid 2x2 --scale 16 --roots 4 --verbose
	@echo ""
	OMP_NUM_THREADS=2 mpirun --oversubscribe -n 4 ./p16_opt_hybrid \
	    --grid 2x2 --scale 16 --roots 4 --all --verbose

## ---- Benchmark suite ----
bench: all
	@echo "=== Full Benchmark Suite ==="
	bash scripts/run_all.sh

clean:
	rm -f $(TARGETS) *.o
	@echo "Cleaned."

