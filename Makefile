# =============================================================================
# Makefile — 2-D hybrid MPI + OpenMP direction-optimizing BFS (Paper 16)
# CS-3006 PDC Project | Section D | ITZ16_D_16
#
#   make            build the four executables
#   make help       list every target
# =============================================================================

CXX        ?= mpicxx
CXXSEQ     ?= g++
ARCH_FLAGS ?= -march=native
EXTRA_FLAGS ?=
CXXFLAGS    = -std=c++17 -O3 $(ARCH_FLAGS) -fopenmp -Isrc/include \
              -Wall -Wextra -Wpedantic $(EXTRA_FLAGS)
LDFLAGS     = -fopenmp
# mpicxx may be a plain g++ wrapper: make sure CXX is the MPI one
ifeq ($(origin CXX),default)
CXX = mpicxx
endif

TARGETS = seq_bfs p16_csr_mpi p16_base_mpi p16_opt_hybrid

COMMON_HDRS = src/include/graph2d.hpp src/include/avx2_bitmap.hpp \
              src/include/graph500_validator.hpp
ENGINE_HDRS = $(COMMON_HDRS) src/include/driver.hpp src/include/bfs2d.hpp \
              src/include/dist_common.hpp src/include/bitmap_csr.hpp

.PHONY: all help toy test test-full test-mini validate validate-snap \
        bench profile demo demo-quick plots report clean distclean

all: $(TARGETS)

help:
	@echo "Build"
	@echo "  make                 build seq_bfs, p16_csr_mpi, p16_base_mpi, p16_opt_hybrid"
	@echo "  make ARCH_FLAGS=-march=x86-64   build the scalar (no AVX2) fallback"
	@echo "Correctness"
	@echo "  make toy             hand-checked 12-vertex G_toy levels"
	@echo "  make test            quick matrix (3 grids x 12 variants x 4 graphs)"
	@echo "  make test-full       full matrix (8 grids, incl. non-square)"
	@echo "  make validate        large graphs (scale 20/22), thread + grid sweeps"
	@echo "  make validate-snap   every SNAP graph in data/snap/"
	@echo "Experiments"
	@echo "  make bench           benchmark suite E1-E10 -> results/final/E*.csv"
	@echo "  make demo            live demo, steps 0-8 with pauses (make demo STEPS=\"2 3\")"
	@echo "  make demo-quick      demo steps 0-5 only (about 2 min of running)"
	@echo "  make profile         perf hotspots + STREAM + Roofline -> results/final/profile/"
	@echo "  make plots           figures -> report/fig/"
	@echo "  make report          report/report.pdf from report/report.md"
	@echo "  make clean           remove binaries"

seq_bfs: src/seq_bfs.cpp $(COMMON_HDRS)
	$(CXXSEQ) $(CXXFLAGS) -o $@ src/seq_bfs.cpp

p16_csr_mpi: src/p16_csr_mpi.cpp $(COMMON_HDRS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ src/p16_csr_mpi.cpp

p16_base_mpi: src/p16_base_mpi.cpp $(ENGINE_HDRS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ src/p16_base_mpi.cpp

p16_opt_hybrid: src/p16_opt_hybrid.cpp $(ENGINE_HDRS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ src/p16_opt_hybrid.cpp

toy: seq_bfs
	./seq_bfs --mode toy --verbose

test: all
	bash tests/run_tests.sh quick

test-full: all
	bash tests/run_tests.sh

test-mini: all
	OMP_NUM_THREADS=2 mpirun -n 4 ./p16_base_mpi   --grid 2x2 --scale 16 --roots 4 --verbose
	OMP_NUM_THREADS=2 mpirun -n 4 ./p16_opt_hybrid --grid 2x2 --scale 16 --roots 4 --all --verbose

validate: all
	bash tests/validate_large.sh

validate-snap: all
	bash tests/validate_snap.sh

bench: all
	bash scripts/bench.sh

demo:
	bash scripts/demo.sh $(STEPS)

demo-quick:
	bash scripts/demo.sh 0 1 2 3 4 5

profile: all
	bash scripts/profile.sh

plots:
	python3 scripts/make_plots.py

report:
	python3 scripts/md2pdf.py report/report.md report/report.pdf

clean:
	rm -f $(TARGETS) *.o

distclean: clean
	rm -f data/test/road_*.txt
