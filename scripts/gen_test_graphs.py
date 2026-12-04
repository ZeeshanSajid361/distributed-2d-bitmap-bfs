#!/usr/bin/env python3
"""Generate deterministic synthetic test graphs (no download needed).

road_like.txt : 2-D lattice (W x H) with ~8 % of edges randomly deleted and a
                few diagonal shortcuts -> high diameter, avg degree ~3.6, like
                SNAP roadNet-*. |V| is NOT a power of two / multiple of 256,
                which exercises the partial last row block.
multi_comp.txt: 5 disconnected random components + isolated vertices, for
                checking unreachable handling (parent = -1).
Usage: python3 scripts/gen_test_graphs.py [W] [H] [road_file_name]
"""
import random, sys, os
W = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
H = int(sys.argv[2]) if len(sys.argv) > 2 else 997
ROAD = sys.argv[3] if len(sys.argv) > 3 else "road_like.txt"
out = os.path.join(os.path.dirname(__file__), "..", "data", "test")
os.makedirs(out, exist_ok=True)
rnd = random.Random(7)

with open(os.path.join(out, ROAD), "w") as f:
    f.write(f"# road-like lattice {W}x{H}, seed 7\n# vertices {W*H}\n")
    for y in range(H):
        for x in range(W):
            v = y * W + x
            if x + 1 < W and rnd.random() > 0.08: f.write(f"{v} {v+1}\n")
            if y + 1 < H and rnd.random() > 0.08: f.write(f"{v} {v+W}\n")
            if x + 1 < W and y + 1 < H and rnd.random() < 0.01: f.write(f"{v} {v+W+1}\n")

with open(os.path.join(out, "multi_comp.txt"), "w") as f:
    n_comp, size = 5, 2000
    N = n_comp * size + 37               # 37 trailing isolated vertices
    f.write(f"# 5 random components of {size} vertices + 37 isolated\n# vertices {N}\n")
    for c in range(n_comp):
        base = c * size
        for i in range(1, size):          # random spanning tree keeps it connected
            f.write(f"{base+i} {base+rnd.randrange(i)}\n")
        for _ in range(size * 3):
            f.write(f"{base+rnd.randrange(size)} {base+rnd.randrange(size)}\n")
print("wrote", out)
