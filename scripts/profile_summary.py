#!/usr/bin/env python3
"""Summarise scripts/profile.sh output: BFS-only hardware counters, the MPI-time
split of p16_csr_mpi, and the Roofline points (results/final/profile/roofline.csv).

Roofline in graph units: performance = traversed edges per second (TEPS),
arithmetic intensity = traversed edges per DRAM byte. Bandwidth roof =
STREAM-triad bandwidth x intensity. DRAM bytes = LLC misses x 64 B.
Usage: python3 scripts/profile_summary.py results/final/profile N NP
"""
import csv, re, sys, os

out, N, NP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
P = lambda f: os.path.join(out, f)


def stat(f):
    d = {}
    for row in csv.reader(open(P(f))):
        if len(row) > 3 and re.match(r"^[0-9.]+$", row[0]):
            ev = row[2].rstrip("/").split("/")[-1]           # cpu_core/cycles/ -> cycles
            d[ev] = d.get(ev, 0.0) + float(row[0])           # sum P- and E-core PMUs
    return d


def bfs_only(tag, n):
    a, b = stat(f"stat_{tag}_1.csv"), stat(f"stat_{tag}_{n + 1}.csv")
    return {k: (b[k] - a[k]) / n for k in a}                 # per BFS


def run(tag, n):
    t = open(P(f"run_{tag}_{n + 1}.txt")).read()
    g = lambda k: float(re.search(k + r" *: *([0-9.e+-]+)", t).group(1))
    return g("Median time"), g("Mean time"), g("Harm. TEPS")


bw = {int(m.group(1)): float(m.group(2)) for m in
      re.finditer(r"threads=(\d+) triad=([0-9.]+)", open(P("stream.txt")).read())}
bw1, bwmax = bw[1], max(bw.values())

print(f"STREAM triad: 1 thread {bw1:.1f} GB/s, peak {bwmax:.1f} GB/s")
print("\nBFS-only counters, per BFS (R-MAT, difference of two runs)")
print(f"{'code':24} {'median ms':>9} {'GTEPS':>6} {'IPC':>5} {'LLC miss%':>9} "
      f"{'L1 miss%':>8} {'DRAM MB':>8} {'GB/s':>6} {'instr/edge':>10}")
rows = []
for tag, n, label, thr in [("seq_td", N, "seq top-down", 1), ("seq_hy", N, "seq hybrid", 1),
                           ("base", NP, "p16_base_mpi 1x1x16", 16),
                           ("opt", NP, "p16_opt_hybrid --all 1x1x16", 16)]:
    c, (med, mean, teps) = bfs_only(tag, n), run(tag, n)
    edges = teps * mean                                      # traversed edges per BFS
    dram = c["cache-misses"] * 64
    ai = edges / dram
    gbs = dram / mean / 1e9
    peak = bw1 if thr == 1 else bwmax
    roof = ai * peak * 1e9
    print(f"{label:24} {med*1e3:9.2f} {teps/1e9:6.2f} {c['instructions']/c['cycles']:5.2f} "
          f"{100*c['cache-misses']/c['cache-references']:9.1f} "
          f"{100*c['L1-dcache-load-misses']/c['L1-dcache-loads']:8.1f} {dram/1e6:8.1f} "
          f"{gbs:6.1f} {c['instructions']/edges:10.1f}")
    rows.append([label, thr, f"{teps:.4e}", f"{edges:.4e}", f"{dram:.4e}", f"{ai:.5f}",
                 f"{gbs:.2f}", f"{peak:.1f}", f"{roof:.4e}", f"{100*teps/roof:.1f}"])

with open(P("roofline.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["code", "threads", "teps", "edges_per_bfs", "dram_bytes_per_bfs",
                "ai_edges_per_byte", "achieved_gbs", "roof_gbs", "roof_teps", "pct_of_roof"])
    w.writerows(rows)
print("\nRoofline (edges/byte -> bandwidth roof):")
for r in rows:
    print(f"  {r[0]:28} AI={float(r[5]):.3f} edges/B  roof={float(r[8])/1e9:.2f} GTEPS  "
          f"measured={float(r[2])/1e9:.2f} GTEPS = {r[9]}% of roof")

t = open(P("csr_pmpi.txt")).read()
means = [float(x) for x in re.findall(r"Mean time *: *([0-9.]+)", t)]
pm = re.findall(r"next_bmp\(BOR\)=([0-9.]+) +Allreduce parent_cand\(MAX,n ints\)=([0-9.]+) +"
                r"final gather=([0-9.]+)", t)
roots = int(re.search(r"Roots *: *(\d+)", t).group(1))
print("\np16_csr_mpi 4x4: share of BFS time inside MPI (max over ranks)")
for mean, (bmp, par, gat) in zip(means, pm):
    tot = mean * roots
    bmp, par, gat = float(bmp), float(par), float(gat)
    print(f"  BFS total {tot:.2f} s: Allreduce parent_cand (line 218) {100*par/tot:.0f}%, "
          f"Allreduce next_bmp (line 214) {100*bmp/tot:.0f}%, final gather {100*gat/tot:.0f}%, "
          f"all MPI {100*(bmp+par+gat)/tot:.0f}%")
