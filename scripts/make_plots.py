#!/usr/bin/env python3
"""make_plots.py - figures for the report/slides from results/final/E*.csv.

CS-3006 PDC Project | Section D | ITZ16_D_16
Every figure is drawn from the CSVs written by scripts/bench.sh; a missing CSV
just skips its figure. Output: report/fig/*.png (200 dpi).

Colour follows the ENTITY in every figure (never its rank):
  sequential = grey reference, p16_csr_mpi = aqua, p16_base_mpi = blue,
  p16_opt_hybrid = orange.  Phases: compute / overlapped / exposed / wait.
"""
import csv, os, sys, math
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results", "final")
FIG = os.path.join(ROOT, "report", "fig")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREY, TEXT, TEXT2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
C = {"seq": GREY, "csr": AQUA, "base": BLUE, "opt": ORANGE}
NAME = {"seq": "sequential BFS", "csr": "p16_csr_mpi (naive 2-D)",
        "base": "p16_base_mpi (Paper 16)", "opt": "p16_opt_hybrid --all"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
    "lines.markersize": 5, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(exp):
    p = os.path.join(RES, exp + ".csv")
    if not os.path.exists(p):
        print(f"  skip {exp}: no {p}")
        return None
    rows = []
    with open(p) as f:
        for r in csv.DictReader(f):
            for k in ("median_s", "mean_s", "harm_teps", "comp_ms", "ovl_ms", "comm_ms",
                      "wait_ms", "mem_mib", "index_mib", "csr_index_mib", "orig_mib"):
                try:
                    r[k] = float(r[k])
                except (ValueError, KeyError, TypeError):
                    r[k] = None
            r["threads"] = int(r["threads"])
            rows.append(r)
    return aggregate(rows)


NUM = ("median_s", "mean_s", "harm_teps", "comp_ms", "ovl_ms", "comm_ms", "wait_ms")


def aggregate(rows):
    """Repeated runs of one (variant, graph) -> one row with the MEDIAN of each
    timing field (bench.sh REPS > 1 interleaves the repetitions)."""
    groups, order = {}, []
    for r in rows:
        k = (r["variant"], r["graph"])
        if k not in groups:
            groups[k] = []; order.append(k)
        groups[k].append(r)
    out = []
    for k in order:
        g = groups[k]
        r = dict(g[0]); r["reps"] = len(g)
        for f in NUM:
            v = sorted(x[f] for x in g if x[f] is not None)
            r[f] = v[len(v) // 2] if v else None
        out.append(r)
    return out


def get(rows, variant, graph=None):
    for r in rows:
        if r["variant"] == variant and (graph is None or r["graph"] == graph):
            return r
    return None


def ms(r):
    return 1e3 * r["median_s"] if r and r["median_s"] else None


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("  wrote report/fig/" + name)


def plain_log(ax, ticks, axis="y"):
    """log axis with plain-number ticks (1, 2, 5, 10 ...) instead of 10^k."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    a.set_minor_locator(NullLocator())


def label_end(ax, x, y, text, color=TEXT2, dy=0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points",
                fontsize=7.5, color=color, va="center")


# ---------------------------------------------------------------- E1 threads
def fig_threads():
    rows = load("E1")
    if not rows:
        return
    T = [1, 2, 4, 8, 16]
    seq = ms(get(rows, "seq"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for k in ("base", "opt"):
        y = [ms(get(rows, f"{k}_t{t}")) for t in T]
        a.plot(T, y, "o-", color=C[k], label=NAME[k])
        b.plot(T, [seq / v for v in y], "o-", color=C[k], label=NAME[k])
        label_end(b, T[-1], seq / y[-1], f"{seq / y[-1]:.2f}x", dy=6 if k == "opt" else -6)
    a.axhline(seq, color=GREY, ls="--", lw=1.2, label=NAME["seq"])
    a.set(xscale="log", yscale="log", xlabel="OpenMP threads (1 MPI rank)",
          ylabel="median BFS time (ms, log)", title="Thread scaling: time")
    plain_log(a, [2, 5, 10, 20])
    b.axhline(1, color=GREY, ls="--", lw=1.2)
    b.set(xscale="log", xlabel="OpenMP threads (1 MPI rank)",
          ylabel="speedup S(T) vs sequential", title="Thread scaling: speedup")
    for ax in (a, b):
        ax.set_xticks(T, [str(t) for t in T])
        ax.minorticks_off()
    a.legend(loc="lower left")
    save(fig, "thread_scaling.png")


# ---------------------------------------------------------------- E2 grids
def fig_grids():
    rows = load("E2")
    if not rows:
        return
    grids = ["1x1", "1x2", "2x1", "2x2", "2x4", "4x2", "4x4"]
    th = {"1x1": 16, "1x2": 8, "2x1": 8, "2x2": 4, "2x4": 2, "4x2": 2, "4x4": 1}
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    w = 0.27
    for i, k in enumerate(("csr", "base", "opt")):
        ys = [ms(get(rows, f"{k}_{g}")) for g in grids]
        xs = [j + (i - 1) * w for j in range(len(grids))]
        ax.bar(xs, [y or 0 for y in ys], w * 0.92, color=C[k], label=NAME[k])
    ax.set_yscale("log")
    ax.set_xticks(range(len(grids)), [f"{g}\n×{th[g]} thr" for g in grids])
    ax.set(ylabel="median BFS time (ms, log)", title="16 cores split into R×C MPI ranks × T threads")
    plain_log(ax, [2, 5, 10, 20, 50, 100])
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "rank_scaling.png")


# ---------------------------------------------------------------- E3/E4 strong + weak
def fig_strong_weak():
    s, wk = load("E3"), load("E4")
    if not s and not wk:
        return
    P = [1, 2, 4, 8, 16]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.6))
    if s:
        seq = ms(get(s, "seq"))
        for k in ("base", "opt"):
            y = [ms(get(s, f"{k}_p{p}")) for p in P]
            sp = [seq / v for v in y]
            a.plot(P, sp, "o-", color=C[k], label=NAME[k])
            b.plot(P, [x / p for x, p in zip(sp, P)], "o-", color=C[k])
            label_end(a, P[-1], sp[-1], f"{sp[-1]:.1f}x", dy=6 if k == "opt" else -6)
        a.plot(P, P, ":", color=GREY, lw=1, label="ideal (linear)")
        a.set(xscale="log", yscale="log", xlabel="MPI ranks P (1 thread)", ylabel="S(P) = T_seq / T(P)",
              title="Strong scaling: speedup")
        plain_log(a, [0.5, 1, 2, 4, 8, 16])
        b.set(xscale="log", xlabel="MPI ranks P (1 thread)", ylabel="E(P) = S(P) / P",
              title="Strong scaling: efficiency", ylim=(0, None))
        a.legend(loc="upper left", fontsize=6.5)
    if wk:
        for k in ("base", "opt"):
            y = [get(wk, f"{k}_p{p}")["harm_teps"] / 1e9 for p in P]
            c.plot(P, y, "o-", color=C[k], label=NAME[k])
            label_end(c, P[-1], y[-1], f"{y[-1]:.1f}", dy=6 if k == "opt" else -6)
        y0 = get(wk, "opt_p1")["harm_teps"] / 1e9
        c.plot(P, [y0 * p for p in P], ":", color=GREY, lw=1, label="ideal (linear)")
        c.set(xscale="log", yscale="log", xlabel="MPI ranks P (2^17 vertices each)",
              ylabel="harmonic-mean GTEPS (log)", title="Weak scaling (scale 17→21)")
        plain_log(c, [0.5, 1, 2, 4, 8, 16])
    for ax in (a, b, c):
        ax.set_xticks(P, [str(p) for p in P])
        ax.minorticks_off()
    fig.tight_layout()
    save(fig, "strong_weak_scaling.png")


# ---------------------------------------------------------------- E5 ablation
def fig_ablation():
    rows = load("E5")
    if not rows:
        return
    order = [("base", "Paper 16 base (all core features on)"),
             ("base_no-reorder", "  − degree reordering"), ("base_reorder-plain", "  plain sort (not dealt over segments)"), ("base_no-hublb", "  − hub edge-range balancing"),
             ("base_bu-allreduce", "  − ring (row Allreduce instead)"), ("base_csr", "  − Bitmap-CSR (plain CSR)"),
             ("nonblocking", "+ Ext 1 non-blocking ring"), ("simd", "+ Ext 2 AVX2 kernels"),
             ("adaptive", "+ Ext 3a adaptive switching"), ("density-gate", "+ Ext 3b density gate"),
             ("dedup", "+ Ext 4 top-down dedup"), ("sparse", "+ Ext 5 sparse frontier"),
             ("all", "all extensions (--all)"), ("all_no-reorder", "all extensions, no reorder")]
    data = [(lbl, ms(get(rows, v)), v) for v, lbl in order if get(rows, v)]
    base = ms(get(rows, "base"))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ys = range(len(data))[::-1]
    cols = [BLUE if v.startswith("base") else ORANGE for _, _, v in data]
    ax.barh(list(ys), [d[1] for d in data], 0.62, color=cols)
    for y, (lbl, t, v) in zip(ys, data):
        ax.text(t, y, f" {t:.2f} ms ({base / t:.2f}x)", va="center", fontsize=7.5, color=TEXT2)
    ax.set_yticks(list(ys), [d[0] for d in data])
    ax.axvline(base, color=GREY, ls="--", lw=1)
    ax.set(xlabel="median BFS time (ms), R-MAT scale 20, 2×2 ranks × 4 threads",
           title="Ablation: Paper 16 core features (blue) and our extensions (orange)")
    ax.set_xlim(0, max(d[1] for d in data) * 1.3)
    ax.grid(axis="y", visible=False)
    save(fig, "ablation.png")


# ---------------------------------------------------------------- E6 suite
SUITE = ["rmat16", "rmat18", "rmat20", "amazon", "webgoogle", "livejournal", "roadPA", "roadCA"]
SNAME = {"rmat16": "R-MAT 16", "rmat18": "R-MAT 18", "rmat20": "R-MAT 20", "amazon": "Amazon",
         "webgoogle": "web-Google", "livejournal": "LiveJournal", "roadPA": "roadNet-PA", "roadCA": "roadNet-CA"}


def fig_suite():
    rows = load("E6")
    if not rows:
        return
    gs = [g for g in SUITE if get(rows, "seq", g)]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w = 0.27
    for i, (k, v, lbl) in enumerate((("base", "base", NAME["base"] + " 2×2×4"),
                                     ("opt", "opt_all", NAME["opt"] + " 2×2×4"),
                                     ("csr", "opt_all_1x1", NAME["opt"] + " 1×1×16"))):
        ys = []
        for g in gs:
            t, s0 = ms(get(rows, v, g)), ms(get(rows, "seq", g))
            ys.append(s0 / t if t and s0 else 0)
        col = {"base": BLUE, "opt": ORANGE, "csr": "#b04a12"}[k]
        ax.bar([j + (i - 1) * w for j in range(len(gs))], ys, w * 0.92, color=col, label=lbl)
    ax.axhline(1, color=GREY, ls="--", lw=1.2)
    ax.text(len(gs) - 0.5, 1.04, "sequential", ha="right", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(range(len(gs)), [SNAME[g] for g in gs], rotation=20, ha="right")
    ax.set(ylabel="speedup vs seq_bfs (median time)", title="Graph suite: speedup over the sequential BFS (higher is better)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "graph_suite.png")


# ---------------------------------------------------------------- E7 memory
def fig_memory():
    rows = load("E7")
    if not rows:
        return
    gs = [g for g in SUITE if get(rows, "bcsr", g)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.3, 1]})
    w = 0.38
    csr = [get(rows, "csr", g)["index_mib"] for g in gs]
    bc = [get(rows, "bcsr", g)["index_mib"] for g in gs]
    a.bar([j - w / 2 for j in range(len(gs))], csr, w * 0.92, color=AQUA, label="CSR row index")
    a.bar([j + w / 2 for j in range(len(gs))], bc, w * 0.92, color=BLUE, label="Bitmap-CSR index")
    for j, (x, y) in enumerate(zip(csr, bc)):
        a.annotate(f"−{100 * (1 - y / x):.0f}%", (j + w / 2, y), xytext=(0, 2), textcoords="offset points",
                   ha="center", va="bottom", fontsize=6, color=TEXT2)
    a.set_xticks(range(len(gs)), [SNAME[g] for g in gs], rotation=30, ha="right")
    a.set(ylabel="row index, sum over 16 ranks (MiB)", title="4×4 grid: row-index memory")
    a.legend(loc="upper left")
    # orig-ID overhead relative to the matrix with reordering
    ov = []
    for g in gs:
        r, nr = get(rows, "bcsr", g), get(rows, "noreorder", g)
        if r and nr and nr["mem_mib"]:
            ov.append(100 * (r["mem_mib"] - nr["mem_mib"]) / nr["mem_mib"])
        else:
            ov.append(0)
    b.barh(range(len(gs))[::-1], ov, 0.6, color=ORANGE)
    for y, v in zip(range(len(gs))[::-1], ov):
        b.text(v, y, f" +{v:.0f}%", va="center", fontsize=7, color=TEXT2)
    b.set_yticks(range(len(gs))[::-1], [SNAME[g] for g in gs])
    b.set(xlabel="extra memory per rank (%)", title="Cost of SRC/DST(Orig) arrays", xlim=(0, max(ov + [1]) * 1.35))
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "memory.png")


# ---------------------------------------------------------------- E8 phases
def fig_phases():
    rows = load("E8")
    if not rows:
        return
    bars = [(r["graph"], r["variant"], r) for r in rows if r["comp_ms"] is not None]
    if not bars:
        return
    short = {"rmat20": "R-MAT20", "livejournal": "LiveJ.", "roadCA": "roadCA"}
    labels = [f"{short.get(g, g)}\n{v.replace('opt_all', 'opt').replace('_', ' ')}" for g, v, _ in bars]
    parts = [("comp_ms", "local compute", BLUE), ("ovl_ms", "overlapped comm", AQUA),
             ("comm_ms", "exposed comm", ORANGE), ("wait_ms", "barrier / imbalance", YELLOW)]
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    x = range(len(bars))
    for _, _, r in bars:
        tot = sum(r[k] or 0 for k, _, _ in parts) or 1
        r["_tot"] = tot
    bottom = [0.0] * len(bars)
    for k, lbl, col in parts:
        vals = [100 * (r[k] or 0) / r["_tot"] for _, _, r in bars]
        ax.bar(x, vals, 0.7, bottom=bottom, color=col, label=lbl, edgecolor="white", linewidth=1)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for j, (_, _, r) in enumerate(bars):
        ax.text(j, 101, f"{r['_tot']:.0f} ms", ha="center", va="bottom", fontsize=6, color=TEXT2)
    ax.set_xticks(list(x), labels, fontsize=6.5)
    ax.set(ylabel="share of BFS time (%)", ylim=(0, 112),
           title="Where the time goes (per root, slowest rank, --profile)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    ax.grid(axis="x", visible=False)
    save(fig, "phases.png")


# ---------------------------------------------------------------- E9 overlap
def fig_overlap():
    rows = load("E9")
    if not rows:
        return
    grids = ["1x4", "2x2", "4x4"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    for ax, tr, title in ((axs[0], "shm", "shared memory (default)"), (axs[1], "net", "forced TCP transport")):
        w = 0.27
        for i, (v, lbl, col) in enumerate((("blocking", "blocking ring", BLUE),
                                            ("nonblocking", "non-blocking, K=4", ORANGE),
                                            ("nonblocking_k8", "non-blocking, K=8", MAGENTA))):
            ys = [ms(get(rows, f"{v}_{tr}_{g}")) or 0 for g in grids]
            ax.bar([j + (i - 1) * w for j in range(3)], ys, w * 0.92, color=col, label=lbl)
        ax.set_xticks(range(3), grids)
        ax.set(xlabel="grid (16 cores total)", ylabel="median BFS time (ms)", title=title)
    axs[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "overlap.png")


# ---------------------------------------------------------------- E10 shuffle
def fig_shuffle():
    rows = load("E10")
    if not rows:
        return
    gs = [g for g in ("livejournal", "webgoogle", "amazon", "roadCA", "rmat20") if get(rows, "base_2x2", g)]
    combos = [("base", "2x2"), ("opt_all", "2x2"), ("base", "4x4"), ("opt_all", "4x4")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    w = 0.2
    cols = {("base", "2x2"): BLUE, ("opt_all", "2x2"): ORANGE, ("base", "4x4"): "#7fb2ee", ("opt_all", "4x4"): "#f9ac84"}
    for i, (v, g4) in enumerate(combos):
        ys = []
        for g in gs:
            t0, t1 = ms(get(rows, f"{v}_{g4}", g)), ms(get(rows, f"{v}_shuffle_{g4}", g))
            ys.append(100 * (t1 / t0 - 1) if t0 and t1 else 0)
        lbl = ("base" if v == "base" else "opt --all") + f" {g4.replace('x', '×')}"
        a.bar([j + (i - 1.5) * w for j in range(len(gs))], ys, w * 0.92, color=cols[(v, g4)], label=lbl)
    a.axhline(0, color=GREY, lw=1)
    a.set_xticks(range(len(gs)), [SNAME[g] for g in gs], rotation=20, ha="right")
    a.set(ylabel="time change with --shuffle (%)", title="Random permutation: faster (<0) or slower")
    a.legend(fontsize=6.5, ncol=2, loc="upper left")
    # LiveJournal phase split, opt --all 4x4
    parts = [("comp_ms", "compute", BLUE), ("ovl_ms", "overlapped", AQUA),
             ("comm_ms", "exposed comm", ORANGE), ("wait_ms", "imbalance wait", YELLOW)]
    names = [("opt_all_4x4", "contiguous"), ("opt_all_shuffle_4x4", "shuffled")]
    left = [0.0, 0.0]
    for k, lbl, col in parts:
        vals = [(get(rows, v, "livejournal") or {}).get(k) or 0 for v, _ in names]
        b.barh([1, 0], vals, 0.55, left=left, color=col, label=lbl, edgecolor="white", linewidth=1)
        left = [l + v for l, v in zip(left, vals)]
    b.set_yticks([1, 0], [n for _, n in names])
    b.set(xlabel="ms per root (slowest rank)", title="LiveJournal, opt --all 4×4")
    b.legend(fontsize=6.5, loc="lower right")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "shuffle.png")


# ---------------------------------------------------------------- profile: Roofline + MPI share
def fig_roofline():
    """Left: graph Roofline (TEPS vs traversed edges per DRAM byte) with the STREAM
    roofs; right: share of p16_csr_mpi BFS time inside each MPI call (PMPI)."""
    import re
    prof = os.path.join(RES, "profile")
    with open(os.path.join(prof, "roofline.csv")) as f:
        pts = list(csv.DictReader(f))
    st = open(os.path.join(prof, "stream.txt")).read()
    bw = {int(m.group(1)): float(m.group(2))
          for m in re.finditer(r"threads=(\d+) triad=([0-9.]+)", st)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})

    x = [0.01, 1.0]
    for gbs, lab, ls in ((max(bw.values()), f"DRAM roof, all cores ({max(bw.values()):.1f} GB/s)", "-"),
                         (bw[1], f"DRAM roof, 1 core ({bw[1]:.1f} GB/s)", "--")):
        a.plot(x, [v * gbs for v in x], ls, color=TEXT2, lw=1.2, label=lab)
    style = {"seq top-down": (GREY, "v"), "seq hybrid": (GREY, "o"),
             "p16_base_mpi 1x1x16": (BLUE, "s"), "p16_opt_hybrid --all 1x1x16": (ORANGE, "D")}
    short = {"seq top-down": "seq top-down", "seq hybrid": "seq hybrid",
             "p16_base_mpi 1x1x16": "base, 16 thr", "p16_opt_hybrid --all 1x1x16": "opt --all, 16 thr"}
    for p in pts:
        col, mk = style.get(p["code"], (TEXT, "o"))
        ai, g = float(p["ai_edges_per_byte"]), float(p["teps"]) / 1e9
        a.plot(ai, g, mk, color=col, ms=7, mec="white", mew=1.2, zorder=3)
        left = "base" in p["code"]                       # keep the two 16-thread labels apart
        dy = -10 if "top-down" in p["code"] else (0 if left else 9)
        a.annotate(f"{short.get(p['code'], p['code'])} ({float(p['pct_of_roof']):.0f}% of roof)", (ai, g),
                   xytext=(-7 if left else 7, dy), textcoords="offset points", fontsize=7.5,
                   color=TEXT, va="center", ha="right" if left else "left")
    a.set(xscale="log", yscale="log", xlim=(0.01, 1.0), ylim=(0.05, 40),
          xlabel="arithmetic intensity (traversed edges / DRAM byte)",
          ylabel="GTEPS (log)", title="Roofline, R-MAT 20 (measured with perf)")
    plain_log(a, [0.01, 0.03, 0.1, 0.3, 1], axis="x")
    plain_log(a, [0.1, 0.3, 1, 3, 10, 30])
    a.legend(loc="upper left", fontsize=7)

    t = open(os.path.join(prof, "csr_pmpi.txt")).read()
    mean = float(re.search(r"Mean time *: *([0-9.]+)", t).group(1))
    roots = int(re.search(r"Roots *: *(\d+)", t).group(1))
    bmp, par, gat = map(float, re.search(r"next_bmp\(BOR\)=([0-9.]+) +Allreduce parent_cand\(MAX,n ints\)="
                                         r"([0-9.]+) +final gather=([0-9.]+)", t).groups())
    tot = mean * roots
    parts = [("Allreduce of n-int parents\n(p16_csr_mpi.cpp:218)", par, MAGENTA),
             ("Allreduce of frontier bitmap\n(line 214)", bmp, YELLOW),
             ("final parent gather", gat, AQUA),
             ("BFS compute + other", max(tot - par - bmp - gat, 0), GREY)]
    left = 0
    for lab, v, col in parts:
        pc = 100 * v / tot
        b.barh(0, pc, left=left, color=col, height=0.5, edgecolor="white", linewidth=2)
        if pc > 6:
            b.text(left + pc / 2, 0, f"{pc:.0f}%", ha="center", va="center", fontsize=8, color=TEXT)
        left += pc
    for i, (lab, v, col) in enumerate(parts):
        b.plot([], [], "s", color=col, label=f"{lab}: {100 * v / tot:.0f}%")
    b.set(xlim=(0, 100), ylim=(-0.5, 2.2), yticks=[], xlabel="% of BFS time (max over 16 ranks)",
          title="p16_csr_mpi 4x4: where time goes")
    b.legend(loc="upper center", fontsize=6.8, ncol=1)
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "roofline.png")


if __name__ == "__main__":
    for f in (fig_threads, fig_grids, fig_strong_weak, fig_ablation, fig_suite,
              fig_memory, fig_phases, fig_overlap, fig_shuffle, fig_roofline):
        try:
            f()
        except Exception as e:      # one broken CSV must not hide the others
            print(f"  {f.__name__} failed: {e}", file=sys.stderr)
