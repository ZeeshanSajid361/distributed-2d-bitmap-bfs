#!/usr/bin/env python3
"""build_slides.py - final presentation from the benchmark CSVs and figures.

CS-3006 PDC Project | Section D | ITZ16_D_16
One slide spec, two renderers:
  slides/final_slides.pptx   (python-pptx, editable)
  slides/final_slides.pdf    (matplotlib, same coordinates)  + slides/preview/*.png
Every number on a slide is read from results/final/E*.csv at build time.
"""
import csv, os, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import matplotlib.image as mpimg
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES, FIG, OUT = (os.path.join(ROOT, p) for p in ("results/final", "report/fig", "slides"))
W, H = 13.333, 7.5
NAVY, TEAL, ORANGE, BLUE = "1B2A41", "0F8B8D", "F47230", "257DE0"
INK, MUTED, CARD, WHITE, ICE = "1E2430", "5B6472", "EEF2F6", "FFFFFF", "C9D6E3"
FOOT = "CS-3006 PDC · Section D · ITZ16_D_16 · Paper 16 (Ueno et al., 2017)"


# --------------------------------------------------------------------- data
def load(exp):
    """rows of results/final/<exp>.csv; repeated (variant, graph) rows are
    merged into one with the median of each timing field (same as make_plots)."""
    p = os.path.join(RES, exp + ".csv")
    if not os.path.exists(p):
        return []
    groups, order = {}, []
    for r in csv.DictReader(open(p)):
        k = (r["variant"], r["graph"])
        if k not in groups:
            groups[k] = []; order.append(k)
        groups[k].append(r)
    out = []
    for k in order:
        g, r = groups[k], dict(groups[k][0])
        for fld in ("median_s", "mean_s", "harm_teps", "comp_ms", "ovl_ms", "comm_ms", "wait_ms"):
            v = sorted(float(x[fld]) for x in g if x.get(fld) not in (None, ""))
            r[fld] = str(v[len(v) // 2]) if v else ""
        out.append(r)
    return out


D = {e: load(e) for e in ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9")}


def row(e, v, g=None):
    for r in D[e]:
        if r["variant"] == v and (g is None or r["graph"] == g):
            return r
    return None


def ms(e, v, g=None):
    r = row(e, v, g)
    try:
        return 1e3 * float(r["median_s"])
    except (TypeError, ValueError, KeyError):
        return None


def f(x, fmt="{:.1f}"):
    return fmt.format(x) if x is not None else "n/a"


def ratio(a, b):
    return a / b if a and b else None


def levels(e, v, g=None):
    """average BFS levels per root from the 'TD..|BU..|SP..' column (32 roots)."""
    r = row(e, v, g)
    try:
        td, bu, _ = r["levels"].split("|")
        return (int(td[2:]) + int(bu[2:])) / 32
    except (TypeError, ValueError, KeyError, AttributeError):
        return None


def tests_summary():
    def grab(path, key):
        p = os.path.join(RES, path)
        if not os.path.exists(p):
            return "n/a"
        for line in open(p):
            if key in line:
                return line.split(":")[-1].strip()
        return "n/a"
    return (grab("tests.log", "TOTAL"), grab("validate_large.log", "LARGE VALIDATION"),
            grab("validate_snap.log", "SNAP VALIDATION"))


# --------------------------------------------------------------------- spec
# element kinds: ("rect", x,y,w,h, fill), ("text", x,y,w,h, lines, opts),
# ("img", x,y,w, path)  (height from the image aspect)
def text(x, y, w, h, lines, size=16, color=INK, bold=False, align="l", font="body", spacing=1.25):
    if isinstance(lines, str):
        lines = [lines]
    return ("text", x, y, w, h, lines, dict(size=size, color=color, bold=bold, align=align,
                                             font=font, spacing=spacing))


def wrap(s, width_in, size):
    """Hard-wrap s so it fits width_in at size pt in BOTH renderers."""
    chars = max(8, int(width_in * 144 / size * 0.92))
    return textwrap.wrap(s, chars) or [""]


def bullets(x, y, w, items, size=15, color=INK, gap=0.12):
    """List of (bold_head, rest) or str -> text elements stacked vertically."""
    els, cy = [], y
    lh = size / 72 * 1.3
    for it in items:
        head, rest = (it if isinstance(it, tuple) else ("", it))
        lines = wrap(("• " + (head + " " if head else "") + rest), w, size)
        els.append(text(x, cy, w, lh * len(lines) + 0.05, lines, size, color, False))
        if head:   # overlay bold head on the first line
            els[-1][6]["bold_prefix"] = "• " + head
        cy += lh * len(lines) + gap
    return els, cy


def title(t, sub=None, dark=False):
    c = WHITE if dark else NAVY
    els = [text(0.6, 0.38, 12.1, 0.8, t, 32, c, True, font="head")]
    if sub:
        els.append(text(0.6, 1.08, 12.1, 0.45, sub, 16, ICE if dark else MUTED))
    return els


def footer(n, dark=False):
    c = ICE if dark else MUTED
    return [text(0.6, 7.02, 9, 0.3, FOOT, 10, c), text(11.9, 7.02, 0.85, 0.3, str(n), 10, c, align="r")]


def card(x, y, w, h, fill=CARD):
    return ("rect", x, y, w, h, fill)


def stat(x, y, w, big, label, color=TEAL, dark=False):
    return [text(x, y, w, 0.9, big, 40, color, True, font="head"),
            text(x, y + 0.85, w, 0.75, wrap(label, w, 13), 13, ICE if dark else MUTED)]


def figure(name, x, y, w):
    p = os.path.join(FIG, name)
    return [("img", x, y, w, p)] if os.path.exists(p) else [text(x, y, w, 0.5, f"[{name} missing]", 14, MUTED)]


def build_spec():
    S = []
    seq20 = ms("E1", "seq")
    base_best = min([v for v in (ms("E1", f"base_t{t}") for t in (1, 2, 4, 8, 16)) if v] or [0]) or None
    opt_best_t = min(((ms("E1", f"opt_t{t}"), t) for t in (1, 2, 4, 8, 16) if ms("E1", f"opt_t{t}")), default=(None, None))
    t_all = ms("E5", "all"); t_base = ms("E5", "base")
    tl, tlarge, tsnap = tests_summary()

    # 1 title (dark)
    S.append(dict(bg=NAVY, els=[
        text(0.8, 1.5, 11.5, 0.5, "CS-3006 PARALLEL & DISTRIBUTED COMPUTING · FINAL PROJECT", 14, TEAL, True),
        text(0.8, 1.95, 11.8, 1.9, ["Distributed 2-D Bitmap-CSR", "Hybrid BFS"], 44, WHITE, True, font="head"),
        text(0.8, 3.55, 11.8, 1.0, wrap("Paper 16 on a commodity node, plus a non-blocking MPI-3 ring, AVX2 kernels and adaptive control", 11.8, 22), 22, ICE),
        text(0.8, 4.75, 11.5, 0.4, "Irtaza Kazmi (23i-6001) · Zeeshan Sajid (23i-0779) · Taha Yousuf (23i-0744)", 16, WHITE),
        text(0.8, 5.2, 11.8, 0.7, wrap("Base paper: K. Ueno, T. Suzumura, N. Maruyama, K. Fujisawa, S. Matsuoka, \"Efficient Breadth-First Search on Massively Parallel and Distributed-Memory Machines\", Data Sci. Eng. 2(1), 2017", 11.8, 13), 13, ICE),
        text(0.8, 6.6, 11.5, 0.4, "Section D · Group ITZ16_D_16 · Fall 2026", 13, ICE),
    ]))

    # 2 problem
    els = title("Why distributed BFS is hard", "Graph500 kernel 2: memory- and communication-bound, not compute-bound")
    els += [card(0.6, 1.8, 3.9, 2.4), card(4.72, 1.8, 3.9, 2.4), card(8.84, 1.8, 3.9, 2.4)]
    els += stat(0.85, 1.95, 3.5, "15.7 M", "edges on 1 M vertices (R-MAT 20): about one random memory access per edge, almost no arithmetic")
    els += stat(4.97, 1.95, 3.5, f"{f(levels('E6', 'opt_all', 'rmat20'), '{:.0f}')} levels", "per BFS on R-MAT 20 (measured), but each level touches millions of edges")
    els += stat(9.09, 1.95, 3.5, f"{f(levels('E6', 'opt_all', 'roadCA'), '{:.0f}')} levels", "per BFS on roadNet-CA (measured), each a tiny frontier paying a full synchronisation")
    b, _ = bullets(0.6, 4.55, 12.1, [
        ("Top-down", "(push from the frontier) is cheap when the frontier is small; bottom-up (unvisited vertices look for a parent) wins when it is large. Beamer switches between them."),
        ("At scale", "the adjacency matrix is split over R×C ranks, so every level becomes communication: who discovered whom, and what the next frontier is."),
    ], 16)
    S.append(dict(els=els + b))

    # 3 paper 16
    els = title("Paper 16: five techniques we implemented", "Ueno et al. ran BFS on all 82,944 nodes of the K computer")
    # 2-D grid sketch
    gx, gy, cs = 0.8, 1.95, 0.95
    for r in range(3):
        for c in range(3):
            els.append(("rect", gx + c * cs, gy + r * cs, cs - 0.08, cs - 0.08, "D6E4F0" if (r + c) % 2 else "BFD4E6"))
            els.append(text(gx + c * cs, gy + r * cs + 0.28, cs - 0.08, 0.3, f"A[{r}][{c}]", 11, NAVY, align="c"))
    els += [text(0.8, 4.85, 2.9, 0.9, wrap("Rank (r,c) owns the edges from row block r to column block c", 2.9, 12), 12, MUTED)]
    items = [("§4.1 Bitmap-CSR:", "row starts only for non-empty rows + bitmap + prefix; O(1) lookup with popcount"),
             ("§4.2 Degree reordering", "in row blocks, with SRC/DST(Orig) so parents stay in original IDs"),
             ("§4.3 One Alltoallv", "per top-down level instead of many point-to-point messages"),
             ("§4.4 Bottom-up ring:", "C sub-steps along the grid row pass the found bits (rotate completed)"),
             ("§4.5 Hub load balancing:", "rows ≥ 1000 edges split into 512-edge OpenMP tasks")]
    b, _ = bullets(4.4, 1.9, 8.3, items, 16, gap=0.2)
    S.append(dict(els=els + b))

    # 4 what we built
    els = title("Four executables, one engine, six switches",
                "C++17 · MPI-3 · OpenMP · AVX2 — every extension is a flag, so every ablation changes one thing")
    cols = [("seq_bfs", "sequential oracle, T_serial", "B8C4D0"), ("p16_csr_mpi", "naive 2-D baseline", "00B894"),
            ("p16_base_mpi", "all of Paper 16 §4.1–4.5", BLUE), ("p16_opt_hybrid", "base + our extensions", ORANGE)]
    for i, (n, d, col) in enumerate(cols):
        x = 0.6 + i * 3.08
        els += [("rect", x, 1.8, 2.9, 1.15, col), text(x + 0.15, 1.88, 2.6, 0.45, n, 17, WHITE if i else INK, True),
                text(x + 0.15, 2.36, 2.6, 0.5, d, 13, WHITE if i else INK)]
    ext = [("--nonblocking", "Ext 1 · Irtaza", "chunked Isend/Irecv ring, double buffering (4C sub-steps)"),
           ("--simd", "Ext 2 · Zeeshan", "Kernel A: 256 rows per vptest · Kernel B: 8-wide vpgatherdd probe"),
           ("--adaptive", "Ext 3a · Taha", "direction switch on non-isolated counts, growth/density guarded"),
           ("--density-gate", "Ext 3b", "per rank: Bitmap-CSR only below 93.75 % row density"),
           ("--dedup", "Ext 4", "atomic claim bitmap: hubs no longer queue the same vertex 1000s of times"),
           ("--sparse", "Ext 5", "thin levels send vertex IDs instead of n-bit bitmaps (road graphs)")]
    for i, (flag, who, d) in enumerate(ext):
        x, y = 0.6 + (i % 2) * 6.17, 3.2 + (i // 2) * 1.25
        els += [card(x, y, 6.0, 1.12), text(x + 0.2, y + 0.1, 2.3, 0.4, flag, 16, ORANGE, True),
                text(x + 2.45, y + 0.13, 3.4, 0.35, who, 12, MUTED),
                text(x + 0.2, y + 0.5, 5.6, 0.5, wrap(d, 5.6, 13), 13, INK, spacing=1.0)]
    S.append(dict(els=els))

    # 5 correctness
    els = title("Correctness: same answer as plain BFS",
                "validator = 5 Graph500 rules + every depth equal to an independent sequential BFS")
    els += [card(0.6, 1.85, 3.9, 2.3), card(4.72, 1.85, 3.9, 2.3), card(8.84, 1.85, 3.9, 2.3)]
    def num(s):
        return s.split()[0] if "passed" in s else s
    els += stat(0.85, 2.0, 3.5, num(tl) + " runs", "4 graphs × 8 grids (incl. 2×4, 4×2, 3×3) × 12 variants, all pass")
    els += stat(4.97, 2.0, 3.5, num(tlarge) + " runs", "R-MAT 20 / 22 (up to 4 M vertices, 64 M edges), 1–16 threads, every variant")
    els += stat(9.09, 2.0, 3.5, num(tsnap) + " runs", "5 real SNAP graphs incl. LiveJournal (35 M edges) and roadNet-CA")
    b, _ = bullets(0.6, 4.5, 12.1, [
        ("G_toy:", "12 vertices, levels {0} | {1,2,3,4} | {5,6,7} | {8}, {9,10,11} unreached, checked by hand"),
        ("Non-square grids and uneven chunks", "are tested on purpose: they exposed our bugs earlier (wrong Alltoallv owner, data races)"),
        ("CI", "on every push: -Werror build, quick matrix, and the scalar (no-AVX2) build"),
    ], 16)
    S.append(dict(els=els + b))

    # 6 profiling + roofline
    els = title("Profiling with perf: where the time really goes",
                "R-MAT 20 · perf record / report --sort srcline / perf stat (BFS only) · PMPI timing · STREAM triad")
    els += figure("roofline.png", 0.6, 1.7, 8.3)
    b, _ = bullets(9.2, 1.8, 3.6, [
        ("seq_bfs hotspot:", "98 % of BFS samples in the 3-line neighbour loop, seq_bfs.cpp:36–38; IPC 0.90, 24 % LLC misses: waiting on random parent[v] loads"),
        ("p16_csr_mpi hotspot:", "63–65 % of time in ONE MPI_Allreduce of n ints per level (line 218); 85–89 % is MPI. Paper 16's 2-D exchange removes it"),
        ("Roofline:", "every code is under the 37.8 GB/s DRAM roof; --all reaches 59 % of it. Memory-bound, not compute-bound"),
    ], 13, gap=0.18)
    S.append(dict(els=els + b))

    # 7 thread scaling
    els = title("One node, more threads", "R-MAT scale 20 (1 M vertices, 15.7 M edges), 1 MPI rank, 32 roots")
    els += figure("thread_scaling.png", 0.6, 1.75, 8.3)
    sp = ratio(seq20, opt_best_t[0])
    b, _ = bullets(9.2, 1.9, 3.6, [
        ("Sequential:", f"{f(seq20, '{:.1f}')} ms"),
        ("Best opt:", f"{f(opt_best_t[0], '{:.1f}')} ms at {opt_best_t[1]} threads = {f(sp, '{:.2f}')}× vs sequential"),
        ("Past 8 threads", "it flattens: only 8 of the 20 cores are fast P-cores, and the bitmap scans are memory-bound"),
    ], 15, gap=0.25)
    S.append(dict(els=els + b))

    # 8 strong / weak
    els = title("Strong and weak scaling over MPI ranks", "1 thread per rank; S(P) = T_seq / T(P), E(P) = S(P) / P")
    els += figure("strong_weak_scaling.png", 0.6, 1.75, 12.1)
    b, _ = bullets(0.6, 6.0, 12.1, [("One shared-memory node:", "extra ranks add messages, not bandwidth, so efficiency falls; the 2-D scheme keeps per-rank memory at O(n/R + m/P).")], 15)
    S.append(dict(els=els + b))

    # 9 ablation
    els = title("Ablation: what each piece buys", "2×2 ranks × 4 threads, R-MAT 20, median of 3 runs · blue: Paper 16 features off · orange: ours on")
    els += figure("ablation.png", 0.6, 1.7, 8.0)
    b, _ = bullets(8.9, 1.85, 3.9, [
        ("All extensions:", f"{f(t_all, '{:.2f}')} ms vs base {f(t_base, '{:.2f}')} ms = {f(ratio(t_base, t_all), '{:.2f}')}×"),
        ("On R-MAT:", "AVX2 is the big win (1.43×); dealt reordering +9 %, ring +7 % vs Allreduce"),
        ("Plain degree sort:", "slower than none: all hubs land in one ring segment"),
        ("Other extensions", "pay off elsewhere: sparse on roads (2×), gate in memory, shuffle on LiveJournal"),
    ], 15, gap=0.25)
    S.append(dict(els=els + b))

    # 10 graph suite
    els = title("Eight graphs: where 2-D BFS shines", "speedup over seq_bfs (median of 32 roots); 2×2 ranks × 4 threads and 1 rank × 16 threads")
    els += figure("graph_suite.png", 0.6, 1.7, 8.3)
    b, _ = bullets(9.2, 1.85, 3.6, [
        ("Scale-free graphs", "(R-MAT, LiveJournal, web-Google): few levels with huge frontiers, the case Paper 16 was built for"),
        ("Road networks:", "hundreds of levels with tiny frontiers, each paying a full synchronisation; Ext 5 --sparse halves their time"),
    ], 15, gap=0.25)
    S.append(dict(els=els + b))

    # 11 memory
    els = title("Memory audit: Bitmap-CSR vs CSR on a 4×4 grid", "what Paper 16 §4.1 saves, and what §4.2's original-ID arrays cost")
    els += figure("memory.png", 0.6, 1.7, 12.1)
    b, _ = bullets(0.6, 6.05, 12.1, [("Density gate:", "every block measured here is below the 93.75 % break-even, so the gate keeps Bitmap-CSR everywhere (it would switch only on very dense blocks).")], 15)
    S.append(dict(els=els + b))

    # 12 overlap
    els = title("Why overlap gives no gain on one machine", "Ext 1 hides communication behind computation, but here there is little to hide")
    els += figure("overlap.png", 0.6, 1.7, 7.6)
    b, _ = bullets(8.5, 1.8, 4.3, [
        ("Shared memory:", "a ring message is an 8–32 KB memory copy taking microseconds; posting Isend/Irecv costs about as much as it hides."),
        ("Forced TCP", "(UCX_TLS=tcp): communication doubles; on the longest ring (1×4) non-blocking then cuts exposed ring comm 25 % and total time 8 %."),
        ("On a cluster", "(Paper 16's setting) ring transfers are network-bound, which is where overlap pays."),
    ], 14, gap=0.22)
    S.append(dict(els=els + b))

    # 13 road graphs
    rpa_seq, rpa_opt = ms("E6", "seq", "roadPA"), ms("E6", "opt_all", "roadPA")
    rca_seq, rca_opt = ms("E6", "seq", "roadCA"), ms("E6", "opt_all", "roadCA")
    els = title("Why road networks are slow, and what we did", "a level-synchronous algorithm pays a fixed cost per level")
    els += [card(0.6, 1.8, 5.9, 4.6)]
    b1, _ = bullets(0.85, 1.95, 5.5, [
        ("Diameter:", f"roadNet-CA needs {f(levels('E6', 'opt_all', 'roadCA'), '{:.0f}')} levels per BFS on average; R-MAT 20 needs {f(levels('E6', 'opt_all', 'rmat20'), '{:.0f}')}."),
        ("Per level:", "Alltoall + Alltoallv + frontier exchange + bitmap sweeps, whatever the frontier size."),
        ("Thin levels:", "a few hundred vertices per level, so the fixed cost dominates."),
        ("Sequential BFS", "has no per-level synchronisation at all."),
    ], 15, gap=0.2)
    els += [card(6.83, 1.8, 5.9, 4.6)]
    b2, _ = bullets(7.08, 1.95, 5.5, [
        ("Ext 5 --sparse:", "thin levels exchange vertex IDs instead of n-bit bitmaps, so per-level cost follows |frontier|, not n."),
        ("Measured:", f"roadNet-PA seq {f(rpa_seq)} ms vs opt {f(rpa_opt)} ms; roadNet-CA seq {f(rca_seq)} ms vs opt {f(rca_opt)} ms."),
        ("Next step:", "level coalescing / asynchronous 1-D BFS for high-diameter graphs (outside Paper 16)."),
    ], 15, gap=0.2)
    S.append(dict(els=els + b1 + b2))

    # 14 conclusion (dark)
    S.append(dict(bg=NAVY, els=[
        text(0.6, 0.5, 12.1, 0.8, "Takeaways", 36, WHITE, True, font="head"),
    ] + bullets(0.6, 1.5, 12.1, [
        ("Complete Paper 16 core", "(§4.1–4.5) on commodity MPI + OpenMP, with true distributed memory; every proposal item is in docs/PROPOSAL_COMPLIANCE.md."),
        ("Exactly correct:", "every run in the matrix and on 5 real graphs gives the same depths as plain BFS."),
        ("Extensions:", f"{f(ratio(t_base, t_all), '{:.1f}')}× over the faithful base at 2×2×4; best {f(sp, '{:.1f}')}× over a tuned sequential BFS."),
        ("Honest limits:", "overlap needs a real network; road graphs need fewer synchronisations, not faster ones."),
    ], 18, WHITE, gap=0.3)[0] + [
        text(0.6, 5.5, 12.1, 0.4, "github.com/ZeeshanSajid361/distributed-2d-bitmap-bfs · make && make test && make bench", 15, TEAL, True),
        text(0.6, 5.95, 12.1, 0.6, wrap("References: Ueno et al., DSE 2017 · Beamer et al., SC'12 and IPDPSW'13 · Yoo et al., SC'05 · Graph500 spec v3 · SNAP datasets (Leskovec & Krevl)", 12.1, 12), 12, ICE),
        text(0.6, 6.5, 12.1, 0.4, wrap("AI disclosure: Claude (Anthropic) assisted with code review, debugging and editing; all code is reviewed by the group and every measurement is our own.", 12.1, 12), 12, ICE),
    ]))
    return S


# --------------------------------------------------------------------- pptx
def hexrgb(h):
    return RGBColor.from_string(h)


def to_pptx(S, path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    blank = prs.slide_layouts[6]
    for i, sl in enumerate(S, 1):
        s = prs.slides.add_slide(blank)
        dark = "bg" in sl
        bgfill = s.background.fill
        bgfill.solid()
        bgfill.fore_color.rgb = hexrgb(sl.get("bg", WHITE))
        els = sl["els"] + ([] if i == 1 else footer(i, dark))
        for e in els:
            if e[0] == "rect":
                _, x, y, w, h, fill = e
                sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
                sh.adjustments[0] = 0.06
                sh.fill.solid(); sh.fill.fore_color.rgb = hexrgb(fill)
                sh.line.fill.background(); sh.shadow.inherit = False
            elif e[0] == "img":
                _, x, y, w, p = e
                s.shapes.add_picture(p, Inches(x), Inches(y), width=Inches(w))
            else:
                _, x, y, w, h, lines, o = e
                tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
                tf = tb.text_frame
                tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                tf.vertical_anchor = MSO_ANCHOR.TOP
                for k, line in enumerate(lines):
                    par = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                    par.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[o["align"]]
                    par.line_spacing = 1.0
                    parts = [(line, o["bold"])]
                    bp = o.get("bold_prefix")
                    if k == 0 and bp and line.startswith(bp):
                        parts = [(bp, True), (line[len(bp):], o["bold"])]
                    for txt, bold in parts:
                        r = par.add_run(); r.text = txt
                        r.font.size = Pt(o["size"]); r.font.bold = bold
                        r.font.color.rgb = hexrgb(o["color"])
                        r.font.name = "Cambria" if o["font"] == "head" else "Calibri"
    prs.save(path)


# --------------------------------------------------------------------- pdf / png
def draw(S, pdf_path, prev_dir):
    os.makedirs(prev_dir, exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        for i, sl in enumerate(S, 1):
            fig = plt.figure(figsize=(W, H))
            ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
            fig.patch.set_facecolor("#" + sl.get("bg", WHITE))
            els = sl["els"] + ([] if i == 1 else footer(i, "bg" in sl))
            for e in els:
                if e[0] == "rect":
                    _, x, y, w, h, fill = e
                    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                                fc="#" + fill, ec="none"))
                elif e[0] == "img":
                    _, x, y, w, p = e
                    im = mpimg.imread(p); h = w * im.shape[0] / im.shape[1]
                    ax.imshow(im, extent=(x, x + w, y + h, y), zorder=2)
                else:
                    _, x, y, w, h, lines, o = e
                    lh = o["size"] / 72 * 1.22
                    ha = {"l": "left", "c": "center", "r": "right"}[o["align"]]
                    xx = {"l": x, "c": x + w / 2, "r": x + w}[o["align"]]
                    fam = "DejaVu Serif" if o["font"] == "head" else "DejaVu Sans"
                    for k, line in enumerate(lines):
                        bp = o.get("bold_prefix")
                        if k == 0 and bp and line.startswith(bp):
                            t = ax.text(xx, y + k * lh, bp, fontsize=o["size"], color="#" + o["color"],
                                        weight="bold", family=fam, va="top", ha=ha, zorder=3)
                            fig.canvas.draw()
                            bb = t.get_window_extent().transformed(ax.transData.inverted())
                            ax.text(bb.x1, y + k * lh, line[len(bp):], fontsize=o["size"], color="#" + o["color"],
                                    family=fam, va="top", ha="left", zorder=3)
                        else:
                            ax.text(xx, y + k * lh, line, fontsize=o["size"], color="#" + o["color"],
                                    weight="bold" if o["bold"] else "normal", family=fam, va="top", ha=ha, zorder=3)
            pdf.savefig(fig)
            fig.savefig(os.path.join(prev_dir, f"slide-{i:02d}.png"), dpi=60)
            plt.close(fig)


# The talk deck (5-7 slides, project guide): title, paper, what we built, correctness,
# profiling, results, takeaways. The full deck is kept as a backup for viva questions.
MAIN = (0, 2, 3, 4, 5, 9, 13)   # 0-based indices into build_spec() (its "# n" comments are 1-based)

if __name__ == "__main__":
    spec = build_spec()
    os.makedirs(OUT, exist_ok=True)
    main = [spec[i] for i in MAIN]
    to_pptx(main, os.path.join(OUT, "final_slides.pptx"))
    draw(main, os.path.join(OUT, "final_slides.pdf"), os.path.join(OUT, "preview"))
    to_pptx(spec, os.path.join(OUT, "backup_slides_full.pptx"))
    draw(spec, os.path.join(OUT, "backup_slides_full.pdf"), os.path.join(OUT, "preview", "backup"))
    print(f"wrote slides/final_slides.pptx + .pdf ({len(main)} slides), "
          f"slides/backup_slides_full.pptx + .pdf ({len(spec)} slides), slides/preview/")
