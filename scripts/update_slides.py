#!/usr/bin/env python3
"""Refresh slides/final_slides.pptx text + result tables from results/final/summary.csv.
Keeps the deck's existing styling (edits text of existing runs only)."""
import csv, os
from pptx import Presentation
from pptx.util import Inches

root = os.path.join(os.path.dirname(__file__), "..")
rows = list(csv.DictReader(open(os.path.join(root, "results/final/summary.csv"))))
R = {(r["experiment"], r["variant"]): r for r in rows}
med = lambda e, v: float(R[(e, v)]["median_s"])
teps = lambda e, v: R[(e, v)]["harm_teps"]
seq = med("E1", "seq")

def set_par(par, text):
    runs = par.runs
    if not runs: par.text = text; return
    runs[0].text = text
    for r in runs[1:]: r._r.getparent().remove(r._r)

def set_tf(tf, lines):
    pars = tf.paragraphs
    for i, line in enumerate(lines):
        if i < len(pars): set_par(pars[i], line)
        else:
            p = tf.add_paragraph(); p.text = line
            if pars[0].runs and pars[0].runs[0].font.size: p.runs[0].font.size = pars[-1].runs[0].font.size if pars[-1].runs else None
    for p in pars[len(lines):]: p._p.getparent().remove(p._p)

def set_table(tbl, data):
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            if i < len(tbl.rows) and j < len(tbl.columns):
                c = tbl.cell(i, j)
                set_par(c.text_frame.paragraphs[0], str(val))

prs = Presentation(os.path.join(root, "slides/final_slides.pptx"))
S = prs.slides
shape = lambda s, name: next(sh for sh in s.shapes if sh.name == name)

# slide 2: problem table
set_table(shape(S[1], "Table 5").table, [
    ["Challenge", "Impact on naive distributed BFS", "Paper 16 / our answer"],
    ["Irregular memory access", "random reads into frontier bitmaps", "Bitmap-CSR O(1) lookup, AVX2 super-block skip"],
    ["Communication volume", "naive: world Allreduce of n bits + n ints / level", "2-D exchange: row Allreduce (n/R) + col Allgatherv"],
    ["Hub vertices (power law)", "same v pushed once per frontier neighbour", "direction switching + atomic dedup of (v,parent)"]])

# slide 3: correct the Bitmap-CSR description
set_tf(shape(S[2], "TextBox 9").text_frame, [
    "3. Bitmap-CSR (Paper 16 §4.1)",
    "Row starts stored only for NON-EMPTY rows + 1-bit/row bitmap + 64-bit prefix per word. "
    "row = prefix[r/64] + popcount(bitmap[r/64] & mask): O(1). Smaller than CSR iff non-empty-row "
    "density ρ < ρ* = 93.75 % (our 4-byte row starts) → density gate."])

# slide 4: executables + extensions
set_table(shape(S[3], "Table 4").table, [
    ["Executable", "Role", "Key features"],
    ["seq_bfs", "Oracle + T_serial", "CSR, direction-optimizing BFS (α=15, β=18)"],
    ["p16_csr_mpi", "Naive 2-D baseline", "plain CSR, world Allreduce of bitmap + parent[n]"],
    ["p16_base_mpi", "Paper 16 core", "Bitmap-CSR, 1 Alltoallv/level, 2-D exchange, OpenMP"],
    ["p16_opt_hybrid", "Ours (no flags = base)", "--nonblocking --simd --adaptive --density-gate --dedup"]])
set_table(shape(S[3], "Table 5").table, [
    ["Extension", "Owner", "Key technique"],
    ["Ext.1 --nonblocking", "Irtaza Kazmi", "8-chunk bottom-up, MPI_Iallreduce(row_comm) overlaps next chunk (FUNNELED)"],
    ["Ext.2 --simd (+--dedup)", "Zeeshan Sajid", "256-row vptest skip + 8-wide vpgatherdd probe; atomic claim dedup"],
    ["Ext.3 --adaptive / gate", "Taha Yousuf", "growth/density-guarded switch on non-isolated counts; ρ* storage gate"]])

# slide 5: audit & fixes
s5 = S[4]
set_tf(shape(s5, "TextBox 2").text_frame, ["Self-Audit: Bugs Found & Fixed", "Earlier numbers withdrawn — everything re-measured"])
set_tf(shape(s5, "TextBox 5").text_frame, ["Fix 1: Wrong Alltoallv destination",
    "// BUG: pairs sent to col_comm[col_block(v)] (only right on square grids)\x0b"
    "// FIX: send to the ROW owner of v in my column\x0b"
    "dst = row_block_of(v);   // col_comm ordered by row\x0b"
    "tested on 1x2 2x1 2x4 4x2 3x3 4x4 grids"])
set_tf(shape(s5, "TextBox 7").text_frame, ["Fix 2: Extensions that did not run",
    "// --adaptive locked top-down at level 0 (never BU)\x0b"
    "// --all skipped SIMD (non-blocking branch first)\x0b"
    "// 'non-blocking' reduced the WHOLE bitmap per chunk (5x volume)\x0b"
    "// FIX: chunk = own row slice only; one kernel for all paths"])
set_tf(shape(s5, "TextBox 9").text_frame, ["Fix 3: Races & metrics",
    "• OpenMP bottom-up did non-atomic |= on shared words → atomic fetch_or / one owner thread per 256 rows.\x0b"
    "• Seq 'TEPS' was roots/time; roots were always IDs 0–40 → Graph500 TEPS, shared random roots, median time.\x0b"
    "• Validator now also demands exact BFS depth = sequential distance."])

# slide 6: results
s6 = S[5]
set_tf(shape(s6, "TextBox 2").text_frame, ["Experimental Results (R-MAT scale 20, 16 roots, median)",
    "i7-13850HX, ≤16 cores · timed runs use --no-validate; correctness proven by the test matrix"])
def row(label, grid, e, v):
    t = med(e, v); return [label, grid, f"{t*1e3:.2f}", teps(e, v), f"{seq/t:.2f}×", R[(e, v)]["comm_pct"] or "—", "✓"]
data = [["Variant", "Grid×thr", "Median (ms)", "Harm. TEPS", "Speedup vs seq", "Comm %", "Tested"],
        ["seq_bfs", "1×1", f"{seq*1e3:.2f}", teps("E1", "seq"), "1.00×", "—", "✓"],
        row("p16_csr_mpi", "2×2×1", "E2", "csr_2x2"),
        row("p16_base_mpi", "1×1×16", "E2", "base_1x1"),
        row("p16_base_mpi", "2×2×4", "E2", "base_2x2"),
        row("opt --all", "1×1×16", "E2", "opt_1x1"),
        row("opt --all", "2×2×4", "E2", "opt_2x2"),
        row("opt --all", "4×4×1", "E2", "opt_4x4"),
        row("opt --dedup only", "2×2×4", "E3", "opt_dedup"),
        row("opt --simd only", "2×2×4", "E3", "opt_simd")]
set_table(shape(s6, "Table 4").table, data)
best = min(("opt_1x1", "opt_1x2", "opt_2x2", "opt_2x4", "opt_4x4"), key=lambda v: med("E2", v))
set_tf(shape(s6, "TextBox 5").text_frame, [
    f"• Best: opt --all {best[4:]} = {seq/med('E2', best):.2f}× faster than the sequential oracle; base never beats seq on one node.",
    f"• Road-like graph (|V|≈1M, high diameter): opt --all {med('E4','opt_all')*1e3:.0f} ms vs base {med('E4','base')*1e3:.0f} ms vs seq {med('E4','seq')*1e3:.0f} ms."])

# slide 7: conclusion
set_tf(shape(S[6], "TextBox 4").text_frame, [
    "• 4 from-scratch executables; 1 + 4×8×9 = 289-configuration test matrix (8 grid shapes incl. non-square) passes with exact BFS depths.",
    "• 2-D exchange + Bitmap-CSR reproduce Paper 16's core on one node; profiling showed duplicate top-down pairs and per-row scans, not MPI, dominate.",
    f"• Our extensions turn base ({med('E2','base_2x2')*1e3:.1f} ms) into {med('E2','opt_2x2')*1e3:.1f} ms on 2×2×4 — {med('E2','base_2x2')/med('E2','opt_2x2'):.1f}× (largest gains: dedup, SIMD skip).",
    "• Limitations: single shared-memory node (MPI = shared-mem copies), no physical reordering, no ring rotation, synthetic road graph instead of SNAP."])
prs.save(os.path.join(root, "slides/final_slides.pptx"))
print("slides updated")
