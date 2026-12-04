#!/usr/bin/env python3
"""Render report/report.md -> report/report.pdf (python-markdown + WeasyPrint)."""
import os, markdown
from weasyprint import HTML
d = os.path.join(os.path.dirname(__file__), "..", "report")
md = open(os.path.join(d, "report.md"), encoding="utf-8").read()
body = markdown.markdown(md, extensions=["tables", "fenced_code"])
css = """
@page { size: A4; margin: 12mm 13mm 13mm 13mm;
        @bottom-center { content: counter(page); font-size: 8pt; color: #666; } }
body { font-family: 'DejaVu Serif', serif; font-size: 9pt; line-height: 1.25; }
h1 { font-size: 15pt; margin: 0 0 4px 0; } h2 { font-size: 11.5pt; margin: 10px 0 3px; border-bottom: 1px solid #ccc; }
h3 { font-size: 10pt; margin: 7px 0 2px; }
table { border-collapse: collapse; margin: 4px 0; font-size: 8.3pt; }
th, td { border: 1px solid #bbb; padding: 1.5px 5px; } th { background: #eee; }
code, pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 8pt; }
pre { background: #f6f6f6; padding: 4px 6px; white-space: pre-wrap; }
img { max-width: 66%; max-height: 58mm; display: block; margin: 3px auto; } .appendix { break-before: page; } p { margin: 3px 0; } ul, ol { margin: 2px 0; padding-left: 18px; }
"""
html = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"
HTML(string=html, base_url=d).write_pdf(os.path.join(d, "report.pdf"))
print("wrote report/report.pdf")
