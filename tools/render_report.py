"""Renders report.md -> report.pdf (A4) via headless Chrome.  Needs: pip install markdown.

    python tools/render_report.py
"""

import os
import subprocess
import sys

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
CSS = """@page{size:A4;margin:16mm 15mm}body{font-family:Helvetica,Arial,sans-serif;font-size:10pt;line-height:1.32;color:#111}
h1{font-size:15pt;margin:0 0 4pt}h2{font-size:12pt;margin:10pt 0 3pt;border-bottom:1px solid #ccc}p,li{margin:2pt 0}
table{border-collapse:collapse;font-size:8.3pt;margin:4pt 0}td,th{border:1px solid #bbb;padding:1.5pt 4pt}th{background:#f0f0f0}
blockquote{margin:4pt 0;padding:3pt 8pt;background:#f6f6f6;border-left:3px solid #888}img{display:block;margin:4pt auto}
code{font-size:8.5pt}ul,ol{margin:2pt 0;padding-left:18pt}"""

with open(os.path.join(ROOT, "report.md")) as f:
    body = markdown.markdown(f.read(), extensions=["tables"])
html_path = os.path.join(ROOT, "report.html")
with open(html_path, "w") as f:
    f.write(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>")
pdf_path = os.path.join(ROOT, "report.pdf")
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}", f"file://{html_path}"], check=True, capture_output=True)
os.remove(html_path)
print("wrote", pdf_path, file=sys.stderr)
