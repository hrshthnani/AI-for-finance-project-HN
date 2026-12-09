"""Build the submission PDF: python paper/build_pdf.py  (needs pandoc + google-chrome)."""
import re, subprocess, pathlib
here = pathlib.Path(__file__).parent
root = here.parent
t = (here/'manuscript.md').read_text()
body = t.split('## 1. Introduction')[1].split('## Annex A')[0]
out = []
for l in body.splitlines():
    s = l.strip()
    if s.startswith('|') or s.startswith('![') or s.startswith('**Table'):
        continue
    out.append(re.sub(r'[#*`]', '', l))
words = len(' '.join(out).split())
print('main-text words:', words)
(here/'_tmp.md').write_text(t.replace('@@WORDS@@', f'{words:,}'))
css = """
@page{size:A4;margin:22mm 20mm}
body{font-family:Georgia,'Times New Roman',serif;font-size:11pt;line-height:1.45;color:#111}
h2{font-size:15pt;margin-top:1.4em;border-bottom:1px solid #999;padding-bottom:2px}
h3{font-size:12pt;margin-top:1.1em;break-after:avoid}table{break-inside:avoid}
table{border-collapse:collapse;margin:8px 0 12px;font-size:9.5pt;width:100%}
th,td{border:1px solid #999;padding:3px 6px;text-align:left}
th{background:#eee}
img{max-width:100%;display:block;margin:6px auto}
figure{margin:8px 0;text-align:center}figcaption{font-size:9.5pt;font-style:italic}
.cover{margin-top:70mm}.ctitle{font-size:22pt;font-weight:bold;line-height:1.3;margin-bottom:30px}
.covertable{font-size:12pt;width:100%}.covertable td{border:none;border-bottom:1px solid #ccc;padding:8px 4px}
.covertable td:first-child{font-weight:bold;width:34%}
.pb{break-after:page;height:1px}
"""
(here/'_style.css').write_text(css)
subprocess.run(['pandoc', str(here/'_tmp.md'), '-f', 'markdown+raw_html+implicit_figures', '-t', 'html5', '-s',
 '--metadata', 'pagetitle=Manuscript', '-c', str(here/'_style.css'), '--resource-path', str(root), '-o', str(here/'_tmp.html'),
 '--self-contained'], check=True)
pdf = here/'Pappu_Harshith_Capstone_Manuscript.pdf'
subprocess.run(['google-chrome', '--headless', '--no-sandbox', '--disable-gpu', '--no-pdf-header-footer',
 f'--print-to-pdf={pdf}', str(here/'_tmp.html')], check=True, capture_output=True)
for f in ('_tmp.md', '_tmp.html', '_style.css'):
    (here/f).unlink()
print(pdf)
