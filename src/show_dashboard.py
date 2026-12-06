"""Show the plain-English dashboard INSIDE a Jupyter / Colab notebook.

    import sys; sys.path.insert(0, "src")
    from show_dashboard import show
    show()          # (re)builds the dashboard from results/tables and displays it under the cell
"""
import html as _html, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def show(rebuild: bool = True, height: int = 5200):
    from IPython.display import HTML, display
    if rebuild:
        for s in ("export_dashboard_data.py", "build_dashboard.py"):
            subprocess.run([sys.executable, str(ROOT / "src" / s)], check=True, cwd=str(ROOT / "src"), capture_output=True)
    page = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    # srcdoc iframe isolates the page's CSS/JS from the notebook; the page posts its height so the frame fits exactly
    display(HTML(
        f'<iframe id="dash" srcdoc="{_html.escape(page, quote=True)}" style="width:100%;height:{height}px;border:0"></iframe>'
        "<script>window.addEventListener('message',e=>{if(e.data&&e.data.dashH){document.getElementById('dash').style.height=(e.data.dashH+8)+'px'}})</script>"))


if __name__ == "__main__":
    print("Use inside a notebook:  from show_dashboard import show; show()")
