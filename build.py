"""
Build viz/index.html from viz/template.html, model.py and viz/bridge.py.

The page runs model.py itself (in the browser, via Pyodide), so after editing
the model, rebuild and reload:

    python build.py
"""

from pathlib import Path

ROOT = Path(__file__).parent


def main():
    page = (ROOT / "viz" / "template.html").read_text()
    for marker, path in [("{{MODEL_PY}}", ROOT / "model.py"),
                         ("{{BRIDGE_PY}}", ROOT / "viz" / "bridge.py")]:
        source = path.read_text()
        # The source sits inside a <script> tag, which ends at the first "</".
        assert "</" not in source, f"{path.name} contains '</', which would end the <script> tag"
        page = page.replace(marker, source)
    out = ROOT / "viz" / "index.html"
    out.write_text(page)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
