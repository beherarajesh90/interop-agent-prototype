"""Stage the live demo as a standalone static bundle (for example a Claude artifact).

Writes dist/artifact/index.html (the demo page, switched to in-browser mode) and
dist/artifact/py/ (the Python package files the page loads into Pyodide).

    python site/build_artifact.py --results https://github.com/beherarajesh90/interop-agent-prototype#results \
        --pyodide-dir dist/pyodide-0.28.3   # needed where the host's policy blocks the CDN
"""
from __future__ import annotations

import argparse
import base64
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "interop_agent"


def build(results: str, out: Path = ROOT / "dist" / "artifact", pyodide_dir: Path | None = None) -> Path:
    page = (PKG / "web" / "index.html").read_text(encoding="utf-8")
    files = re.search(r"const PY_FILES = \[(.*?)\];", page, re.S)
    assert files, "PY_FILES list not found in the demo page"
    names = re.findall(r'"([^"]+)"', files.group(1))
    if out.exists():
        shutil.rmtree(out)
    for name in names:
        # .py.txt: some hosts (Claude artifacts) serve only known file types; the page adds the suffix back
        dest = out / "py" / (name + ".txt" if name.endswith(".py") else name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PKG / name, dest)
    attrs = f'<html lang="en" data-static="1" data-py-base="py/" data-py-suffix=".txt" data-results="{results}"'
    if pyodide_dir:  # hosts that block the CDN (e.g. Claude artifacts) get Pyodide shipped beside the page
        dest = out / "pyodide"
        dest.mkdir(parents=True)
        for f in sorted(Path(pyodide_dir).iterdir()):
            if f.suffix in (".zip", ".whl"):  # archives go out as base64 text; the page decodes them
                (dest / (f.name + ".b64.txt")).write_text(base64.b64encode(f.read_bytes()).decode("ascii"), encoding="ascii")
            else:
                shutil.copyfile(f, dest / f.name)
        attrs += ' data-pyodide="pyodide/" data-packed="1"'
    attrs += ">"
    assert page.count('<html lang="en">') == 1
    (out / "index.html").write_text(page.replace('<html lang="en">', attrs), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="https://github.com/beherarajesh90/interop-agent-prototype#results")
    ap.add_argument("--pyodide-dir", help="folder with a downloaded Pyodide 0.28.3 runtime and the pydantic wheels")
    a = ap.parse_args()
    out = build(a.results, pyodide_dir=Path(a.pyodide_dir) if a.pyodide_dir else None)
    print(out)
    for f in sorted(out.rglob("*")):
        if f.is_file():
            print(" ", f.relative_to(out).as_posix())
