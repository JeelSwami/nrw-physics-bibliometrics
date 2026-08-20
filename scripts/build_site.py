"""
Inline the analysis output into the site template.

The result is a single self-contained page. That matters twice over: GitHub
Pages serves it with no build step, and it also works anywhere that blocks
cross-file requests. Because the data comes straight out of the notebook
export, the site cannot drift away from the analysis.

Run:  python3 scripts/build_site.py   (after build_notebook.py)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "scripts" / "site_template.html"
DATA = ROOT / "docs" / "data" / "analysis.json"
OUT = ROOT / "docs" / "index.html"


def main() -> None:
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    # Compact, ASCII escaped, and with the closing-tag sequence neutralised.
    # ASCII matters: the page carries no charset declaration of its own, so any
    # raw UTF-8 byte would render as mojibake wherever the host assumes latin-1.
    blob = (json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
            .replace("</", "<\\/"))

    html = TEMPLATE.read_text(encoding="utf-8")
    if "__DATA__" not in html:
        raise SystemExit("template is missing the __DATA__ placeholder")
    OUT.write_text(html.replace("__DATA__", blob), encoding="utf-8")

    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} kB, "
          f"{len(payload['institutions'])} institutions, "
          f"{payload['meta']['n_works']:,} articles)")


if __name__ == "__main__":
    main()
