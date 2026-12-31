"""Zip the code (no data, no models) for upload to Kaggle or Colab as a private dataset.

Usage:
    uv run python -I scripts/make_code_bundle.py
Writes dist/sar-flood-mapping-code.zip. See docs/RUN_ON_KAGGLE.md.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

INCLUDE = [
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "LICENSE",
    "src",
    "scripts",
    "configs",
    "tests",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache"}


def main() -> None:
    out = Path("dist/sar-flood-mapping-code.zip")
    out.parent.mkdir(exist_ok=True)
    files = []
    for item in INCLUDE:
        path = Path(item)
        if path.is_file():
            files.append(path)
        else:
            files += [p for p in path.rglob("*") if p.is_file() and not SKIP_PARTS & set(p.parts)]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(files):
            zf.write(p, Path("sar-flood-mapping") / p)
    print(f"Wrote {out} ({len(files)} files, {out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
