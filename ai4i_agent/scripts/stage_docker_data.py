"""Stage Buoc_E_chunks_hoan_chinh into ai4i_agent/data/ before docker build."""

from __future__ import annotations

import shutil
from pathlib import Path

from agent.schemas import PACKAGE_ROOT

REQUIRED_FILES = ("chunks.jsonl", "parents.jsonl", "index_hinh_bang_muc.json")


def stage_data(src_dir: Path | None = None, dst_dir: Path | None = None) -> Path:
    src = src_dir or (PACKAGE_ROOT.parent / "Buoc_E_chunks_hoan_chinh")
    dst = dst_dir or (PACKAGE_ROOT / "data")
    dst.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_FILES:
        src_file = src / fname
        if not src_file.exists():
            raise FileNotFoundError(f"Missing required source file: {src_file}")
        shutil.copy2(src_file, dst / fname)
    return dst


if __name__ == "__main__":
    out = stage_data()
    print(f"Staged Docker data files to {out}")
