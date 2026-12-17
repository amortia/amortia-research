#!/usr/bin/env python3
"""Compile a Technical Note's LaTeX paper via tectonic and sync assets to ../amortia/site/research/."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SITE_RESEARCH = ROOT.parent / "amortia" / "site" / "research"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile and publish an Amortia Technical Note.")
    parser.add_argument("note_dir", help="Subdirectory under papers/ (e.g., tn05_latency_pid)")
    parser.add_argument(
        "--site-research",
        type=Path,
        default=DEFAULT_SITE_RESEARCH,
        help="Destination site/research directory in the amortia repo",
    )
    parser.add_argument("--no-copy", action="store_true", help="Compile PDF in place without syncing to site/")
    args = parser.parse_args()

    paper_dir = ROOT / "papers" / args.note_dir
    if not paper_dir.is_dir():
        print(f"Error: {paper_dir} does not exist", file=sys.stderr)
        return 1

    tex_files = sorted(paper_dir.glob("*.tex"))
    if len(tex_files) != 1:
        print(f"Error: expected exactly 1 .tex file in {paper_dir}, found {len(tex_files)}", file=sys.stderr)
        return 1

    tex_path = tex_files[0]
    out_dir = paper_dir if args.no_copy else (args.site_research / "papers")
    out_dir.mkdir(parents=True, exist_ok=True)

    tectonic = shutil.which("tectonic") or "/opt/homebrew/bin/tectonic"
    cmd = [tectonic, "-o", str(out_dir), str(tex_path)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    if not args.no_copy:
        assets_dir = args.site_research / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        for png in sorted(paper_dir.glob("*-dark.png")):
            dest = assets_dir / png.name
            shutil.copy2(png, dest)
            print(f"Synced chart -> {dest}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
