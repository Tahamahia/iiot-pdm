"""Download the CWRU bearing data used in this project and link it as data/cwru.

Sparse, shallow clone of the public mirror github.com/XiongMeijing/CWRU-1 with only
Data/12k_DE, Data/12k_FE, Data/48k_DE and Data/Normal (~480 MB), then data/cwru is
linked to the mirror's Data folder: a directory junction on Windows (no admin rights
or Developer Mode needed, unlike symlinks), a symlink elsewhere. Does nothing if
data/cwru already exists.

Usage:  python scripts/fetch_cwru.py [--mirror data/cwru_mirror] [--link data/cwru]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/XiongMeijing/CWRU-1"
FOLDERS = ["Data/12k_DE/*", "Data/12k_FE/*", "Data/48k_DE/*", "Data/Normal/*"]


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", default="data/cwru_mirror", help="where to clone the mirror")
    ap.add_argument("--link", default="data/cwru", help="link that the code reads the data from")
    a = ap.parse_args()
    mirror, link = Path(a.mirror), Path(a.link)

    if os.path.lexists(link):
        print(f"{link} already exists; nothing to do")
        return 0

    if not (mirror / ".git").exists():
        mirror.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO, str(mirror))
    git("-C", str(mirror), "sparse-checkout", "set", "--no-cone", *FOLDERS)
    git("-C", str(mirror), "checkout")

    target = (mirror / "Data").resolve()
    link.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True)
    else:
        link.symlink_to(target, target_is_directory=True)

    for sub in ("Normal", "12k_DE", "12k_FE", "48k_DE"):
        print(f"{sub}: {len(list((link / sub).glob('*.mat')))} files")
    print(f"CWRU data ready in {link}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
