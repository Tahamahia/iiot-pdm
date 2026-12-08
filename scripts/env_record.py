"""Environment record of the interpreter that ran the final test (.venv, results/phase3/NOTES.md,
"Phase 3c execution record"). Read-only: it runs the interpreter and `pip freeze`, reads
.venv/pyvenv.cfg and the install metadata; it installs, removes or changes nothing.

Written to results/env/environment_<date>.txt. Paths are shown relative to the repository
(<repo>) or the user profile (<home>), so the file carries no personal path.

Usage:  .venv/Scripts/python.exe scripts/env_record.py [--date 2026-12-08]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import platform
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FINAL_RUN = dt.datetime(2026, 12, 5, 22, 32, 29)          # results/phase3c/final_test.log, local time
KEY = ["numpy", "scipy", "pandas", "matplotlib", "scikit-learn", "torch", "jax", "jaxlib", "paho-mqtt",
       "pymodbus", "asyncua", "amqtt", "PyYAML", "psutil", "pytest", "pdm"]


def redact(s: str) -> str:
    for p, tag in ((str(REPO), "<repo>"), (str(Path.home()), "<home>")):
        s = s.replace(p, tag).replace(p.replace("\\", "/"), tag)
    return s


def run(*a: str) -> str:
    return subprocess.run([sys.executable, *a], capture_output=True, text=True, encoding="utf-8").stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.date.today().isoformat())
    a = ap.parse_args()
    venv = Path(sys.prefix)
    L = [f"# Environment record {a.date}", "",
         "Interpreter that ran the final test (results/phase3/NOTES.md, Phase 3c execution record: `.venv`).",
         "Recorded read-only by scripts/env_record.py: nothing in the environment was installed, removed or changed.",
         "", "## Interpreter", "",
         f"python {sys.version}", f"implementation {platform.python_implementation()}; platform {platform.platform()}",
         f"executable {sys.executable}", f"sys.prefix {sys.prefix}", f"sys.base_prefix {sys.base_prefix}",
         f"pip: {run('-m', 'pip', '--version').strip()}", f"git HEAD when recorded: "
         + subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip(),
         "", "## .venv/pyvenv.cfg (verbatim)", "", (venv / "pyvenv.cfg").read_text(encoding="utf-8").strip(), ""]
    L += ["## Where the key packages are imported from", "",
          "include-system-site-packages = true: a package not installed in .venv is imported from the base interpreter's",
          "site-packages (this is why the first-attempt traceback in NOTES.md shows numpy under C:\\Python313).", ""]
    for k in KEY:
        try:
            d = md.distribution(k)
        except md.PackageNotFoundError:
            L.append(f"{k:14s} not installed")
            continue
        loc = Path(d.locate_file("")).resolve()
        where = ".venv" if str(loc).startswith(str(venv.resolve())) else "base interpreter"
        L.append(f"{k:14s} {d.version:12s} {where:16s} {loc}")
    changed = []
    for d in md.distributions():
        p = getattr(d, "_path", None)
        if p is not None and Path(p).exists():
            t = dt.datetime.fromtimestamp(Path(p).stat().st_mtime)
            if t > FINAL_RUN:
                changed.append(f"{d.metadata['Name']} {d.version} (metadata modified {t:%Y-%m-%d %H:%M})")
    L += ["", f"## Packages whose install metadata changed after the final run ({FINAL_RUN:%Y-%m-%d %H:%M})", ""]
    L += changed or ["none"]
    L += ["", "## pip freeze --local (installed in .venv itself)", "", run("-m", "pip", "freeze", "--local").strip(),
          "", "## pip freeze (everything this interpreter can import: .venv plus the base interpreter's site-packages)", "",
          run("-m", "pip", "freeze").strip(), ""]
    out = REPO / "results" / "env" / f"environment_{a.date}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(redact("\n".join(L)) + "\n", encoding="utf-8")
    print(out.relative_to(REPO))


if __name__ == "__main__":
    main()
