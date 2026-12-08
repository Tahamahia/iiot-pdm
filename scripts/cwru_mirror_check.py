"""Data provenance check: is the CWRU GitHub mirror (XiongMeijing/CWRU-1, read through data/cwru)
identical to the official Case Western Reserve University Bearing Data Center files?

For Normal (baseline, loads 0-3), IR007, OR007@6 and B007 (12 kHz drive end, loads 0-3), the
official file https://engineering.case.edu/sites/default/files/<n>.mat is downloaded into a fresh,
empty directory given on the command line (outside the repository, never committed). The file
number n is the Data Center's numbering (Normal 97-100, IR007 105-108, B007 118-121, OR007@6
130-133 for loads 0-3); the mirror file must contain the variable X<n>_DE_time. Every drive-end
array (*_DE_time) in the mirror file is compared with the same variable in the official file:
exact equality (same shape, dtype and every value), otherwise the maximum absolute difference.
(The official 99.mat, Normal at load 2, holds both X098_* and X099_* arrays; the mirror keeps
both, and both are compared.) Also reported: size and sha256 of both .mat files (containers can
differ in header bytes even when the arrays are identical) and the RPM value stored in each.

Usage:  python -I scripts/cwru_mirror_check.py --official-dir <new empty dir> [--mirror data/cwru]
        python -I scripts/cwru_mirror_check.py --md-only     (rewrite the md from the existing jsonl; no download)
Outputs: results/data_checks/cwru_mirror_check.{md,jsonl}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io as sio

URL = "https://engineering.case.edu/sites/default/files/{n}.mat"
BASE = {"Normal": 97, "IR007": 105, "B007": 118, "OR007@6": 130}       # official file number at load 0
SETS = [("Normal", "Normal", k) for k in range(4)] + [("12k_DE", c, k) for c in ("IR007", "OR007@6", "B007")
                                                      for k in range(4)]
OUT = Path("results/data_checks")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def variables(p: Path) -> dict:
    return {k: v for k, v in sio.loadmat(p).items() if not k.startswith("__")}


def compare(var: str, mm: dict, om: dict) -> dict:
    x_m, x_o = mm[var], om.get(var)
    r = {"variable": var, "samples": int(x_m.size), "mirror_dtype": str(x_m.dtype)}
    if x_o is None:
        return {**r, "official_has_variable": False, "exact_equal": False, "max_abs_diff": None}
    same_shape = x_o.shape == x_m.shape
    return {**r, "official_has_variable": True, "official_shape": list(x_o.shape), "official_dtype": str(x_o.dtype),
            "exact_equal": bool(same_shape and x_o.dtype == x_m.dtype and np.array_equal(x_o, x_m)),
            "max_abs_diff": float(np.max(np.abs(x_o.astype(np.float64) - x_m.astype(np.float64)))) if same_shape else None}


def rpm(m: dict):
    k = [k for k in m if k.endswith("RPM")]
    return float(np.ravel(m[k[0]])[0]) if k else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-dir", help="new empty directory for the official downloads (not with --md-only)")
    ap.add_argument("--mirror", default="data/cwru")
    ap.add_argument("--md-only", action="store_true", help="rewrite the md from the existing jsonl (no download)")
    a = ap.parse_args()
    if a.md_only:
        rows = [json.loads(l) for l in (OUT / "cwru_mirror_check.jsonl").read_text(encoding="utf-8").splitlines()]
        write_md(rows[0], rows[1:])
        return
    if not a.official_dir:
        ap.error("--official-dir is required (or --md-only)")
    off_dir = Path(a.official_dir)
    off_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for sub, cls, load in SETS:
        n = BASE[cls] + load
        mp = Path(a.mirror, sub, f"{cls}_{load}.mat")
        op = off_dir / f"{n}.mat"
        if not op.exists():
            urllib.request.urlretrieve(URL.format(n=n), op)
            time.sleep(0.5)
        mm, om = variables(mp), variables(op)
        des = sorted(k for k in mm if k.endswith("_DE_time"))
        assert f"X{n:03d}_DE_time" in des, (mp, des)
        f = {"set": f"{sub}/{cls}_{load}", "class": cls, "load_hp": load, "file_number": n, "url": URL.format(n=n),
             "mirror_file": mp.as_posix(), "mirror_bytes": mp.stat().st_size, "mirror_sha256": sha(mp),
             "official_bytes": op.stat().st_size, "official_sha256": sha(op),
             "mirror_variables": sorted(mm), "official_variables": sorted(om),
             "rpm_mirror": rpm(mm), "rpm_official": rpm(om), "arrays": [compare(v, mm, om) for v in des]}
        f["byte_identical"] = f["mirror_sha256"] == f["official_sha256"]
        files.append(f)
        for r in f["arrays"]:
            print(f"{f['set']:<20} {r['variable']:<14} equal {r['exact_equal']}  bytes identical {f['byte_identical']}", flush=True)
    arrays = [r for f in files for r in f["arrays"]]
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"kind": "cwru_mirror_check", "date": time.strftime("%Y-%m-%d"), "mirror": "github.com/XiongMeijing/CWRU-1",
            "official": "engineering.case.edu/bearingdatacenter", "n_files": len(files), "n_arrays": len(arrays),
            "n_arrays_exact_equal": sum(r["exact_equal"] for r in arrays),
            "n_files_byte_identical": sum(f["byte_identical"] for f in files),
            "n_files_same_variables": sum(f["mirror_variables"] == f["official_variables"] for f in files)}
    (OUT / "cwru_mirror_check.jsonl").write_text("\n".join(json.dumps(x) for x in [meta] + files) + "\n", encoding="utf-8")
    write_md(meta, files)


def write_md(meta: dict, files: list[dict]):
    """cwru_mirror_check.md from the jsonl rows (every number and note is read from them)."""
    L = ["# CWRU mirror check: GitHub mirror vs official Bearing Data Center files", "",
         f"Generated by `scripts/cwru_mirror_check.py` from `cwru_mirror_check.jsonl` (check run on {meta['date']}).", "",
         "* Mirror: `github.com/XiongMeijing/CWRU-1`, read through `data/cwru` as `scripts/fetch_cwru.py` sets it up.",
         "* Official: `https://engineering.case.edu/sites/default/files/<n>.mat` (Case Western Reserve University Bearing "
         "Data Center), downloaded into a scratch directory outside the repository (not committed).",
         "* Files: Normal baseline and 12 kHz drive-end IR007, OR007@6, B007, loads 0–3 (official numbers 97–100, "
         "105–108, 130–133, 118–121).",
         "* Compared: every drive-end array `X<n>_DE_time` in the mirror file against the same variable in the official "
         "file (shape, dtype, every value); otherwise the maximum absolute difference.", "",
         f"**Result: {meta['n_arrays_exact_equal']} of {meta['n_arrays']} drive-end arrays are exactly equal; "
         f"{meta['n_files_byte_identical']} of {meta['n_files']} .mat files are byte-identical; "
         f"{meta['n_files_same_variables']} of {meta['n_files']} files hold the same variables.**", "",
         "| Mirror file | load (hp) | official file | variable | samples | exactly equal | max abs diff | RPM mirror / official | "
         "bytes mirror / official | byte-identical | sha256 official (12) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "–" if v is None else f"{v:g}"
    for f in files:
        for r in f["arrays"]:
            L.append(f"| {f['set']} | {f['load_hp']} | {f['file_number']}.mat | `{r['variable']}` | {r['samples']} | "
                     f"{'**yes**' if r['exact_equal'] else '**no**'} | {fmt(r['max_abs_diff'])} | "
                     f"{fmt(f['rpm_mirror'])} / {fmt(f['rpm_official'])} | {f['mirror_bytes']} / {f['official_bytes']} | "
                     f"{'yes' if f['byte_identical'] else 'no'} | {f['official_sha256'][:12]} |")
    diff = [f for f in files if f["mirror_variables"] != f["official_variables"]]
    multi = [f for f in files if len(f["arrays"]) > 1]
    no_rpm = [f for f in files if f["rpm_mirror"] is None and f["rpm_official"] is None]
    names = lambda fs: ", ".join(f"{f['file_number']}.mat ({f['class']}, load {f['load_hp']})" for f in fs)
    L += ["", "Variables per file: " + ("identical in the mirror and official file for every pair." if not diff else
          "differ for " + "; ".join(f"{f['set']} (mirror {f['mirror_variables']}, official {f['official_variables']})"
                                    for f in diff) + "."), "", "Notes:", ""]
    if multi:
        L.append("* " + "; ".join(f"The official {f['file_number']}.mat ({f['class']}, load {f['load_hp']}) contains "
                                  + " and ".join(f"`{r['variable'].split('_')[0]}_*`" for r in f["arrays"]) + " arrays"
                                  for f in multi) + "; the mirror keeps the file as it is.")
    if no_rpm:
        L.append(f"* No RPM variable in the official or the mirror file: {names(no_rpm)}. The project uses the Data "
                 "Center's nominal speed for these (`pdm.datasets.cwru.NOMINAL_RPM`).")
    L.append("* The Normal baseline is sampled at 48 kHz (the Data Center's description); the project resamples it to "
             "12 kHz in code (`target_fs=12000`), so the stored arrays are compared as they are.")
    L.append("")
    (OUT / "cwru_mirror_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
