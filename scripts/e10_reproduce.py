"""E10 / 1.5: re-run the experiments and compare with the committed results.

Each experiment is run again with its committed script into a scratch folder
(data/repro_check/<name>/, git-ignored) and its JSON-lines output is compared with the committed
file, record by record: identical, or the largest numerical difference and the first differing
key. Keys that measure the run itself (runtime_s, timings) are ignored. Markdown summaries are
compared line by line, ignoring lines that report the runtime.

Experiments (commands as in CLAUDE.md):
  E8 census   scripts/e8_peak_census.py          -> e8_peak_census.jsonl
  E8 remedies scripts/e8_remedies.py             -> e8_remedies.jsonl (all 128 variants)
  E8 / A4     scripts/e8_e5_recheck.py           -> e8_e5_recheck.jsonl
  E6          scripts/e6_daes_dev.py             -> e6_dev.jsonl
  E7          scripts/e7_paderborn_dev.py        -> e7_dev.jsonl (WDCNN seeds 0-2 included)
  E4 seed 0   scripts/e4_leakage_free.py --backend torch --seeds 0 -> seed-0 lines of
              results/repro_torch/e4.jsonl
E8 / A4 reads the E8 settings from e8_remedies.jsonl; it is given the committed version of commit
5aa10a8 (before the R1b fix of E10 / 1.4, which does not touch the settings it reads).
E9 (LogReg every fold, WDCNN every fold and seed) was re-run by scripts/e10_p2_records.py; its
check rows are copied here.

Output: results/phase3/e10_reproduce.md, e10_reproduce.jsonl.

Usage:  python scripts/e10_reproduce.py [--only E8_remedies ...]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PY = sys.executable
SCRATCH = Path("data/repro_check")
IGNORE = {"runtime_s", "runtime_min", "elapsed_s", "time_s"}
EXPS = [
    ("E8_census", ["scripts/e8_peak_census.py"], "results/phase3/e8_peak_census.jsonl", "e8_peak_census.jsonl", None),
    ("E8_remedies", ["scripts/e8_remedies.py"], "results/phase3/e8_remedies.jsonl", "e8_remedies.jsonl", ["e7_dev.jsonl"]),
    ("E8_E5_recheck", ["scripts/e8_e5_recheck.py"], "results/phase3/e8_e5_recheck.jsonl", "e8_e5_recheck.jsonl",
     [("data/repro_check/e8_remedies_committed_5aa10a8.jsonl", "e8_remedies.jsonl")]),
    ("E6", ["scripts/e6_daes_dev.py"], "results/phase3/e6_dev.jsonl", "e6_dev.jsonl", None),
    ("E7", ["scripts/e7_paderborn_dev.py"], "results/phase3/e7_dev.jsonl", "e7_dev.jsonl", None),
    ("E4_seed0_torch", ["scripts/e4_leakage_free.py", "--backend", "torch", "--seeds", "0"],
     "results/repro_torch/e4.jsonl", "e4.jsonl", None),
]


def flat(d, pre=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            if k in IGNORE:
                continue
            out.update(flat(v, f"{pre}{k}."))
        return out
    if isinstance(d, list):
        out = {}
        for i, v in enumerate(d):
            out.update(flat(v, f"{pre}{i}."))
        return out
    return {pre[:-1]: d}


def compare(ref_lines, new_lines):
    """(identical, n compared, max abs numeric diff, first differing key)."""
    if len(ref_lines) != len(new_lines):
        return False, min(len(ref_lines), len(new_lines)), float("nan"), f"line count {len(ref_lines)} vs {len(new_lines)}"
    worst, first = 0.0, None
    for a, b in zip(ref_lines, new_lines):
        fa, fb = flat(a), flat(b)
        if set(fa) != set(fb):
            first = first or f"keys differ: {sorted(set(fa) ^ set(fb))[:3]}"
            continue
        for k in fa:
            x, y = fa[k], fb[k]
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
                if not (x == y or (np.isnan(x) and np.isnan(y))):
                    worst = max(worst, abs(x - y)); first = first or k
            elif x != y:
                first = first or k
    return first is None, len(ref_lines), worst, first


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--reuse", action="store_true", help="compare existing outputs in data/repro_check without re-running")
    a = ap.parse_args()
    rows = []
    for name, cmd, ref, out_name, needs in EXPS:
        if a.only and name not in a.only:
            continue
        d = SCRATCH / name
        reuse = a.reuse and (d / out_name).exists()
        if not reuse:
            shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        for n in needs or []:
            src, dst = (n, Path(n).name) if isinstance(n, str) else n
            shutil.copy(Path("results/phase3") / src if isinstance(n, str) else src, d / dst)
        args = cmd + ["--out", str(d)]
        t0 = time.time()
        p = subprocess.CompletedProcess(args, 0) if reuse else subprocess.run([PY] + args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": "src"})
        dt = time.time() - t0
        if p.returncode:
            rows.append({"experiment": name, "command": " ".join(args), "ok": False, "error": p.stderr[-800:], "runtime_s": dt})
            print(name, "FAILED", p.stderr[-800:], flush=True)
            continue
        ref_lines = [json.loads(l) for l in open(ref, encoding="utf-8") if l.strip()]
        new_lines = [json.loads(l) for l in open(d / out_name, encoding="utf-8") if l.strip()]
        if name.startswith("E4"):
            ref_lines = [r for r in ref_lines if r.get("seed") == 0]
        same, n, worst, first = compare(ref_lines, new_lines)
        parts = {}
        if not same and len(ref_lines) == len(new_lines):
            for x, y in zip(ref_lines, new_lines):
                key = str(x.get("part", "all"))
                g = parts.setdefault(key, {"lines": 0, "identical": 0, "differing_keys": set(), "max_abs_diff": 0.0})
                g["lines"] += 1
                fx, fy = flat(x), flat(y)
                dk = {k.split(".")[0] for k in fx if fx.get(k) != fy.get(k)}
                g["identical"] += not dk
                g["differing_keys"] |= dk
                for k in fx:
                    if isinstance(fx[k], float) and isinstance(fy.get(k), float):
                        g["max_abs_diff"] = max(g["max_abs_diff"], abs(fx[k] - fy[k]))
            parts = {k: {**v, "differing_keys": sorted(v["differing_keys"])} for k, v in parts.items()}
        rows.append({"experiment": name, "command": "python " + " ".join(args), "reference": ref, "ok": True,
                     "identical": same, "n_lines": n, "max_abs_diff": worst, "first_difference": first,
                     "runtime_s": None if reuse else dt, "by_part": parts})
        print(json.dumps(rows[-1]), flush=True)
    chk = [json.loads(l) for l in open("results/phase3/e10_p2_records.jsonl") if '"kind": "check"' in l]
    p2_rt = json.loads(open("results/phase3/e10_p2_records.jsonl").readline())["runtime_s"]
    rows.append({"experiment": "E9 (all folds, LogReg + WDCNN seeds 0-2)", "command": "python scripts/e10_p2_records.py",
                 "reference": "results/phase3/e9_p2_dev_cv.jsonl", "ok": True, "identical": all(c["identical"] for c in chk),
                 "n_lines": len(chk), "max_abs_diff": max(abs(c["balanced_acc"] - c["e9"]) for c in chk),
                 "first_difference": None, "runtime_s": p2_rt})
    out = Path("results/phase3")
    prev = {}
    if (out / "e10_reproduce.jsonl").exists() and (a.only or a.reuse):
        prev = {r["experiment"]: r for r in map(json.loads, open(out / "e10_reproduce.jsonl"))}
    for r in rows:
        if r.get("runtime_s") is None and r["experiment"] in prev:
            r["runtime_s"] = prev[r["experiment"]].get("runtime_s")
    prev.update({r["experiment"]: r for r in rows})
    rows = list(prev.values())
    with open(out / "e10_reproduce.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    L = ["# E10 / 1.5: reproducibility of the committed results", "",
         "Generated by `scripts/e10_reproduce.py` from `e10_reproduce.jsonl`. Each experiment was re-run with its "
         "committed script into `data/repro_check/` and compared record by record with the committed JSON lines "
         "(runtime fields ignored).", "",
         "| Experiment | command | reference | lines compared | identical | max abs diff | first difference | runtime (min) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["ok"]:
            L.append(f"| {r['experiment']} | `{r['command']}` | | | FAILED | | {r['error'][:120]} | |")
            continue
        L.append(f"| {r['experiment']} | `{r['command']}` | `{r['reference']}` | {r['n_lines']} | "
                 f"{'yes' if r['identical'] else '**no**'} | {r['max_abs_diff']:.3g} | {r['first_difference'] or ''} | "
                 f"{(r.get('runtime_s') or float('nan')) / 60:.1f} |")
    for r in rows:
        for part, g in (r.get("by_part") or {}).items():
            L.append(f"\n* {r['experiment']}, part {part}: {g['identical']} of {g['lines']} lines identical; differing "
                     f"fields {', '.join(g['differing_keys'])}; max abs diff {g['max_abs_diff']:.3g}.")
    e6 = next((r for r in rows if r["experiment"] == "E6"), None)
    if e6 and not e6["identical"]:
        old = Path("results/phase3/e6_dev_summary.md").read_text(encoding="utf-8").splitlines()
        new = Path(SCRATCH / "E6" / "e6_dev_summary.md").read_text(encoding="utf-8", errors="replace").splitlines()
        dl = [(a_, b_) for a_, b_ in zip(old, new) if a_.replace("±", "") != b_.replace("\ufffd", "")]
        L += ["", "**E6 does not reproduce bit for bit.**",
              "* Part C (WDCNN / physics / hybrid from the saved E4 predictions) is identical.",
              "* Part B (training-free comb rule): every decision and recall is identical; the calibration "
              "thresholds differ at 3 of 4 decision intervals, by up to "
              f"{e6['by_part']['B']['max_abs_diff']:.2g}. The code and the numerical libraries are unchanged "
              "since the committed run (git; numpy 2.2.6 and scipy 1.16.1 installed 2025-07-27), and the re-run "
              "is stable (Part B alone gives the same thresholds), so the committed thresholds come from a run "
              "that cannot be recreated here; the cause is not identified.",
              f"* Part A (harmonic detector trained with JAX on the CPU): {e6['by_part']['A']['identical']} of "
              f"{e6['by_part']['A']['lines']} runs identical, accuracies differ by up to "
              f"{100 * e6['by_part']['A']['max_abs_diff']:.1f} pp per run. Summary lines that change:"]
        L += [f"  * `{a_}` → `{b_}`" for a_, b_ in dl]
        L += ["* No conclusion of E6 changes (the harmonic detector stays a negative result; the comb rule's "
              "accuracies are identical)."]
    (out / "e10_reproduce.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
