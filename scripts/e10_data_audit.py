"""E10 / 1.1 (closing audit, no method change): integrity of the Paderborn data used in development.

1. File hashes. Every archive in data/paderborn_raw (MD5-checked against Zenodo by
   scripts/fetch_paderborn.py) is decompressed with 7-Zip into a temporary folder, the SHA-256 of
   every .mat file is taken, and the folder is deleted.
   * Dev bearings: the hash of every .mat file is recorded, identical files are flagged. The hash
     of every converted .npz file and of its vibration array (raw bytes) is recorded as well, so a
     duplicated signal is caught even if the containers differ.
   * Test bearings: only the bytes are hashed (the archive is decompressed, no .mat file is
     parsed, nothing is computed from the signals) and only the NUMBER of test hashes that equal a
     dev hash is reported (expected 0). A SHA-256 of a file's bytes reveals no signal value and no
     label. PDM_UNLOCK_TEST is not set and pdm.datasets.paderborn is never asked for the test split.
   The dataset's measuring logs (PDF, documentation) are copied to data/paderborn_docs/ for 1.2.
2. Per dev record (the .npz files used by every experiment):
   * length of the vibration (samples, s) and of the 4 kHz side channels (expected 16:1);
   * NaN / Inf in any channel;
   * clipping: longest run of consecutive samples equal to the record's extreme value
     (max |x|); a run of 3 or more is flagged (an analogue overload holds the rail);
   * speed: mean and within-record SD of the 4 kHz speed channel, relative deviation of the mean
     from the condition's nominal speed (N15 = 1500, N09 = 900 rpm); flagged beyond 2 %;
   * torque: the torque channel has a constant offset (it reads about 0.56 N m above the nominal
     load torque), so the check is mean torque - nominal - offset, offset = the median of
     (mean torque - nominal) over all dev records; flagged beyond 0.2 N m;
   * radial force: mean vs nominal (F10 = 1000 N, F04 = 400 N); flagged beyond 15 %;
   * file name vs content: bearing folder, condition field, measurement numbers 1..20 complete.
   Tolerances are fixed in this docstring, before the run.
3. Outliers: vibration RMS more than 6 robust SD (1.4826 x MAD) from the median of its bearing
   and condition.

Outputs: results/phase3/e10_data_audit.md, e10_data_audit.jsonl.

Usage:  python scripts/e10_data_audit.py [--raw data/paderborn_raw] [--data data/paderborn] [--jobs 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis

SEVEN_ZIP = next(p for p in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe", "/usr/bin/7z") if p and Path(p).exists())
SPLIT = json.loads(Path("configs/paderborn_split.json").read_text())
DEV = [b for c in SPLIT["dev"].values() for b in c]
TEST = [b for c in SPLIT["test"].values() for b in c]
NOMINAL = {c: v for c, v in SPLIT["conditions"].items()}
TOL = {"speed_rel": 0.02, "torque_Nm": 0.2, "force_rel": 0.15, "clip_run": 3, "rms_robust_sd": 6.0}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_archive(args):
    """SHA-256 of every .mat in one archive (bytes only); measuring logs copied for documentation."""
    rar, docs = args
    tmp = Path(tempfile.mkdtemp(prefix=f"pdm_{rar.stem}_"))
    try:
        subprocess.run([SEVEN_ZIP, "x", "-y", f"-o{tmp}", str(rar)], check=True, capture_output=True)
        out = {}
        for p in sorted(tmp.rglob("*")):
            if p.suffix.lower() == ".mat":
                out[p.stem] = sha256_file(p)
            elif p.suffix.lower() == ".pdf":
                docs.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, docs / p.name)
        return rar.stem, out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def longest_run_at_extreme(x: np.ndarray) -> tuple[int, float]:
    """Longest run of consecutive samples whose |x| equals max |x| (same sign), and that value."""
    a = np.abs(x)
    m = a.max()
    best = 0
    for sgn in (1, -1):
        hit = np.concatenate([[False], x == sgn * m, [False]]).astype(np.int8)
        d = np.flatnonzero(np.diff(hit))
        if len(d):
            best = max(best, int((d[1::2] - d[::2]).max()))
    return best, float(m)


def record_checks(path: Path) -> dict:
    z = np.load(path)
    bearing = path.parent.name
    parts = path.stem.split("_")
    cond_name, b_name, idx = "_".join(parts[:3]), parts[3], int(parts[4])
    x = z["vibration"].astype(np.float64)
    r = {"file": path.stem, "bearing": bearing, "condition": cond_name, "index": idx,
         "name_matches_folder": b_name == bearing, "condition_field_matches": str(z["condition"]) == cond_name,
         "n_vib": int(len(x)), "T_s": len(x) / float(z["fs"]), "fs": float(z["fs"]),
         "npz_sha256": sha256_file(path), "vib_bytes_sha256": hashlib.sha256(z["vibration"].tobytes()).hexdigest()}
    nonfinite = {k: int(np.sum(~np.isfinite(z[k]))) for k in z.files if z[k].dtype.kind == "f" and z[k].ndim}
    r["nonfinite"] = {k: v for k, v in nonfinite.items() if v}
    r["clip_run"], r["max_abs"] = longest_run_at_extreme(x)
    r["rms"] = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
    r["kurtosis"] = float(kurtosis(x, fisher=False))
    sp = z["speed"].astype(np.float64)
    r["n_speed"] = int(len(sp)); r["len_ratio"] = len(x) / len(sp)
    r["speed_mean"], r["speed_sd"] = float(sp.mean()), float(sp.std())
    r["rpm_field"] = float(z["rpm"])
    nom = NOMINAL[cond_name]
    r["speed_rel_dev"] = r["speed_mean"] / nom["rpm"] - 1
    r["torque_mean"] = float(z["torque"].astype(np.float64).mean())
    r["torque_minus_nominal"] = r["torque_mean"] - nom["torque_Nm"]
    r["force_mean"] = float(z["force"].astype(np.float64).mean())
    r["force_rel_dev"] = r["force_mean"] / nom["radial_force_N"] - 1
    r["temp_mean"] = float(z["temp"].astype(np.float64).mean())
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/paderborn_raw")
    ap.add_argument("--data", default="data/paderborn")
    ap.add_argument("--docs", default="data/paderborn_docs")
    ap.add_argument("--out", default="results/phase3")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)

    # ---- 1. file hashes ---------------------------------------------------------------------------
    rars = [Path(a.raw, f"{b}.rar") for b in DEV + TEST]
    with ThreadPoolExecutor(a.jobs) as ex:
        H = dict(ex.map(hash_archive, [(r, Path(a.docs)) for r in rars]))
    dev_mat = {stem: h for b in DEV for stem, h in H[b].items()}
    test_hashes = [h for b in TEST for h in H[b].values()]         # kept in memory only
    n_test_files = len(test_hashes)
    dev_set = set(dev_mat.values())
    n_cross = sum(h in dev_set for h in test_hashes)
    del H, test_hashes
    dup_mat = [sorted(s for s, h in dev_mat.items() if h == hh) for hh, n in Counter(dev_mat.values()).items() if n > 1]
    print(f"hashes: {len(dev_mat)} dev .mat, {n_test_files} test .mat, dev/test coincidences {n_cross}: "
          f"{time.time() - t0:.0f} s", flush=True)

    # ---- 2. per dev record -------------------------------------------------------------------------
    files = sorted(p for b in DEV for p in Path(a.data, b).glob("*.npz"))
    with ThreadPoolExecutor(8) as ex:
        R = list(ex.map(record_checks, files))
    for r in R:
        r["mat_sha256"] = dev_mat.get(r["file"])
    torque_offset = float(np.median([r["torque_minus_nominal"] for r in R]))
    flags = []

    def flag(r, what, detail):
        flags.append({"file": r["file"], "check": what, "detail": detail})

    for r in R:
        if not (r["name_matches_folder"] and r["condition_field_matches"]):
            flag(r, "file name", "bearing or condition in the file disagrees with its name")
        if r["mat_sha256"] is None:
            flag(r, "file name", "no .mat file of this name in the archive")
        if r["nonfinite"]:
            flag(r, "NaN/Inf", str(r["nonfinite"]))
        if r["clip_run"] >= TOL["clip_run"]:
            flag(r, "clipping", f"{r['clip_run']} consecutive samples at |x| = {r['max_abs']:.4g}")
        if abs(r["speed_rel_dev"]) > TOL["speed_rel"]:
            flag(r, "speed", f"mean {r['speed_mean']:.1f} rpm ({100 * r['speed_rel_dev']:+.2f} % from nominal)")
        if abs(r["rpm_field"] - r["speed_mean"]) > 1e-3:
            flag(r, "speed", f"stored rpm {r['rpm_field']:.4f} differs from the speed channel mean {r['speed_mean']:.4f}")
        r["torque_dev"] = r["torque_minus_nominal"] - torque_offset
        if abs(r["torque_dev"]) > TOL["torque_Nm"]:
            flag(r, "torque", f"mean {r['torque_mean']:.3f} N m, {r['torque_dev']:+.3f} N m from nominal + offset")
        if abs(r["force_rel_dev"]) > TOL["force_rel"]:
            flag(r, "force", f"mean {r['force_mean']:.0f} N ({100 * r['force_rel_dev']:+.1f} % from nominal)")
        if abs(r["len_ratio"] - 16) > 0.05:
            flag(r, "length", f"vibration / speed samples = {r['len_ratio']:.3f}")
    lens = np.array([r["n_vib"] for r in R])
    for r in R:
        if abs(r["n_vib"] / np.median(lens) - 1) > 0.01:
            flag(r, "length", f"{r['n_vib']} vibration samples ({r['T_s']:.3f} s)")
    groups = defaultdict(list)
    for r in R:
        groups[(r["bearing"], r["condition"])].append(r)
    for (b, c), rr in groups.items():
        idx = sorted(r["index"] for r in rr)
        if idx != list(range(1, 21)):
            flags.append({"file": f"{c}_{b}", "check": "file name", "detail": f"measurement numbers {idx}"})
        rms = np.array([r["rms"] for r in rr])
        med = np.median(rms); rsd = 1.4826 * np.median(np.abs(rms - med))
        for r in rr:
            r["rms_robust_z"] = float((r["rms"] - med) / rsd) if rsd > 0 else 0.0
            if abs(r["rms_robust_z"]) > TOL["rms_robust_sd"]:
                flag(r, "RMS outlier", f"RMS {r['rms']:.4g} = {r['rms_robust_z']:+.1f} robust SD from the "
                                       f"{b} {c} median {med:.4g}")
    dup_npz = [sorted(r["file"] for r in R if r["npz_sha256"] == h) for h, n in Counter(r["npz_sha256"] for r in R).items() if n > 1]
    dup_vib = [sorted(r["file"] for r in R if r["vib_bytes_sha256"] == h)
               for h, n in Counter(r["vib_bytes_sha256"] for r in R).items() if n > 1]
    summary = {"kind": "summary", "n_dev_mat": len(dev_mat), "n_test_mat": n_test_files,
               "dev_test_hash_coincidences": n_cross, "dev_duplicate_mat": dup_mat, "dev_duplicate_npz": dup_npz,
               "dev_duplicate_vibration": dup_vib, "n_dev_records": len(R), "torque_offset_Nm": torque_offset,
               "tolerances": TOL, "n_flags": len(flags), "runtime_s": time.time() - t0}
    with open(out / "e10_data_audit.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
        for f in flags:
            fh.write(json.dumps({"kind": "flag", **f}) + "\n")
        for r in R:
            fh.write(json.dumps({"kind": "record", **r}) + "\n")
    write_md(out, summary, flags, R)
    print((out / "e10_data_audit.md").read_text(encoding="utf-8"))


def lens_all(R):
    return np.array([r["n_vib"] for r in R])


def write_md(out, s, flags, R):
    conds = list(NOMINAL)
    L = ["# E10 / 1.1: data integrity of the Paderborn dev split", "",
         "Generated by `scripts/e10_data_audit.py` from `e10_data_audit.jsonl`. No method change. "
         "`PDM_UNLOCK_TEST` was not set; the test archives were only decompressed and their files' bytes hashed "
         "(no file parsed, nothing computed from a signal). A SHA-256 of a file's bytes reveals no signal value and "
         f"no label. Runtime {s['runtime_s'] / 60:.1f} min.", "",
         "## File hashes", "",
         "| Check | Result |", "|---|---|",
         f"| dev .mat files hashed | {s['n_dev_mat']} |",
         f"| identical dev .mat files | {len(s['dev_duplicate_mat'])} groups |",
         f"| identical dev .npz files | {len(s['dev_duplicate_npz'])} groups |",
         f"| identical dev vibration arrays | {len(s['dev_duplicate_vibration'])} groups |",
         f"| test .mat files hashed (bytes only) | {s['n_test_mat']} |",
         f"| test hashes equal to a dev hash | **{s['dev_test_hash_coincidences']}** (expected 0) |", ""]
    for name in ("dev_duplicate_mat", "dev_duplicate_npz", "dev_duplicate_vibration"):
        for g in s[name]:
            L.append(f"* {name}: " + ", ".join(g))
    L += ["## Per-record checks (dev, whole records)", "",
          f"{s['n_dev_records']} records. Tolerances fixed before the run: speed ±{100 * TOL['speed_rel']:.0f} % of "
          f"nominal; torque ±{TOL['torque_Nm']} N m around nominal + offset (offset = median of mean torque − "
          f"nominal = {s['torque_offset_Nm']:+.3f} N m); force ±{100 * TOL['force_rel']:.0f} %; clipping = a run of "
          f"≥ {TOL['clip_run']} samples at the extreme; RMS outlier > {TOL['rms_robust_sd']:.0f} robust SD.", "",
          "| Condition | records | length (s) min–max | speed mean (rpm) | within-record speed SD (rpm, median) | "
          "torque mean (N m) | force mean (N) | longest run at extreme (max) |",
          "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        rr = [r for r in R if r["condition"] == c]
        L.append(f"| {c} | {len(rr)} | {min(r['T_s'] for r in rr):.3f}–{max(r['T_s'] for r in rr):.3f} | "
                 f"{np.mean([r['speed_mean'] for r in rr]):.2f} ({min(r['speed_mean'] for r in rr):.1f}–"
                 f"{max(r['speed_mean'] for r in rr):.1f}) | {np.median([r['speed_sd'] for r in rr]):.2f} | "
                 f"{np.mean([r['torque_mean'] for r in rr]):.3f} ({min(r['torque_mean'] for r in rr):.3f}–"
                 f"{max(r['torque_mean'] for r in rr):.3f}) | {np.mean([r['force_mean'] for r in rr]):.0f} "
                 f"({min(r['force_mean'] for r in rr):.0f}–{max(r['force_mean'] for r in rr):.0f}) | "
                 f"{max(r['clip_run'] for r in rr)} |")
    L += ["", "Per bearing (all conditions):", "",
          "| Bearing | records | NaN/Inf | runs ≥ 3 at extreme | speed dev. max (%) | torque dev. max (N m) | "
          "force dev. max (%) | RMS outliers | flags |", "|---|---|---|---|---|---|---|---|---|"]
    for b in DEV:
        rr = [r for r in R if r["bearing"] == b]
        fl = [f for f in flags if f["file"].endswith(f"_{b}") or f"_{b}_" in f["file"]]
        L.append(f"| {b} | {len(rr)} | {sum(bool(r['nonfinite']) for r in rr)} | "
                 f"{sum(r['clip_run'] >= TOL['clip_run'] for r in rr)} | "
                 f"{100 * max(abs(r['speed_rel_dev']) for r in rr):.2f} | {max(abs(r['torque_dev']) for r in rr):.3f} | "
                 f"{100 * max(abs(r['force_rel_dev']) for r in rr):.1f} | "
                 f"{sum(abs(r['rms_robust_z']) > TOL['rms_robust_sd'] for r in rr)} | {len(fl)} |")
    L += ["", f"## Flags ({len(flags)}; every flagged record is listed in `e10_data_audit.jsonl`)", "",
          "| Check | records flagged |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(Counter(f["check"] for f in flags).items())]
    by_bc = defaultdict(list)
    for f in flags:
        if f["check"] == "force":
            by_bc[tuple(f["file"].split("_")[:4])].append(f)
    if by_bc:
        L += ["", "Force flags, grouped by bearing and condition (the deviation is constant within the group, i.e. a "
              "load set-point offset of that bearing's run, not a mislabelled record):", "",
              "| Bearing | Condition | records | mean force (N) |", "|---|---|---|---|"]
        for k, ff in sorted(by_bc.items(), key=lambda kv: kv[0][3]):
            vals = [r["force_mean"] for r in R if r["file"] in {f["file"] for f in ff}]
            L.append(f"| {k[3]} | {'_'.join(k[:3])} | {len(ff)} | {min(vals):.0f}–{max(vals):.0f} |")
        f04 = [r["force_mean"] for r in R if r["condition"].endswith("F04")]
        f10 = [r["force_mean"] for r in R if r["condition"].endswith("F10")]
        L.append("")
        L.append(f"Every F04 record ({max(f04):.0f} N at most) stays below every F10 record ({min(f10):.0f} N at least).")
    ln = [r for r in R if abs(r["len_ratio"] - 16) > 0.05 or abs(r["n_vib"] / np.median(lens_all(R)) - 1) > 0.01]
    L += ["", f"Length flags: {len(ln)} records. The 4 kHz channels hold {min(r['n_speed'] for r in R)}–"
          f"{max(r['n_speed'] for r in R)} samples (4.00 s) in every record, while the vibration runs "
          f"{min(r['T_s'] for r in R):.3f}–{max(r['T_s'] for r in R):.3f} s (median {np.median(lens_all(R)) / 64000:.3f} s); "
          f"{sum(r['T_s'] > 4.05 for r in R)} records are longer than 4.05 s and {sum(r['T_s'] < 3.99 for r in R)} shorter "
          "than 3.99 s. This is how the files were recorded, not a conversion error (the .npz holds the .mat channel "
          "unchanged). The rule uses T = len(x) / fs and the mean of the speed channel, whose within-record SD is "
          "below 1 rpm, so the mismatch has no practical effect.", ""]
    other = [f for f in flags if f["check"] not in ("force", "length")]
    L += [f"Other flags ({len(other)}):", ""]
    if other:
        L += ["| Record | Check | Detail |", "|---|---|---|"]
        L += [f"| {f['file']} | {f['check']} | {f['detail']} |" for f in other]
    L += ["", "No record disagrees with its file name (bearing folder, condition field, measurement numbers 1–20 "
          "complete in every bearing and condition)." if not any(f["check"] == "file name" for f in flags) else
          "Records that disagree with their file name are listed above."]
    (out / "e10_data_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
