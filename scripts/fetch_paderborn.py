"""Download the Paderborn bearing archives of the pre-registered split and convert them to .npz.

Source: the CC BY 4.0 mirror https://doi.org/10.5281/zenodo.15845309 (31 .rar archives with MD5
sums). Only the 28 bearings listed in configs/paderborn_split.json (dev + test) are fetched; the
excluded ones are not. For each archive:
  1. download to data/paderborn_raw/<bearing>.rar (resumed with HTTP Range after a network error);
  2. verify its MD5 against the Zenodo record (a mismatch deletes the file and retries once);
  3. extract with 7-Zip (install: winget install 7zip.7zip);
  4. convert each measurement <condition>_<bearing>_<n>.mat to data/paderborn/<bearing>/<stem>.npz:
       vibration  float32, the accelerometer signal (channel "vibration_1")
       fs         its sampling rate in Hz (from the raster name, see RASTER_FS)
       rpm        mean measured shaft speed in rev/min (channel "speed")
       condition  operating-condition code, e.g. N15_M07_F10
       speed, current, torque, force, temp   side channels (float32), each with its own *_fs
                  (speed = shaft speed in rev/min at 4 kHz; current = phase current 1 at 64 kHz)
     Files that cannot be read are logged, not fatal.
The extracted .mat files are deleted after conversion (the .rar stays). Everything under data/ is
git-ignored. The MD5 log (one line per archive) is written to results/phase3/paderborn_md5.log.

Conversion of a .mat file: each file holds one struct named after the file, whose fields X and Y
are lists of channels with Name, Raster and Data (Lessmeier et al. 2016). The channel names are
read from the file, not assumed; run with --inspect to print them for one file.

Usage:  python scripts/fetch_paderborn.py [--only K001 ...] [--inspect] [--jobs 6]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

RECORD_API = "https://zenodo.org/api/records/{record}"
SEVEN_ZIP = [shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe", "/usr/bin/7z"]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, size: int, tries: int = 30) -> None:
    """Download url to dest, resuming with an HTTP Range request after any network error."""
    for attempt in range(tries):
        have = dest.stat().st_size if dest.exists() else 0
        if have == size:
            return
        if have > size:
            dest.unlink(); have = 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab" if have else "wb") as f:
                if have and r.status != 206:      # server ignored the range: start over
                    f.truncate(0)
                shutil.copyfileobj(r, f, 1 << 20)
        except Exception as e:                    # noqa: BLE001 - any network error: resume
            print(f"    {dest.name}: {type(e).__name__} at {dest.stat().st_size if dest.exists() else 0} "
                  f"of {size} bytes, resuming ({attempt + 1}/{tries})", flush=True)
            time.sleep(min(2 * (attempt + 1), 20))
    if not dest.exists() or dest.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: download incomplete after {tries} attempts")


def channels(mat_path: Path) -> dict:
    """{channel name: (raster, data)} for every channel in X and Y of one Paderborn .mat file."""
    from scipy.io import loadmat
    m = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    rec = next(v for k, v in m.items() if not k.startswith("__"))
    out = {}
    for group in ("X", "Y"):
        for ch in np.atleast_1d(getattr(rec, group)):
            out[str(ch.Name)] = (str(ch.Raster), np.asarray(ch.Data, np.float64).ravel())
    return out


# Sampling rate of each raster (Lessmeier et al. 2016): vibration and phase currents 64 kHz,
# mechanical channels (speed, torque, force) 4 kHz, temperatures 1 Hz. The records are about,
# not exactly, 4 s long (e.g. 256 823 vibration samples), so fs is not derived from the length.
RASTER_FS = {"HostService": 64_000, "Mech_4kHz": 4_000, "Temp_1Hz": 1}


# Side channels stored next to the vibration (name in the file -> key in the npz). Each key K is
# saved as float32 with its own sampling rate K_fs (from its raster). Missing channels are skipped.
SIDE = {"speed": "speed", "phase_current_1": "current", "torque": "torque", "force": "force",
        "temp_2_bearing_module": "temp"}
CONVERTED_VERSION = "v2"   # v2: + speed, phase current 1, torque, force, bearing temperature


def convert(mat_path: Path, out_dir: Path) -> dict:
    ch = channels(mat_path)
    raster, vib = ch["vibration_1"]
    speed = ch["speed"][1]
    stem = mat_path.stem
    cond = "_".join(stem.split("_")[:3])
    fs = RASTER_FS[raster]
    rec = {"vibration": vib.astype(np.float32), "fs": np.float64(fs), "rpm": np.float64(speed.mean()),
           "condition": np.str_(cond)}
    for name, key in SIDE.items():
        if name in ch:
            r, data = ch[name]
            rec[key] = data.astype(np.float32)
            rec[f"{key}_fs"] = np.float64(RASTER_FS[r])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{stem}.npz", **rec)
    return {"file": stem, "fs": fs, "rpm": float(speed.mean()), "n": int(len(vib))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="configs/paderborn_split.json")
    ap.add_argument("--raw", default="data/paderborn_raw")
    ap.add_argument("--out", default="data/paderborn")
    ap.add_argument("--md5-log", default="results/phase3/paderborn_md5.log")
    ap.add_argument("--only", nargs="*", default=None, help="only these bearings (default: all 28 of the split)")
    ap.add_argument("--inspect", action="store_true", help="print the channels of the first .mat file and stop")
    ap.add_argument("--jobs", type=int, default=6,
                    help="parallel downloads (Zenodo limits the rate per connection); verification, "
                         "extraction and conversion stay sequential")
    a = ap.parse_args()
    split = json.loads(Path(a.split).read_text())
    wanted = [b for part in ("dev", "test") for cls in split[part].values() for b in cls]
    if a.only:
        wanted = [b for b in wanted if b in a.only]
    rec = json.loads(urllib.request.urlopen(RECORD_API.format(record=split["source"]["zenodo_record"]),
                                            timeout=60).read())
    files = {f["key"]: f for f in rec["files"]}
    missing = [b for b in wanted if f"{b}.rar" not in files]
    if missing:
        sys.exit(f"not in the Zenodo record: {missing}")
    seven = next((p for p in SEVEN_ZIP if p and Path(p).exists()), None)
    if seven is None:
        sys.exit("7-Zip not found: install it (Windows: winget install 7zip.7zip)")
    raw, out = Path(a.raw), Path(a.out)
    raw.mkdir(parents=True, exist_ok=True)
    log_path = Path(a.md5_log); log_path.parent.mkdir(parents=True, exist_ok=True)
    md5_lines = {l.split()[1]: l for l in log_path.read_text().splitlines()} if log_path.exists() else {}
    bad = []
    if a.jobs > 1 and not a.inspect:
        from concurrent.futures import ThreadPoolExecutor

        def fetch(b):
            f = files[f"{b}.rar"]
            try:
                download(f["links"]["self"], raw / f"{b}.rar", f["size"])
            except Exception as e:                # noqa: BLE001 - retried in the sequential loop
                print(f"[{b}] parallel download failed: {e}", flush=True)

        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(fetch, wanted))
    for b in wanted:
        f = files[f"{b}.rar"]
        dest = raw / f"{b}.rar"
        expect = f["checksum"].split(":", 1)[1]
        for attempt in (1, 2):
            print(f"[{b}] {f['size'] / 1e6:.0f} MB", flush=True)
            download(f["links"]["self"], dest, f["size"])
            got = md5sum(dest)
            if got == expect:
                break
            print(f"[{b}] MD5 mismatch ({got} != {expect}), re-downloading", flush=True)
            dest.unlink()
        status = "OK" if got == expect else "FAIL"
        md5_lines[f"{b}.rar"] = f"{status} {b}.rar {f['size']} expected={expect} got={got}"
        log_path.write_text("\n".join(md5_lines[k] for k in sorted(md5_lines)) + "\n")
        if status != "OK":
            bad.append((b, "md5")); continue
        done = out / b / ".converted"
        if done.exists() and not a.inspect and done.read_text().startswith(CONVERTED_VERSION):
            print(f"[{b}] already converted ({done.read_text().strip()})", flush=True)
            continue
        tmp = raw / "extract"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run([seven, "x", "-y", f"-o{tmp}", str(dest)], check=True, stdout=subprocess.DEVNULL)
        mats = sorted(tmp.rglob("*.mat"))
        if a.inspect:
            ch = channels(mats[0])
            print(f"{mats[0].name}:")
            for name, (raster, data) in ch.items():
                print(f"  {name:16s} raster={raster:10s} n={len(data):7d} mean={data.mean():.4g}")
            return
        n_ok = 0
        for mp in mats:
            try:
                convert(mp, out / b); n_ok += 1
            except Exception as e:                # noqa: BLE001 - log unreadable files, keep going
                bad.append((mp.name, f"{type(e).__name__}: {e}"))
                print(f"  unreadable: {mp.name}: {type(e).__name__}: {e}", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        (out / b).mkdir(parents=True, exist_ok=True)
        done.write_text(f"{CONVERTED_VERSION}: {n_ok} of {len(mats)} measurements, md5 {got}\n")
        print(f"[{b}] {n_ok} of {len(mats)} measurements converted", flush=True)
    if bad:
        Path(out / "unreadable.log").write_text("\n".join(f"{x}\t{y}" for x, y in bad) + "\n")
        print(f"{len(bad)} problems, see {out / 'unreadable.log'}")


if __name__ == "__main__":
    main()
