"""E10 physics note (Amendment 3 round, dev split only): where do the defect peaks sit, and how close
are the interferers to the frozen tooth windows? Nothing here can change a setting: the frozen
configuration (configs/final_test_v1.json) is only read.

1. Peak positions. For every dev faulty bearing (KI: BPFI, KA: BPFO), condition, record and
   harmonic h = 1..3, the largest SES level L inside +/-3 % of h o_d (o_d = defect order at
   D = 28.55 mm, contact angle 0) is located exactly as for KA01 in E8 (scripts/e8_remedies.py:
   raw path, full band, no notch; pdm.dsp.remedies.peak_offset). Its offset is

       off_28 = f_peak / (h o_d f_r) - 1                           (relative to D = 28.55 mm)
       off_29 = (1 + off_28) o_d(28.55) / o_d(29.05) - 1           (relative to D = 29.05 mm)

   f_r = mean measured shaft speed of the record. A peak counts as clear only if
     * prominence = 10 log10(S_peak / median S within +/-10 Hz) >= 10 dB (the E8 census criterion), and
     * it is at least 2 bins (2 / T Hz, the Hann main lobe) from every interferer of the frozen
       gate check (shaft orders 1..30, the 27 fixed lines, m f_e with f_e = 4 f_r, m = 1..6),
   and a (bearing, condition, h) is used only if at least half of its 20 records have a clear peak
   (the census recurrence rule). Offsets are summarised as median [P5, P95] over the clear records,
   grouped by manufacturer (dataset documentation: IBU, MTK).

2. KA01's BPFO offset (+0.31 % vs 28.55 mm) has two explanations that differ on BPFI:
     A: D = 28.55 mm with a contact angle alpha that moves BPFO by the measured offset and no slip:
        BPFO(alpha)/BPFO(0) = (1 - r cos alpha)/(1 - r), r = d/D; BPFI then moves by
        (1 + r cos alpha)/(1 + r) - 1;
     B: D = 29.05 mm, contact angle 0, and a slip s that brings BPFO(29.05) down to the measured
        value: 1 - s = (1 + off) BPFO(28.55)/BPFO(29.05); BPFI then sits at
        (1 - s) BPFI(29.05)/BPFI(28.55) - 1 relative to 28.55 mm.
   Test (fixed here, before looking): per inner-race bearing, the median off_28 of its clear peaks;
   their median over bearings with a 95 % bearing-bootstrap interval (20 000 resamples, seed 0).
   The data support A (or B) if the interval contains A's (B's) prediction and excludes the other's;
   otherwise they cannot tell. Because a speed-measurement bias shifts every offset alike, the same
   test is repeated on the difference (median inner-race offset - median outer-race offset over
   bearings), for which A and B predict off_I - off_O.

3. Gating margin. For every tooth gated "separable" in the frozen config, the distance in bins
   (1/T, T = 4 s) from the nearest interferer to the nearer edge of the tooth window
   [h o (1 - s_max) - 1/(T f_r), h o (1 + eps) + 1/(T f_r)] at the condition's frozen gate speed;
   flagged if < 2 bins (inside the Hann main lobe of the interferer: it can leak into the window).

Usage:  python scripts/e10_geometry.py
Outputs: results/phase3/e10_geometry.{md,jsonl}
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pdm import p1
from pdm.bearing import PADERBORN_6203, BearingGeometry
from pdm.datasets import paderborn as P
from pdm.diagnosability import Interferers
from pdm.dsp import remedies as R

FS, T = p1.FS, 4.0
G28 = PADERBORN_6203
G29 = BearingGeometry("6203, D = 29.05 mm", G28.n_balls, G28.ball_diameter, p1.D_DOC_IBU_MTK)
O28, O29 = G28.fault_orders(), G29.fault_orders()
CFG = json.loads(Path("configs/final_test_v1.json").read_text(encoding="utf-8"))
LINES = CFG["p1"]["fixed_lines_hz"]
MIN_DB, MIN_BINS, RECUR, TOL = 10.0, 2.0, 0.5, 0.03


def interferers_hz(fr: float) -> np.ndarray:
    return np.array([o * fr for _, o in Interferers(max_order=30, fixed_hz=tuple(LINES), fe_hz=4 * fr).lines(fr)])


def record_peaks(args):
    """Per harmonic: off_28 (%), prominence (dB) and distance (bins of 1/T_rec) to the nearest interferer."""
    x, rpm, d = args
    fr, Trec = rpm / 60.0, len(x) / FS
    f, S = R.spectrum(x, FS)
    top = np.searchsorted(f, 25.5 * fr)
    f, S = f[:top], S[:top]
    L = R.log_level(f, S, fr)
    I = interferers_hz(fr)
    out = []
    for h in (1, 2, 3):
        c = h * O28[d]
        off = R.peak_offset(f, L, fr, c, TOL)
        fp = (1 + off / 100) * c * fr
        i = int(np.argmin(np.abs(f - fp)))
        nb = (f >= fp - 10) & (f <= fp + 10)
        prom = 10 * np.log10(S[i] / np.median(S[nb]))
        out.append({"h": h, "off28": off, "prom_db": float(prom), "intf_bins": float(np.abs(I - fp).min() * Trec)})
    return out


def to29(off28: float, d: str) -> float:
    return 100 * ((1 + off28 / 100) * O28[d] / O29[d] - 1)


def summ(v) -> dict:
    v = np.asarray(v, float)
    return {"n": int(len(v)), "median": float(np.median(v)), "p5": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95))} if len(v) else {"n": 0}


def boot_median(vals: dict, n=20_000, seed=0) -> dict:
    """Median over bearings of the per-bearing values; 95 % interval with bearings resampled."""
    v = np.array([vals[b] for b in sorted(vals)])
    rng = np.random.default_rng(seed)
    d = np.median(v[rng.integers(0, len(v), (n, len(v)))], 1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"median": float(np.median(v)), "lo": float(lo), "hi": float(hi), "n_bearings": int(len(v))}


def boot_diff(a: dict, b: dict, n=20_000, seed=0) -> dict:
    va, vb = np.array([a[k] for k in sorted(a)]), np.array([b[k] for k in sorted(b)])
    rng = np.random.default_rng(seed)
    d = np.median(va[rng.integers(0, len(va), (n, len(va)))], 1) - np.median(vb[rng.integers(0, len(vb), (n, len(vb)))], 1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(np.median(va) - np.median(vb)), "lo": float(lo), "hi": float(hi)}


def verdict(iv: dict, a: float, b: float) -> str:
    ina, inb = iv["lo"] <= a <= iv["hi"], iv["lo"] <= b <= iv["hi"]
    return "supports A" if ina and not inb else ("supports B" if inb and not ina else "cannot tell")


def gating_margins() -> list[dict]:
    c = CFG["p1"]
    s, e = c["s_max"], c["eps"]
    rows = []
    for cond, rpm in c["gate_rpm"].items():
        fr = rpm / 60
        I = Interferers(max_order=30, fixed_hz=tuple(LINES), fe_hz=4 * fr).lines(fr)
        gate = np.array(c["gates"][c["geometry_key"]][cond], bool)
        for k, d in enumerate(("BPFI", "BPFO", "2BSF")):
            for h in (1, 2, 3):
                if not gate[k, h - 1]:
                    continue
                o = c["orders"][d]
                lo, hi = h * o * (1 - s) - 1 / (T * fr), h * o * (1 + e) + 1 / (T * fr)
                dist = [((lo - x) if x < lo else (x - hi)) * fr * T for _, x in I]
                j = int(np.argmin(dist))
                rows.append({"condition": cond, "rpm": rpm, "channel": d, "h": h, "nearest": I[j][0],
                             "nearest_hz": I[j][1] * fr, "side": "below" if I[j][1] < lo else "above",
                             "margin_bins": float(dist[j]), "flag_lt_2_bins": bool(dist[j] < 2)})
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    meta = {r["bearing"]: r["manufacturer"] for r in json.load(open("results/phase3/e10_bearing_metadata.json")) if "manufacturer" in r}
    cfg = P.split_config()
    faulty = sorted(b for k, v in cfg["dev"].items() for b in v if not b.startswith("K0"))
    M = [m for m in P.load("dev", bearings_only=faulty)]
    chan = {b: ("BPFI" if b.startswith("KI") else "BPFO") for b in faulty}
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(record_peaks, [(m.x, m.rpm, chan[m.bearing]) for m in M], chunksize=4))
    print(f"peaks of {len(M)} records: {time.time() - t0:.0f} s", flush=True)
    recs = [{"bearing": m.bearing, "manufacturer": meta[m.bearing], "condition": m.condition, "index": m.index,
             "channel": chan[m.bearing], **p, "clear": p["prom_db"] >= MIN_DB and p["intf_bins"] >= MIN_BINS}
            for m, r in zip(M, res) for p in r]
    bch = {}
    for r in recs:
        bch.setdefault((r["bearing"], r["condition"], r["h"]), []).append(r)
    used = []
    table = []
    for (b, c, h), rs in sorted(bch.items()):
        cl = [r for r in rs if r["clear"]]
        ok = len(cl) >= RECUR * len(rs)
        table.append({"bearing": b, "manufacturer": meta[b], "condition": c, "h": h, "n": len(rs), "n_clear": len(cl),
                      "used": ok, "median_prom_db": float(np.median([r["prom_db"] for r in rs])),
                      "median_off28": float(np.median([r["off28"] for r in cl])) if cl else None})
        if ok:
            used += cl
    groups = {}
    for d in ("BPFI", "BPFO"):
        for man in ("IBU", "MTK", "all"):
            v = [r for r in used if r["channel"] == d and (man == "all" or r["manufacturer"] == man)]
            groups[f"{d} {man}"] = {"off28": summ([r["off28"] for r in v]), "off29": summ([to29(r["off28"], d) for r in v]),
                                    "prom_db": summ([r["prom_db"] for r in v]),
                                    "bearings": sorted({r["bearing"] for r in v}),
                                    "bc_h": sum(1 for t in table if t["used"] and t["bearing"].startswith("KI" if d == "BPFI" else "KA")
                                                and (man == "all" or t["manufacturer"] == man))}
    perb = {d: {b: float(np.median([r["off28"] for r in used if r["bearing"] == b]))
                for b in sorted({r["bearing"] for r in used if r["channel"] == d})} for d in ("BPFI", "BPFO")}
    ka01 = float(np.median([r["off28"] for r in used if r["bearing"] == "KA01"]))
    # hypotheses fitted to KA01's measured BPFO offset (this script's clear peaks, all harmonics)
    rr = G28.ball_diameter / G28.pitch_diameter
    alpha = p1.angle_from_offset(ka01 / 100, "OR", G28)
    rc = rr * np.cos(np.radians(alpha))
    A_I = 100 * ((1 + rc) / (1 + rr) - 1)
    slip = 1 - (1 + ka01 / 100) * O28["BPFO"] / O29["BPFO"]
    B_I = 100 * ((1 - slip) * O29["BPFI"] / O28["BPFI"] - 1)
    hyp = {"KA01_bpfo_off28_pct": ka01, "A_alpha_deg": alpha, "A_bpfi_off28_pct": A_I,
           "B_slip_pct": 100 * slip, "B_bpfi_off28_pct": B_I,
           "A_diff_pct": A_I - ka01, "B_diff_pct": B_I - ka01}
    inner = boot_median(perb["BPFI"])
    diff = boot_diff(perb["BPFI"], perb["BPFO"])
    test = {"inner": {**inner, "verdict": verdict(inner, A_I, B_I)},
            "inner_minus_outer": {**diff, "verdict": verdict(diff, A_I - ka01, B_I - ka01)}}
    gm = gating_margins()
    out = {"kind": "e10_geometry", "criterion": {"prominence_db_min": MIN_DB, "interferer_bins_min": MIN_BINS,
                                                 "recurrence": RECUR, "search_tol": TOL},
           "n_records": len(M), "bch": table, "groups": groups, "per_bearing_median_off28": perb,
           "hypotheses": hyp, "test": test, "gating_margins": gm, "runtime_s": time.time() - t0}
    Path("results/phase3/e10_geometry.jsonl").write_text(json.dumps(out) + "\n", encoding="utf-8")
    write_md(out)


def write_md(o: dict):
    f = lambda v: f"{v:+.2f}"
    L = ["# E10 physics note: defect-peak positions and gating margins (dev only)", "",
         "Generated by `scripts/e10_geometry.py` from `e10_geometry.jsonl`. Dev split only; the frozen configuration is "
         "only read, and nothing here can change a setting (Amendment 3). Any later use of these numbers on test "
         f"results is exploratory. Runtime {o['runtime_s'] / 60:.1f} min.", "",
         "## 1. Peak positions", "",
         "For every dev faulty record and h = 1..3: the largest SES level within ±3 % of h·BPFI (KI) or h·BPFO (KA) "
         "at D = 28.55 mm, located as for KA01 in E8. **Clear-peak criterion** (fixed before looking): prominence "
         f"≥ {o['criterion']['prominence_db_min']:.0f} dB over the median SES within ±10 Hz (the E8 census criterion), "
         f"and ≥ {o['criterion']['interferer_bins_min']:.0f} bins (1/T) from every interferer of the frozen gate check; "
         "a (bearing, condition, h) is used only if at least half of its 20 records have a clear peak.", "",
         "| Group | bearings | (bearing, cond., h) used | clear records | offset vs 28.55 mm, median [P5, P95] (%) | "
         "offset vs 29.05 mm (%) | prominence median [P5, P95] (dB) |", "|---|---|---|---|---|---|---|"]
    for k, g in o["groups"].items():
        if g["off28"]["n"]:
            a, b, p = g["off28"], g["off29"], g["prom_db"]
            L.append(f"| {k} | {', '.join(g['bearings'])} | {g['bc_h']} | {a['n']} | {f(a['median'])} [{f(a['p5'])}, {f(a['p95'])}] | "
                     f"{f(b['median'])} [{f(b['p5'])}, {f(b['p95'])}] | {p['median']:.1f} [{p['p5']:.1f}, {p['p95']:.1f}] |")
        else:
            L.append(f"| {k} | – | 0 | 0 | – | – | – |")
    L += ["", "Per (bearing, condition, h): clear records out of 20 and median offset of the clear peaks vs 28.55 mm "
          "(used = at least half clear).", "",
          "| Bearing | maker | condition | h | clear / n | median prominence (dB) | median offset (%) | used |",
          "|---|---|---|---|---|---|---|---|"]
    for t in o["bch"]:
        L.append(f"| {t['bearing']} | {t['manufacturer']} | {t['condition']} | {t['h']} | {t['n_clear']} / {t['n']} | "
                 f"{t['median_prom_db']:.1f} | {'–' if t['median_off28'] is None else f(t['median_off28'])} | "
                 f"{'yes' if t['used'] else 'no'} |")
    L += ["", "Per-bearing median offset vs 28.55 mm of the used clear peaks (%): "
          + "; ".join(f"{b} {f(v)}" for d in ("BPFI", "BPFO") for b, v in o["per_bearing_median_off28"][d].items()) + ".", ""]
    h, t = o["hypotheses"], o["test"]
    L += ["## 2. KA01's BPFO offset: contact angle or documented diameter?", "",
          f"KA01's clear BPFO peaks sit at {f(h['KA01_bpfo_off28_pct'])} % vs 28.55 mm. Two explanations fit it:", "",
          "| Hypothesis | parameter | predicted BPFI offset vs 28.55 mm | predicted (BPFI − BPFO) offset |", "|---|---|---|---|",
          f"| A: D = 28.55 mm, contact angle, no slip | α = {h['A_alpha_deg']:.2f}° | {f(h['A_bpfi_off28_pct'])} % | {f(h['A_diff_pct'])} pp |",
          f"| B: D = 29.05 mm, contact angle 0, slip | slip = {h['B_slip_pct']:.3f} % | {f(h['B_bpfi_off28_pct'])} % | {f(h['B_diff_pct'])} pp |",
          "", "Test (fixed before looking): median over inner-race bearings of each bearing's median clear-peak offset, "
          "95 % bearing bootstrap (20 000 resamples, seed 0). A hypothesis is supported if the interval contains its "
          "prediction and excludes the other's; otherwise the data cannot tell. The difference to the outer-race "
          "bearings cancels any speed-measurement bias.", "",
          "| Quantity | measured | 95 % interval | verdict |", "|---|---|---|---|",
          f"| inner-race offset ({t['inner']['n_bearings']} bearings) | {f(t['inner']['median'])} % | "
          f"[{f(t['inner']['lo'])}, {f(t['inner']['hi'])}] | **{t['inner']['verdict']}** |",
          f"| inner − outer offset | {f(t['inner_minus_outer']['diff'])} pp | [{f(t['inner_minus_outer']['lo'])}, "
          f"{f(t['inner_minus_outer']['hi'])}] | **{t['inner_minus_outer']['verdict']}** |", ""]
    # how much the verdict rests on: teeth per bearing, and each bearing against the two predictions
    nt = {b: sum(1 for x in o["bch"] if x["used"] and x["bearing"] == b) for d in o["per_bearing_median_off28"]
          for b in o["per_bearing_median_off28"][d]}
    pi = o["per_bearing_median_off28"]["BPFI"]
    near = {b: ("A" if abs(v - h["A_bpfi_off28_pct"]) < abs(v - h["B_bpfi_off28_pct"]) else "B") for b, v in pi.items()}
    L += ["**How much the verdict rests on.** Used (bearing, condition, h) per bearing: "
          + ", ".join(f"{b} {n}" for b, n in nt.items()) + ". No IBU faulty bearing passes the criterion, so the "
          "manufacturers cannot be compared on dev. "
          + (f"With {len(pi)} inner-race bearings the bootstrap median takes only the bearing values and their means, so the "
             "interval is essentially the range of the bearings. " if len(pi) <= 3 else "")
          + "Per inner-race bearing (median offset, distance to A / B, nearer): "
          + "; ".join(f"{b} {f(v)} % ({abs(v - h['A_bpfi_off28_pct']):.2f} / {abs(v - h['B_bpfi_off28_pct']):.2f} pp, "
                      f"{nt[b]} teeth, nearer {near[b]})" for b, v in pi.items()) + ".", ""]
    L += ["## 3. Gating margins of the frozen separable teeth", "",
          "Distance (bins of 1/T, T = 4 s) from the nearest interferer to the nearer edge of the tooth window, at the "
          "frozen gate speed. Under 2 bins the interferer's Hann main lobe reaches into the window (limitation (b) of "
          "Amendment 3).", "",
          "| Condition | gate speed (rpm) | tooth | nearest interferer | side | margin (bins) | < 2 bins |", "|---|---|---|---|---|---|---|"]
    for r in o["gating_margins"]:
        L.append(f"| {r['condition']} | {r['rpm']:.1f} | {r['channel']} h{r['h']} | {r['nearest']} ({r['nearest_hz']:.2f} Hz) | "
                 f"{r['side']} | {r['margin_bins']:.2f} | {'**yes**' if r['flag_lt_2_bins'] else 'no'} |")
    nfl = sum(r["flag_lt_2_bins"] for r in o["gating_margins"])
    L += ["", f"{nfl} of {len(o['gating_margins'])} separable teeth have an interferer within 2 bins of the window edge.", ""]
    Path("results/phase3/e10_geometry.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
