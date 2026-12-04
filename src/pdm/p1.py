"""P1: the training-free envelope rule for the final Paderborn test (protocol P1, Amendment 2).

One decision per whole record (about 4 s at 64 kHz). Every step is the E8 pipeline (R3 + R4 + R5,
scripts/e8_remedies.py); this module gathers it in one place so that the development reference
(scripts/e10_p1_dev.py), the final test (scripts/final_test.py) and its dry run use the same code.

Pipeline for one record x (fs = 64 kHz, mean measured speed rpm, f_r = rpm / 60, T = len(x) / fs):

1. Spectrum (pdm.dsp.remedies.spectrum, identical to pdm.dsp.daes): cepstral pre-whitening,
   squared envelope, Hann, |FFT| zero-padded to 2^ceil(log2(8 N)); kept up to 25.5 orders.
   L(f) = log(S / median of S over 0.5 .. 25 orders): 0 = typical background, > 0 = a peak.
2. Tooth evidence (R3): for channel d in (BPFI, BPFO, 2BSF) and harmonic h = 1, 2, 3, the largest L
   inside the tooth interval [h o_d (1 - s_max) - D, h o_d (1 + eps) + D] (orders), D = 1/(T f_r)
   one bin; clipped to [-3, 8]. o_d are the defect orders of the bearing geometry (contact angle
   0 for the incumbent, alpha_eff for candidate C2).
3. Gating (R4): a tooth whose interval contains an interferer (integer orders 1..30, f_e = 4 f_r
   and its multiples 1..6, lines fixed in Hz from the healthy census) is dropped; the channel
   value is the mean of its remaining teeth; a channel with none is not diagnosable (NaN).
   The gate table is computed once, from the calibration records' mean speed per condition.
4. Calibration (R5), per operating condition, healthy records only:
   * incumbent: z = (channel - mean) / SD (population SD + 1e-6) over the calibration records;
     threshold = 99th percentile (numpy, linear interpolation) of the per-record max z;
   * C1 (cross-bearing threshold): mean / SD over all calibration bearings; the threshold is the
     99th percentile of the max z of each calibration bearing's records standardised with the
     mean / SD of the OTHER calibration bearings (out-of-bearing scores: what a new healthy
     bearing looks like to the rule).
5. Decision: max z > threshold -> the class of the largest z (1 inner, 2 outer, 3 ball; ball is
   never reachable because 2BSF is gated); otherwise healthy (0).

Census of fixed lines (from scripts/e8_peak_census.py, unchanged): SES of each healthy calibration
record on a 2^18-point FFT, prominence 20 log10(S / median over +/-10 Hz), peaks >= 10 dB at least
3 bins apart within 0.5 .. 25 orders. Per condition, peaks are grouped (single linkage, gap
<= 2 bins) and a group present in >= 50 % of the condition's records is kept. A kept group is
"fixed in Hz" if a kept group of the other speed (1500 vs 900 rpm) lies within Delta f = 1/T;
fixed lines closer than Delta f are merged.
"""
from __future__ import annotations

import csv
import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from .bearing import PADERBORN_6203, SKF_6205, BearingGeometry
from .diagnosability import Interferers, assess
from .dsp import remedies as R
from .dsp.daes import DEFECTS, _ses

FS = 64_000
N_CAL = 12                      # healthy measurements 1..12 calibrate (pre-registered)
CENSUS_NFFT = 2 ** 18
CENSUS_MED_HZ, CENSUS_MIN_DB, CENSUS_RECUR = 10.0, 10.0, 0.5
PERCENTILE = 99.0


# ---- slip window and contact angle (CWRU drive end, Phase 1) ------------------------------------
def phase1_offsets(path="results/phase1/records.csv") -> dict:
    """Relative offset (fraction) of the measured defect frequency from the kinematic one
    (contact angle 0), for the CWRU drive-end Phase 1 records that the CPW method diagnosed
    correctly, per fault type (OR, IR, B)."""
    out = {"OR": [], "IR": [], "B": []}
    for r in csv.DictReader(open(path)):
        k = r["fault"]
        if k != "Normal" and r["pred_cpw"] == k:
            out[k].append(float(r[f"fmeas_cpw_{k}"]) / float(r[f"ftheo_{k}"]) - 1)
    return {k: np.array(v) for k, v in out.items()}


def angle_from_offset(offset: float, kind: str, g: BearingGeometry = SKF_6205) -> float:
    """Contact angle alpha (deg) for which the kinematic frequency moves by `offset` (fraction).

    With r = d/D: BPFO(alpha) / BPFO(0) = (1 - r cos alpha) / (1 - r), so an outer-race peak above
    the alpha = 0 value means cos alpha = (1 - (1 + o)(1 - r)) / r; BPFI(alpha) / BPFI(0) =
    (1 + r cos alpha) / (1 + r), so cos alpha = ((1 + o)(1 + r) - 1) / r. A load-induced contact
    angle raises BPFO and lowers BPFI, the signs seen on CWRU drive end."""
    r = g.ball_diameter / g.pitch_diameter
    c = (1 - (1 + offset) * (1 - r)) / r if kind == "OR" else ((1 + offset) * (1 + r) - 1) / r
    return math.degrees(math.acos(min(1.0, c)))


def with_angle(g: BearingGeometry, alpha_deg: float) -> BearingGeometry:
    return BearingGeometry(f"{g.name}, alpha {alpha_deg:.2f} deg", g.n_balls, g.ball_diameter, g.pitch_diameter,
                           alpha_deg)


def slip_window(alpha_deg: float = 0.0, path="results/phase1/records.csv") -> dict:
    """s_max, eps = -P5, P95 (floored at 0) of the Phase 1 offsets after moving the kinematic
    frequencies to contact angle alpha (alpha = 0 reproduces E8's s_max = 0.28 %, eps = 0.56 %)."""
    off = phase1_offsets(path)
    g0, ga = SKF_6205.fault_orders(), with_angle(SKF_6205, alpha_deg).fault_orders()
    key = {"OR": "BPFO", "IR": "BPFI", "B": "BSF"}
    res = np.concatenate([(1 + off[k]) * g0[key[k]] / ga[key[k]] - 1 for k in ("OR", "IR", "B")])
    p5, p95 = np.percentile(100 * res, [5, 95])
    return {"alpha_deg": alpha_deg, "n": int(len(res)), "p5_pct": float(p5), "p95_pct": float(p95),
            "median_pct": float(np.median(100 * res)), "s_max": max(-p5, 0) / 100, "eps": max(p95, 0) / 100}


def alpha_eff(path="results/phase1/records.csv") -> dict:
    """C2 (Amendment 2): effective contact angle from CWRU drive end only = mean of the angle
    solved from the median outer-race offset and the angle solved from the median inner-race offset."""
    off = phase1_offsets(path)
    a_or = angle_from_offset(float(np.median(off["OR"])), "OR")
    a_ir = angle_from_offset(float(np.median(off["IR"])), "IR")
    return {"median_OR_pct": 100 * float(np.median(off["OR"])), "n_OR": int(len(off["OR"])),
            "median_IR_pct": 100 * float(np.median(off["IR"])), "n_IR": int(len(off["IR"])),
            "alpha_OR_deg": a_or, "alpha_IR_deg": a_ir, "alpha_eff_deg": 0.5 * (a_or + a_ir)}


# ---- census of fixed lines ------------------------------------------------------------------------
def census_peaks(x: np.ndarray, fs: float, rpm: float) -> dict:
    """SES peaks (Hz, dB prominence) of one healthy record (scripts/e8_peak_census.py)."""
    fr = rpm / 60
    f, S = _ses(x.astype(np.float64), fs, CENSUS_NFFT)
    top = np.searchsorted(f, 27 * fr)
    df = f[1] - f[0]
    med = median_filter(S[:top], size=2 * int(CENSUS_MED_HZ / df) + 1, mode="nearest")
    prom = 20 * np.log10(S[:top] / (med + 1e-30) + 1e-30)
    pk, _ = find_peaks(prom, height=CENSUS_MIN_DB, distance=3)
    pk = pk[(f[pk] >= 0.5 * fr) & (f[pk] <= 25 * fr)]
    return {"peaks_hz": f[pk].tolist(), "peaks_db": prom[pk].tolist(), "T_s": len(x) / fs}


def group_peaks(recs: list[dict], tol_hz: float) -> list[dict]:
    """Single-linkage groups of the peaks of all records of one condition (gap <= tol_hz), kept if
    present in >= 50 % of the records (scripts/e8_peak_census.py)."""
    pts = sorted((f, db, r) for r, rec in enumerate(recs) for f, db in zip(rec["peaks_hz"], rec["peaks_db"]))
    groups, cur = [], []
    for p in pts:
        if cur and p[0] - cur[-1][0] > tol_hz:
            groups.append(cur); cur = []
        cur.append(p)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        recs_in = {r for _, _, r in g}
        if len(recs_in) >= CENSUS_RECUR * len(recs):
            best = {}
            for f, db, r in g:
                if r not in best or db > best[r][1]:
                    best[r] = (f, db)
            out.append({"hz": float(np.median([v[0] for v in best.values()])), "presence": len(recs_in) / len(recs),
                        "mean_db": float(np.mean([v[1] for v in best.values()]))})
    return out


def fixed_lines(census: list[dict]) -> list[float]:
    """Lines fixed in Hz from census rows {condition, peaks_hz, peaks_db, T_s} (scripts/e8_remedies.py)."""
    dF = 1 / np.median([r["T_s"] for r in census])
    conds = sorted({r["condition"] for r in census})
    G = {c: [g["hz"] for g in group_peaks([r for r in census if r["condition"] == c], 2 * FS / CENSUS_NFFT)]
         for c in conds}
    slow = [c for c in conds if c.startswith("N09")]
    fast = [c for c in conds if c.startswith("N15")]
    fixed = set()
    for c in conds:
        other = [h for oc in (fast if c in slow else slow) for h in G[oc]]
        fixed |= {round(f, 2) for f in G[c] if any(abs(f - h) <= dF for h in other)}
    lines = []
    for f in sorted(fixed):
        if not lines or f - lines[-1] > dF:
            lines.append(f)
    return lines


# ---- evidence, gates, calibration, decision -------------------------------------------------------
def tooth_evidence(x: np.ndarray, rpm: float, geometries: dict[str, tuple[BearingGeometry, float, float]],
                   fs: float = FS) -> dict[str, np.ndarray]:
    """Tooth evidence (3 channels x 3 harmonics) of one record for each named (geometry, s_max, eps);
    the spectrum is computed once. x is used as stored (float32), exactly as E8 did."""
    T, fr = len(x) / fs, rpm / 60.0
    f, S = R.spectrum(x, fs)
    top = np.searchsorted(f, 25.5 * fr)
    f, S = f[:top], S[:top]
    L = R.log_level(f, S, fr)
    return {k: R.tooth_evidence(f, L, fr, g.fault_orders(), s, e, T) for k, (g, s, e) in geometries.items()}


def gate_table(g: BearingGeometry, cond_rpm: dict[str, float], lines: list[float], s_max: float, eps: float,
               T: float = 4.0) -> dict[str, np.ndarray]:
    """{condition: (3, 3) bool}, True = tooth separable from every interferer (pdm.diagnosability)."""
    out = {}
    for c, rpm in cond_rpm.items():
        fr = rpm / 60
        rows = assess(g, rpm, T=T, s_max=s_max, eps=eps,
                      interferers=Interferers(max_order=30, fixed_hz=tuple(lines), fe_hz=4 * fr))
        out[c] = np.array([[r["separable"] for r in rows if r["channel"] == d] for d in DEFECTS])
    return out


def channels(E: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Channel value = mean of the separable teeth; NaN for a channel with none. E, G: (n, 3, 3)."""
    with np.errstate(invalid="ignore"):
        return np.where(G.any(2), (E * G).sum(2) / G.sum(2), np.nan)


def fit_standard(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN (gated) channel
        return np.nanmean(C, 0), np.nanstd(C, 0) + 1e-6


def max_z(C: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (C - mu) / sd
    return np.where(np.isnan(z), -np.inf, z)


@dataclass
class Calibration:
    mu: np.ndarray
    sd: np.ndarray
    thr: float
    n: int

    def z(self, C: np.ndarray) -> np.ndarray:
        return max_z(C, self.mu, self.sd)

    def predict(self, C: np.ndarray) -> np.ndarray:
        z = self.z(C)
        return np.where(z.max(1) > self.thr, 1 + z.argmax(1), 0)

    def as_dict(self) -> dict:
        return {"mean": self.mu.tolist(), "sd": self.sd.tolist(), "threshold": self.thr, "n": self.n}


def calibrate(C: np.ndarray, bearing: np.ndarray | None = None, method: str = "incumbent") -> Calibration:
    """Calibration of one condition from healthy channel values C (n, 3).
    incumbent: threshold from the in-sample max z; C1: from out-of-bearing max z (needs bearing)."""
    mu, sd = fit_standard(C)
    if method == "incumbent":
        mz = max_z(C, mu, sd).max(1)
    elif method == "C1":
        bs = sorted(set(bearing))
        assert len(bs) >= 2, "C1 needs at least two calibration bearings"
        mz = np.concatenate([max_z(C[bearing == b], *fit_standard(C[bearing != b])).max(1) for b in bs])
    else:
        raise ValueError(method)
    return Calibration(mu, sd, float(np.percentile(mz, PERCENTILE)), int(len(C)))


def group_decisions(z: np.ndarray, thr: float, key: list) -> tuple[list, np.ndarray]:
    """C3: one decision per group of records (same key): detection if the median of the per-record
    max z exceeds the threshold, class of the channel with the largest median z."""
    keys = sorted(set(key))
    out = []
    for k in keys:
        zz = z[[i for i, kk in enumerate(key) if kk == k]]
        zm = np.median(zz, 0)
        out.append(1 + int(np.argmax(zm)) if np.median(zz.max(1)) > thr else 0)
    return keys, np.array(out)


# ---- protocol (Amendment 2): fit on healthy calibration records, apply to evaluation records -------
D_DOC_IBU_MTK = 29.05                     # mm, dataset documentation (results/phase3/e10_bearing_metadata.md)
GEOM_KEYS = ("inc", "C2", "D29")
# variant -> (geometry rule, calibration method). Geometry rule "doc" = C5: per-bearing documented
# pitch diameter (29.05 mm -> key "D29", 28.55 mm -> key "inc").
VARIANTS = {"incumbent": ("inc", "incumbent"), "C1": ("inc", "C1"), "C2": ("C2", "incumbent"),
            "C5": ("doc", "incumbent"), "C1 + C2": ("C2", "C1"), "C1 + C5": ("doc", "C1")}


def geometries() -> dict[str, tuple[BearingGeometry, float, float]]:
    """The three tooth-centre models of Amendment 2: {key: (geometry, s_max, eps)}.
    inc: 6203 with D = 28.55 mm at contact angle 0 and the CWRU slip window (E8);
    C2:  the same bearing at alpha_eff (CWRU drive end) with the slip window re-estimated after
         the same correction;
    D29: the documented IBU / MTK pitch diameter 29.05 mm at contact angle 0, E8's slip window."""
    s0, a = slip_window(0.0), alpha_eff()["alpha_eff_deg"]
    s2 = slip_window(a)
    return {"inc": (PADERBORN_6203, s0["s_max"], s0["eps"]),
            "C2": (with_angle(PADERBORN_6203, a), s2["s_max"], s2["eps"]),
            "D29": (BearingGeometry("6203 documented IBU/MTK", 8, 6.75, D_DOC_IBU_MTK), s0["s_max"], s0["eps"])}


def geometry_key(rule: str, bearing: str, pitch_mm: dict[str, float]) -> str:
    if rule != "doc":
        return rule
    d = pitch_mm[bearing]
    if abs(d - D_DOC_IBU_MTK) < 1e-9:
        return "D29"
    assert abs(d - PADERBORN_6203.pitch_diameter) < 1e-9, (bearing, d)
    return "inc"


def record_features(args) -> tuple[dict, dict | None]:
    """Tooth evidence of one record for every geometry key, and its census peaks if asked
    (healthy calibration candidates only). args = (x float32, rpm, speed-channel mean, geoms, census?)."""
    x, rpm, speed_mean, geoms, want_census = args
    E = tooth_evidence(x, rpm, geoms)
    return E, (census_peaks(x, FS, speed_mean) if want_census else None)


def channel_values(D: dict, idx: np.ndarray, model: dict, pitch_mm: dict) -> np.ndarray:
    """Gated channel values (n, 3) of records idx; each record uses the geometry its variant assigns
    to its bearing and the gate table of that geometry at the record's condition."""
    rule = VARIANTS[model["variant"]][0]
    out = np.empty((len(idx), 3))
    for j, i in enumerate(idx):
        k = geometry_key(rule, D["bearing"][i], pitch_mm)
        out[j] = channels(D["E"][k][i][None], model["gates"][k][D["cond"][i]][None])[0]
    return out


def calibrate_conditions(D: dict, idx: np.ndarray, model: dict, pitch_mm: dict) -> dict[str, Calibration]:
    """Per-condition calibration (incumbent or C1) from the healthy records idx."""
    C = channel_values(D, idx, model, pitch_mm)
    cond, bear = D["cond"][idx], D["bearing"][idx]
    method = VARIANTS[model["variant"]][1]
    return {c: calibrate(C[cond == c], bear[cond == c], method) for c in sorted(set(cond))}


def fit(D: dict, idx: np.ndarray, variant: str, geoms: dict, pitch_mm: dict, T: float = 4.0) -> dict:
    """Everything P1 learns from the healthy calibration records idx, and nothing else:
    fixed lines (census of these records), gate speeds (their mean record speed per condition),
    gate tables (per geometry the variant can use), per-condition calibration."""
    assert all(D["label"][i] == 0 and D["index"][i] <= N_CAL for i in idx), "calibration = healthy 1..12 only"
    lines = fixed_lines([{**D["census"][i], "condition": D["cond"][i]} for i in idx])
    conds = sorted(set(D["cond"][idx]))
    cond_rpm = {c: float(np.mean([D["rpm"][i] for i in idx if D["cond"][i] == c])) for c in conds}
    rule = VARIANTS[variant][0]
    keys = {"D29", "inc"} if rule == "doc" else {rule}
    model = {"variant": variant, "lines": lines, "cond_rpm": cond_rpm,
             "gates": {k: gate_table(geoms[k][0], cond_rpm, lines, geoms[k][1], geoms[k][2], T) for k in sorted(keys)}}
    model["calibration"] = calibrate_conditions(D, idx, model, pitch_mm)
    return model


def apply(D: dict, idx: np.ndarray, model: dict, pitch_mm: dict) -> tuple[np.ndarray, np.ndarray]:
    """(z (n, 3), predicted class (n,)) of records idx: max z > threshold of the record's condition
    -> 1 + argmax (1 inner, 2 outer, 3 ball), else 0."""
    C = channel_values(D, idx, model, pitch_mm)
    z, pred = np.empty_like(C), np.empty(len(idx), int)
    for c, cal in model["calibration"].items():
        s = D["cond"][idx] == c
        z[s], pred[s] = cal.z(C[s]), cal.predict(C[s])
    return z, pred


def group_predict(D: dict, idx: np.ndarray, z: np.ndarray, model: dict) -> list[tuple]:
    """C3: (bearing, condition, group, label, prediction) per group of 5 consecutive measurements."""
    out = []
    for c, cal in model["calibration"].items():
        s = np.flatnonzero(D["cond"][idx] == c)
        key = [(D["bearing"][idx[j]], (D["index"][idx[j]] - 1) // 5) for j in s]
        keys, pred = group_decisions(z[s], cal.thr, key)
        lab = {(D["bearing"][idx[j]], (D["index"][idx[j]] - 1) // 5): D["label"][idx[j]] for j in s}
        out += [(b, c, g, int(lab[(b, g)]), int(p)) for (b, g), p in zip(keys, pred)]
    return out


# ---- scoring ------------------------------------------------------------------------------------------
def class_of(bearing: str) -> int:
    return 0 if bearing.startswith("K0") else (1 if bearing.startswith("KI") else 2)


def balanced(acc: dict[str, float]) -> float:
    """Mean over the three classes of the mean per-bearing accuracy (each bearing weighs equally
    within its class, each class equally overall)."""
    return float(np.mean([np.mean([v for b, v in acc.items() if class_of(b) == c]) for c in range(3)]))


def bootstrap(acc: dict[str, float], n: int = 20_000, seed: int = 0) -> dict:
    """95 % percentile interval of the balanced accuracy when bearings are resampled with replacement
    within each class (the bearing, not the record, is the independent unit)."""
    rng = np.random.default_rng(seed)
    by = {c: np.array([acc[b] for b in sorted(acc) if class_of(b) == c]) for c in range(3)}
    draws = np.mean([by[c][rng.integers(0, len(by[c]), (n, len(by[c])))].mean(1) for c in range(3)], 0)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": balanced(acc), "lo": float(lo), "hi": float(hi), "n_resamples": n, "seed": seed}


def score(rows: list[tuple]) -> dict:
    """rows = (fold, bearing, condition, label, prediction). A bearing evaluated in several folds gets
    the mean of its per-fold accuracies (per bearing and per bearing x condition)."""
    from collections import defaultdict
    hit = defaultdict(list)
    for f, b, c, y, p in rows:
        hit[(f, b, c)].append(p == y)
    bc = defaultdict(list)
    for (f, b, c), v in hit.items():
        bc[(b, c)].append(float(np.mean(v)))
    per_bc = {k: float(np.mean(v)) for k, v in bc.items()}
    bears, conds = sorted({b for b, _ in per_bc}), sorted({c for _, c in per_bc})
    per_b = {b: float(np.mean([per_bc[(b, c)] for c in conds if (b, c) in per_bc])) for b in bears}
    recall = {c: float(np.mean([v for b, v in per_b.items() if class_of(b) == c])) for c in range(3)}
    per_cond = {c: {k: float(np.mean([per_bc[(b, c)] for b in bears if class_of(b) == k and (b, c) in per_bc]))
                    for k in range(3)} for c in conds}
    conf = np.zeros((3, 4))
    nf = defaultdict(set)
    for f, b, c, y, p in rows:
        nf[b].add(f)
    for f, b, c, y, p in rows:
        conf[y, p] += 1 / len(nf[b])          # a bearing scored in k folds counts 1/k per fold
    return {"balanced_acc": balanced(per_b), "recall": recall, "per_bearing": per_b,
            "per_condition": {c: {**v, "balanced": float(np.mean(list(v.values())))} for c, v in per_cond.items()},
            "confusion": conf.tolist(), "n_rows": len(rows), "bootstrap": bootstrap(per_b)}


def build(M: list, geoms: dict, jobs: int = 8) -> dict:
    """Per-record arrays of a list of pdm.datasets.paderborn.Measurement (loaded with side=("speed",)):
    bearing, cond, index, label, rpm (mean measured speed, used for the evidence and the gate speed),
    E = {geometry key: (n, 3, 3) tooth evidence}, census = SES peaks of the healthy records 1..12
    (None for the others; computed with the speed channel's mean, as scripts/e8_peak_census.py)."""
    from concurrent.futures import ProcessPoolExecutor
    assert all(m.fs == FS for m in M), "expected 64 kHz vibration"
    want = [m.label == 0 and m.index <= N_CAL for m in M]
    args = [(m.x, m.rpm, float(m.side["speed"][0].mean()), geoms, w) for m, w in zip(M, want)]
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(record_features, args, chunksize=2))
    return {"bearing": np.array([m.bearing for m in M]), "cond": np.array([m.condition for m in M]),
            "index": np.array([m.index for m in M]), "label": np.array([m.label for m in M]),
            "rpm": np.array([m.rpm for m in M]),
            "E": {k: np.stack([r[0][k] for r in res]) for k in geoms}, "census": [r[1] for r in res]}


def pitch_table(path="results/phase3/e10_bearing_metadata.json") -> dict[str, float]:
    """Documented pitch diameter (mm) of every dev / test bearing (installation metadata, C5)."""
    import json
    return {r["bearing"]: float(r["pitch_mm"]) for r in json.load(open(path)) if r["split"] in ("dev", "test")}


def lohbo(D: dict, variant: str, geoms: dict, pitch_mm: dict, healthy=("K001", "K002", "K003")) -> dict:
    """Dev reference of the primary protocol (Amendment 2): leave one healthy bearing out. Fold h
    calibrates on the other healthy bearings' measurements 1..12 and evaluates bearing h (all
    measurements) and every faulty bearing (all measurements)."""
    rows, groups, folds = [], [], []
    for h in healthy:
        cal = np.flatnonzero((D["label"] == 0) & (D["bearing"] != h) & (D["index"] <= N_CAL)
                             & np.isin(D["bearing"], healthy))
        ev = np.flatnonzero((D["bearing"] == h) | (D["label"] > 0))
        m = fit(D, cal, variant, geoms, pitch_mm)
        z, pred = apply(D, ev, m, pitch_mm)
        rows += [(h, D["bearing"][i], D["cond"][i], int(D["label"][i]), int(p)) for i, p in zip(ev, pred)]
        groups += [(h, b, c, y, p) for b, c, g, y, p in group_predict(D, ev, z, m)]
        folds.append({"held_out": h, "model": model_dict(m), "n_cal": int(len(cal)), "n_eval": int(len(ev))})
    return {"rows": rows, "groups": groups, "folds": folds}


def commissioning(D: dict, variant: str, geoms: dict, pitch_mm: dict, healthy=("K001", "K002", "K003"),
                  model: dict | None = None) -> dict:
    """Secondary protocol: calibrate on the healthy bearings' measurements 1..12, evaluate their
    measurements 13..20 and every faulty record (on dev this is E8's protocol). If a frozen model is
    given, only its per-condition calibration is recomputed (lines, gates, gate speeds stay)."""
    cal = np.flatnonzero((D["label"] == 0) & (D["index"] <= N_CAL) & np.isin(D["bearing"], healthy))
    ev = np.flatnonzero((np.isin(D["bearing"], healthy) & (D["index"] > N_CAL)) | (D["label"] > 0))
    if model is None:
        m = fit(D, cal, variant, geoms, pitch_mm)
    else:
        m = {**model, "calibration": None}
        m["calibration"] = calibrate_conditions(D, cal, m, pitch_mm)
    z, pred = apply(D, ev, m, pitch_mm)
    return {"rows": [("all", D["bearing"][i], D["cond"][i], int(D["label"][i]), int(p)) for i, p in zip(ev, pred)],
            "model": model_dict(m), "model_obj": m}


def model_dict(m: dict) -> dict:
    """JSON form of a fitted model (every number P1 uses)."""
    return {"variant": m["variant"], "fixed_lines_hz": m["lines"], "gate_rpm": m["cond_rpm"],
            "gates": {k: {c: g.astype(int).tolist() for c, g in t.items()} for k, t in m["gates"].items()},
            "calibration": {c: cal.as_dict() for c, cal in m["calibration"].items()}}
