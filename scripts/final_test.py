"""Phase 3c: the single final Paderborn test run (P1 primary + secondary, P2), frozen in
configs/final_test_v1.json (Amendments 1 and 2, results/phase3/NOTES.md).

Refuses to run unless:
  * every source file and model listed in the config has the frozen sha256 (text files hashed with
    LF line endings, so a Windows checkout gives the same hash);
  * the git working tree is clean and the config's code commit is an ancestor of HEAD;
  * real run: PDM_UNLOCK_TEST=1 (set only on the project owner's explicit instruction) and no
    results/phase3c/final_test.jsonl exists yet (the test is run once);
  * dry run: PDM_UNLOCK_TEST is NOT set (the dry run never touches the test split).
Everything is computed before anything is written.

P1 (training-free envelope rule, pdm.p1, variant fixed in the config):
  * the frozen model is recomputed from the dev calibration records (K001-K003 measurements 1..12)
    and must equal the config's numbers (fixed lines, gate speeds, gate tables, mean / SD /
    threshold per condition); the config's numbers are then used;
  * primary: frozen model applied to every test record (headline number);
  * C3: groups of 5 consecutive measurements, median max z (primary protocol only);
  * secondary ("uses the knowledge that K004-K006 are healthy"): per-condition mean / SD / threshold
    recomputed with the frozen recipe on K004-K006 measurements 1..12 (lines, gates, gate speeds
    frozen), evaluated on K004-K006 measurements 13..20 and all faulty test records.
P2 (trained on all dev, frozen in results/phase3/p2_models/):
  * LogReg_DAES: 18 DAES features (scripts/e9_p2_dev_cv.evidence), standardised with the frozen
    scaler, class = argmax of the frozen linear scores (multinomial logistic regression);
  * WDCNN seeds 0-2: vibration resampled 64 -> 12 kHz (resample_poly 3/16), non-overlapping
    2048-sample windows, record class = majority vote of the windows; reported per seed, mean ± SD
    over seeds, and pooled over seeds for the bootstrap.
Scoring (pdm.p1.score): per-record 3-class balanced accuracy = mean over classes of the mean
per-bearing accuracy; recall per class, per condition, per bearing; confusion matrix with a ball
column (ball is "not diagnosable" on the 6203: never a true class, counted wrong if predicted);
95 % bearing-bootstrap intervals (20 000 resamples, seed 0).

--dry-run-dev substitutes the dev bearings for the test bearings: primary -> leave one healthy
bearing out (pdm.p1.lohbo), secondary -> commissioning on K001-K003 with the frozen model; both
must reproduce the dev reference stored in the config exactly. P2 is applied to the dev records
it was trained on (in-sample, a pipeline check only) and the logistic regression is refitted on dev
to check that the frozen coefficients come from this code.
Outputs: results/phase3c/final_test.{md,jsonl,log} (real run) or
results/phase3/final_test_dryrun.{md,jsonl,log} (dry run).

Usage:  python scripts/final_test.py --dry-run-dev
        PDM_UNLOCK_TEST=1 python scripts/final_test.py      (only on the owner's explicit GO)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e9_p2_dev_cv import WIN, balanced_acc, evidence            # noqa: E402

from pdm import p1                                              # noqa: E402
from pdm.datasets import paderborn as P                         # noqa: E402

CONFIG = Path("configs/final_test_v1.json")
CLS = ["healthy", "inner", "outer"]
LOG: list[str] = []


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    LOG.append(line)
    print(line, flush=True)


def sha_file(path: str | Path) -> str:
    b = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".json", ".csv", ".m", ".md", ".txt"):
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def git(*a) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8").stdout


def preflight(cfg: dict, dry: bool):
    bad = [p for p, h in {**cfg["source_sha256"], **cfg["model_sha256"]}.items() if sha_file(p) != h]
    if bad:
        sys.exit(f"REFUSED: files differ from the frozen config: {bad}")
    if git("status", "--porcelain").strip():
        sys.exit("REFUSED: the git working tree is not clean")
    if subprocess.run(["git", "merge-base", "--is-ancestor", cfg["code_commit"], "HEAD"]).returncode:
        sys.exit(f"REFUSED: code commit {cfg['code_commit']} is not an ancestor of HEAD")
    if dry and os.environ.get("PDM_UNLOCK_TEST"):
        sys.exit("REFUSED: the dry run must not be run with PDM_UNLOCK_TEST set")
    if not dry:
        if os.environ.get("PDM_UNLOCK_TEST") != "1":
            sys.exit("REFUSED: the final run needs PDM_UNLOCK_TEST=1 (project owner's explicit instruction)")
        if Path("results/phase3c/final_test.jsonl").exists():
            sys.exit("REFUSED: the final test has already been run (results/phase3c/final_test.jsonl exists)")
    log(f"preflight ok: {len(cfg['source_sha256'])} sources, {len(cfg['model_sha256'])} models, clean tree, "
        f"HEAD {git('rev-parse', '--short', 'HEAD').strip()}, code commit {cfg['code_commit'][:7]}")


# ---- P1 -------------------------------------------------------------------------------------------
def frozen_model(cfg: dict) -> dict:
    c = cfg["p1"]
    key = p1.VARIANTS[c["variant"]][0]
    return {"variant": c["variant"], "lines": c["fixed_lines_hz"], "cond_rpm": c["gate_rpm"],
            "gates": {k: {cc: np.array(g, bool) for cc, g in t.items()} for k, t in c["gates"].items()},
            "calibration": {cc: p1.Calibration(np.array(v["mean"]), np.array(v["sd"]), v["threshold"], v["n"])
                            for cc, v in c["calibration"].items()}, "_key": key}


def check_refit(D: dict, cfg: dict, geoms: dict) -> dict:
    """Recompute the P1 model from the dev calibration records; it must equal the frozen numbers."""
    c = cfg["p1"]
    g, s, e = geoms[p1.VARIANTS[c["variant"]][0]]
    assert [g.n_balls, g.ball_diameter, g.pitch_diameter, g.contact_angle_deg] == c["geometry"], "geometry"
    assert (s, e) == (c["s_max"], c["eps"]), "slip window"
    cal = np.flatnonzero((D["label"] == 0) & (D["index"] <= p1.N_CAL) & np.isin(D["bearing"], cfg["calibration_bearings"]))
    m = p1.model_dict(p1.fit(D, cal, c["variant"], geoms, {}))
    f = {"fixed_lines_hz": c["fixed_lines_hz"], "gate_rpm": c["gate_rpm"], "gates": c["gates"], "calibration": c["calibration"]}
    same = {k: json.loads(json.dumps(m[k])) == f[k] for k in f}
    log(f"P1 model recomputed from {len(cal)} dev calibration records equals the frozen config: {same}")
    if not all(same.values()):
        sys.exit("REFUSED: the recomputed P1 model differs from the frozen config")
    return same


def p1_test(D: dict, model: dict) -> dict:
    ev = np.arange(len(D["label"]))
    z, pred = p1.apply(D, ev, model, {})
    rows = [("test", D["bearing"][i], D["cond"][i], int(D["label"][i]), int(p)) for i, p in zip(ev, pred)]
    groups = [("test", b, c, y, p) for b, c, g, y, p in p1.group_predict(D, ev, z, model)]
    return {"rows": rows, "groups": groups}


# ---- P2 -------------------------------------------------------------------------------------------
def p2_predict(M: list, cfg: dict, refit_check: bool) -> dict:
    """Record predictions of the frozen P2 models for the measurements M."""
    from concurrent.futures import ProcessPoolExecutor

    import torch
    from scipy.signal import resample_poly

    from pdm.models.train import device, predict
    from pdm.models.wdcnn import WDCNN
    c = cfg["p2"]
    lr = json.loads(Path(c["logreg"]["file"]).read_text())
    with ProcessPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(evidence, [(m.x, m.rpm, lr["s_max"], lr["eps"]) for m in M], chunksize=8)))
    Xs = (X - np.array(lr["scaler_mean"])) / np.array(lr["scaler_scale"])
    scores = Xs @ np.array(lr["coef"]).T + np.array(lr["intercept"])
    out = {"LogReg_DAES": scores.argmax(1)}
    if refit_check:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        y = np.array([m.label for m in M])
        sc = StandardScaler().fit(X)
        r = LogisticRegression(class_weight="balanced", max_iter=5000).fit(sc.transform(X), y)
        out["_refit_max_abs_diff"] = float(max(np.abs(r.coef_ - np.array(lr["coef"])).max(),
                                               np.abs(r.intercept_ - np.array(lr["intercept"])).max(),
                                               np.abs(sc.mean_ - np.array(lr["scaler_mean"])).max()))
    W, wrec = [], []
    for i, m in enumerate(M):
        x12 = resample_poly(m.x.astype(np.float64), 3, 16).astype(np.float32)
        n = len(x12) // WIN
        W.append(x12[:n * WIN].reshape(n, WIN)); wrec += [i] * n
    W, wrec = np.concatenate(W), np.array(wrec)
    for seed, path in zip(c["wdcnn"]["seeds"], c["wdcnn"]["files"]):
        net = WDCNN(3, 64)
        net.load_state_dict(torch.load(path, map_location="cpu"))
        net.to(device())
        pw = predict(net, W)
        out[f"WDCNN_seed{seed}"] = np.array([np.bincount(pw[wrec == r], minlength=3).argmax() for r in range(len(M))])
    log(f"P2 predictions for {len(M)} records ({len(W)} WDCNN windows)")
    return out


def p2_scores(M: list, pred: dict, tag: str) -> dict:
    res = {}
    for k, p in pred.items():
        if k.startswith("_"):
            continue
        res[k] = p1.score([(tag, m.bearing, m.condition, m.label, int(q)) for m, q in zip(M, p)])
    seeds = [k for k in res if k.startswith("WDCNN_seed")]
    res["WDCNN seeds pooled"] = p1.score([(f"{tag}{k}", m.bearing, m.condition, m.label, int(q))
                                          for k in seeds for m, q in zip(M, pred[k])])
    res["_wdcnn_mean_sd"] = [float(np.mean([res[k]["balanced_acc"] for k in seeds])),
                             float(np.std([res[k]["balanced_acc"] for k in seeds]))]
    return res


# ---- report ---------------------------------------------------------------------------------------
def norm(x):
    return json.loads(json.dumps(x, default=float))


def score_md(name: str, s: dict) -> list[str]:
    b, r = s["bootstrap"], s["recall"]
    L = [f"### {name}", "",
         f"Balanced accuracy **{100 * s['balanced_acc']:.1f} %** [95 % bearing bootstrap {100 * b['lo']:.1f}, "
         f"{100 * b['hi']:.1f}]; recall healthy {100 * r[0]:.1f} %, inner {100 * r[1]:.1f} %, outer {100 * r[2]:.1f} %.", "",
         "| Condition | healthy | inner | outer | balanced |", "|---|---|---|---|---|"]
    for c, d in s["per_condition"].items():
        L.append(f"| {c} | {100 * d[0]:.1f} | {100 * d[1]:.1f} | {100 * d[2]:.1f} | {100 * d['balanced']:.1f} |")
    L += ["", "| Bearing | class | accuracy (%) |", "|---|---|---|"]
    for bb in sorted(s["per_bearing"], key=lambda x: (p1.class_of(x), x)):
        L.append(f"| {bb} | {CLS[p1.class_of(bb)]} | {100 * s['per_bearing'][bb]:.1f} |")
    L += ["", "| true \\ predicted | healthy | inner | outer | ball (not diagnosable) |", "|---|---|---|---|---|"]
    for k, row in enumerate(s["confusion"]):
        L.append(f"| {CLS[k]} | " + " | ".join(f"{x:.0f}" for x in row) + " |")
    return L + [""]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-dev", action="store_true")
    ap.add_argument("--data", default="data/paderborn")
    a = ap.parse_args()
    dry = a.dry_run_dev
    t0 = time.time()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    log(f"{'DRY RUN on dev' if dry else 'FINAL TEST'}; config {CONFIG} ({sha_file(CONFIG)[:12]})")
    preflight(cfg, dry)
    geoms = p1.geometries()
    dev = P.load("dev", root=a.data, side=("speed",))
    Ddev = p1.build(dev, geoms)
    log(f"P1 features of {len(dev)} dev records")
    res = {"kind": "final_test" if not dry else "dry_run_dev", "config_sha256": sha_file(CONFIG),
           "head": git("rev-parse", "HEAD").strip(), "refit_equal": check_refit(Ddev, cfg, geoms)}
    model = frozen_model(cfg)
    hb = cfg["calibration_bearings"]
    if dry:
        lo = p1.lohbo(Ddev, cfg["p1"]["variant"], geoms, {}, healthy=tuple(hb))
        sec = p1.commissioning(Ddev, cfg["p1"]["variant"], geoms, {}, healthy=tuple(hb), model=model)
        res["P1 primary"] = p1.score(lo["rows"])
        res["P1 primary, C3 groups"] = p1.score(lo["groups"])
        res["P1 secondary"] = p1.score(sec["rows"])
        ref = cfg["dev_reference"]["p1"]
        res["reproduces_dev_reference"] = {
            "P1 primary": norm(res["P1 primary"]) == ref["lohbo"],
            "P1 primary, C3 groups": norm(res["P1 primary, C3 groups"]) == ref["lohbo_c3"],
            "P1 secondary": norm(res["P1 secondary"]) == ref["commissioning"]}
        log(f"dev reference reproduced exactly: {res['reproduces_dev_reference']}")
        M2, tag = dev, "dev"
    else:
        test = P.load("test", root=a.data, side=("speed",))
        Dt = p1.build(test, geoms)
        log(f"P1 features of {len(test)} test records")
        pr = p1_test(Dt, model)
        th = cfg["test_healthy_bearings"]
        sec = p1.commissioning(Dt, cfg["p1"]["variant"], geoms, {}, healthy=tuple(th), model=model)
        res["P1 primary"] = p1.score(pr["rows"])
        res["P1 primary, C3 groups"] = p1.score(pr["groups"])
        res["P1 secondary"] = p1.score(sec["rows"])
        res["P1 secondary calibration"] = sec["model"]["calibration"]
        M2, tag = test, "test"
    pred = p2_predict(M2, cfg, refit_check=dry)
    res["P2"] = p2_scores(M2, pred, tag)
    if dry:
        res["P2_logreg_refit_max_abs_diff"] = pred["_refit_max_abs_diff"]
        log(f"LogReg refitted on dev vs frozen coefficients: max abs diff {pred['_refit_max_abs_diff']:.2g}")
    res["runtime_s"] = time.time() - t0
    log(f"all results computed in {res['runtime_s'] / 60:.1f} min; writing")
    # ---- write (nothing was written before this point) ----
    out = Path("results/phase3") if dry else Path("results/phase3c")
    stem = "final_test_dryrun" if dry else "final_test"
    out.mkdir(parents=True, exist_ok=True)
    title = ("Final test DRY RUN on the dev split (pipeline check; the test split was not touched)" if dry
             else "Phase 3c: final Paderborn test (single run)")
    L = [f"# {title}", "", f"Generated by `scripts/final_test.py{' --dry-run-dev' if dry else ''}` from `{stem}.jsonl`, "
         f"config `{CONFIG}` (sha256 {res['config_sha256'][:12]}), HEAD {res['head'][:7]}; runtime {res['runtime_s'] / 60:.1f} min.", ""]
    if dry:
        L += ["Dev bearings stand in for the test bearings: P1 primary = leave one healthy bearing out; P1 secondary = "
              "commissioning on K001–K003 with the frozen model; P2 = frozen models on the dev records they were trained "
              "on (**in-sample: a pipeline check, not an estimate**).", "",
              f"* Frozen P1 model recomputed from the dev calibration records: {res['refit_equal']}",
              f"* Dev reference reproduced exactly: {res['reproduces_dev_reference']}",
              f"* LogReg refitted on dev vs frozen coefficients: max abs diff {res['P2_logreg_refit_max_abs_diff']:.2g}", ""]
    else:
        L += [f"* Frozen P1 model recomputed from the dev calibration records: {res['refit_equal']}", ""]
    L += ["## P1 primary (headline)", ""] + score_md("P1 primary, per record", res["P1 primary"])
    L += score_md("P1 primary, C3: groups of 5 consecutive measurements (secondary metric)", res["P1 primary, C3 groups"])
    L += ["## P1 secondary: per-bearing commissioning (uses the knowledge that "
          f"{'K001–K003' if dry else 'K004–K006'} are healthy)", ""] + score_md("P1 secondary", res["P1 secondary"])
    L += ["## P2" + (" (in-sample on dev: pipeline check only)" if dry else ""), ""]
    for k, s in res["P2"].items():
        if not k.startswith("_"):
            L += score_md(f"P2 {k}", s)
    mu, sd = res["P2"]["_wdcnn_mean_sd"]
    L += [f"WDCNN mean ± SD over seeds 0–2: {100 * mu:.1f} ± {100 * sd:.1f} %.", ""]
    (out / f"{stem}.jsonl").write_text(json.dumps(res, default=float) + "\n", encoding="utf-8")
    (out / f"{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"wrote {out / stem}.md / .jsonl / .log")
    (out / f"{stem}.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
