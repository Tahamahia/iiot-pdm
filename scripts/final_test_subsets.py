"""Amendment 3: pre-declared subset analyses of the final test run, computed from its output only.

Reads results/phase3c/final_test.jsonl (written once by scripts/final_test.py) and writes
results/phase3c/final_test_subsets.{md,jsonl}. It never loads data, never refits anything, and must
not change after the owner's GO (committed before it).

Inputs: the per-bearing accuracies of each scored result (pdm.p1.score: a bearing's accuracy is the
mean over conditions of its per-condition record accuracy). Every number below is a function of
those per-bearing accuracies only.

S1, by manufacturer (dataset documentation): FAG = KA04, KA15, KI16, KI21; IBU / MTK = every other
faulty test bearing. For group G, with acc_G = {healthy bearings} + {G's faulty bearings}:
    inner recall_G = mean accuracy of G's inner-race bearings,
    outer recall_G = mean accuracy of G's outer-race bearings,
    balanced_G     = mean(healthy recall of ALL healthy bearings, inner recall_G, outer recall_G)
                   = pdm.p1.balanced(acc_G)       (the healthy recall is shared by both groups);
    interval       = pdm.p1.bootstrap(acc_G): 95 % percentile interval, 20 000 resamples, seed 0,
                     bearings resampled within class (the frozen reporting rule).
S2, sensitivity: the same metrics over all bearings except KI04 and KI14 (multiple damage: their
fact sheets also list an outer-race damage).

Results covered: P1 primary, P1 secondary, P2 LogReg_DAES, P2 WDCNN (seeds pooled; per-seed
balanced accuracy alongside), in the frozen reporting order.

Mechanics check (every run): pdm.p1.balanced and pdm.p1.bootstrap applied to the full per-bearing
table must reproduce the stored balanced accuracy and interval exactly; otherwise the script stops.

--dry-run-dev tests the mechanics on results/phase3/final_test_dryrun.jsonl with a dev stand-in:
S1 groups MTK vs IBU (dev has no FAG bearing), S2 drops KI01 and KI03 (dev has no multiple-damage
bearing; two inner-race bearings stand in for KI04 / KI14). Its P2 numbers are in-sample (pipeline
check only), like the dry run's. Outputs: results/phase3/final_test_subsets_dryrun.{md,jsonl}.

Usage:  python scripts/final_test_subsets.py               (after the final run)
        python scripts/final_test_subsets.py --dry-run-dev
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from pdm import p1

CLS = ["healthy", "inner", "outer"]
TEST_GROUPS = {"FAG": ["KA04", "KA15", "KI16", "KI21"]}          # the rest of the faulty test bearings: IBU / MTK
TEST_S2_DROP = ["KI04", "KI14"]
DEV_S2_DROP = ["KI01", "KI03"]
RESULTS = [("P1 primary", lambda r: r["P1 primary"]), ("P1 secondary", lambda r: r["P1 secondary"]),
           ("P2 LogReg_DAES", lambda r: r["P2"]["LogReg_DAES"]), ("P2 WDCNN, seeds pooled", lambda r: r["P2"]["WDCNN seeds pooled"])]


def metrics(acc: dict[str, float]) -> dict:
    """Balanced accuracy, recall per class and bearing-bootstrap interval of a per-bearing table."""
    have = {c: [v for b, v in acc.items() if p1.class_of(b) == c] for c in range(3)}
    if not all(have.values()):
        return {"bearings": sorted(acc), "missing_class": [CLS[c] for c in range(3) if not have[c]]}
    bs = p1.bootstrap(acc)
    return {"bearings": sorted(acc), "balanced_acc": p1.balanced(acc),
            "recall": {CLS[c]: sum(v) / len(v) for c, v in have.items()}, "lo": bs["lo"], "hi": bs["hi"]}


def groups_for(per_bearing: dict, dry: bool) -> tuple[dict, list]:
    meta = {r["bearing"]: r["manufacturer"] for r in json.load(open("results/phase3/e10_bearing_metadata.json")) if "manufacturer" in r}
    faulty = sorted(b for b in per_bearing if p1.class_of(b) > 0)
    if dry:
        g = {m: [b for b in faulty if meta[b] == m] for m in ("MTK", "IBU")}
        return g, DEV_S2_DROP
    fag = sorted(b for b in faulty if meta[b] == "FAG")
    assert fag == TEST_GROUPS["FAG"], f"FAG bearings in the output {fag} differ from Amendment 3"
    return {"FAG": fag, "IBU / MTK": [b for b in faulty if b not in fag]}, TEST_S2_DROP


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-dev", action="store_true")
    dry = ap.parse_args().dry_run_dev
    src = Path("results/phase3/final_test_dryrun.jsonl" if dry else "results/phase3c/final_test.jsonl")
    out = Path("results/phase3") if dry else Path("results/phase3c")
    stem = "final_test_subsets_dryrun" if dry else "final_test_subsets"
    res = json.loads(src.read_text(encoding="utf-8").splitlines()[0])
    assert res["kind"] == ("dry_run_dev" if dry else "final_test"), res["kind"]
    healthy = sorted(b for b in res["P1 primary"]["per_bearing"] if p1.class_of(b) == 0)
    groups, drop = groups_for(res["P1 primary"]["per_bearing"], dry)
    rep = {"kind": stem, "source": src.as_posix(), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
           "healthy": healthy, "S1_groups": groups, "S2_dropped": drop, "results": {}}
    for name, get in RESULTS:
        s = get(res)
        acc = s["per_bearing"]
        full = metrics(acc)
        # mechanics check: the full table reproduces the stored numbers exactly
        assert full["balanced_acc"] == s["balanced_acc"] and (full["lo"], full["hi"]) == (s["bootstrap"]["lo"], s["bootstrap"]["hi"]), name
        r = {"all": full,
             "S1": {g: metrics({b: acc[b] for b in healthy + bs}) for g, bs in groups.items()},
             "S2": metrics({b: v for b, v in acc.items() if b not in drop})}
        if name.startswith("P2 WDCNN"):
            r["per_seed_balanced"] = {k: {"all": res["P2"][k]["balanced_acc"],
                                          "S1": {g: p1.balanced({b: res["P2"][k]["per_bearing"][b] for b in healthy + bs})
                                                 for g, bs in groups.items()},
                                          "S2": p1.balanced({b: v for b, v in res["P2"][k]["per_bearing"].items() if b not in drop})}
                                      for k in sorted(res["P2"]) if k.startswith("WDCNN_seed")}
        rep["results"][name] = r
    rep["mechanics_check"] = "full per-bearing tables reproduce the stored balanced accuracy and interval exactly"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.jsonl").write_text(json.dumps(rep) + "\n", encoding="utf-8")
    L = write_md(rep, dry)
    (out / f"{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def row(label: str, m: dict) -> str:
    if "missing_class" in m:
        return f"| {label} | {len(m['bearings'])} | – | – | – | – | no {', '.join(m['missing_class'])} bearing |"
    r = m["recall"]
    return (f"| {label} | {len(m['bearings'])} | **{100 * m['balanced_acc']:.1f}** | [{100 * m['lo']:.1f}, {100 * m['hi']:.1f}] | "
            f"{100 * r['healthy']:.1f} | {100 * r['inner']:.1f} | {100 * r['outer']:.1f} |")


def write_md(rep: dict, dry: bool) -> list[str]:
    g = rep["S1_groups"]
    L = [f"# {'DRY RUN (dev stand-in): ' if dry else ''}Pre-declared subset analyses S1 and S2 (Amendment 3)", "",
         f"Generated by `scripts/final_test_subsets.py{' --dry-run-dev' if dry else ''}` from `{rep['source']}` "
         f"(sha256 {rep['source_sha256'][:12]}). Reported after the primary, which stays the headline.", ""]
    if dry:
        L += ["**Mechanics test on dev, not a result.** S1 uses MTK vs IBU in place of FAG vs IBU / MTK (dev has no FAG "
              "bearing); S2 drops KI01 and KI03 in place of KI04 and KI14. P2 numbers are in-sample (the dry run applies "
              "the frozen models to their own training records).", ""]
    L += [f"* Healthy bearings (shared healthy recall): {', '.join(rep['healthy'])}.",
          *[f"* S1 group {k}: {', '.join(v)}." for k, v in g.items()],
          f"* S2 drops: {', '.join(rep['S2_dropped'])}.",
          f"* Check: {rep['mechanics_check']}.", "",
          "Balanced accuracy = mean of (healthy recall, inner recall, outer recall); 95 % bearing bootstrap, 20 000 "
          "resamples, seed 0, bearings resampled within class.", ""]
    for name, r in rep["results"].items():
        L += [f"## {name}", "", "| Set | bearings | balanced acc. (%) | 95 % interval | healthy | inner | outer |",
              "|---|---|---|---|---|---|---|", row("all (primary metric)", r["all"])]
        L += [row(f"S1: {k}", m) for k, m in r["S1"].items()]
        L += [row(f"S2: without {', '.join(rep['S2_dropped'])}", r["S2"]), ""]
        if "per_seed_balanced" in r:
            L += ["| Seed | all | " + " | ".join(f"S1 {k}" for k in g) + " | S2 |", "|---" * (3 + len(g)) + "|"]
            for k, v in r["per_seed_balanced"].items():
                L.append(f"| {k} | {100 * v['all']:.1f} | " + " | ".join(f"{100 * v['S1'][kk]:.1f}" for kk in g)
                         + f" | {100 * v['S2']:.1f} |")
            L.append("")
    return L


if __name__ == "__main__":
    main()
