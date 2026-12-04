"""E10 / 1.5: results/MANIFEST.md, one row per tracked results file: file -> script -> command -> commit.

The mapping is explicit (RULES below, first matching glob wins), written by reading each script's
output paths; the commit is the last commit that changed the file (git log -1). "manual" marks
hand-written notes and summaries, which quote results files but are not produced by code.
Files that no rule matches are listed as "UNMAPPED" so that the table never guesses.

Usage:  python scripts/e10_manifest.py
"""
from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

PH3 = "python scripts/{} [--data data/paderborn] [--out results/phase3]"
MANUAL = ("manual", "")
# (glob, script, command); first match wins
RULES = [
    ("results/adabn_exact_before_after.md", "scripts/adabn_before_after.py",
     "python scripts/adabn_before_after.py --rev 7f06157 --out results/adabn_exact_before_after.md"),
    ("results/e3_kernel_sweep/results*.jsonl", "scripts/repro_wdcnn.py",
     "python scripts/repro_wdcnn.py --exp E3 ... (kernel sweep; backend jax for results_jax.jsonl)"),
    ("results/e3_kernel_sweep/table.md", "scripts/e3_kernel_table.py", "python scripts/e3_kernel_table.py"),
    ("results/phase1/matlab_phase1.csv", "matlab/verify_phase1.m", "cd matlab; T = verify_phase1();"),
    ("results/phase1/fig*", "scripts/phase1_figures.py", "python scripts/phase1_figures.py --data data/cwru"),
    ("results/phase1/*", "scripts/phase1_verify.py", "python scripts/phase1_verify.py --data data/cwru"),
    ("results/repro*/fig*", "scripts/repro_figures.py", "python scripts/repro_figures.py"),
    ("results/repro*/summary.md", "scripts/repro_figures.py", "python scripts/repro_figures.py"),
    ("results/repro/results.jsonl", "scripts/repro_wdcnn.py",
     "python scripts/repro_wdcnn.py --exp E4 E2 E1 E3 --seeds 0 1 2 --backend jax"),
    ("results/repro_torch/results.jsonl", "scripts/repro_wdcnn.py",
     "python scripts/repro_wdcnn.py --exp E4 E2 E1 E3 --seeds 0 1 2 --backend torch"),
    ("results/repro/e4*", "scripts/e4_leakage_free.py", "python scripts/e4_leakage_free.py --backend jax"),
    ("results/repro_torch/e4*", "scripts/e4_leakage_free.py", "python scripts/e4_leakage_free.py --backend torch"),
    ("results/repro/e5.jsonl", "scripts/e5_unseen_bearing.py", "python scripts/e5_unseen_bearing.py --backend jax"),
    ("results/repro_torch/e5.jsonl", "scripts/e5_unseen_bearing.py", "python scripts/e5_unseen_bearing.py --backend torch"),
    ("results/repro_torch/COMPARISON.md", "scripts/compare_backends.py", "python scripts/compare_backends.py"),
    ("results/repro_torch/diagnostics/adabn_old_vs_exact_jax.jsonl", "scripts/diag_adabn_old_vs_exact.py",
     "python scripts/diag_adabn_old_vs_exact.py --out results/repro_torch/diagnostics/adabn_old_vs_exact_jax.jsonl"),
    ("results/repro_torch/diagnostics/jax_torchinit/*.jsonl", "scripts/diag_backend_init.py",
     "python scripts/diag_backend_init.py --backend jax --init torch --out results/repro_torch/diagnostics/jax_torchinit"),
    ("results/repro_torch/diagnostics/torch_jaxinit/*.jsonl", "scripts/diag_backend_init.py",
     "python scripts/diag_backend_init.py --backend torch --init jax --out results/repro_torch/diagnostics/torch_jaxinit"),
    ("results/repro_torch/diagnostics/*_vs_*.md", "scripts/compare_backends.py",
     "python scripts/compare_backends.py --ref ... --new ... (pair named in the file)"),
    ("results/repro_torch/diagnostics/unified/COMPARISON_E1E3_8seeds.md", "scripts/compare_backends.py",
     "python scripts/compare_backends.py --ref ... --new ... (8-seed pair named in the file)"),
    ("results/repro_torch/diagnostics/unified/*/results.jsonl", "scripts/repro_wdcnn.py",
     "python scripts/repro_wdcnn.py ... (exact command in the folder's README.md)"),
    ("results/repro_torch/diagnostics/*", *MANUAL),
    ("results/phase3/NOTES.md", *MANUAL), ("results/phase3/PADERBORN_DEV_NOTES.md", *MANUAL),
    ("results/phase3/e8_dev_summary.md", *MANUAL), ("results/phase3/e10_audit.md", *MANUAL),
    ("results/phase3/paderborn_md5.log", "scripts/fetch_paderborn.py", "python scripts/fetch_paderborn.py"),
    ("results/phase3/e6_dev*", "scripts/e6_daes_dev.py", "python scripts/e6_daes_dev.py"),
    ("results/phase3/fig8_*", "scripts/e6_daes_dev.py", "python scripts/e6_daes_dev.py"),
    ("results/phase3/fig9_*", "scripts/fig9_paderborn_daes.py", PH3.format("fig9_paderborn_daes.py")),
    ("results/phase3/e7_dev*", "scripts/e7_paderborn_dev.py", "python scripts/e7_paderborn_dev.py --seeds 0 1 2"),
    ("results/phase3/fig10_*", "scripts/e7_paderborn_dev.py", "python scripts/e7_paderborn_dev.py --seeds 0 1 2"),
    ("results/phase3/e8_peak_census*", "scripts/e8_peak_census.py", PH3.format("e8_peak_census.py")),
    ("results/phase3/fig11_*", "scripts/e8_peak_census.py", PH3.format("e8_peak_census.py")),
    ("results/phase3/e8_remedies*", "scripts/e8_remedies.py", PH3.format("e8_remedies.py")),
    ("results/phase3/e8_e5_recheck*", "scripts/e8_e5_recheck.py", "python scripts/e8_e5_recheck.py"),
    ("results/phase3/e9_*", "scripts/e9_p2_dev_cv.py", PH3.format("e9_p2_dev_cv.py")),
    ("results/phase3/p2_models/*", "scripts/e9_p2_dev_cv.py", PH3.format("e9_p2_dev_cv.py")),
    ("results/phase3/e10_data_audit*", "scripts/e10_data_audit.py", "python scripts/e10_data_audit.py"),
    ("results/phase3/e10_p2_records*", "scripts/e10_p2_records.py", "python scripts/e10_p2_records.py"),
    ("results/phase3/e10_k002*", "scripts/e10_k002.py", "python scripts/e10_k002.py"),
    ("results/phase3/e10_bearing_metadata*", "scripts/e10_bearing_metadata.py", "python scripts/e10_bearing_metadata.py"),
    ("results/phase3/e10_matlab_params.json", "scripts/e10_matlab_prep.py", "python scripts/e10_matlab_prep.py"),
    ("results/phase3/e10_matlab_python.csv", "scripts/e10_matlab_prep.py", "python scripts/e10_matlab_prep.py"),
    ("results/phase3/e10_matlab_single_*.csv", "matlab/verify_p1.m",
     "matlab -batch \"addpath('matlab'); verify_p1('results/phase3/e10_matlab_params.json','configs/e10_matlab_records.json','results/phase3/e10_matlab_single','single')\""),
    ("results/phase3/e10_matlab_matlab*.csv", "matlab/verify_p1.m", "matlab -batch \"addpath('matlab'); verify_p1()\""),
    ("results/phase3/e10_matlab*", "scripts/e10_matlab_compare.py", "python scripts/e10_matlab_compare.py"),
    ("results/phase3/e10_reproduce*", "scripts/e10_reproduce.py", "python scripts/e10_reproduce.py"),
    ("results/phase3/e10_close*", "scripts/e10_close.py", "python scripts/e10_close.py"),
    ("results/phase3/e10_p1_dev*", "scripts/e10_p1_dev.py", "python scripts/e10_p1_dev.py"),
    ("results/phase3/e10_candidates*", "scripts/e10_p1_dev.py", "python scripts/e10_p1_dev.py"),
    ("results/phase3/e10_final_matlab*.csv", "matlab/verify_p1.m",
     "matlab -batch \"addpath('matlab'); verify_p1('results/phase3/e10_final_matlab_params.json','configs/e10_matlab_records.json','results/phase3/e10_final_matlab')\""),
    ("results/phase3/e10_final_matlab_p*", "scripts/e10_matlab_prep.py",
     "python scripts/e10_matlab_prep.py --config configs/final_test_v1.json --name e10_final_matlab"),
    ("results/phase3/e10_final_matlab*", "scripts/e10_matlab_compare.py", "python scripts/e10_matlab_compare.py --name e10_final_matlab"),
    ("results/phase3/final_test_dryrun*", "scripts/final_test.py", "python scripts/final_test.py --dry-run-dev"),
    ("results/phase3/BRAIN_CLOSE.md", *MANUAL),
    ("results/phase4/docker_check*", "scripts/phase4_docker_check.py", "docker compose up --build; python scripts/phase4_docker_check.py"),
    ("results/phase4/*", "scripts/phase4_validate.py", "python scripts/phase4_validate.py"),
]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8").stdout


def main():
    files = [f for f in git("ls-files", "results").splitlines() if not f.endswith("MANIFEST.md")]
    L = ["# Results manifest", "",
         "Generated by `scripts/e10_manifest.py` (explicit mapping). Every tracked file under `results/` → the "
         "script that writes it → its command (defaults shown in brackets) → the last commit that changed the file. "
         "\"manual\" = written by hand (notes and summaries that quote results files).", "",
         "| Results file | script | command | commit |", "|---|---|---|---|"]
    unmapped = 0
    for f in files:
        rule = next((r for r in RULES if fnmatch.fnmatch(f, r[0])), None)
        commit = git("log", "-1", "--format=%h %ad", "--date=short", "--", f).strip()
        if rule is None:
            unmapped += 1
            L.append(f"| `{f}` | UNMAPPED | | {commit} |")
        elif rule[1] == "manual":
            L.append(f"| `{f}` | manual | | {commit} |")
        else:
            L.append(f"| `{f}` | `{rule[1]}` | `{rule[2]}` | {commit} |")
    Path("results/MANIFEST.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(files)} files, {unmapped} unmapped, {sum('| manual |' in l for l in L)} manual")


if __name__ == "__main__":
    main()
