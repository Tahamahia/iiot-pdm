# Data sources and provenance

This repository does not redistribute any dataset. `data/` is git-ignored; the fetch scripts
download the files to the user's machine. Every result that uses the data names the files it read.

## CWRU bearing data (Phases 1, 2, 2b, 3a)

* **Official source:** Case Western Reserve University Bearing Data Center,
  <https://engineering.case.edu/bearingdatacenter> (files at
  `https://engineering.case.edu/sites/default/files/<n>.mat`). Cite the Data Center as the source of
  the data; the benchmark conventions follow Smith and Randall (MSSP 64-65, 2015) and Hendriks et al.
  (MSSP 169, 2022), see `CLAUDE.md`.
* **Obtained via:** the GitHub mirror `github.com/XiongMeijing/CWRU-1`, folders `Data/12k_DE`,
  `Data/12k_FE`, `Data/48k_DE` and `Data/Normal` (sparse, shallow clone by `scripts/fetch_cwru.py`;
  checked-out mirror commit `06ee2dbb5a323ace727a1d6ba97421869c8540b5`). The mirror renames the files
  (for example `105.mat` -> `12k_DE/IR007_0.mat`) but keeps the official variable names
  (`X105_DE_time`, ...).
* **Mirror verified against the official files:** `results/data_checks/cwru_mirror_check.md`
  (`scripts/cwru_mirror_check.py`). Normal and the 12 kHz drive-end IR007, OR007@6 and B007 files
  (loads 0-3, 16 files) were downloaded from the Data Center and compared: all 17 drive-end arrays
  are exactly equal, and all 16 `.mat` files are byte-identical to the mirror's.
* Note: the official Normal baseline is sampled at 48 kHz; the code resamples it to 12 kHz
  (`target_fs=12000`, `CLAUDE.md`).

## Paderborn bearing data (Phase 3b, 3c)

* **Official source:** KAt-DataCenter, Chair of Design and Drive Technology, Paderborn University,
  <https://mb.uni-paderborn.de/kat/datacenter>.
* **License:** CC BY-NC 4.0 (the source's license). Use here is non-commercial academic use (an EE599
  graduation project).
* **Required citation** (as the source requests):
  * C. Lessmeier, J. K. Kimotho, D. Zimmer, W. Sextro, "Condition Monitoring of Bearing Damage in
    Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark
    Data Set for Data-Driven Classification," *Proc. European Conference of the PHM Society*, 2016;
  * "KAt-DataCenter: mb.uni-paderborn.de/kat/datacenter, Chair of Design and Drive Technology,
    Paderborn University".
* **Obtained via:** the Zenodo mirror doi:10.5281/zenodo.15845309 (`scripts/fetch_paderborn.py`,
  every archive MD5-checked against the Zenodo record; log: `results/phase3/paderborn_md5.log`,
  28 archives). The Zenodo record is labelled CC BY 4.0; that label does not override the source
  license, and the data are used under CC BY-NC 4.0. (`configs/paderborn_split.json` records the
  mirror's label, "CC BY 4.0"; the file is frozen by `configs/final_test_v1.json` and is not edited:
  this file is the authoritative license statement.)
* **Coverage:** KA08 is absent from the mirror (listed as `not_in_mirror` in
  `configs/paderborn_split.json`). KB23, KB24 and KB27 (combined inner and outer damage) are in the
  mirror but excluded by the pre-registered split.
* **Split:** dev / test / excluded bearings fixed in `configs/paderborn_split.json`, pre-registered in
  `results/phase3/NOTES.md`. The test split was opened once for the Phase 3c final run, and after it
  only for exploratory analyses under the policy in `CLAUDE.md`.
