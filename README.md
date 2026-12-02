# Virtual IIoT Platform for Predictive Maintenance

EE599 Graduation Project, Electrical and Electronic Engineering, University of Tripoli
Student: Muhannad Shanqir · Supervisor: Dr. Ramadan Al-Tuwaibi

A fully virtual Industrial IoT chain (emulated sensors → Modbus TCP / OPC UA → MQTT → edge
analytics → historian & SCADA dashboard) driven by real vibration data recorded on physical
bearing test rigs (CWRU, NASA IMS).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
bash scripts/fetch_cwru.sh                              # ~360 MB of real vibration records
pytest                                                  # unit tests (kinematics + DSP)
python scripts/phase1_verify.py --data data/cwru        # Phase 1 experiment
python scripts/phase1_figures.py --data data/cwru       # thesis figures
```

## Layout

```
src/pdm/
  bearing.py          bearing kinematics: FTF, BPFO, BPFI, BSF from geometry and speed
  datasets/cwru.py    loader for CWRU .mat records (labels, speed, resampling)
  dsp/features.py     time-domain condition indicators (RMS, kurtosis, crest, ...)
  dsp/envelope.py     spectral kurtosis band selection, cepstral pre-whitening, squared envelope spectrum
  diagnosis.py        rule-based diagnosis from evidence at the defect frequencies
scripts/              experiments and figure generation
tests/                unit tests
results/phase1/       records.csv, summary.csv, figures (PNG + PDF)
```

## Phase 1 result (real CWRU data, 64 records)

| Pre-processing | Healthy | Inner race | Outer race | Ball | Overall |
|---|---|---|---|---|---|
| Spectral-kurtosis band-pass | 4/4 | 12/16 | 22/28 | 4/16 | 66 % |
| Cepstral pre-whitening | 4/4 | 12/16 | 24/28 | 4/16 | 69 % |

* Decision thresholds were calibrated on the healthy records only (3 dB above the strongest
  defect evidence seen on a healthy bearing), so fault records never influenced them.
* Measured defect frequencies sit within 0.7 % of bearing theory for 39 of 40 detected faults
  (outer race slightly above theory, inner race slightly below, as expected from slip).
* Cepstral pre-whitening never reported a *wrong* defect type; its errors are all "missed".
* Misses concentrate in IR028, OR014@6 and the ball faults. Smith & Randall (2015) also
  reported that a subset of CWRU records, including most ball faults, are not clearly
  diagnosable by envelope analysis. This is the motivation for the machine-learning stage.

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 1 | Signal processing core, verified against bearing theory on real data | done |
| 2 | Machine-learning diagnosis (features + RF/SVM, 1D-CNN), cross-load validation | next |
| 3 | Prognosis / RUL on NASA IMS run-to-failure data | |
| 4 | Virtual field layer: sensor emulators, Modbus TCP, OPC UA, MQTT gateway (Docker) | |
| 5 | Edge node, InfluxDB historian, Grafana SCADA dashboard, alarms | |
| 6 | Network-impairment experiments (tc netem), end-to-end latency | |
| 7 | Thesis writing and defence | |

## References

* R. B. Randall, J. Antoni, "Rolling element bearing diagnostics — A tutorial," MSSP 25(2), 2011.
* J. Antoni, "The spectral kurtosis: a useful tool for characterising non-stationary signals," MSSP 20(2), 2006.
* W. A. Smith, R. B. Randall, "Rolling element bearing diagnostics using the Case Western Reserve
  University data: A benchmark study," MSSP 64–65, 2015.
* Case Western Reserve University Bearing Data Center.
