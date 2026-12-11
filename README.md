# Smart Energy Management System (SEMS)

**Hierarchical edge-computing framework with non-intrusive load monitoring and microgrid harmonisation**

- **Author:** Ayanda Prince Nxumalo
- **Institution:** Durban University of Technology, Department of Electronic and Computer Engineering
- **Report:** Engineering Research Project (ERPJ802), November 2026
- **Supervisor:** Prof. B. Nleya; **Co-supervisor:** Dr. K. Loji

> **Repository status: documentation, a reconstructed draft and the Simulink model.**
> No original host-side implementation source, dataset or report file is included in
> this repository. `src/python/sems_pipeline.py` is a draft reconstructed from the
> report description; it is **not** the submitted source. The exact 55-feature
> composition from Table 3.2 was not available when the draft was written. The
> Simulink microgrid model supplied by the author is in
> `matlab/xMicroGrid_NShandu.slx`. The 13 photographs in `media/photos/` are unlabelled;
> the captions below are suggested and have not been verified against the images.

## Implementation source

**Explicit statement:** No original host-side implementation source code is included in
this repository. The report describes a host-side Python process and a MATLAB/Simulink
microgrid model. The Simulink model supplied by the author is included at
`matlab/xMicroGrid_NShandu.slx`; no original `.py`, `.ipynb`, `.m` script, firmware or
full source listing has been supplied.

> **Implementation status:** No original Python implementation source is currently
> released in this repository. The submitted report describes the hardware,
> data-acquisition method, feature-extraction algorithm, Random Forest classifier,
> Shrinkage Mahalanobis open-set detector and Simulink microgrid model. The Simulink
> model is included in `matlab/`. A reconstructed draft of the host-side pipeline is
> provided in `src/python/sems_pipeline.py`; it is not the submitted code.

## Hardware and wiring description

### Hardware used

- **Raspberry Pi Pico W** — edge data acquisition and USB CDC link to host.
- **ZMPT101B voltage sensor** — mains voltage measurement.
- **ACS712-5B current sensor** — current measurement, 5 A physical ceiling (~1,150 W).
- **Host PC** — Python process for event detection, feature extraction, Random Forest classification and Shrinkage Mahalanobis anomaly gate.
- **Test loads** — 100 W incandescent lamp for calibration; soldering iron, monitor and smartphone charger for validation.
- **Breadboard prototype** — not a permanent installation and not safety-certified.

### Sample rate and acquisition

- Mains: **230 V, 50 Hz, single-phase** South African residential supply.
- Sampling rate: **1 kHz**.
- At 50 Hz this gives approximately **20 samples per electrical cycle** and a theoretical Nyquist frequency of **500 Hz**.
- The report notes this is suitable for fundamental and selected lower-order waveform characteristics, but limits high-order harmonic and fast-transient measurement.

### Wiring / connection description

> **Important:** The report excerpt does not specify exact GPIO pin numbers. Use the
> firmware pin definitions and verify all connections. The following is a generic wiring
> description, not a certified mains wiring diagram.

| Device | Connection | Notes |
|---|---|---|
| ZMPT101B | AC mains L/N to sensor input; sensor output to Pico W ADC | Use proper isolation and conditioning. Do **not** connect mains directly to the Pico W. Ensure ADC input stays within 0–3.3 V. |
| ACS712-5B | Connected in series with the load live conductor; VCC/GND to supply; output to Pico W ADC | Output is biased around mid-supply; level-shift/divide as required for the Pico W ADC. Respect the 5 A limit. |
| Pico W | USB to host PC | Provides power and USB CDC serial data to the Python host process. |
| Host PC | Runs Python inference pipeline | Reads serial data, detects current steps, captures event windows, extracts 55 SVI features, classifies, and applies anomaly gate. |

**Safety note:** This is a 230 V mains project. Use an RCD, fuse, isolation and enclosed
connections. The breadboard prototype in the report is not a certified electrical
installation.

### Data-collection method

- The Pico W acquires voltage and current at **1 kHz**.
- The host Python process detects current steps and captures **32-cycle event windows**.
- From each event window, the pipeline extracts **55 Supply-Voltage-Invariant (SVI) features**, including harmonic/distortion and fundamental reactive-power information.
- Physical validation used **1,219 laboratory events** across four domestic appliances.
- Offline training used the **TDHA25 dataset**.
- A separate MATLAB/Simulink model represents renewable generation, power conversion, storage, loads and a **700 V DC bus**.

## Algorithm description — draft

1. **Acquire** `v[n]` and `i[n]` at 1 kHz from ZMPT101B and ACS712-5B via the Pico W.
2. **Calibrate** the sensors using a two-stage calibration procedure; the report uses a 100 W incandescent lamp as a reference.
3. **Detect events** from current-step changes in the aggregate current signal.
4. **Capture** a 32-cycle window around each detected switching event.
5. **Extract 55 SVI features**, including RMS voltage/current, active power, apparent power, fundamental reactive power Q1, power factor, displacement power factor, current distortion, THD and related harmonic features.
6. **Known-load classification:** apply a Random Forest classifier trained on TDHA25-derived features for closed-set appliance recognition.
7. **Open-set rejection:** compute a class-conditional Shrinkage Mahalanobis distance `D_min`; if `D_min > τ_D`, reject as unknown/out-of-distribution. The report uses threshold **τ_D = 6.667**.
8. **Microgrid simulation:** use Simulink to model renewable generation, conversion, storage and loads; evaluate energy balance and 700 V DC-bus stability.

This is a draft algorithm description; the original implementation code has not been
supplied.

## Reconstructed draft implementation

`src/python/sems_pipeline.py` is a **reconstructed draft**, not the original submitted
source. It implements the flow above with a placeholder 55-feature SVI vector; replace
`feature_names()` and `extract_svi_features()` with the final Table 3.2 composition if it
differs.

Requirements:

```bash
pip install numpy pandas scikit-learn joblib pyserial
```

Expected training CSV format (the 55 columns from `feature_names()` plus `label`):

```csv
label,Vrms,Irms,P,S,Q1,PF,DPF,THD_I_pct,...,DistortionPower
incandescent,...
soldering_iron,...
monitor,...
smartphone_charger,...
```

Important caveats:

- The report excerpt does not include Table 3.2's exact 55-feature composition. The vector in the draft is a technically consistent placeholder.
- The report uses `tau_D = 6.667`. The code defaults to that but allows calibration from unknown-event features.
- The serial parser assumes the Pico W sends ASCII `v_raw,i_raw` lines. If the firmware sends binary frames, modify `SerialDAQ.read_sample()`.
- The breadboard prototype is **not mains-safe or certified**. Use isolation, fusing, RCD protection and supervision for any 230 V testing.

## MATLAB/Simulink microgrid model

`matlab/xMicroGrid_NShandu.slx` is the Simulink model supplied by the author for the
microgrid study (renewable generation, power conversion, storage, loads and the 700 V DC
bus). It is a binary Simulink model: open it in MATLAB/Simulink. The model is treated as
code and covered by the MIT licence; see [LICENSE](LICENSE).

## Dataset and sharing constraints

> No dataset files are included in this repository.
> - **TDHA25** is used for offline training and is **not redistributed** here; users must obtain it from the original source under its original licence/access conditions.
> - The **1,219 physical event captures** from the laboratory validation are **not included** in this repository. The report excerpt does not state public-sharing permissions. Recommended release: feature CSV and metadata only; raw waveforms available on request subject to supervisor/institutional approval.
> - Replace this with the author's final decision before publishing.

## Results table

The report excerpt references Tables 5.1–5.4 but does not reproduce all numeric values.
The table below records only values explicitly stated in the excerpt.

| Experiment / test | Metric | Result | Status / source |
|---|---|---:|---|
| Sensor calibration | 100 W incandescent lamp, pre- vs post-calibration | Table 5.1 referenced; exact values not in excerpt | Insert from final report |
| Microgrid simulation | Steady-state and dynamic parameters across solar irradiance transitions | Table 5.2 referenced; exact values not in excerpt | Insert from final report |
| Physical appliance events | Number of laboratory events | **1,219 events** | Report Table 5.3 |
| Low-power appliance ambiguity | Monitor average active power | **10.0 W** | Abstract |
| Low-power appliance ambiguity | Smartphone charger average active power | **10.5 W** | Abstract |
| Low-power discrimination | Difference found in fundamental reactive power and current distortion | Qualitative finding | Abstract |
| Open-set anomaly gate | Shrinkage Mahalanobis distances for calibrated out-of-catalogue events | **30.83–880.47** | Abstract |
| Open-set anomaly gate | Rejection threshold | **6.667** | Abstract |
| Open-set anomaly gate | Outcome | All calibrated out-of-catalogue events rejected | Abstract |
| Random Forest closed-set accuracy | Known-appliance classification accuracy | **Not reported in excerpt** | Add from full report if available |

## Photographs and suggested captions

`media/photos/` contains 13 photographs. They are unlabelled, and the captions below are
**suggested**; verify each against the actual image before relying on it.

1. `fig01_overall_breadboard.jpg` — Overall SEMS breadboard prototype showing the Raspberry Pi Pico W, ZMPT101B voltage sensor, ACS712-5B current sensor and host USB connection.
2. `fig02_pico_w_daq.jpg` — Close-up of the Raspberry Pi Pico W edge data-acquisition unit and USB CDC link to the host PC.
3. `fig03_zmpt101b.jpg` — ZMPT101B voltage-sensing module and conditioned ADC interface used for 230 V mains voltage measurement.
4. `fig04_acs712.jpg` — ACS712-5B current sensor connected in series with the test load for aggregate current measurement.
5. `fig05_analog_frontend.jpg` — Analog front-end and signal-conditioning stage used to keep voltage and current signals within the Pico W ADC range.
6. `fig06_calibration_lamp.jpg` — Two-stage sensor calibration setup using a 100 W incandescent lamp as the reference load.
7. `fig07_soldering_iron.jpg` — Soldering iron thermal load during switching-event capture and feature extraction.
8. `fig08_monitor_load.jpg` — Low-power monitor load test illustrating the ~10 W active-power ambiguity.
9. `fig09_charger_load.jpg` — Smartphone charger load test showing non-sinusoidal current and distortion signature.
10. `fig10_event_capture.jpg` — Host terminal showing event detection and 32-cycle waveform capture output.
11. `fig11_inference_terminal.jpg` — Live host terminal showing Random Forest classification and Shrinkage Mahalanobis open-set gate decision.
12. `fig12_simulink_microgrid.jpg` — MATLAB/Simulink microgrid model with renewable generation, storage, power conversion, DC bus and loads.
13. `fig13_full_test_setup.jpg` — Full laboratory test arrangement with isolated mains, sensors, Pico W, test appliance and host PC.

## Repository layout

```text
.
├─ README.md
├─ LICENSE                     MIT (source code, firmware, scripts)
├─ LICENSE-docs                CC BY 4.0 (documentation, figures, photographs)
├─ docs/
│  └─ STATUS.md
├─ src/
│  └─ python/
│     └─ sems_pipeline.py       reconstructed draft, not the submitted source
├─ data/
│  ├─ raw/                     placeholder
│  └─ processed/               placeholder
├─ matlab/
│  └─ xMicroGrid_NShandu.slx   Simulink microgrid model (supplied by the author)
├─ notebooks/                  placeholder
└─ media/photos/               13 unlabelled photographs
```

## Licence

**Decision: split licence.**

- **Source code, firmware, scripts and the Simulink model:** MIT License — see [LICENSE](LICENSE).
- **Documentation, author-owned figures and photographs:** Creative Commons Attribution 4.0 International (CC BY 4.0) — see [LICENSE-docs](LICENSE-docs).
- **Third-party datasets, images and quoted material:** retain their original licences; do **not** relicense them under MIT/CC BY.
- **TDHA25 and any restricted physical dataset:** excluded from the repository licence unless the original licence and institutional approval explicitly allow redistribution.

SPDX identifiers: `MIT` for code, `CC-BY-4.0` for documentation and figures.
