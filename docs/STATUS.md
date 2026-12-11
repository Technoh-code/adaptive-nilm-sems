# Status: documentation and reconstructed draft; original source still missing

## Present

| Item | Count | Notes |
|---|---|---|
| Photographs | 13 | WhatsApp JPEGs, 2026-12-04, unlabelled |
| Source code / models | 2 | `src/python/sems_pipeline.py` — reconstructed draft, **not** the submitted source; `matlab/xMicroGrid_NShandu.slx` — Simulink microgrid model supplied by the author |
| Datasets | 0 | TDHA25 and the 1,219 laboratory captures are not included |
| Models | 0 | No trained model or configuration |
| Documentation | README, STATUS | Derived from the report excerpt supplied by the author |
| Licence | Split | MIT for code; CC BY 4.0 for documentation/figures/photographs |

## Supplied from the report

- Hardware list, wiring description, sample rate and data-collection method.
- Algorithm description (event detection, 55 SVI features, Random Forest, Shrinkage Mahalanobis gate at `tau_D = 6.667`).
- Results explicitly quoted in the abstract (1,219 events, 10.0 W and 10.5 W loads, open-set distances 30.83–880.47).
- Dataset and sharing statements.
- Suggested captions for the 13 photographs (unverified).
- Simulink microgrid model (`matlab/xMicroGrid_NShandu.slx`).

## Still required

- [ ] Original implementation source: host Python and Pico W firmware.
- [ ] Final Table 3.2 feature list (the draft uses a placeholder 55-feature vector).
- [ ] Exact values from Tables 5.1–5.4 (calibration and microgrid simulation).
- [ ] Dataset release decision and permissions for the 1,219 physical captures.
- [ ] Verified captions matched to the actual photographs.
- [ ] Random Forest closed-set accuracy, if reported in the full report.

## Classification

Current status: **documented archive with a reconstructed draft**. It is not a verified
NILM/SEMS implementation, and the draft has not been validated against the original
pipeline.
