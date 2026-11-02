# Flow-diffusion qBOLD

Code for Chalet et al., *Flow-diffusion qBOLD MRI: a physiology-informed framework for oxygen metabolism mapping* (NeuroImage, under revision).

## Contents

| Path | What | Used for |
|---|---|---|
| `python/flow_diff_qBOLD_model.py` | Flow-diffusion qBOLD forward model and solver | Simulations, calibration |
| `python/sim_utils.py`, `plot_utils.py`, `stats_utils.py` | Sampling and inversion scenarios; figure helpers; agreement statistics | Notebooks |
| `notebooks/calibration.ipynb` | Cρ/k calibration and leave-one-subject-out check | Cρ/k, calibration figure |
| `notebooks/simulations_OEF.ipynb`, `simulations_CBVdHb.ipynb` | Verification of the inversion and error maps | Simulation figures |
| `matlab/wrappers/wrapper_flow_diffusion_qBOLD.m` | Voxelwise inversion | In vivo OEF, CBVdHb, MTTcap, CMRO2 maps |
| `data/` | Per-subject summary tables (see Data) | Calibration, figures |
| `results/` | Notebook outputs (CSV, PNG) | |

The notebook for the in vivo figures is to be added.


Notebooks for the simulations, the calibration and the main figures: to be added.

## MATLAB inversion

The model equations and the solver can be found as local functions at the end of the wrapper (lines 301–359). `matlab/support_functions/` holds `python_cmd.m` (selecting which Python to call) and the Python scripts that write the JSON sidecars of the output maps.

Requirements: MATLAB with the Optimization Toolbox (`fsolve`) and the Image Processing Toolbox (`niftiread`, `niftiwrite`). Tested on MATLAB 2022b and 2025a.


## Python

The notebooks run from `notebooks/` (they import `../python`, read `../data` and write `../results`). Requirements: Python ≥ 3.10, numpy, scipy, pandas, matplotlib, seaborn, pingouin.


## Data

`data/` holds de-identified per-subject summary tables (12 healthy volunteers, IDs recoded `sub-01` … `sub-12`); no images or voxel-level data.

| File | Columns | Content |
|---|---|---|
| `roi_medians.csv` | `subject, method, ROI, map, median` | Median over the voxels of each ROI: `cortical GM` and 5 lobes (`Frontal`, `Temporal`, `Insula`, `Parietal`, `Occipital`) |
| `subject_physiology.csv` | `subject, sex, Hb, PaO2, PaCO2` | Hb (g/dL), arterial PaO2 and PaCO2 (mmHg) |
| `snr_summary.csv` | `subject, T2s_brain_median, sigma_T2s, T2_brain_median, sigma_T2` | Whole-brain median T2* and T2 and their noise σ (ms), for the R2′ noise simulations |

Methods in `roi_medians.csv`:
- `qBOLD`: flow-diffusion qBOLD with each subject's Hb, PaO2 and PaCO2 (Cρ/k = 2.1), inside the GM mask (SPM GM PVE > 0.5), 0 < OEF < 100 %. Maps `R2'` (s⁻¹), `CBF` (resting pCASL, mL/100g/min), `OEF` (%), `CBV` (CBVdHb, mL/100g), `CMRO2` (µmol/100g/min), `MTTcap` (s).
- `qBOLD_fixedPhysio`: the same inversion with population values (PaO2 91.51 mmHg, PaCO2 37.50 mmHg, Hb 13.49 g/dL in men and 11.97 g/dL in women). Maps `OEF`, `CBV`, `CMRO2`, `MTTcap`.
- `cBOLD_rsCBF`: calibrated BOLD (breath-hold, PETCO2 regression) with the CBF from resting-state pCASL as baseline CBF, inside SPM GM PVE > 0.5. Its OEF0 calibrates Cρ/k (`notebooks/calibration.ipynb`).
- `cBOLD_baselineCBF`: calibrated BOLD with baseline CBF from the 10 first pCASL series prior to breath-hold (independent of the qBOLD CBF), inside SPM GM PVE > 0.5. Reference for the qBOLD vs cBOLD agreement.
- cBOLD maps: `OEF0` (%), `CBF0` (mL/100g/min), `CBV0` (mL/100g), `CMRO20` (µmol/100g/min), `MCTT0` (s).

Other *in vivo* data used in the article may be shared upon reasonable request to the corresponding author.


## License

MIT, see `LICENSE`.

