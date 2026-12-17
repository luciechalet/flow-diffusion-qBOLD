# Flow-diffusion qBOLD

Code for Chalet et al., *Flow-diffusion qBOLD MRI: a physiology-informed framework for oxygen metabolism mapping*, NeuroImage (2026) 122382, https://doi.org/10.1016/j.neuroimage.2026.122382

## Contents

| Path | What | Used for |
|---|---|---|
| `python/flow_diff_qBOLD_model.py` | Flow-diffusion qBOLD forward model and solver | Simulations, calibration |
| `python/sim_utils.py`, `plot_utils.py`, `stats_utils.py` | Sampling and inversion scenarios; figure helpers; agreement statistics | Notebooks |
| `notebooks/calibration.ipynb` | Cρ/k calibration and leave-one-subject-out check | Cρ/k, calibration figure |
| `notebooks/simulations_OEF.ipynb`, `simulations_CBVdHb.ipynb` | Verification of the inversion and error maps | Simulation figures |
| `notebooks/figures_in_vivo.ipynb` | qBOLD vs cBOLD agreement, regional tests, CBF independence, fixed vs measured physiology | In vivo figures (main and supplementary) |
| `notebooks/identifiability.ipynb` | Monotonicity and conditioning of the R2′ → OEF inversion | Identifiability figure |
| `notebooks/input_bias.ipynb` | OEF and CBVdHb bias from an additive R2′ offset and from arterial transit time | Input-bias figure |
| `notebooks/monte_carlo_sensitivity.ipynb`, `python/monte_carlo.py` | Global (Sobol) sensitivity to the model constants and measured inputs | Sensitivity figures |
| `notebooks/solver_check.ipynb`, `matlab/tests/solver_check.m` | Python solver vs MATLAB wrapper on the same ROI inputs | Implementation check |
| `matlab/wrappers/wrapper_flow_diffusion_qBOLD.m` | Voxelwise inversion | In vivo OEF, CBVdHb, MTTcap, CMRO2 maps |
| `data/` | Per-subject summary tables (see Data) | Calibration, figures |
| `results/` | Notebook outputs (CSV, PNG) | |

## MATLAB inversion

The model equations and the solver can be found as local functions at the end of the wrapper (lines 301–359). `matlab/support_functions/` holds `python_cmd.m` (selecting which Python to call) and the Python scripts that write the JSON sidecars of the output maps.

Requirements: MATLAB with the Optimization Toolbox (`fsolve`) and the Image Processing Toolbox (`niftiread`, `niftiwrite`). Tested on MATLAB 2022b and 2025a.


## Python

The notebooks run from `notebooks/` (they import `../python`, read `../data` and write `../results`). Requirements: Python ≥ 3.10, numpy, scipy, pandas, matplotlib, seaborn, pingouin, statannotations and SALib. Tested with Python 3.10.18, numpy 2.2.6, scipy 1.15.2, pandas 2.3.0, matplotlib 3.10.3, seaborn 0.13.2, pingouin 0.5.5, statannotations 0.7.1, SALib 1.5.2.


## Data

`data/` holds de-identified per-subject summary tables (12 healthy volunteers, IDs recoded `sub-01` … `sub-12`); no images or voxel-level data.

| File | Columns | Content |
|---|---|---|
| `roi_medians.csv` | `subject, method, ROI, map, median` | Median over the voxels of each ROI, `cortical GM` and 5 lobes (`Frontal`, `Temporal`, `Insula`, `Parietal`, `Occipital`): qBOLD inputs and outputs, fixed-physiology qBOLD outputs and cBOLD maps. Used by `notebooks/figures_in_vivo.ipynb` |
| `roi_medians_calibration.csv` | `subject, method, ROI, map, median` | Same layout; the qBOLD inputs (`R2'`, `CBF`) and the cBOLD maps used for the Cρ/k calibration |
| `subject_physiology.csv` | `subject, sex, Hb, PaO2, PaCO2` | Hb (g/dL), arterial PaO2 and PaCO2 (mmHg) |
| `snr_summary.csv` | `subject, T2s_brain_median, sigma_T2s, T2_brain_median, sigma_T2` | Whole-brain median T2* and T2 and their noise σ (ms), for the R2′ noise simulations |

Methods in `roi_medians.csv` and `roi_medians_calibration.csv` (every ROI in SPM GM PVE > 0.5):
- `qBOLD`: flow-diffusion qBOLD inverted voxelwise at Cρ/k = 2.01 with each subject's measured Hb, PaO2 and PaCO2 (`matlab/wrappers/wrapper_flow_diffusion_qBOLD.m`). Inputs `R2'` (s⁻¹) and `CBF` (resting pCASL, mL/100g/min); outputs `OEF` (%), `CMRO2` (µmol/100g/min), `CBV` (CBVdHb, mL/100g) and `MTTcap` (s), restricted to voxels with 0 < OEF < 100 %. `roi_medians_calibration.csv` holds the two inputs only.
- `qBOLD_fixedPhysio`: the same inversion with population values instead of the measured physiology (Hb 13.49 g/dL in men, 11.97 g/dL in women; PaO2 91.51 mmHg; PaCO2 37.50 mmHg): `OEF`, `CMRO2`, `CBV`, `MTTcap`.
- `cBOLD_baselineCBF`: calibrated BOLD (breath-hold, PETCO2 regression) with the baseline CBF from the pCASL series before the 1st breath-hold, independent of the qBOLD CBF. OEF0 calibrates Cρ/k (`notebooks/calibration.ipynb`), and is the reference for the qBOLD vs cBOLD agreement (`notebooks/figures_in_vivo.ipynb`).
- `cBOLD_rsCBF`: the same calibrated BOLD with the resting-state pCASL CBF (the qBOLD CBF input) as baseline CBF.
- cBOLD maps: `OEF0` (%), `CBF0` (mL/100g/min), `CBV0` (mL/100g), `CMRO20` (µmol/100g/min), `MCTT0` (s).

Other *in vivo* data used in the article may be shared upon reasonable request to the corresponding author.

## How to cite

If you use this code, please cite the article:

> Chalet L, Di Censo D, Fear EJ, Rocco G, Pomante S, Graziano F, Carriero M, Biondetti E, Perpetuini D, Caporale AS, Zappalà S, Fasano F, Germuska M, Wise RG, Chiarelli AM. Flow-diffusion qBOLD MRI: a physiology-informed framework for oxygen metabolism mapping. *NeuroImage* 2026;122382. https://doi.org/10.1016/j.neuroimage.2026.122382

```bibtex
@article{chalet_flow-diffusion_2026,
  title   = {Flow-diffusion {qBOLD} {MRI}: {A} physiology-informed framework for oxygen metabolism mapping},
  author  = {Chalet, Lucie and Di Censo, Davide and Fear, Elizabeth J. and Rocco, Giulia and Pomante, Sara and Graziano, Francesca and Carriero, Manuela and Biondetti, Emma and Perpetuini, David and Caporale, Alessandra S. and Zappalà, Stefano and Fasano, Fabrizio and Germuska, Michael and Wise, Richard G. and Chiarelli, Antonio M.},
  journal = {NeuroImage},
  year    = {2026},
  pages   = {122382},
  issn    = {1053-8119},
  doi     = {10.1016/j.neuroimage.2026.122382}
}
```

## License

MIT, see `LICENSE`.

