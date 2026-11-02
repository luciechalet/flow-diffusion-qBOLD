# Flow-diffusion qBOLD

Code for Chalet et al., *Flow-diffusion qBOLD MRI: a physiology-informed framework for oxygen metabolism mapping* (NeuroImage, under revision).

## Contents

| Folder | What | Used for |
|---|---|---|
| `python/flow_diff_qBOLD_model.py` | Flow-diffusion qBOLD forward model and solver | Simulations, calibration |
| `matlab/wrappers/wrapper_flow_diffusion_qBOLD.m` | Voxelwise inversion | In vivo OEF, CBVdHb, MTTcap, CMRO2 maps |

Notebooks for the simulations, the calibration and the main figures: to be added.

## MATLAB inversion

The model equations and the solver can be found as local functions at the end of the wrapper (lines 301–359). `matlab/support_functions/` holds `python_cmd.m` (selecting which Python to call) and the Python scripts that write the JSON sidecars of the output maps.

Requirements: MATLAB with the Optimization Toolbox (`fsolve`) and the Image Processing Toolbox (`niftiread`, `niftiwrite`). Tested on MATLAB 2022b and 2025a.

## Data

The calibration and the figures use a table of per-subject ROI medians.
*In vivo* data used in the article may be shared upon reasonable request to the corresponding author.

## License

MIT, see `LICENSE`.

