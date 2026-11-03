"""Monte-Carlo global sensitivity of flow-diffusion qBOLD to the model constants and measured inputs.
Each Sobol sample is one set of factors (relative scales of the model constants and measured inputs, cohort PmO2) used to
generate R2' and CBF for a fixed virtual cohort; the inversion always uses the nominal model, Cρ/k = CRHO_K and PmO2 = 0,
as in vivo. Writes one row per Sobol sample (factors, OEF and CBVdHb bias and RMSE) to results/monte_carlo/monte_carlo_runs.csv.
Run from python/:  python monte_carlo.py --N 512"""
import argparse, os, time
import numpy as np
import pandas as pd
from SALib.sample import sobol as sobol_sample
import flow_diff_qBOLD_model as fm
import sim_utils as su

N_COHORT = 500                                         # virtual subjects, the same for every Sobol sample
HCT_FACTOR = 3 * 1e-2 * 0.85                           # Hct = 3 × Hb (g/dL) × 0.85 (capillary fraction), as in sim_utils
DXI0, DXI_RBC = 4 * np.pi * 0.264, -4 * np.pi * 0.014  # calc_chi_blood defaults (ppm SI)

# Factors: relative scale of each constant or measured input (0.9-1.1 = ±10 % around the value the inversion uses),
# and the PmO2 of the cohort (mmHg; the inversion assumes 0)
PROBLEM = {
    "names":  ["Crho_k", "k", "rho", "Hct_factor", "h", "P50", "DeltaXi0", "DeltaXi_RBC", "w",
               "Hb_measured", "PaO2_measured", "PaCO2_measured", "PmO2"],
    "bounds": [[0.9, 1.1]] * 12 + [[0, 10]],
}
PROBLEM["num_vars"] = len(PROBLEM["names"])
