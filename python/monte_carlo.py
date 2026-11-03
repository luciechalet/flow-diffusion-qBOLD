"""Monte-Carlo global sensitivity of flow-diffusion qBOLD to the model constants and measured inputs.
Each Sobol sample is one set of factors (relative scales of the model constants and measured inputs, cohort PmO2) used to
generate R2' and CBF for a fixed virtual cohort; the inversion always uses the nominal model, Cρ/k = CRHO_K and PmO2 = 0,
as in vivo. Writes one row per Sobol sample (factors, OEF and CBVdHb bias and RMSE) to results/monte_carlo/monte_carlo_runs.csv.
Run from python/:  python monte_carlo.py --N 1024"""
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

def run_sample(x, c):
    """One Sobol sample x (factor values in PROBLEM order) on the cohort c (dict of arrays): generate R2' and CBF with the scaled
    constants, invert them with the nominal model. Errors are absolute, recovered - true: OEF in %, CBVdHb in mL/100 g."""
    f = dict(zip(PROBLEM["names"], x))
    # Generation: scaled constants, true Hb and gases, cohort PmO2
    k, rho, h, w = fm.k * f["k"], fm.rho * f["rho"], fm.h * f["h"], 0.5 * f["w"]
    Crho_k_true = su.CRHO_K * f["Crho_k"]
    P50 = fm.calc_P50(c["PaCO2"]) * f["P50"]
    CaO2 = fm.calc_CaO2(c["PaO2"], P50, c["Hb"], h=h)
    SO2 = fm.calc_SO2(c["OEF"], c["Hb"], CaO2)
    chi = fm.calc_chi_blood(SO2, HCT_FACTOR * f["Hct_factor"] * c["Hb"],
                            DeltaXi_RBCo_Water=DXI_RBC * f["DeltaXi_RBC"], DeltaXi0=DXI0 * f["DeltaXi0"])
    R2p = fm.calc_R2p(c["CBVdHb"], chi, Crho_k_true * k / rho, fm.Dr_cylinders)  # depends on k, rho only through Crho_k_true
    CBF = fm.calc_CBF(c["CBVdHb"], c["OEF"], CaO2, P50, f["PmO2"], rho=rho, k=k, h=h, w=w)
    # Inversion, as in vivo: nominal model, measured Hb and gases, Cρ/k = CRHO_K, PmO2 = 0
    Hb_m = c["Hb"] * f["Hb_measured"]
    P50_m = fm.calc_P50(c["PaCO2"] * f["PaCO2_measured"])
    CaO2_m = fm.calc_CaO2(c["PaO2"] * f["PaO2_measured"], P50_m, Hb_m)
    with np.errstate(divide="ignore", invalid="ignore"):  # unsolvable samples are NaN (fallback=False) and counted
        SO2_rec, _ = fm.flow_diffusion_qBOLD_solver_vec(R2p, CBF, CaO2_m, P50_m, Hb_m, HCT_FACTOR * Hb_m,
                                                        su.CRHO_K * fm.k / fm.rho, PmO2=0, fallback=False)
        OEF_rec = fm.calc_OEF(SO2_rec, Hb_m, CaO2_m)
        CBVdHb_rec = fm.calc_CBVdHb(CBF, OEF_rec, CaO2_m, P50_m, 0)
    # Evaluation filter of the simulations notebooks: CBF > 10 and R2' > 0
    keep = (CBF > 10) & (R2p > 0)
    solved = keep & np.isfinite(OEF_rec)
    e_OEF = (OEF_rec - c["OEF"])[solved] * 100
    e_CBV = (CBVdHb_rec - c["CBVdHb"])[solved] * 100
    return {"Crho_k_true": Crho_k_true, "kept_pct": keep.mean() * 100, "unsolved_pct": (keep & ~solved).sum() / keep.sum() * 100,
            "OEF_bias": e_OEF.mean(), "OEF_RMSE": np.sqrt(np.mean(e_OEF**2)),
            "CBVdHb_bias": e_CBV.mean(), "CBVdHb_RMSE": np.sqrt(np.mean(e_CBV**2))}



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--N", type=int, default=1024, help="Sobol base sample (power of 2); runs = N × (num_vars + 2)")
    p.add_argument("--seed", type=int, default=0, help="seed of the cohort and of the Sobol sequence")
    p.add_argument("--out", default=os.path.join("..", "results", "monte_carlo", "monte_carlo_runs.csv"))
    a = p.parse_args()
    cohort = {name: col.to_numpy() for name, col in su.sample_physiology(N_COHORT, seed=a.seed).items()}  # its PmO2 column is not used
    X = sobol_sample.sample(PROBLEM, a.N, calc_second_order=False, seed=a.seed)
    print(f"{len(X)} Sobol samples × {N_COHORT} subjects")
    t0, rows = time.time(), []
    for i, x in enumerate(X):
        rows.append(run_sample(x, cohort))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(X)}  {time.time() - t0:.0f} s", flush=True)
    out = pd.concat([pd.DataFrame(X, columns=PROBLEM["names"]), pd.DataFrame(rows)], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
