"""Simulation helpers for the flow-diffusion qBOLD notebooks: physiological sampling, forward model, inversion scenarios, binned errors.
Distributions and ranges are those of the submitted article (old simulations notebook, cells 8-9)."""
import numpy as np
import pandas as pd
from scipy.stats import truncnorm
import flow_diff_qBOLD_model as fm
import os
from scipy.stats import truncnorm, binned_statistic_2d

KPA_TO_MMHG = 7.50062  # 1 kPa = 7.50062 mmHg

# Sampled physiology: independent truncated normals (no correlations), name: (mean, SD, min, max), in sampling order
PRIORS = {
    "PaO2":   (12.2 * KPA_TO_MMHG, 1.3 * KPA_TO_MMHG, 9.7 * KPA_TO_MMHG, 15.0 * KPA_TO_MMHG),  # mmHg, baseline, Forrer et al 2023 doi.org/10.1001/jamanetworkopen.2023.18036
    "PaCO2":  (5.0 * KPA_TO_MMHG, 0.4 * KPA_TO_MMHG, 3.9 * KPA_TO_MMHG, 5.6 * KPA_TO_MMHG),   # mmHg, idem
    "Hb":     (12.65, 18.5 * 0.10, 9, 18.5),       # g/dL, healthy non-pregnant adults, men and women averaged, Braat et al 2024 doi.org/10.1016/S2352-3026(24)00030-9; SD = 10 % of max
    "PmO2":   (0, 50 * 0.30, 0, 50),               # mmHg, 0 assumed in healthy volunteers (half-normal); SD = 30 % of max
    "OEF":    (0.35, 0.6 * 0.15, 0.1, 0.6),        # fraction, Wehrli et al 2024 doi.org/10.2463/mrms.rev.2024-0028; SD = 15 % of max
    "CBVdHb": (0.02, 0.05 * 0.15, 0.005, 0.05),    # fraction, Alzaidi et al 2024 doi.org/10.1002/mrm.30165; SD = 15 % of max
}
HB_MALE, HB_FEMALE = 13.49, 11.97  # g/dL, Braat et al 2024: fixed-Hb scenario
CRHO_K = 2.01  # Cρ/k used in vivo (wrapper default) and in all notebooks; calibrate_Crho_k gives the median 2.013 (baseline-CBF cBOLD, GM PVE > 0.5)

def _draw(n, rng):
    """n independent draws of every PRIORS variable, plus the derived Hct, P50 and CaO2 (old cells 8-9)."""
    d = pd.DataFrame({name: truncnorm.rvs((lo - m) / sd, (hi - m) / sd, loc=m, scale=sd, size=n, random_state=rng)
                      for name, (m, sd, lo, hi) in PRIORS.items()})
    d["Hct"] = 3 * d["Hb"] * 1e-2 * 0.85  # Hct ≈ 3 × Hb (g/dL); 85 % of it in the capillaries
    d["P50"] = fm.calc_P50(d["PaCO2"])
    d["CaO2"] = fm.calc_CaO2(d["PaO2"], d["P50"], Hb=d["Hb"])
    return d


def sample_physiology(n, seed=0):
    """Exactly n samples with PmO2 < PO2_cap, the capillary O2 tension at the venous end. A draw with PmO2 >= PO2_cap would need
    CBF <= 0 (no O2 gradient into the tissue): it is rejected and redrawn, so PmO2 is sampled conditioned on PmO2 < PO2_cap."""
    rng = np.random.default_rng(seed)
    parts, kept, rejected = [], 0, 0
    while kept < n:
        d = _draw(n - kept, rng)
        ok = d["PmO2"] < d["P50"] * np.power(2 / d["OEF"] - 1, 1 / fm.h)
        parts.append(d[ok])
        kept += ok.sum()
        rejected += (~ok).sum()
    print(f"sample_physiology: {n} samples (seed {seed}); {rejected} draws rejected for PmO2 >= PO2_cap ({rejected / (n + rejected) * 100:.2f} % of all draws)")
    return pd.concat(parts, ignore_index=True)


def forward(d, Crho_k):
    """Forward flow-diffusion qBOLD model (old cell 11): the 'measured' R2' (s-1) and CBF (mL/100g/min) of each sample for a given Cρ/k."""
    d = d.copy()
    d["SO2"] = fm.calc_SO2(d["OEF"], d["Hb"], d["CaO2"])
    d["chi_blood"] = fm.calc_chi_blood(d["SO2"], d["Hct"])
    d["R2p"] = fm.calc_R2p(d["CBVdHb"], d["chi_blood"], C_factor=Crho_k * fm.k / fm.rho, Dr_cylinders=fm.Dr_cylinders)
    d["CBF"] = fm.calc_CBF(d["CBVdHb"], d["OEF"], d["CaO2"], d["P50"], d["PmO2"])
    q = [0.025, 0.5, 0.975]
    print(f"forward (Cρ/k = {Crho_k:.3f}): R2' quantiles 2.5/50/97.5 % = {d['R2p'].quantile(q).round(2).tolist()} s-1; "
          f"CBF = {d['CBF'].quantile(q).round(1).tolist()} mL/100g/min; min CBF = {d['CBF'].min():.2g}")
    return d


def calibrate_Crho_k(data_dir, cbold="cBOLD_baselineCBF", roi="cortical GM", PmO2=0):
    """Per-subject Cρ/k from the shared tables (= revisions notebook 09, cell 4): qBOLD R2' and CBF, cBOLD OEF0, measured Hb, PaO2, PaCO2.
    The calibrated value is the median over subjects: 2.013 for cBOLD_baselineCBF, qBOLD R2' and CBF at GM PVE > 0.5, cortical GM, PmO2 = 0."""
    m = pd.read_csv(os.path.join(data_dir, "roi_medians_calibration.csv")).query("ROI == @roi").pivot(index="subject", columns=["method", "map"], values="median")
    p = pd.read_csv(os.path.join(data_dir, "subject_physiology.csv")).set_index("subject").loc[m.index]
    P50 = fm.calc_P50(p["PaCO2"])
    CaO2 = fm.calc_CaO2(p["PaO2"], P50, p["Hb"])
    Hct = 3 * p["Hb"] * 1e-2 * 0.85
    oef = m[(cbold, "OEF0")] / 100
    cbv = fm.calc_CBVdHb(m[("qBOLD", "CBF")], oef, CaO2, P50, PmO2)
    chi = fm.calc_chi_blood(fm.calc_SO2(oef, p["Hb"], CaO2), Hct)
    return fm.calc_Crho_k(m[("qBOLD", "R2'")], cbv, chi).rename("Crho_k")


ASL_SNR, ASL_SNR_SD = 6.1, 5.4  # CBF SNR, Chiarelli et al 2022 doi.org/10.1177/0271678X221077332
SCENARIOS = ["ideal", "PmO2_0", "PmO2_10", "no_gas", "Hb_male", "Hb_female", "R2p_noise", "CBF_noise", "R2p_CBF_noise"]


def load_sigma_R2p(data_dir):
    """Per-subject σ_R2' (s-1) propagated from the T2* and T2 noise (old cell 38): sqrt((R2*·σ_T2*/T2*)² + (R2·σ_T2/T2)²)."""
    s = pd.read_csv(os.path.join(data_dir, "snr_summary.csv")).set_index("subject")
    R2s, R2 = 1000 / s["T2s_brain_median"], 1000 / s["T2_brain_median"]
    return np.sqrt((R2s * s["sigma_T2s"] / s["T2s_brain_median"])**2 + (R2 * s["sigma_T2"] / s["T2_brain_median"])**2).rename("sigma_R2p")


def run_scenario(d, scenario, Crho_k, sigma_R2p=None, seed=1):
    """Invert the simulated R2' and CBF under one scenario (old cells 12, 18, 25, 30, 40, 45, 50); adds the measured inputs,
    OEF_recovered, CBVdHb_recovered, MCTT_recovered and fval. What the inversion is given, per scenario:
      ideal              everything true
      PmO2_0, PmO2_10    PmO2 fixed to 0 or 10 mmHg
      no_gas             PaO2, PaCO2 fixed to the prior means (P50 and CaO2 from them; measured Hb)
      Hb_male, Hb_female Hb fixed to HB_MALE or HB_FEMALE (CaO2, Hct and OEF from it)
      R2p_noise          R2' + N(0, σ), σ per sample from N(mean, SD) of the per-subject sigma_R2p (load_sigma_R2p)
      CBF_noise          CBF + N(0, CBF/SNR), SNR per sample log-normal with mean ASL_SNR and SD ASL_SNR_SD
      R2p_CBF_noise      both noises"""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; one of {SCENARIOS}")
    rng = np.random.default_rng(seed)
    d = d.copy()
    R2p, CBF = d["R2p"], d["CBF"]
    CaO2, P50, Hb, Hct, PmO2 = d["CaO2"], d["P50"], d["Hb"], d["Hct"], d["PmO2"]
    if scenario in ("PmO2_0", "PmO2_10"):
        PmO2 = float(scenario.split("_")[1])
    if scenario == "no_gas":
        P50 = fm.calc_P50(PRIORS["PaCO2"][0])
        CaO2 = fm.calc_CaO2(PRIORS["PaO2"][0], P50, Hb=Hb)
    if scenario in ("Hb_male", "Hb_female"):
        Hb = HB_MALE if scenario == "Hb_male" else HB_FEMALE
        CaO2 = fm.calc_CaO2(d["PaO2"], P50, Hb=Hb)
        Hct = 3 * Hb * 1e-2 * 0.85
    if scenario in ("R2p_noise", "R2p_CBF_noise"):
        sigma = rng.normal(sigma_R2p.mean(), sigma_R2p.std(), len(d))
        R2p = R2p + rng.normal(0, sigma)
    if scenario in ("CBF_noise", "R2p_CBF_noise"):
        s_ln = np.sqrt(np.log(1 + (ASL_SNR_SD / ASL_SNR)**2))  # log-normal SNR with mean ASL_SNR and SD ASL_SNR_SD
        snr = rng.lognormal(np.log(ASL_SNR) - s_ln**2 / 2, s_ln, len(d))
        CBF = CBF + rng.normal(0, CBF / snr)
    d["R2p_measured"], d["CBF_measured"] = R2p, CBF
    with np.errstate(divide="ignore", invalid="ignore"):  # expected at the solver's bracket edge (OEF = OEF_cap: CBVdHb -> inf) and for OEF > 1 (NaN, counted as unsolved)
        SO2, d["fval"] = fm.flow_diffusion_qBOLD_solver_vec(R2p, CBF, CaO2, P50, Hb, Hct, Crho_k * fm.k / fm.rho, PmO2=PmO2)
        d["OEF_recovered"] = fm.calc_OEF(SO2, Hb, CaO2)
        d["CBVdHb_recovered"] = fm.calc_CBVdHb(CBF, d["OEF_recovered"], CaO2, P50, PmO2)
        d["MCTT_recovered"] = fm.calc_MCTT(CBF, d["CBVdHb_recovered"])
    return d


def error_summary(r, param, y, y_range, x="MCTT_recovered", x_range=(0.5, 4), bins=40):
    """Error of param ("OEF" or "CBVdHb", in %) for one solved scenario: overall summary, and RMSE binned on (y, x) for plot_utils.error_figure.
    Evaluated only on samples with measured CBF > 10 mL/100g/min and R2' > 0,
    and solved (recovered value not NaN). Returns (panel dict: grid, x_edges, y_edges; summary dict)."""
    kept = (r["CBF_measured"] > 10) & (r["R2p_measured"] > 0)
    solved = kept & r[f"{param}_recovered"].notna()
    s = r[solved]
    err = (s[f"{param}_recovered"] - s[param]) * 100  # %: percentage points of OEF, mL/100 mL of CBVdHb
    stat, y_edges, x_edges, _ = binned_statistic_2d(s[y], s[x], err**2, statistic="mean", bins=bins, range=[y_range, x_range])
    summary = {"param": param, "n": len(r), "kept_%": kept.mean() * 100, "unsolved_%_of_kept": (kept & ~solved).sum() / kept.sum() * 100,
               "RMSE_%": np.sqrt((err**2).mean()), "bias_%": err.mean(), "r": np.corrcoef(s[param], s[f"{param}_recovered"])[0, 1]}
    return {"grid": np.sqrt(stat), "x_edges": x_edges, "y_edges": y_edges}, summary
