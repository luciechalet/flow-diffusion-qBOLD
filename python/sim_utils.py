"""Simulation helpers for the flow-diffusion qBOLD notebooks: physiological sampling, forward model, inversion scenarios, binned errors.
Distributions and ranges are those of the submitted article (old simulations notebook, cells 8-9)."""
import numpy as np
import pandas as pd
from scipy.stats import truncnorm
import flow_diff_qBOLD_model as fm
import os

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


def calibrate_Crho_k(data_dir, cbold="cBOLD_rsCBF_submitted", roi="cortical GM", PmO2=0):
    """Per-subject Cρ/k from the shared tables (= revisions notebook 09, cell 4): qBOLD R2' and CBF, cBOLD OEF0, measured Hb, PaO2, PaCO2.
    The calibrated value is the median over subjects: 2.097 for the submitted cBOLD run, cortical GM, PmO2 = 0."""
    m = pd.read_csv(os.path.join(data_dir, "roi_medians.csv")).query("ROI == @roi").pivot(index="subject", columns=["method", "map"], values="median")
    p = pd.read_csv(os.path.join(data_dir, "subject_physiology.csv")).set_index("subject").loc[m.index]
    P50 = fm.calc_P50(p["PaCO2"])
    CaO2 = fm.calc_CaO2(p["PaO2"], P50, p["Hb"])
    Hct = 3 * p["Hb"] * 1e-2 * 0.85
    oef = m[(cbold, "OEF0")] / 100
    cbv = fm.calc_CBVdHb(m[("qBOLD", "CBF")], oef, CaO2, P50, PmO2)
    chi = fm.calc_chi_blood(fm.calc_SO2(oef, p["Hb"], CaO2), Hct)
    return fm.calc_Crho_k(m[("qBOLD", "R2'")], cbv, chi).rename("Crho_k")
