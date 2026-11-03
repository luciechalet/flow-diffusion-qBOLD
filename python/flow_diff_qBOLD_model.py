import numpy as np
from scipy.optimize import fsolve


## Definition of fixed parameters
B0=3 # Tesla - static magnetic field strength
gamma = 2.675e8 # rad⋅s−1⋅T−1 - gyromagnetic ratio
Dr_cylinders = ((1/3)*gamma*B0)/1e6 # Hz/ppm SI - Geometry of field deformation induced by straight cylinders (model for blood vessels) Yablonskiy and Haacke, 1994
O2conv=44.66 # 1 mLO2/mL ≈ 44.66µmolO2/mL conversion of mL O2 to µmolO2
h=2.8 # Hill coefficient, adimensional
k=3 # oxygen effective permeability (3 µmol/mmHg/mL/min)
rho=2 # relation between CBVdHb and CBVcapillary (2)
phi=1.32 # Oxygen binding capacity of hemoglobin, ml of oxygen/g of Hb
eps=0.0031 # mL/mmHg/dL the oxygen plasma solubility
HCO3m=24 # mmol/L - Bicarbonate concentration in blood (HCO₃⁻)
DeltaXi_RBCo_Water = (-4*np.pi*0.014) # ppm SI - Susceptibility difference between fully oxygenated RBC and water in SI Berg et al., 2021
DeltaXi0 = (4*np.pi*0.264) # ppm SI - Susceptibility difference between fully oxygenated and fully deoxygenated RBC in SI

## Physiological models
def calc_SaO2(PaO2,P50,h=2.8): # Hill Equation: Hill A.V. The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves. J. Physiol. (1910) 40 iv–vii.
    return 1/(1+np.pow(P50/PaO2,h))

def calc_CaO2(PaO2,P50,Hb, h=2.8, phi=1.32, eps=0.0031): # Oxygen content equation: CaO2 = (φ * Hb * SaO2) + (PaO2 * ε) where φ is the oxygen binding capacity of hemoglobin, Hb is the hemoglobin concentration, SaO2 is the arterial oxygen saturation, PaO2 is the partial pressure of oxygen in arterial blood, and ε is the oxygen plasma solubility.
    SaO2 = calc_SaO2(PaO2,P50,h)
    return (phi * Hb * SaO2) + (PaO2 * eps)  # mLO2/dL

def calc_pH(PaCO2,HCO3m=24): # Calculate pH from PaCO2 and HCO3- using the Henderson–Hasselbalch equation
    try:
        return 6.1 + np.log10(HCO3m / (0.03 * PaCO2))  # (Henderson–Hasselbalch)
    except:
        return 6.1 + np.log10(HCO3m / (0.03 * PaCO2.astype(float)))

def calc_P50(PaCO2,HCO3m=24): # Calculate P50 from pH 
    pH=calc_pH(PaCO2,HCO3m)  # Ensure pH is calculated before calculating P50
    return 221.87 - 26.37 * pH  # blood oxygen tension at which haemoglobin is 50% saturated (mmHg)

def calc_OEF(SO2,Hb,CaO2,phi=1.32): # oxygen extraction fraction (OEF)
    return 1-(SO2*phi*Hb)/CaO2

def calc_CBVdHb(CBF,OEF,CaO2,P50,PmO2,O2conv=44.66,rho=2,k=3,h=2.8,w=0.5): # deoxygenated blood volume fraction (CBVdHb); w: mean capillary SO2 = 1 - w*OEF (0.5 = linear SO2 decline along the capillary)
    return rho * (CBF*1e-2 * OEF * CaO2*1e-2 * O2conv) / (k * (P50 * np.pow(1/(w*OEF)-1,1/h) - PmO2))

def calc_chi_blood(SO2,Hct,DeltaXi_RBCo_Water=-4*np.pi*0.014,DeltaXi0=4*np.pi*0.264): # magnetic susceptibility of blood (chi_blood) in ppm SI
    return Hct * (DeltaXi0 * (1-SO2) + DeltaXi_RBCo_Water) # optionally, one may remove the shift of the magnetic susceptibility of fully oxygenated RBCs relative to water (DeltaXi_RBCo_Water) under the hypothesis that fully oxygenated RBCs have the same magnetic susceptibility as water, which would result in a simplified equation: xi_blood = Hct * DeltaXi0 * (1-SO2) as found in qBOLD

def calc_CMRO2(CBF,OEF,CaO2,O2conv=44.66): # Calculate CMRO2 from CBF, OEF, CaO2 with the Fick principle
    return CBF * OEF * CaO2 * 0.01 * O2conv  # µmolO2/100g/min

def calc_MCTT(CBF,CBVdHb,rho=2): # mean capillary transit time (MCTT) in seconds
    return 60 * (CBVdHb / (CBF*1e-2*rho))  # CBF is in mL/100g/min, convert to mL/g/s by multiplying by 1e-2 and dividing by 60

## Inverse models
def calc_SO2(OEF, Hb, CaO2, phi=1.32):
    return (1 - OEF) * (CaO2 / (phi * Hb))

def calc_Crho_k(R2p, CBVdHb, chi_blood, rho=2, k=3):
    return R2p / (CBVdHb * chi_blood * Dr_cylinders * (k/rho))

def calc_CBF(CBVdHb,OEF,CaO2,P50,PmO2,O2conv=44.66,rho=2,k=3,h=2.8,w=0.5): # cerebral blood flow (CBF) in mL/100g/min
    return  (CBVdHb * (k * (P50 * np.pow(1/(w*OEF)-1,1/h) - PmO2)) / (rho * (OEF * CaO2*1e-2 * O2conv))) *1e2

## flow-diffusion qBOLD functions
def calc_R2p(CBVdHb,chi_blood,C_factor,Dr_cylinders): # transverse relaxation rate R2' in s⁻¹
    return Dr_cylinders * CBVdHb * chi_blood * C_factor

def _solve_one(R2p_measured, CBF, CaO2, P50, Hb, Hct, C_factor, PmO2=0, SO2_init=np.random.uniform(0.5, 0.9), rho=2, k=3, h=2.8):  # Default initial guess for SO2 is a random value between 0.5 and 0.9
    if R2p_measured.size > 1 and np.isscalar(C_factor):  # If R2p_measured is an array and C_factor is a scalar, broadcast C_factor to match the shape of R2p_measured
        C_factor = np.full_like(R2p_measured, C_factor)  # Ensure C_factor has the same shape as R2p_measured

    # Solving the flow-diffusion qBOLD model consists in finding the SO2 value for which modeled R2' (calc_R2p) is equal to the measured R2' value.
    def solve_me(SO2):
        OEF = calc_OEF(SO2, Hb, CaO2)
        CBVdHb = calc_CBVdHb(CBF, OEF, CaO2, P50, PmO2, rho=rho, k=k, h=h)
        chi_blood = calc_chi_blood(SO2, Hct)
        return calc_R2p(CBVdHb, chi_blood, C_factor, Dr_cylinders) - R2p_measured

    # Equivalent to: y0 = initP.Yv; options = optimoptions('fsolve','Display','none'); [y,fval] = fsolve(solveMe, y0, options);
    y, info, ier, _  = fsolve(solve_me, SO2_init, full_output=True)
    if info['nfev'] == 0 or ier != 1 or abs(SO2_init - y[0]) <1e-3:  # Check if fsolve did not converge or if the solution is too far from the initial guess
        y, info, ier, _ = fsolve(solve_me, 1-SO2_init, full_output=True)
    fval = info['fvec']
    return y[0], fval[0]

def flow_diffusion_qBOLD_solver_vec(R2p_measured, CBF, CaO2, P50, Hb, Hct,
                                     C_factor, PmO2=0.0, iters=60,
                                     fallback=True, SO2_init=None, rng=None,
                                     rho=2, k=3, h=2.8):
    """Returns (SO2, fval) as float arrays, same length as the broadcast inputs."""
    args = [np.asarray(v, dtype=float) for v in
            (R2p_measured, CBF, CaO2, P50, Hb, Hct, C_factor, PmO2)]
    R2p_measured, CBF, CaO2, P50, Hb, Hct, C_factor, PmO2 = np.broadcast_arrays(*args)

    a = phi * Hb / CaO2          # OEF = 1 - a * SO2

    def modelled_R2p(SO2):
        OEF = calc_OEF(SO2, Hb, CaO2)
        CBVdHb = calc_CBVdHb(CBF, OEF, CaO2, P50, PmO2, rho=rho, k=k, h=h)
        chi_blood = calc_chi_blood(SO2, Hct)
        return calc_R2p(CBVdHb, chi_blood, C_factor, Dr_cylinders)
    # Bracket in SO2: OEF must stay in (0, OEF_cap), where OEF_cap is the OEF at which
    # P50*(2/OEF - 1)^(1/h) - PmO2 changes sign (CBVdHb -> inf).
    OEF_cap = np.minimum(2.0 / (1.0 + np.power(PmO2 / P50, h)), 1.0)
    lo = (1.0 - OEF_cap) / a
    hi = 1.0 / a
                                                                               
    with np.errstate(divide='ignore', invalid='ignore'):
        max_R2p = np.where(PmO2 > 0, np.inf, modelled_R2p(lo))
        solvable = (CBF > 0) & (R2p_measured > 0) & (R2p_measured <= max_R2p)

    SO2, step = lo.copy(), hi - lo
    for _ in range(iters):
        step *= 0.5
        SO2 += step * (modelled_R2p(SO2 + step) > R2p_measured)
    fval = modelled_R2p(SO2) - R2p_measured

    if fallback:
        if SO2_init is None:
            rng = np.random.default_rng(0) if rng is None else rng
            SO2_init = rng.uniform(0.5, 0.9)
        with np.errstate(all='ignore'):
            for i in np.flatnonzero(~solvable):
                SO2[i], fval[i] = _solve_one(
                    R2p_measured[i], CBF[i], CaO2[i], P50[i], Hb[i], Hct[i],
                    C_factor[i], PmO2[i], SO2_init, rho=rho, k=k, h=h)
    else:
        SO2 = np.where(solvable, SO2, np.nan)
        fval = np.where(solvable, fval, np.nan)

    return SO2, fval
