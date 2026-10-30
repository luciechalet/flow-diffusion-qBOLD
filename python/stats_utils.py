"""Agreement statistics for the qBOLD vs cBOLD comparisons, copied unchanged from the revisions repo (revision_utils.py)."""
import numpy as np
import pandas as pd


def deming(a, b, delta=1.0):
    """Deming regression of b on a. delta = error variance of b / error variance of a (1 = both methods equally noisy)."""
    ma, mb = a.mean(), b.mean()
    saa, sbb, sab = ((a - ma)**2).mean(), ((b - mb)**2).mean(), ((a - ma) * (b - mb)).mean()
    slope = (sbb - delta*saa + np.sqrt((sbb - delta*saa)**2 + 4*delta*sab**2)) / (2*sab)
    return slope, mb - slope*ma


def icc_a1(a, b):
    """ICC(A,1): two-way, absolute agreement, single measurement (McGraw & Wong 1996). Same as pingouin 'ICC2'."""
    Y = np.column_stack([a, b]); n, k = Y.shape; g = Y.mean()
    ss_rows = k * ((Y.mean(axis=1) - g)**2).sum()
    ss_cols = n * ((Y.mean(axis=0) - g)**2).sum()
    ss_err = ((Y - g)**2).sum() - ss_rows - ss_cols
    msr, msc, mse = ss_rows/(n-1), ss_cols/(k-1), ss_err/((n-1)*(k-1))
    return (msr - mse) / (msr + (k-1)*mse + k*(msc - mse)/n)


def _agreement_point(a, b):
    diff, avg = b - a, (a + b) / 2
    bias, sd = diff.mean(), diff.std(ddof=1)
    slope, intercept = deming(a, b)
    return {"bias": bias, "loa_low": bias - 1.96*sd, "loa_high": bias + 1.96*sd,
            "icc": icc_a1(a, b), "deming_slope": slope, "deming_intercept": intercept,
            "prop_bias_slope": np.polyfit(avg, diff, 1)[0], "r": np.corrcoef(a, b)[0, 1]}


def agreement(d, x="cBOLD", y="mqBOLD-flowD", n_boot=5000, seed=0):
    """Agreement of y vs x, one row per subject, with 95% percentile bootstrap CIs (resampling subjects)."""
    d = d.dropna(subset=[x, y])
    assert d["subject"].is_unique, "agreement() expects one row per subject"
    a, b = d[x].to_numpy(float), d[y].to_numpy(float)
    est = _agreement_point(a, b)
    rng = np.random.default_rng(seed)
    boots = pd.DataFrame([_agreement_point(a[i], b[i]) for i in rng.integers(0, len(a), (n_boot, len(a)))])
    out = {"n_subjects": len(a)}
    for k, v in est.items():
        out[k] = v
        out[k + "_ci_low"], out[k + "_ci_high"] = np.nanpercentile(boots[k], [2.5, 97.5])
    return out
