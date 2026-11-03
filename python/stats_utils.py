"""Agreement and lobe statistics for the in vivo comparisons, copied unchanged from the revisions repo (revision_utils.py)."""
import itertools
import numpy as np
import pandas as pd
import pingouin as pg
from statannotations.Annotator import Annotator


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

LOBES = ["Frontal", "Temporal", "Insula", "Parietal", "Occipital"]
LOBE_PAIRS = list(itertools.combinations(LOBES, 2))  # the 10 pairs, same order as the old notebook's lobe_pairs


def paired(long_df, roi, map_c, map_q, stat="median"):
    """One row per subject: cBOLD map_c and qBOLD map_q values of `stat` in `roi`, subjects missing either dropped."""
    sub = long_df[(long_df["ROI"] == roi) & long_df["map"].isin([map_c, map_q])]
    sub = sub.drop_duplicates(subset=["subject", "map", stat])
    if sub.duplicated(["subject", "map"]).any():
        raise ValueError(f"Conflicting duplicate rows for {roi} {map_c}/{map_q}")
    wide = sub.pivot(index="subject", columns="map", values=stat).rename(columns={map_c: "cBOLD", map_q: "mqBOLD-flowD"})
    return wide.dropna().reset_index()


def lobe_tests(ax, data, map_name, value="median", plot="violinplot", **annot_kws):
    """Lobes as repeated measures: Shapiro-Wilk per lobe, Friedman, then Wilcoxon signed-rank on all 10 pairs (Holm), stars on ax.
    Returns the test results as a DataFrame (one row per test) for the notebook's own stats CSV."""
    wide = data.drop_duplicates(["subject", "ROI", value]).pivot(index="subject", columns="ROI", values=value)[LOBES].dropna()
    long = wide.reset_index().melt(id_vars="subject", var_name="ROI", value_name=value)
    n = {"n_subjects": len(wide), "n_obs": len(long)}
    sw = pg.normality(long, dv=value, group="ROI")
    fr = pg.friedman(long, dv=value, within="ROI", subject="subject")
    pw = pg.pairwise_tests(long, dv=value, within="ROI", subject="subject", parametric=False, padjust="holm")
    rows = [{"map": map_name, "test": "Shapiro-Wilk", "param1": roi, "stat": sw.loc[roi, "W"], "p": sw.loc[roi, "pval"], **n} for roi in LOBES]
    rows.append({"map": map_name, "test": "Friedman", "param1": "ROI", "stat": fr["Q"].iloc[0], "p": fr["p-unc"].iloc[0], **n})
    rows += [{"map": map_name, "test": "Wilcoxon signed-rank", "param1": r["A"], "param2": r["B"], "stat": r["W-val"], "p": r["p-unc"],
              "correction": "Holm", "corrected_p": r["p-corr"], **n} for _, r in pw.iterrows()]
    print(f"{map_name}: Friedman Q={fr['Q'].iloc[0]:.2f}, p={fr['p-unc'].iloc[0]:.3g} (n={n['n_subjects']} subjects, {n['n_obs']} obs)")
    if fr["p-unc"].iloc[0] < 0.05:
        p_corr = {frozenset((r["A"], r["B"])): r["p-corr"] for _, r in pw.iterrows()}
        annot = Annotator(ax, LOBE_PAIRS, data=long, x="ROI", y=value, order=LOBES, plot=plot)
        annot.configure(text_format="star", loc="outside", hide_non_significant=True, line_height=0, **annot_kws)
        annot.set_pvalues_and_annotate([p_corr[frozenset(p)] for p in LOBE_PAIRS])
    return pd.DataFrame(rows)
