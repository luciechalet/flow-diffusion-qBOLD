import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import gaussian_kde
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import pingouin as pg
from statannotations.Annotator import Annotator
from stats_utils import LOBES, paired
from matplotlib.colors import to_rgba

def _quantile_to_level(density, quantile):
     """seaborn's iso-proportion -> iso-density mapping (seaborn/distributions.py)."""
     values = np.ravel(density)
     sorted_values = np.sort(values)[::-1]
     normalized = np.cumsum(sorted_values) / values.sum()
     idx = np.searchsorted(normalized, 1 - np.asarray(quantile))
     return np.take(sorted_values, idx, mode='clip')


def fast_kdeplot(data, x, y, ax, levels, *, bw_adjust=1.0, gridsize=200, cut=3,
                fine=4, min_density_frac=0.02, fill=True, cmap=None, cbar=False,
                cbar_ax=None, cbar_kws=None, thresh=None, **contour_kws):
    """Drop-in replacement for the notebook's robust_kdeplot.

    Same bandwidth rule (Scott x bw_adjust, full data covariance), same support
    (data range +/- cut*bw, gridsize nodes per axis) and the same iso-proportion level
    semantics as seaborn -- but the density is obtained by binning the samples onto a
    lattice and convolving with the Gaussian kernel by FFT, which is O(N + G^2 log G)
    instead of O(N * G^2).

    min_density_frac drops drawn contours whose density is below that fraction of the
    peak (see Step 4).
    """
    xv = np.asarray(data[x], dtype=float)
    yv = np.asarray(data[y], dtype=float)
    m = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[m], yv[m]

    kde = gaussian_kde(np.vstack([xv, yv]))     # cheap: covariance + Scott factor only
    kde.set_bandwidth(kde.factor * bw_adjust)
    cov = kde.covariance
    bwx, bwy = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])

    x0, x1 = xv.min() - bwx * cut, xv.max() + bwx * cut
    y0, y1 = yv.min() - bwy * cut, yv.max() + bwy * cut
    xi = np.linspace(x0, x1, gridsize)
    yi = np.linspace(y0, y1, gridsize)

    n = (gridsize - 1) * fine + 1               # fine lattice for the binning step
    dx, dy = (x1 - x0) / (n - 1), (y1 - y0) / (n - 1)
    xe = np.linspace(x0 - dx / 2, x1 + dx / 2, n + 1)
    ye = np.linspace(y0 - dy / 2, y1 + dy / 2, n + 1)
    counts, _, _ = np.histogram2d(xv, yv, bins=[xe, ye])

    rx, ry = int(np.ceil(cut * bwx / dx)), int(np.ceil(cut * bwy / dy))
    KX, KY = np.meshgrid(np.arange(-rx, rx + 1) * dx,
                        np.arange(-ry, ry + 1) * dy, indexing='ij')
    P = np.linalg.inv(cov)
    kernel = np.exp(-0.5 * (P[0, 0] * KX ** 2 + 2 * P[0, 1] * KX * KY + P[1, 1] * KY ** 2))
    kernel /= kernel.sum()
    density = fftconvolve(counts, kernel, mode='same') / (xv.size * dx * dy)
    density = density[::fine, ::fine].T          # -> (len(yi), len(xi)), as seaborn

    draw_levels = np.unique(_quantile_to_level(density, levels))
    if min_density_frac:
        draw_levels = draw_levels[draw_levels >= min_density_frac * density.max()]

    contour_func = ax.contourf if fill else ax.contour
    cset = contour_func(xi, yi, density, levels=draw_levels, cmap=cmap, **contour_kws)
    if cbar:
        ax.figure.colorbar(cset, cbar_ax, ax, **({} if cbar_kws is None else cbar_kws))
    return ax

# Parula colormap
# Source - https://stackoverflow.com/a/43264077
# Posted by Nick Sweet
# Retrieved 2026-07-13, License - CC BY-SA 3.0

from matplotlib.colors import LinearSegmentedColormap

cm_data = [[0.2081, 0.1663, 0.5292], [0.2116238095, 0.1897809524, 0.5776761905], 
 [0.212252381, 0.2137714286, 0.6269714286], [0.2081, 0.2386, 0.6770857143], 
 [0.1959047619, 0.2644571429, 0.7279], [0.1707285714, 0.2919380952, 
  0.779247619], [0.1252714286, 0.3242428571, 0.8302714286], 
 [0.0591333333, 0.3598333333, 0.8683333333], [0.0116952381, 0.3875095238, 
  0.8819571429], [0.0059571429, 0.4086142857, 0.8828428571], 
 [0.0165142857, 0.4266, 0.8786333333], [0.032852381, 0.4430428571, 
  0.8719571429], [0.0498142857, 0.4585714286, 0.8640571429], 
 [0.0629333333, 0.4736904762, 0.8554380952], [0.0722666667, 0.4886666667, 
  0.8467], [0.0779428571, 0.5039857143, 0.8383714286], 
 [0.079347619, 0.5200238095, 0.8311809524], [0.0749428571, 0.5375428571, 
  0.8262714286], [0.0640571429, 0.5569857143, 0.8239571429], 
 [0.0487714286, 0.5772238095, 0.8228285714], [0.0343428571, 0.5965809524, 
  0.819852381], [0.0265, 0.6137, 0.8135], [0.0238904762, 0.6286619048, 
  0.8037619048], [0.0230904762, 0.6417857143, 0.7912666667], 
 [0.0227714286, 0.6534857143, 0.7767571429], [0.0266619048, 0.6641952381, 
  0.7607190476], [0.0383714286, 0.6742714286, 0.743552381], 
 [0.0589714286, 0.6837571429, 0.7253857143], 
 [0.0843, 0.6928333333, 0.7061666667], [0.1132952381, 0.7015, 0.6858571429], 
 [0.1452714286, 0.7097571429, 0.6646285714], [0.1801333333, 0.7176571429, 
  0.6424333333], [0.2178285714, 0.7250428571, 0.6192619048], 
 [0.2586428571, 0.7317142857, 0.5954285714], [0.3021714286, 0.7376047619, 
  0.5711857143], [0.3481666667, 0.7424333333, 0.5472666667], 
 [0.3952571429, 0.7459, 0.5244428571], [0.4420095238, 0.7480809524, 
  0.5033142857], [0.4871238095, 0.7490619048, 0.4839761905], 
 [0.5300285714, 0.7491142857, 0.4661142857], [0.5708571429, 0.7485190476, 
  0.4493904762], [0.609852381, 0.7473142857, 0.4336857143], 
 [0.6473, 0.7456, 0.4188], [0.6834190476, 0.7434761905, 0.4044333333], 
 [0.7184095238, 0.7411333333, 0.3904761905], 
 [0.7524857143, 0.7384, 0.3768142857], [0.7858428571, 0.7355666667, 
  0.3632714286], [0.8185047619, 0.7327333333, 0.3497904762], 
 [0.8506571429, 0.7299, 0.3360285714], [0.8824333333, 0.7274333333, 0.3217], 
 [0.9139333333, 0.7257857143, 0.3062761905], [0.9449571429, 0.7261142857, 
  0.2886428571], [0.9738952381, 0.7313952381, 0.266647619], 
 [0.9937714286, 0.7454571429, 0.240347619], [0.9990428571, 0.7653142857, 
  0.2164142857], [0.9955333333, 0.7860571429, 0.196652381], 
 [0.988, 0.8066, 0.1793666667], [0.9788571429, 0.8271428571, 0.1633142857], 
 [0.9697, 0.8481380952, 0.147452381], [0.9625857143, 0.8705142857, 0.1309], 
 [0.9588714286, 0.8949, 0.1132428571], [0.9598238095, 0.9218333333, 
  0.0948380952], [0.9661, 0.9514428571, 0.0755333333], 
 [0.9763, 0.9831, 0.0538]]

parula_map = LinearSegmentedColormap.from_list('parula', cm_data)

# set plotting style and color palette
custom_params = {'axes.facecolor': 'white',
    'axes.edgecolor': 'black',
    'axes.grid': True,
    'axes.axisbelow': 'line',
    'axes.labelcolor': 'black',
    'figure.facecolor': 'white',
    'grid.color': "#b0b0b081",
    'grid.alpha': 0.5,
    'grid.linestyle': '-',
    'text.color': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'patch.edgecolor': 'black',
    'patch.force_edgecolor': False,
    'image.cmap': 'viridis',
    'font.family': ['sans-serif'],
    'font.sans-serif': ['DejaVu Sans',
        'Bitstream Vera Sans',
        'Computer Modern Sans Serif',
        'Lucida Grande',
        'Verdana',
        'Geneva',
        'Lucid',
        'Arial',
        'Helvetica',
        'Avant Garde',
        'sans-serif'],
    'xtick.bottom': True,
    'xtick.top': False,
    'ytick.left': True,
    'ytick.right': False,
    'axes.spines.left': True,
    'axes.spines.bottom': True,
    'axes.spines.right': True,
    'axes.spines.top': True,
    'scatter.marker': 'o',         # The default marker type for scatter plots.
    'scatter.edgecolors': 'inherit'}  # The default edge colors for scatter plots.


def set_style():
    """Figure style of the submitted article (old simulations notebook, cell 1): white axes, light grid, parula palette."""
    sns.set_theme(rc=custom_params, palette=sns.color_palette(cm_data))

kdelevels=[.05, .1, .15, .2, .25, .4, .5, .99, 1]

PmO2_values_heatmap = [0, 5, 10, 15, 20, 25]
CaO2_values_heatmap = [14, 16, 18, 20]
Hb_values_heatmap = [10, 12, 14, 16]
R2p_values_heatmap = [4, 5, 6, 7, 8]
MTTcap_values_heatmap = [1.0, 2.0, 3.0, 4.0]

def error_heatmap(ax, grid, x_edges, y_edges, x_ticks, y_ticks, vmax, cmap=None):
    """Binned error map on numeric axes (replaces sns.heatmap + nearest_tick_labels, which snapped ticks to bin centres).
    Each bin is drawn between its true edges, so ticks sit at their exact values and equal steps look equal.
    grid: rows = y bins, columns = x bins, i.e. the `statistic` of binned_statistic_2d(y, x, ...). Empty bins (NaN) show the black background."""
    mesh = ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(grid), cmap=cmap or parula_map, vmin=0, vmax=vmax, shading="flat")
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.set_box_aspect(1)  # square panel, as square=True did in sns.heatmap
    ax.grid(False)
    ax.set_facecolor("black")
    ax.tick_params(length=0)
    ax.invert_yaxis() # y increases downwards, as in the article and in the cBOLD paper
    return mesh


def error_figure(panels, vmax, cbar_label, cmap=None, x_ticks=MTTcap_values_heatmap, x_label=r"$MTT_{cap}$ (s)"):
    """Article error-map figure: up to 6 panels (A-F, 2 rows x 3) of binned RMSE vs MTTcap, one shared colour bar at the bottom.
    panels: list of dicts with keys grid, x_edges, y_edges, y_ticks, y_label, one per scenario in panel order."""
    fig, axes = plt.subplots(2, 3, figsize=(8.5, 6.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.04, hspace=0.04)
    for i, (ax, p) in enumerate(zip(axes.flat, panels)):
        mesh = error_heatmap(ax, p["grid"], p["x_edges"], p["y_edges"], x_ticks, p["y_ticks"], vmax, cmap)
        ax.set_ylabel(p["y_label"])
        ax.set_xlabel(x_label if i >= 3 else "")
        ax.tick_params(labelbottom=i >= 3)  # x tick labels on the bottom row only, as in the article
        ax.text(0, 1.02, "ABCDEF"[i], transform=ax.transAxes, fontsize=16, fontweight="bold", ha="left", va="bottom")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.colorbar(mesh, ax=axes, orientation="horizontal", shrink=0.4, aspect=30, pad=0.02, ticks=[0, vmax], label=cbar_label)
    return fig


def ba_plot(ax, d, res, x="cBOLD", y="mqBOLD-flowD", label="", unit="", decimals=1, ylim_pct=None):
    """Bland-Altman plot of y - x on ax, with bias and limits of agreement from res (an agreement() result)."""
    avg, diff = (d[x] + d[y]) / 2, d[y] - d[x]
    ax.axhspan(res["loa_low"], res["loa_high"], color="0.93", zorder=0)
    ax.axhline(0, color="0.6", lw=0.8, zorder=1)
    for k, ls in [("bias", "-"), ("loa_low", "--"), ("loa_high", "--")]:
        ax.axhline(res[k], color="0.2", lw=1.2, ls=ls, zorder=2)
    ax.scatter(avg, diff, s=25, color="black", edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xlabel(f"Mean of the two measurements [{unit}]")
    ax.set_ylabel(f"Difference [{unit}]")
    ax.set_title(f"{label}\nICC = {res['icc']:.2f} [{res['icc_ci_low']:.2f}, {res['icc_ci_high']:.2f}]", fontsize=10)
    if ylim_pct is not None:  # y-range = ± ylim_pct % of the mean value: same relative zoom for every map, units unchanged
        half = ylim_pct / 100 * avg.mean()
        ax.set_ylim(-half, half)
        if max(abs(res["loa_low"]), abs(res["loa_high"]), diff.abs().max()) > half:
            print(f"ba_plot '{label}': a point or LoA lies outside ±{ylim_pct}% of the mean and is cut off; raise ylim_pct")
    # value labels last, once the y-range is final: a LoA label within 5 % of the y-range of the bias label would overlap it, so it is dropped
    y0, y1 = ax.get_ylim()
    for k in ["bias", "loa_low", "loa_high"]:
        if k == "bias" or abs(res[k] - res["bias"]) >= 0.05 * (y1 - y0):
            ax.text(1.01, res[k], f"{res[k]:.{decimals}f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="0.2")


SAMPLE_HISTOGRAMS = [("OEF", 100, r'$OEF$ (%)', '#00158d'), ("CBVdHb", 100, r'$CBV_{dHb}$ (%)', '#00158d'),
                     ("P50", 1, r'$P_{50}$ (mmHg)', '#0024ed'), ("CaO2", 1, r'$CaO_2$ (mL O$_2$/dL)', '#0024ed'),
                     ("Hb", 1, r'Hb (g/dL)', '#0024ed'), ("PmO2", 1, r'$PmO_2$ (mmHg)', '#006dc8')]  # column, display factor, title, colour


def sample_histograms(sim):
    """Distributions of the simulated physiology, 2 x 3 histograms with KDE (old simulations notebook, cell 10)."""
    fig, axes = plt.subplots(2, 3, figsize=(8, 6), gridspec_kw={"hspace": 0.4, "wspace": 0.2})
    for i, (ax, (col, factor, title, color)) in enumerate(zip(axes.flat, SAMPLE_HISTOGRAMS)):
        sns.histplot(sim[col] * factor, kde=True, bins=30, ax=ax, color=color, stat='frequency', line_kws={'linewidth': 2})
        ax.set_title(title)
        ax.text(0, 1.02, "ABCDEF"[i], transform=ax.transAxes, fontsize=16, fontweight="bold", ha="left", va="bottom")
        ax.set_xlabel('')
        if i % 3:  # y label "Frequency" on the first column only, as in the article
            ax.set_ylabel('')
        ax.tick_params(axis='y', which='both', labelleft=False, length=0)
        ax.grid(False)
    sns.despine(fig)
    return fig


# ---------------------------------------------------------------- in vivo figures (revisions repo, revision_utils.py, copied unchanged)
# map -> colour range (vmin/vmax), unit, colormap, factor to display units, axis label
plot_parameters = {'T2':{'vmin':50,'vmax':100,'unit':'ms','cmap':'ocean', 'factor':1, 'map_name':r'T$_2$'},
                   'CBV':{'vmin':0, 'vmax':3, 'unit':'mL/100g','cmap':'hot', 'factor':100, 'map_name':r'CBV$_{dHb}$'},
                   'SO2':{'vmin':20, 'vmax':80, 'unit':'%', 'cmap':'RdBu_r', 'factor':100, 'map_name':r'SO$_2$'},
                   'T2s':{'vmin':50, 'vmax':100, 'unit':'ms', 'cmap':'ocean', 'factor':1, 'map_name':r'T$_2$*'},
                   "R2'":{'vmin':10, 'vmax':20, 'unit':'1/s', 'cmap':'ocean', 'factor':1, 'map_name':r"R$_2^\prime$"},
                   'CBF':{'vmin':0, 'vmax':80, 'unit':'mL/100g/min','cmap':'hot', 'factor':1, 'map_name':r'CBF'},
                   'MTTcap':{'vmin':0, 'vmax':3, 'unit':'s','cmap':'viridis', 'factor':1, 'map_name':r'MTT$_{cap}$'},
                   'MTT':{'vmin':0, 'vmax':3, 'unit':'s','cmap':'viridis', 'factor':1, 'map_name':r'MTT'},
                   'OEF':{'vmin':20, 'vmax':80, 'unit':'%','cmap':'RdBu_r', 'factor':100, 'map_name':r'OEF'},
                   'CMRO2':{'vmin':0, 'vmax':250, 'unit':'µmol/100g/min','cmap':'magma', 'factor':1, 'map_name':r'CMRO$_2$'},
                   '[Hb]':{'vmin':10, 'vmax':20, 'unit':'g/dL','cmap':'magma', 'factor':1, 'map_name':r'[Hb]'},
                   'QSM':{'vmin':-0.025, 'vmax':0.025, 'unit':'ppm SI','cmap':'gray', 'factor':1, 'map_name':r'QSM'},}

LOBE_COLORS = ["#00158d", "#0024ed", "#006dc8", "#0fb2db", "#00b6a4"]  # Frontal, Temporal, Insula, Parietal, Occipital (= LOBES order)

# qBOLD-vs-cBOLD comparisons: name -> (cBOLD map, qBOLD map)
MAP_PAIRS = {"OEF": ("OEF0", "OEF"), "CMRO2": ("CMRO20", "CMRO2"), "CBV": ("CBV0", "CBV"), "CBF": ("CBF0", "CBF"), "MTTcap": ("MCTT0", "MTTcap")}


def set_style_in_vivo():
    """Figure style of the in vivo figure ticks, no top/right spines, lobe palette."""
    sns.set_theme(style="ticks", rc={"axes.spines.right": False, "axes.spines.top": False})
    sns.set_palette(sns.color_palette(["#00158d", '#0024ed', '#006dc8', "#0fb2db", '#00b6a4', "#00ffaa"], as_cmap=True), n_colors=5)


def triplot(long_df, m, res, p_lobes=None, lims=None, step=None):
    """Two-panel qBOLD-vs-cBOLD figure for one MAP_PAIRS key m (old notebook cells 28, 29, 36-38; per-lobe regression panel dropped).
    1: cortical GM, one point per subject; 2: lobes, qBOLD (outline) and cBOLD (filled) boxes with each subject's paired values between them,
    stars from p_lobes ({lobe: p}, e.g. Table 2's Holm p). res = agreement() rows of map m indexed by ROI (for the r [CI] label).
    Returns (fig, stats DataFrame with the method x lobe rm-ANOVA)."""
    map_c, map_q = MAP_PAIRS[m]
    name, unit = plot_parameters[m]["map_name"], plot_parameters[m]["unit"]
    lobes_df = pd.concat([paired(long_df, roi, map_c, map_q).assign(ROI=roi) for roi in LOBES], ignore_index=True)
    lobes_long = lobes_df.melt(id_vars=["subject", "ROI"], value_vars=["mqBOLD-flowD", "cBOLD"], var_name="method", value_name="median")
    lobes_long["method"] = lobes_long["method"].map({"mqBOLD-flowD": "qBOLD", "cBOLD": "cBOLD"})

    fig = plt.figure(figsize=(8.5, 3))
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35, width_ratios=[30, 40])
    r_label = lambda r: f"r = {r['r']:.2f} [{r['r_ci_low']:.2f}, {r['r_ci_high']:.2f}]"

    # panel 1: cortical GM
    ax = fig.add_subplot(gs[0])
    sns.regplot(data=paired(long_df, "cortical GM", map_c, map_q), x="cBOLD", y="mqBOLD-flowD", scatter_kws={"s": 10}, ax=ax, color="black")
    ax.text(0.05, 0.95, r_label(res.loc["cortical GM"]), transform=ax.transAxes, fontsize=9, va="top")
    ax.set_xlabel(f"Flow-diff. cBOLD {name}\n[{unit}]")
    ax.set_ylabel(f"Flow-diff. qBOLD {name}")

    # panel 2: lobes; qBOLD box (outline) left and cBOLD box (filled) right of each lobe position, at ±0.3 (statannotations width=1.2 puts the hue pair there);
    # each subject's qBOLD and cBOLD values as points between the two boxes, joined by a thin grey line (the pairing the Wilcoxon test uses)
    ax1 = fig.add_subplot(gs[1])
    for i, (roi, color) in enumerate(zip(LOBES, LOBE_COLORS)):
        d = lobes_df[lobes_df["ROI"] == roi]
        for col, dx, face, med_color in [("mqBOLD-flowD", -0.3, "none", color), ("cBOLD", 0.3, to_rgba(color, 0.5), "white")]:
            line = dict(color=color, lw=1.5)
            ax1.boxplot(d[col], positions=[i + dx], widths=0.15, showfliers=False, patch_artist=True, manage_ticks=False,
                        boxprops=dict(facecolor=face, edgecolor=color, lw=1.5), medianprops=dict(color=med_color, lw=1.5), whiskerprops=line, capprops=line)
        for q, c in zip(d["mqBOLD-flowD"], d["cBOLD"]):
            ax1.plot([i - 0.12, i + 0.12], [q, c], color="0.6", lw=0.6, alpha=0.6, zorder=1)
        ax1.scatter(np.full(len(d), i - 0.12), d["mqBOLD-flowD"], s=12, facecolor="white", edgecolor=color, linewidth=0.8, zorder=3)
        ax1.scatter(np.full(len(d), i + 0.12), d["cBOLD"], s=12, color=color, edgecolor="white", linewidth=0.5, zorder=3)
    ax1.set_xlim(-0.5, len(LOBES) - 0.5)
    if p_lobes is not None:
        pairs = [((roi, "qBOLD"), (roi, "cBOLD")) for roi in LOBES]
        annot = Annotator(ax1, pairs, data=lobes_long, x="ROI", y="median", hue="method", order=LOBES, hue_order=["qBOLD", "cBOLD"], plot="boxplot", width=1.2)
        annot.configure(text_format="star", hide_non_significant=True, line_height=0, loc="outside", verbose=0)
        annot.set_pvalues_and_annotate([p_lobes[roi] for roi in LOBES])
    ax1.set_xlabel(""); ax1.set_xticks([])
    ax1.set_ylabel(f"{name} [{unit}]")

    if lims is not None:
        ticks = np.arange(lims[0], lims[1] + step / 2, step) if step else None
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.plot(lims, lims, color=".3", linestyle="--")
        if ticks is not None: ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax1.set_ylim(lims)
        if ticks is not None: ax1.set_yticks(ticks)

    aov = pg.rm_anova(data=lobes_long, dv="median", within=["method", "ROI"], subject="subject").set_index("Source").loc["method * ROI"]
    stats = pd.DataFrame([{"map": m, "test": "Repeated-measures ANOVA", "param1": "method", "param2": "ROI", "stat": aov["F"], "effect_size_ng2": aov["ng2"],
                           "p": aov["p-GG-corr"], "correction": "Greenhouse-Geisser", "n_subjects": lobes_df["subject"].nunique(), "n_obs": len(lobes_long)}])
    return fig, stats
