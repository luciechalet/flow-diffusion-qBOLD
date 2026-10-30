import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import gaussian_kde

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