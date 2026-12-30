"""Shared R-parity histogram binning, nice axis breaks (`pretty_breaks`), and Gaussian KDE."""

from __future__ import annotations

import math
import sys
from typing import Sequence

import numpy as np

_DBL_EPS = sys.float_info.epsilon
_DBL_MIN = sys.float_info.min
_DBL_MAX = sys.float_info.max


def _r_quantile_type7(arr: np.ndarray, probs: Sequence[float]) -> list[float]:
    """Internal R type-7 quantile (pure NumPy, zero external dependency)."""
    x = np.sort(arr)
    n = len(x)
    out: list[float] = []
    for p in probs:
        h = 1.0 + p * (n - 1.0)
        if h <= 1.0:
            out.append(float(x[0]))
        elif h >= n:
            out.append(float(x[-1]))
        else:
            j = int(math.floor(h))
            g = h - j
            out.append((1.0 - g) * float(x[j - 1]) + g * float(x[j]))
    return out


def pretty_breaks(
    lo: float,
    hi: float,
    n: int = 5,
    *,
    min_n: int | None = None,
    shrink_sml: float = 0.75,
    high_u_bias: float = 1.5,
    u5_bias: float | None = None,
    eps_correct: int = 0,
    bounds: bool = True,
) -> np.ndarray:
    """Compute nice round break points matching R `base::pretty(c(lo, hi), n=n, min.n=min_n)`.

    Faithful port of Martin Maechler's `R_pretty` (`src/appl/pretty.c`) and `base::pretty.default`.
    """
    l_val = float(lo)
    u_val = float(hi)
    if not (math.isfinite(l_val) and math.isfinite(u_val)):
        raise ValueError("pretty_breaks requires finite lo and hi")
    if l_val > u_val:
        l_val, u_val = u_val, l_val

    ndiv = max(1, int(n))
    mn = (ndiv // 3) if min_n is None else min(ndiv, max(0, int(min_n)))
    h = float(high_u_bias)
    h5 = (0.5 + 1.5 * h) if u5_bias is None else float(u5_bias)
    rounding_eps = 1e-10

    dx = u_val - l_val
    if dx == 0.0 and u_val == 0.0:
        cell = 1.0
        i_small = True
    else:
        cell = max(abs(l_val), abs(u_val))
        u_fac = 1.0 + (1.0 / (1.0 + h) if h5 >= 1.5 * h + 0.5 else 1.5 / (1.0 + h5))
        i_small = dx < cell * u_fac * max(1, ndiv) * _DBL_EPS * 3.0

    if i_small:
        if cell > 10.0:
            cell = 9.0 + cell / 10.0
        cell *= shrink_sml
        if mn > 1:
            cell /= mn
    else:
        cell = dx
        if ndiv > 1:
            cell /= ndiv

    if cell < 20.0 * _DBL_MIN:
        cell = 20.0 * _DBL_MIN
    elif cell * 10.0 > _DBL_MAX:
        cell = 0.1 * _DBL_MAX

    base = 10.0 ** math.floor(math.log10(cell))
    unit = base
    cand = 2.0 * base
    if cand - cell < h * (cell - unit):
        unit = cand
        cand = 5.0 * base
        if cand - cell < h5 * (cell - unit):
            unit = cand
            cand = 10.0 * base
            if cand - cell < h * (cell - unit):
                unit = cand

    ns = math.floor(l_val / unit + rounding_eps)
    nu = math.ceil(u_val / unit - rounding_eps)

    if eps_correct and (eps_correct > 1 or not i_small):
        if l_val != 0.0:
            l_val *= 1.0 - _DBL_EPS if l_val > 0.0 else 1.0 + _DBL_EPS
        if u_val != 0.0:
            u_val *= 1.0 + _DBL_EPS if u_val > 0.0 else 1.0 - _DBL_EPS
        if dx == 0.0 and u_val == 0.0:
            u_val = 1.0

    while ns * unit > l_val + rounding_eps * unit:
        ns -= 1
    while nu * unit < u_val - rounding_eps * unit:
        nu += 1

    k = int(math.floor(0.5 + nu - ns))
    if k < mn:
        extra = mn - k
        if ns >= 0:
            nu += extra // 2
            ns -= extra // 2 + (extra % 2)
        else:
            ns -= extra // 2
            nu += extra // 2 + (extra % 2)
        ndiv_out = mn
    else:
        ndiv_out = k

    if bounds:
        out_lo = ns * unit if ns * unit < l_val else l_val
        out_hi = nu * unit if nu * unit > u_val else u_val
    else:
        out_lo = ns * unit
        out_hi = nu * unit

    seq = np.linspace(out_lo, out_hi, ndiv_out + 1, dtype=np.float64)
    if not eps_correct and ndiv_out > 0:
        delta = (out_hi - out_lo) / ndiv_out
        seq = np.where(np.abs(seq) < 1e-14 * delta, 0.0, seq)
    return seq


def histogram_bin_edges(
    values: np.ndarray | Sequence[float],
    *,
    bin_width_type: str = "sturges",
    manual_bins: int = 30,
    use_pretty: bool = True,
) -> tuple[np.ndarray, bool]:
    """Compute histogram bin edges matching Classic JASP / R `graphics::hist`.

    Supports `sturges`, `scott`, `doane`, `fd`, and `manual`. For automatic rules
    (`sturges`, `scott`, `doane`, `fd`), when `use_pretty=True` and the bin count is
    not capped at 10,000, bin edges are snapped via `pretty_breaks(lo, hi, n=k, min_n=1)`
    matching R `graphics::hist(..., breaks=...)` and Classic JASP `.plotMarginal`.

    Returns `(edges, capped_fd_footnote)`.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return (np.array([0.0, 1.0], dtype=np.float64), False)
    lo, hi = float(arr.min()), float(arr.max())
    if lo == hi:
        pad = abs(lo) * 0.1 if lo != 0.0 else 0.5
        return (np.array([lo - pad, hi + pad], dtype=np.float64), False)

    capped = False
    kind = str(bin_width_type).lower()
    if kind == "manual":
        k = max(3, min(10_000, int(round(manual_bins))))
        return (np.linspace(lo, hi, k + 1, dtype=np.float64), False)

    if kind == "sturges":
        k = max(1, int(math.ceil(math.log2(n) + 1.0)))
    elif kind == "scott":
        sd = _safe_std(arr, ddof=1) if n > 1 else 0.0
        h = 3.5 * sd * (n ** (-1.0 / 3.0)) if (math.isfinite(sd) and sd > 0.0) else 0.0
        k = max(1, int(math.ceil((hi - lo) / h))) if h > 0.0 else 1
    elif kind == "fd":
        q75, q25 = _r_quantile_type7(arr, [0.75, 0.25])
        iqr = q75 - q25
        h = 2.0 * iqr * (n ** (-1.0 / 3.0)) if iqr > 0.0 else 0.0
        if h <= 0.0:
            sd = _safe_std(arr, ddof=1) if n > 1 else 0.0
            h = 3.5 * sd * (n ** (-1.0 / 3.0)) if (math.isfinite(sd) and sd > 0.0) else 0.0
        k = max(1, int(math.ceil((hi - lo) / h))) if h > 0.0 else 1
        if k > 10_000:
            k = 10_000
            capped = True
    elif kind == "doane":
        if n <= 2:
            k = 1
        else:
            sigma_g1 = math.sqrt((6.0 * (n - 2.0)) / ((n + 1.0) * (n + 3.0)))
            mean, sd = _safe_mean_and_std(arr, ddof=1)
            if math.isfinite(sd) and sd > 0.0:
                g1 = abs(float(np.mean(((arr - mean) / sd) ** 3)))
            else:
                g1 = 0.0
            k = max(1, int(math.ceil(1.0 + math.log2(n) + math.log2(1.0 + g1 / sigma_g1))))
    else:
        k = max(1, int(math.ceil(math.log2(n) + 1.0)))

    k = max(1, min(10_000, k))
    if use_pretty and not capped:
        edges = pretty_breaks(lo, hi, n=k, min_n=1)
        if len(edges) >= 2 and edges[0] <= lo and edges[-1] >= hi:
            return (edges, False)
    return (np.linspace(lo, hi, k + 1, dtype=np.float64), capped)


def _safe_mean_and_std(arr: np.ndarray, ddof: int = 1) -> tuple[float, float]:
    n = len(arr)
    if n == 0:
        return (math.nan, math.nan)
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale):
        return (math.nan, math.nan)
    if scale == 0.0:
        return (0.0, 0.0 if n > ddof else math.nan)
    if 1e-100 < scale < 1e100:
        mean = float(np.mean(arr))
        if n <= ddof:
            return (mean, math.nan)
        return (mean, float(np.std(arr, ddof=ddof)))
    scaled = arr / scale
    mean_s = float(np.mean(scaled))
    mean = mean_s * scale
    if n <= ddof:
        return (mean, math.nan)
    dev = scaled - mean_s
    dev_scale = float(np.max(np.abs(dev)))
    if dev_scale == 0.0:
        return (mean, 0.0)
    return (mean, float(np.std(dev / dev_scale, ddof=ddof)) * dev_scale * scale)


def _safe_std(arr: np.ndarray, ddof: int = 1) -> float:
    return _safe_mean_and_std(arr, ddof=ddof)[1]


def bw_nrd0(values: np.ndarray | Sequence[float]) -> float:
    """Scale-invariant Silverman rule-of-thumb Gaussian KDE bandwidth matching R `stats::bw.nrd0`.

    Pure NumPy implementation (zero SciPy / `jasp-stats` dependency) safe across extreme float scales.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return 1.0
    if bool(np.all(arr == arr[0])):
        lo = abs(float(arr[0])) if abs(float(arr[0])) > 0.0 else 1.0
        return 0.9 * lo * (n ** (-0.2))

    mu, _ = _safe_mean_and_std(arr, ddof=1)
    if not math.isfinite(mu):
        return 1.0
    d = arr - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0 or not math.isfinite(scale):
        lo = abs(float(arr[0])) if abs(float(arr[0])) > 0.0 else 1.0
        return 0.9 * lo * (n ** (-0.2))

    u = d / scale
    hi = float(np.std(u, ddof=1))
    q75, q25 = _r_quantile_type7(u, [0.75, 0.25])
    iqr_scale = (q75 - q25) / 1.34
    lo_u = min(hi, iqr_scale) if iqr_scale > 0.0 else hi
    if lo_u <= 0.0:
        if hi > 0.0:
            lo_u = hi
        else:
            lo = abs(float(arr[0])) if abs(float(arr[0])) > 0.0 else 1.0
            return 0.9 * lo * (n ** (-0.2))
    return float(0.9 * lo_u * (n ** (-0.2)) * scale)


def gaussian_kde(vals: np.ndarray | Sequence[float], grid: np.ndarray | Sequence[float]) -> np.ndarray:
    """Lightweight Silverman-rule (`bw.nrd0`) Gaussian KDE using pure NumPy (zero SciPy dependency)."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    g = np.asarray(grid, dtype=np.float64)
    n = len(v)
    if n < 2:
        return np.zeros_like(g, dtype=np.float64)
    sd = _safe_std(v, ddof=1)
    q75, q25 = _r_quantile_type7(v, [0.75, 0.25])
    iqr = q75 - q25
    if not math.isfinite(sd) or sd <= 0.0:
        sigma = (iqr / 1.34) if (math.isfinite(iqr) and iqr > 0.0) else 1e-6
    elif math.isfinite(iqr) and iqr > 0.0:
        sigma = min(sd, iqr / 1.34)
    else:
        sigma = sd
    bw = 0.9 * sigma * (n ** (-0.2))
    if not math.isfinite(bw) or bw <= 0.0:
        bw = 1e-6
    diff = (g[:, None] - v[None, :]) / bw
    return np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))


def fft_gaussian_kde(
    values: np.ndarray | Sequence[float],
    *,
    n_grid: int = 512,
    bw: float | None = None,
    cut: float = 3.0,
    adjust: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast O(N + M log M) binned FFT Gaussian KDE matching R `stats::density.default`.

    Uses linear binning (`massdist`) onto a `2 * M`-padded grid with analytical Gaussian FFT
    convolution and scale-invariant standardization to avoid overflow/underflow on extreme scales.

    Returns `(x_grid, y_density, bandwidth)`.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        raise ValueError("KDE requires at least 2 finite values")
    adj = float(adjust)
    if not math.isfinite(adj) or adj <= 0.0:
        raise ValueError("KDE adjust must be positive and finite")
    base_bw = float(bw) if (bw is not None and float(bw) > 0.0) else bw_nrd0(arr)
    bandwidth = adj * base_bw
    if bandwidth <= 0.0 or not math.isfinite(bandwidth):
        raise ValueError("KDE bandwidth must be positive and finite")

    # Standardize to O(1) coordinates so FFT frequency / step arithmetic never overflows or underflows.
    mu, _ = _safe_mean_and_std(arr, ddof=1)
    if not math.isfinite(mu):
        mu = 0.0
    d = arr - mu
    scale = max(float(np.max(np.abs(d))), bandwidth)
    if scale <= 0.0 or not math.isfinite(scale):
        scale = 1.0
    u = d / scale
    bw_u = bandwidth / scale

    lo = float(u.min()) - float(cut) * bw_u
    hi = float(u.max()) + float(cut) * bw_u
    if hi <= lo:
        hi = lo + 1.0

    target = max(2, int(n_grid))
    m = 1
    while m < target:
        m <<= 1
    step = (hi - lo) / (m - 1)

    # Linearly bin observations onto grid indices [0, m - 1]
    pos = (u - lo) / step
    idx_lo = np.floor(pos).astype(np.int64)
    frac = pos - idx_lo
    weights = np.zeros(2 * m, dtype=np.float64)
    valid_lo = (idx_lo >= 0) & (idx_lo < m)
    valid_hi = (idx_lo + 1 >= 0) & (idx_lo + 1 < m)
    np.add.at(weights, idx_lo[valid_lo], (1.0 - frac[valid_lo]) / n)
    np.add.at(weights, idx_lo[valid_hi] + 1, frac[valid_hi] / n)

    # Exact Gaussian kernel in frequency domain (mirrors R `density.default` kords)
    kords = np.fft.fftfreq(2 * m, d=step)
    kernel_ft = np.exp(-2.0 * (math.pi * bw_u * kords) ** 2)
    y_full = np.fft.ifft(np.fft.fft(weights) * kernel_ft).real / step
    with np.errstate(over="ignore", under="ignore"):
        y_grid = np.maximum(0.0, y_full[:m]) / scale
    x_grid = mu + np.linspace(lo, hi, m, dtype=np.float64) * scale
    return x_grid, y_grid, bandwidth
