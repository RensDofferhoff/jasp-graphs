"""Descriptives and distribution plots (`descriptives_interval`, `bar_plot`, `box_plot`, `qq_plot`, `raincloud`, `scatter`, `likert_plot`, `pareto_plot`, `pie_plot`, `correlation_matrix`) built with Altair / Vega-Lite."""

from __future__ import annotations

import json
import math
from statistics import NormalDist
from typing import Any, Literal, Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl

from ._labels import decode_label
from ._palettes import resolve_palette
from .binning import bw_nrd0 as _bw_nrd0, gaussian_kde as _gaussian_kde


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 250):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-15:
            break
    return h


def _betainc(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) with zero SciPy dependency."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(q: float, a: float, b: float) -> float:
    """Exact quantile of Beta(a, b) via monotone bisection."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _betainc(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _t_crit(conf_level: float, df: int) -> float:
    """Two-sided Student-t critical value using the module's incomplete beta inverse."""
    if df <= 0:
        return NormalDist().inv_cdf(0.5 + 0.5 * conf_level)
    alpha = max(1e-12, min(1.0 - 1e-12, 1.0 - conf_level))
    x = _beta_ppf(alpha, 0.5 * df, 0.5)
    if x <= 0.0:
        return NormalDist().inv_cdf(0.5 + 0.5 * conf_level)
    return math.sqrt(df * (1.0 - x) / x)


def _loess_1d_smooth(x: np.ndarray, y: np.ndarray, x_eval: np.ndarray, *, span: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy tricube local linear regression (LOESS) returning (fit, se_fit)."""
    from .binning import _safe_mean_and_std

    n = len(x)
    q = max(3, min(n, int(math.floor(span * n))))
    y_scale = float(np.max(np.abs(y))) if n > 0 else 1.0
    if not math.isfinite(y_scale) or y_scale == 0.0 or (1e-100 < y_scale < 1e100):
        y_scale = 1.0
    y_s = y / y_scale if y_scale != 1.0 else y
    y_hat = np.empty(len(x_eval), dtype=np.float64)
    se_hat = np.empty(len(x_eval), dtype=np.float64)
    for idx, x0 in enumerate(x_eval.tolist()):
        dist = np.abs(x - x0)
        order = np.argpartition(dist, q - 1)[:q]
        d_max = float(np.max(dist[order]))
        if d_max <= 0.0:
            m_y, sd_y = _safe_mean_and_std(y_s[order], ddof=1)
            y_hat[idx] = m_y * y_scale
            se_hat[idx] = (sd_y / math.sqrt(q)) * y_scale if (q > 1 and math.isfinite(sd_y)) else 0.0
            continue
        u = dist[order] / (d_max * 1.0001)
        w = (1.0 - u ** 3) ** 3
        xw = (x[order] - x0) / d_max
        yw = y_s[order]
        X = np.column_stack([np.ones(q, dtype=np.float64), xw])
        xtwx = (X.T * w) @ X
        xtwy = (X.T * w) @ yw
        try:
            reg = xtwx + 1e-12 * np.eye(2)
            beta = np.linalg.solve(reg, xtwy)
            resid = yw - (X @ beta)
            eff_df = max(1.0, float(np.sum(w)) - 2.0)
            s2 = float(np.sum(w * resid * resid)) / eff_df
            inv = np.linalg.inv(reg)
            cov = inv @ ((X.T * (w * w)) @ X) @ inv
            y_hat[idx] = float(beta[0]) * y_scale
            se_hat[idx] = math.sqrt(max(0.0, s2 * float(cov[0, 0]))) * y_scale
        except np.linalg.LinAlgError:
            w_sum = float(np.sum(w))
            y_hat[idx] = (float(np.sum(w * yw) / w_sum) if w_sum > 0 else float(np.mean(yw))) * y_scale
            se_hat[idx] = 0.0
    return y_hat, se_hat


_R_QUANTILE_METHODS: dict[int, str] = {
    1: "inverted_cdf",
    2: "averaged_inverted_cdf",
    3: "closest_observation",
    4: "interpolated_inverted_cdf",
    5: "hazen",
    6: "weibull",
    7: "linear",
    8: "median_unbiased",
    9: "normal_unbiased",
}


def descriptives_interval(
    groups: Sequence[str],
    estimates: Sequence[float],
    ci_lower: Sequence[float],
    ci_upper: Sequence[float],
    *,
    group_order: Sequence[str] | None = None,
    group_label: str = "Group",
    value_label: str = "Value",
    interval_label: str = "95% CI",
    connect_groups: bool = True,
    reference_value: float | None = None,
    width: int = 420,
    height: int = 300,
) -> alt.LayerChart:
    """Build JASP's Descriptives Plot (group Mean/Median +/- CI/SE error bars + optional connecting line & reference rule)."""
    if not (len(groups) == len(estimates) == len(ci_lower) == len(ci_upper)) or len(groups) == 0:
        raise ValueError("groups, estimates, ci_lower, and ci_upper must be non-empty and equal length")

    group_label = decode_label(group_label)
    value_label = decode_label(value_label)
    interval_label = decode_label(interval_label)

    grp_strs = [str(g) for g in groups]
    est_f = [float(v) for v in estimates]
    lo_f = [float(v) for v in ci_lower]
    hi_f = [float(v) for v in ci_upper]
    if group_order is not None:
        ord_map = {str(g): i for i, g in enumerate(group_order)}
        order_idx = sorted(range(len(grp_strs)), key=lambda i: (ord_map.get(grp_strs[i], len(ord_map)), i))
        grp_strs = [grp_strs[i] for i in order_idx]
        est_f = [est_f[i] for i in order_idx]
        lo_f = [lo_f[i] for i in order_idx]
        hi_f = [hi_f[i] for i in order_idx]

    df = pl.DataFrame(
        {
            "group": grp_strs,
            "estimate": est_f,
            "ci_lo": lo_f,
            "ci_hi": hi_f,
        }
    )

    y_title = f"{value_label} ({interval_label})" if interval_label else value_label
    base = alt.Chart(df).encode(x=alt.X("group:N", title=group_label, sort=list(df["group"])))

    err = base.mark_errorbar(ticks={"size": 14}).encode(
        y=alt.Y("ci_lo:Q", title=y_title, scale=alt.Scale(zero=False)),
        y2="ci_hi:Q",
    )
    pts = base.mark_point(filled=True, size=85).encode(
        y=alt.Y("estimate:Q", title=y_title),
        tooltip=[
            alt.Tooltip("group:N", title=group_label),
            alt.Tooltip("estimate:Q", format=".3f", title="Estimate"),
            alt.Tooltip("ci_lo:Q", format=".3f", title="Lower"),
            alt.Tooltip("ci_hi:Q", format=".3f", title="Upper"),
        ],
    )

    layers: list[alt.Chart] = []
    if reference_value is not None and math.isfinite(float(reference_value)):
        layers.append(
            alt.Chart(pl.DataFrame({"y": [float(reference_value)]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
            .encode(y=alt.Y("y:Q", title=y_title))
        )
    if connect_groups and len(groups) >= 2:
        layers.append(base.mark_line(strokeWidth=1.5).encode(y="estimate:Q"))
    layers.extend([err, pts])
    return alt.layer(*layers).properties(width=width, height=height)


def bar_plot(
    groups: Sequence[str],
    estimates: Sequence[float],
    *,
    ci_lower: Sequence[float] | None = None,
    ci_upper: Sequence[float] | None = None,
    group_order: Sequence[str] | None = None,
    group_label: str = "Group",
    value_label: str = "Value",
    interval_label: str = "",
    fix_zero: bool = True,
    reference_value: float | None = None,
    width: int = 420,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Build JASP's Bar Plot (bars with optional CI/SE error bars, optional zero-fixed axis & reference rule)."""
    if len(groups) != len(estimates) or len(groups) == 0:
        raise ValueError("groups and estimates must be non-empty and equal length")

    group_label = decode_label(group_label)
    value_label = decode_label(value_label)
    interval_label = decode_label(interval_label)

    has_err = ci_lower is not None and ci_upper is not None
    if has_err and (len(ci_lower) != len(groups) or len(ci_upper) != len(groups)):
        raise ValueError("ci_lower and ci_upper must match groups length")

    grp_strs = [str(g) for g in groups]
    est_f = [float(v) for v in estimates]
    lo_f = [float(v) for v in ci_lower] if has_err and ci_lower is not None else None
    hi_f = [float(v) for v in ci_upper] if has_err and ci_upper is not None else None
    if group_order is not None:
        ord_map = {str(g): i for i, g in enumerate(group_order)}
        order_idx = sorted(range(len(grp_strs)), key=lambda i: (ord_map.get(grp_strs[i], len(ord_map)), i))
        grp_strs = [grp_strs[i] for i in order_idx]
        est_f = [est_f[i] for i in order_idx]
        if lo_f is not None and hi_f is not None:
            lo_f = [lo_f[i] for i in order_idx]
            hi_f = [hi_f[i] for i in order_idx]

    data: dict[str, list[object]] = {
        "group": grp_strs,
        "estimate": est_f,
    }
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("group:N", title=group_label),
        alt.Tooltip("estimate:Q", format=".3f", title="Mean"),
    ]
    if has_err and lo_f is not None and hi_f is not None:
        data["ci_lo"] = lo_f
        data["ci_hi"] = hi_f
        tooltips.extend(
            [
                alt.Tooltip("ci_lo:Q", format=".3f", title="Lower"),
                alt.Tooltip("ci_hi:Q", format=".3f", title="Upper"),
            ]
        )

    df = pl.DataFrame(data)
    y_title = f"{value_label} ({interval_label})" if (has_err and interval_label) else value_label
    y_scale = alt.Scale(zero=fix_zero)
    x_ord = list(df["group"])
    x_enc = alt.X("group:N", title=group_label, sort=x_ord)

    bars = (
        alt.Chart(df)
        .mark_bar(width={"band": 0.55}, opacity=0.85, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("estimate:Q", title=y_title, scale=y_scale),
            color=alt.Color("group:N", legend=None, sort=x_ord),
            tooltip=tooltips,
        )
    )
    has_ref = reference_value is not None and math.isfinite(float(reference_value))
    if not has_err and not has_ref:
        return bars.properties(width=width, height=height)

    layers: list[alt.Chart] = [bars]
    if has_err:
        layers.append(
            alt.Chart(df)
            .mark_errorbar(ticks={"size": 12}, rule={"strokeWidth": 1.5})
            .encode(
                x=x_enc,
                y=alt.Y("ci_lo:Q", title=y_title, scale=y_scale),
                y2="ci_hi:Q",
            )
        )
    if has_ref:
        layers.append(
            alt.Chart(pl.DataFrame({"y": [float(reference_value)]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
            .encode(y=alt.Y("y:Q", title=y_title))
        )
    return alt.layer(*layers).properties(width=width, height=height)


def qq_plot(
    residuals: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    x_label: str = "Theoretical Quantiles",
    y_label: str = "Standardized Residuals",
    standardize: bool = True,
    ci_level: float | None = None,
    selectable: bool = True,
    width: int = 440,
    height: int = 320,
) -> alt.LayerChart:
    """Build JASP's Q-Q Plot of (standardized) residuals against standard normal quantiles."""
    x_label = decode_label(x_label)
    y_label = decode_label(y_label)

    vals = np.asarray(residuals, dtype=np.float64)
    if row_ids is not None:
        if len(row_ids) != len(vals):
            raise ValueError("row_ids must match residuals length")
        rids = np.asarray(row_ids, dtype=np.int64)
    else:
        rids = np.arange(len(vals), dtype=np.int64)

    mask = np.isfinite(vals)
    vals = vals[mask]
    rids = rids[mask]
    n = len(vals)
    if n < 2:
        raise ValueError("qq_plot requires at least 2 finite values")

    if standardize:
        from .binning import _safe_mean_and_std

        mu, sd = _safe_mean_and_std(vals, ddof=1)
        sample_q = (vals - mu) / sd if (math.isfinite(sd) and sd > 0.0) else (vals - mu)
    else:
        sample_q = vals.copy()

    order = np.argsort(sample_q, kind="mergesort")
    sample_sorted = sample_q[order]
    rids_sorted = rids[order]

    # Blom / Filliben plotting positions: (i - 0.5) / n (matches R qqnorm ppoints for n > 10)
    norm = NormalDist(0.0, 1.0)
    a = 0.375 if n <= 10 else 0.5
    probs = np.array([(i + 1 - a) / (n + 1 - 2 * a) for i in range(n)], dtype=np.float64)
    theo = np.array([norm.inv_cdf(float(pr)) for pr in probs], dtype=np.float64)

    pts_data: dict[str, list[object]] = {
        "theoretical": theo.tolist(),
        "sample": sample_sorted.tolist(),
    }
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("theoretical:Q", format=".3f", title=x_label),
        alt.Tooltip("sample:Q", format=".3f", title=y_label),
    ]
    if selectable:
        pts_data["_row_id"] = rids_sorted.tolist()
        tooltips.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
    pts_df = pl.DataFrame(pts_data)

    theo_lo = float(theo.min())
    theo_hi = float(theo.max())
    ref_df = pl.DataFrame({"x": [theo_lo, theo_hi], "y": [theo_lo, theo_hi]})

    x_scale = alt.Scale(zero=False, nice=5)
    y_scale = alt.Scale(zero=False, nice=5)
    x_axis = alt.Axis(tickCount=5)
    y_axis = alt.Axis(tickCount=5)

    ref_line = (
        alt.Chart(ref_df)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_label, scale=x_scale, axis=x_axis),
            y=alt.Y("y:Q", title=y_label, scale=y_scale, axis=y_axis),
        )
    )

    if selectable:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        pts = (
            alt.Chart(pts_df)
            .mark_circle(clip=True)
            .encode(
                x=alt.X("theoretical:Q", title=x_label, scale=x_scale, axis=x_axis),
                y=alt.Y("sample:Q", title=y_label, scale=y_scale, axis=y_axis),
                opacity=alt.when(sel).then(alt.value(0.92)).otherwise(alt.value(0.25)),
                size=alt.when(sel).then(alt.value(65)).otherwise(alt.value(36)),
                tooltip=tooltips,
            )
            .add_params(sel)
        )
    else:
        pts = (
            alt.Chart(pts_df)
            .mark_circle(size=40, opacity=0.75, clip=True)
            .encode(
                x=alt.X("theoretical:Q", title=x_label, scale=x_scale, axis=x_axis),
                y=alt.Y("sample:Q", title=y_label, scale=y_scale, axis=y_axis),
                tooltip=tooltips,
            )
        )

    layers: list[alt.Chart] = []
    if ci_level is not None and 0.0 < ci_level < 1.0:
        # Exact asymmetric Beta order-statistic concentration bands matching Stirling (1982) / jaspGraphs::plotQQnorm
        alpha = 1.0 - float(ci_level)
        lo_band: list[float] = []
        hi_band: list[float] = []
        for idx in range(1, n + 1):
            p_lo = _beta_ppf(0.5 * alpha, float(idx), float(n - idx + 1))
            p_hi = _beta_ppf(1.0 - 0.5 * alpha, float(idx), float(n - idx + 1))
            lo_band.append(norm.inv_cdf(min(max(p_lo, 1e-15), 1.0 - 1e-15)))
            hi_band.append(norm.inv_cdf(min(max(p_hi, 1e-15), 1.0 - 1e-15)))
        band_df = pl.DataFrame(
            {
                "x": theo.tolist(),
                "lo": lo_band,
                "hi": hi_band,
            }
        )
        layers.append(
            alt.Chart(band_df)
            .mark_area(opacity=0.18, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label, scale=x_scale, axis=x_axis),
                y=alt.Y("lo:Q", title=y_label, scale=y_scale, axis=y_axis),
                y2="hi:Q",
            )
        )
    layers.extend([ref_line, pts])
    return alt.layer(*layers).properties(width=width, height=height)


def raincloud(
    groups: Sequence[str],
    values: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    group_order: Sequence[str] | None = None,
    group_label: str = "Group",
    value_label: str = "Value",
    color_palette: str | Sequence[str] | None = None,
    horizontal: bool = False,
    show_density: bool = True,
    show_box: bool = True,
    show_points: bool = True,
    selectable: bool = True,
    seed: int = 42,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart:
    """Build JASP's signature Raincloud Plot (half-violin KDE + boxplot + deterministic jittered points).

    All coordinates (KDE ridge, box quantiles, deterministic jitter) are precomputed in Python so
    the emitted Vega-Lite spec is deterministic, fast, and theme-free. When `selectable=True`,
    jittered points carry `_row_id` and bind `jasp_select` for click, Shift-click, box-drag, and
    freehand lasso selection in `@jasp/results-ui`.
    """
    group_label = decode_label(group_label)
    value_label = decode_label(value_label)

    val_arr = np.asarray(values, dtype=np.float64)
    grp_list = [str(g) for g in groups]
    if len(grp_list) != len(val_arr) or len(val_arr) == 0:
        raise ValueError("groups and values must be non-empty and equal length")

    if row_ids is not None:
        if len(row_ids) != len(val_arr):
            raise ValueError("row_ids must match values length")
        rid_list = [int(r) for r in row_ids]
    else:
        rid_list = list(range(len(val_arr)))

    # Filter to finite values while preserving group order and original _row_id.
    mask = np.isfinite(val_arr)
    val_arr = val_arr[mask]
    grp_list = [g for g, ok in zip(grp_list, mask.tolist()) if ok]
    rid_list = [r for r, ok in zip(rid_list, mask.tolist()) if ok]
    if len(val_arr) == 0:
        raise ValueError("raincloud requires at least one finite observation")

    obs_set = set(grp_list)
    unique_groups: list[str] = []
    if group_order is not None:
        for g in group_order:
            gs = str(g)
            if gs in obs_set and gs not in unique_groups:
                unique_groups.append(gs)
    for g in grp_list:
        if g not in unique_groups:
            unique_groups.append(g)

    palette_colors = resolve_palette(color_palette)
    color_scale = alt.Scale(domain=unique_groups, range=palette_colors) if palette_colors else alt.Undefined

    def _grp_color(*, title: str | None = None) -> alt.Color:
        kw: dict[str, object] = {"legend": None, "sort": unique_groups}
        if title is not None:
            kw["title"] = title
        if color_scale is not alt.Undefined:
            kw["scale"] = color_scale
        return alt.Color("group:N", **kw)

    rng = np.random.default_rng(seed)
    kde_rows: list[dict[str, float | str]] = []
    box_rows: list[dict[str, float | str]] = []
    pt_rows: list[dict[str, float | int | str]] = []

    for g_idx, g_name in enumerate(unique_groups):
        g_pairs = [(v, r) for g, v, r in zip(grp_list, val_arr.tolist(), rid_list) if g == g_name]
        if len(g_pairs) == 0:
            continue
        g_vals = np.array([v for v, _ in g_pairs], dtype=np.float64)
        g_rids = [r for _, r in g_pairs]

        # 1. Half-violin KDE placed on the positive side `[g_idx + 0.06, g_idx + 0.42]`
        if show_density and len(g_vals) >= 2:
            lo, hi = float(g_vals.min()), float(g_vals.max())
            bw = _bw_nrd0(g_vals)
            if hi > lo and math.isfinite(bw) and bw > 0.0:
                pad = 3.0 * bw
            else:
                pad = max((hi - lo) * 0.15, 1e-3)
            grid = np.linspace(lo - pad, hi + pad, 128)
            dens = _gaussian_kde(g_vals, grid)
            peak = float(dens.max()) if float(dens.max()) > 0 else 1.0
            scaled = (dens / peak) * 0.34
            for xv, dv in zip(grid.tolist(), scaled.tolist()):
                kde_rows.append(
                    {
                        "group": g_name,
                        "value": xv,
                        "pos_base": float(g_idx) + 0.06,
                        "pos_top": float(g_idx) + 0.06 + dv,
                    }
                )

        # 2. Compact boxplot centered at `g_idx`
        if show_box:
            box_half_w = 0.14 if (not show_density and not show_points) else 0.045
            q1, med, q3 = [float(x) for x in np.percentile(g_vals, [25, 50, 75])]
            iqr = q3 - q1
            inliers_lo = g_vals[g_vals >= q1 - 1.5 * iqr]
            inliers_hi = g_vals[g_vals <= q3 + 1.5 * iqr]
            w_lo = min(q1, float(inliers_lo.min())) if len(inliers_lo) else q1
            w_hi = max(q3, float(inliers_hi.max())) if len(inliers_hi) else q3
            box_rows.append(
                {
                    "group": g_name,
                    "pos": float(g_idx),
                    "pos_lo": float(g_idx) - box_half_w,
                    "pos_hi": float(g_idx) + box_half_w,
                    "w_lo": w_lo,
                    "q1": q1,
                    "median": med,
                    "q3": q3,
                    "w_hi": w_hi,
                }
            )

        # 3. Jittered raw observations on the negative side `[g_idx - 0.34, g_idx - 0.10]`
        if show_points:
            jitters = rng.uniform(-0.34, -0.10, size=len(g_vals))
            for xv, jv, rid in zip(g_vals.tolist(), jitters.tolist(), g_rids):
                row_d: dict[str, float | int | str] = {
                    "group": g_name,
                    "value": xv,
                    "pos": float(g_idx) + float(jv),
                }
                if selectable:
                    row_d["_row_id"] = rid
                pt_rows.append(row_d)

    tick_values = list(range(len(unique_groups)))
    label_expr = " || ".join(f"(datum.value == {i} ? {json.dumps(g)} : '')" for i, g in enumerate(unique_groups))
    grp_axis = alt.Axis(
        values=tick_values,
        labelExpr=label_expr,
        grid=False,
        title=group_label,
    )
    grp_scale = alt.Scale(domain=[-0.5, len(unique_groups) - 0.5])

    layers: list[alt.Chart] = []

    def _build_points_layer(pt_df: pl.DataFrame, x_enc: object, y_enc: object) -> alt.Chart:
        tooltips: list[alt.Tooltip] = [
            alt.Tooltip("group:N", title=group_label),
            alt.Tooltip("value:Q", format=".3f", title=value_label),
        ]
        if selectable:
            tooltips.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            return (
                alt.Chart(pt_df)
                .mark_circle(clip=True)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    color=_grp_color(),
                    opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                    size=alt.when(sel).then(alt.value(52)).otherwise(alt.value(28)),
                    tooltip=tooltips,
                )
                .add_params(sel)
            )
        return (
            alt.Chart(pt_df)
            .mark_circle(size=28, opacity=0.55, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                color=_grp_color(),
                tooltip=tooltips,
            )
        )

    val_scale = alt.Scale(zero=False, nice=5)
    val_axis = alt.Axis(tickCount=5)

    axis_attached = False
    if horizontal:
        if kde_rows:
            kde_df = pl.DataFrame(kde_rows)
            layers.append(
                alt.Chart(kde_df)
                .mark_area(opacity=0.45, interpolate="monotone", clip=True)
                .encode(
                    x=alt.X("value:Q", title=value_label, scale=val_scale, axis=val_axis),
                    y=alt.Y("pos_base:Q", axis=grp_axis, scale=grp_scale),
                    y2="pos_top:Q",
                    color=_grp_color(title=group_label),
                )
            )
            axis_attached = True
        if box_rows:
            box_df = pl.DataFrame(box_rows)
            bx = (
                alt.X("w_lo:Q", title=value_label, scale=val_scale, axis=val_axis)
                if not axis_attached
                else "w_lo:Q"
            )
            by = alt.Y("pos:Q", axis=grp_axis, scale=grp_scale) if not axis_attached else "pos:Q"
            axis_attached = True
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=1.5)
                .encode(x=bx, x2="w_hi:Q", y=by, color=_grp_color())
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rect(opacity=0.8, strokeWidth=1.0)
                .encode(
                    x="q1:Q",
                    x2="q3:Q",
                    y="pos_lo:Q",
                    y2="pos_hi:Q",
                    color=_grp_color(),
                    tooltip=[
                        alt.Tooltip("group:N", title=group_label),
                        alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                        alt.Tooltip("median:Q", format=".3f", title="Median"),
                        alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                    ],
                )
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=2.2)
                .encode(x="median:Q", y="pos_lo:Q", y2="pos_hi:Q")
            )
        if pt_rows:
            px = (
                alt.X("value:Q", title=value_label, scale=val_scale, axis=val_axis)
                if not axis_attached
                else "value:Q"
            )
            py = alt.Y("pos:Q", axis=grp_axis, scale=grp_scale) if not axis_attached else "pos:Q"
            layers.append(_build_points_layer(pl.DataFrame(pt_rows), px, py))
    else:
        if kde_rows:
            kde_df = pl.DataFrame(kde_rows)
            layers.append(
                alt.Chart(kde_df)
                .mark_area(opacity=0.45, orient="horizontal", interpolate="monotone", clip=True)
                .encode(
                    x=alt.X("pos_base:Q", axis=grp_axis, scale=grp_scale),
                    x2="pos_top:Q",
                    y=alt.Y("value:Q", title=value_label, scale=val_scale, axis=val_axis),
                    color=_grp_color(title=group_label),
                )
            )
            axis_attached = True
        if box_rows:
            box_df = pl.DataFrame(box_rows)
            bx = alt.X("pos:Q", axis=grp_axis, scale=grp_scale) if not axis_attached else "pos:Q"
            by = (
                alt.Y("w_lo:Q", title=value_label, scale=val_scale, axis=val_axis)
                if not axis_attached
                else "w_lo:Q"
            )
            axis_attached = True
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=1.5)
                .encode(x=bx, y=by, y2="w_hi:Q", color=_grp_color())
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rect(opacity=0.8, strokeWidth=1.0)
                .encode(
                    x="pos_lo:Q",
                    x2="pos_hi:Q",
                    y="q1:Q",
                    y2="q3:Q",
                    color=_grp_color(),
                    tooltip=[
                        alt.Tooltip("group:N", title=group_label),
                        alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                        alt.Tooltip("median:Q", format=".3f", title="Median"),
                        alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                    ],
                )
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=2.2)
                .encode(x="pos_lo:Q", x2="pos_hi:Q", y="median:Q")
            )
        if pt_rows:
            px = alt.X("pos:Q", axis=grp_axis, scale=grp_scale) if not axis_attached else "pos:Q"
            py = (
                alt.Y("value:Q", title=value_label, scale=val_scale, axis=val_axis)
                if not axis_attached
                else "value:Q"
            )
            layers.append(_build_points_layer(pl.DataFrame(pt_rows), px, py))

    return alt.layer(*layers).properties(width=width, height=height)


def scatter(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    groups: Sequence[str] | None = None,
    group_order: Sequence[str] | None = None,
    color_palette: str | Sequence[str] | None = None,
    x_label: str = "X",
    y_label: str = "Y",
    group_label: str = "Group",
    add_regression: bool = False,
    regression_type: str = "linear",
    show_ci: bool = False,
    ci_level: float = 0.95,
    show_legend: bool = True,
    marginal: bool = False,
    plot_above: str | None = None,
    plot_right: str | None = None,
    selectable: bool = True,
    width: int = 460,
    height: int = 340,
) -> alt.Chart | alt.LayerChart | alt.VConcatChart | alt.HConcatChart:
    """Build a theme-free scatter plot with standardized `_row_id` selection hooks,
    optional grouping with `group_order` / `color_palette`, optional linear/smooth regression + CI band,
    and optional top/right marginal density or histogram panels.
    """
    x_label = decode_label(x_label)
    y_label = decode_label(y_label)
    group_label = decode_label(group_label)
    if regression_type not in ("linear", "smooth"):
        raise ValueError("regression_type must be 'linear' or 'smooth'")

    p_above = plot_above if plot_above is not None else ("density" if marginal else "none")
    p_right = plot_right if plot_right is not None else ("density" if marginal else "none")
    if p_above not in ("density", "histogram", "none") or p_right not in ("density", "histogram", "none"):
        raise ValueError("plot_above and plot_right must be 'density', 'histogram', or 'none'")

    ci_lvl = float(ci_level)
    if math.isfinite(ci_lvl) and 1.0 < ci_lvl < 100.0:
        ci_lvl = ci_lvl / 100.0
    if not math.isfinite(ci_lvl) or ci_lvl <= 0.0 or ci_lvl >= 1.0:
        ci_lvl = 0.95

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) != len(y_arr) or len(x_arr) == 0:
        raise ValueError("x and y must be non-empty and equal length")

    if row_ids is not None:
        if len(row_ids) != len(x_arr):
            raise ValueError("row_ids must match x and y length")
        rids = [int(r) for r in row_ids]
    else:
        rids = list(range(len(x_arr)))

    grp_vals = [str(g) for g in groups] if groups is not None else None
    if grp_vals is not None and len(grp_vals) != len(x_arr):
        raise ValueError("groups must match x and y length")

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_clean = x_arr[mask].tolist()
    y_clean = y_arr[mask].tolist()
    rids_clean = [r for r, ok in zip(rids, mask.tolist()) if ok]
    if len(x_clean) == 0:
        raise ValueError("scatter requires at least one finite (x, y) observation")

    has_marginals = p_above != "none" or p_right != "none"
    x_min, x_max = min(x_clean), max(x_clean)
    y_min, y_max = min(y_clean), max(y_clean)
    x_pad = (x_max - x_min) * 0.05 if x_max > x_min else 1e-6
    y_pad = (y_max - y_min) * 0.05 if y_max > y_min else 1e-6
    x_dom = [x_min - x_pad, x_max + x_pad]
    y_dom = [y_min - y_pad, y_max + y_pad]
    x_scale = alt.Scale(domain=x_dom, zero=False) if has_marginals else alt.Scale(zero=False)
    y_scale = alt.Scale(domain=y_dom, zero=False) if has_marginals else alt.Scale(zero=False)

    data: dict[str, list[object]] = {"x": x_clean, "y": y_clean}
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("x:Q", format=".3f", title=x_label),
        alt.Tooltip("y:Q", format=".3f", title=y_label),
    ]
    if selectable:
        data["_row_id"] = rids_clean
        tooltips.insert(0, alt.Tooltip("_row_id:Q", title="Row"))

    x_enc = alt.X("x:Q", title=x_label, scale=x_scale)
    y_enc = alt.Y("y:Q", title=y_label, scale=y_scale)
    enc: dict[str, object] = {"x": x_enc, "y": y_enc, "tooltip": tooltips}

    unique_groups: list[str] | None = None
    color_enc: alt.Color | None = None
    if grp_vals is not None:
        g_clean = [g for g, ok in zip(grp_vals, mask.tolist()) if ok]
        data["group"] = g_clean
        obs_g = set(g_clean)
        unique_groups = []
        if group_order is not None:
            for g in group_order:
                gs = str(g)
                if gs in obs_g and gs not in unique_groups:
                    unique_groups.append(gs)
        for g in g_clean:
            if g not in unique_groups:
                unique_groups.append(g)
        pal = resolve_palette(color_palette)
        ckw: dict[str, object] = {
            "title": group_label,
            "sort": unique_groups,
            "legend": alt.Legend(title=group_label) if show_legend else None,
        }
        if pal:
            ckw["scale"] = alt.Scale(domain=unique_groups, range=pal)
        color_enc = alt.Color("group:N", **ckw)
        enc["color"] = color_enc
        tooltips.insert(1 if selectable else 0, alt.Tooltip("group:N", title=group_label))

    params: list[alt.Parameter] = []
    if selectable:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        params.append(sel)
        enc["opacity"] = alt.when(sel).then(alt.value(0.92)).otherwise(alt.value(0.2))
        enc["size"] = alt.when(sel).then(alt.value(65)).otherwise(alt.value(36))

    pts = alt.Chart(pl.DataFrame(data)).mark_circle(clip=True).encode(**enc)
    if params:
        pts = pts.add_params(*params)

    main_layers: list[alt.Chart] = []
    reg_band: alt.Chart | None = None
    reg_line: alt.Chart | None = None
    if add_regression and len(x_clean) >= 2:
        reg_rows: list[dict[str, object]] = []
        subsets: list[tuple[str | None, np.ndarray, np.ndarray]] = []
        if unique_groups is not None and "group" in data:
            g_arr = data["group"]
            xa_all = np.asarray(x_clean, dtype=np.float64)
            ya_all = np.asarray(y_clean, dtype=np.float64)
            for gn in unique_groups:
                idx = [i for i, gv in enumerate(g_arr) if gv == gn]
                subsets.append((gn, xa_all[idx], ya_all[idx]))
        else:
            subsets.append((None, np.asarray(x_clean, dtype=np.float64), np.asarray(y_clean, dtype=np.float64)))

        for g_name, xs, ys in subsets:
            if len(xs) < 2:
                continue
            sx = float(np.max(np.abs(xs)))
            sy = float(np.max(np.abs(ys)))
            scale_x = sx if (math.isfinite(sx) and (sx >= 1e100 or (0.0 < sx <= 1e-100))) else 1.0
            scale_y = sy if (math.isfinite(sy) and (sy >= 1e100 or (0.0 < sy <= 1e-100))) else 1.0
            xs_s = xs / scale_x if scale_x != 1.0 else xs
            ys_s = ys / scale_y if scale_y != 1.0 else ys
            x_mean_s = float(np.mean(xs_s))
            sxx_s = float(np.sum((xs_s - x_mean_s) ** 2))
            if not math.isfinite(sxx_s) or sxx_s <= 0.0:
                continue
            grid = np.linspace(float(xs.min()), float(xs.max()), 80)
            grid_s = grid / scale_x if scale_x != 1.0 else grid
            se_arr: np.ndarray | None = None
            crit = NormalDist().inv_cdf(0.5 + 0.5 * ci_lvl)
            if regression_type == "smooth" and len(xs) >= 5:
                yhat, se_arr = _loess_1d_smooth(xs, ys, grid)
            else:
                y_mean_s = float(np.mean(ys_s))
                slope_s = float(np.sum((xs_s - x_mean_s) * (ys_s - y_mean_s)) / sxx_s)
                intercept_s = y_mean_s - slope_s * x_mean_s
                yhat = (intercept_s + slope_s * grid_s) * scale_y
                if show_ci and len(xs) >= 3:
                    resid_s = ys_s - (intercept_s + slope_s * xs_s)
                    s2_s = float(np.sum(resid_s * resid_s)) / float(len(xs) - 2)
                    se_arr = np.sqrt(np.maximum(s2_s * (1.0 / len(xs) + ((grid_s - x_mean_s) ** 2) / sxx_s), 0.0)) * scale_y
                    crit = _t_crit(ci_lvl, len(xs) - 2)
            for i, (xv, yv) in enumerate(zip(grid.tolist(), yhat.tolist())):
                r: dict[str, object] = {"x": xv, "y": yv}
                if g_name is not None:
                    r["group"] = g_name
                if show_ci and se_arr is not None:
                    half = crit * float(se_arr[i])
                    r["lo"] = yv - half
                    r["hi"] = yv + half
                reg_rows.append(r)

        if reg_rows:
            reg_df = pl.DataFrame(reg_rows)
            if show_ci and "lo" in reg_df.columns:
                band_enc: dict[str, object] = {"x": alt.X("x:Q", scale=x_scale), "y": alt.Y("lo:Q", scale=y_scale), "y2": "hi:Q"}
                if color_enc is not None:
                    band_enc["color"] = color_enc
                reg_band = alt.Chart(reg_df).mark_area(opacity=0.18, clip=True).encode(**band_enc)
            line_enc: dict[str, object] = {"x": alt.X("x:Q", scale=x_scale), "y": alt.Y("y:Q", scale=y_scale)}
            if color_enc is not None:
                line_enc["color"] = color_enc
            reg_line = alt.Chart(reg_df).mark_line(strokeWidth=2.0, clip=True).encode(**line_enc)

    if reg_band is not None:
        main_layers.append(reg_band)
    main_layers.append(pts)
    if reg_line is not None:
        main_layers.append(reg_line)

    if len(main_layers) == 1:
        main_chart: alt.Chart | alt.LayerChart = main_layers[0].properties(width=width, height=height)
    else:
        mc = alt.layer(*main_layers).properties(width=width, height=height)
        if color_enc is not None:
            mc = mc.resolve_scale(color="shared").resolve_legend(color="shared")
        main_chart = mc

    if not has_marginals:
        return main_chart

    def _build_marginal(arr_vals: list[float], kind: str, vertical: bool, dom: list[float]) -> alt.Chart | alt.LayerChart | None:
        from .binning import _safe_std

        if kind == "none" or len(arr_vals) < 2:
            return None
        m_size = 76
        arr_np = np.asarray(arr_vals, dtype=np.float64)
        dom_scale = alt.Scale(domain=dom, zero=False)
        loop_g: list[str | None] = list(unique_groups) if unique_groups is not None else [None]

        arr_sd = _safe_std(arr_np, ddof=1)
        if kind == "density" and math.isfinite(arr_sd) and arr_sd > 0.0:
            m_rows: list[dict[str, object]] = []
            for g in loop_g:
                if g is not None and "group" in data:
                    ga = np.asarray([v for v, gv in zip(arr_vals, data["group"]) if gv == g], dtype=np.float64)
                else:
                    ga = arr_np
                ga_sd = _safe_std(ga, ddof=1)
                if len(ga) < 2 or not math.isfinite(ga_sd) or ga_sd == 0.0:
                    continue
                grid = np.linspace(dom[0], dom[1], 128)
                dens = _gaussian_kde(ga, grid)
                for xv, dv in zip(grid.tolist(), dens.tolist()):
                    row: dict[str, object] = {"v": xv, "d": dv}
                    if g is not None:
                        row["group"] = g
                    m_rows.append(row)
            if not m_rows:
                return None
            mdf = pl.DataFrame(m_rows)
            ckw_m: dict[str, object] = {"color": color_enc} if color_enc is not None else {}
            if vertical:
                area_r = alt.Chart(mdf).mark_area(orient="horizontal", opacity=0.35, clip=True).encode(
                    y=alt.Y("v:Q", axis=None, scale=dom_scale),
                    x=alt.X("d:Q", axis=None, stack=None),
                    **ckw_m,
                )
                line_r = alt.Chart(mdf).mark_line(strokeWidth=1.6, clip=True).encode(
                    y=alt.Y("v:Q", axis=None, scale=dom_scale),
                    x=alt.X("d:Q", axis=None),
                    order="v:Q",
                    **ckw_m,
                )
                return alt.layer(area_r, line_r).properties(width=m_size, height=height)
            return (
                alt.Chart(mdf)
                .mark_area(opacity=0.35, clip=True, line={"strokeWidth": 1.6})
                .encode(
                    x=alt.X("v:Q", axis=None, scale=dom_scale),
                    y=alt.Y("d:Q", axis=None, stack=None),
                    **ckw_m,
                )
                .properties(width=width, height=m_size)
            )

        if kind == "histogram":
            nb = max(2, int(math.ceil(math.log2(len(arr_np)) + 1.0)))
            edges = (
                np.linspace(float(arr_np.min()), float(arr_np.max()), nb + 1)
                if (math.isfinite(arr_sd) and arr_sd > 0.0)
                else np.array([float(arr_np[0]) - 0.5, float(arr_np[0]) + 0.5])
            )
            h_rows: list[dict[str, object]] = []
            for g in loop_g:
                if g is not None and "group" in data:
                    ga = np.asarray([v for v, gv in zip(arr_vals, data["group"]) if gv == g], dtype=np.float64)
                else:
                    ga = arr_np
                if len(ga) == 0:
                    continue
                cnts, _ = np.histogram(ga, bins=edges)
                for b0, b1, c in zip(edges[:-1].tolist(), edges[1:].tolist(), cnts.astype(int).tolist()):
                    row_h: dict[str, object] = {"b0": b0, "b1": b1, "c": c}
                    if g is not None:
                        row_h["group"] = g
                    h_rows.append(row_h)
            if not h_rows:
                return None
            hdf = pl.DataFrame(h_rows)
            h_op = 0.45 if color_enc is not None else 0.75
            ckw_h: dict[str, object] = {"color": color_enc} if color_enc is not None else {}
            if vertical:
                return (
                    alt.Chart(hdf)
                    .mark_bar(opacity=h_op, clip=True, strokeWidth=0.5)
                    .encode(
                        y=alt.Y("b0:Q", bin=alt.Bin(binned=True), axis=None, scale=alt.Scale(domain=dom)),
                        y2="b1:Q",
                        x=alt.X("c:Q", axis=None, stack=None),
                        **ckw_h,
                    )
                    .properties(width=m_size, height=height)
                )
            return (
                alt.Chart(hdf)
                .mark_bar(opacity=h_op, clip=True, strokeWidth=0.5)
                .encode(
                    x=alt.X("b0:Q", bin=alt.Bin(binned=True), axis=None, scale=alt.Scale(domain=dom)),
                    x2="b1:Q",
                    y=alt.Y("c:Q", axis=None, stack=None),
                    **ckw_h,
                )
                .properties(width=width, height=m_size)
            )
        return None

    top_chart = _build_marginal(x_clean, p_above, vertical=False, dom=x_dom)
    right_chart = _build_marginal(y_clean, p_right, vertical=True, dom=y_dom)
    if top_chart is None and right_chart is None:
        return main_chart
    if top_chart is not None and right_chart is None:
        out: alt.VConcatChart | alt.HConcatChart = alt.vconcat(top_chart, main_chart, spacing=4)
    elif top_chart is None and right_chart is not None:
        out = alt.hconcat(main_chart, right_chart, spacing=4)
    else:
        assert top_chart is not None and right_chart is not None
        out = alt.vconcat(top_chart, alt.hconcat(main_chart, right_chart, spacing=4), spacing=4)
    if color_enc is not None:
        out = out.resolve_scale(color="shared").resolve_legend(color="shared")
    return out


def box_plot(
    groups: Sequence[str],
    values: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    group_order: Sequence[str] | None = None,
    group_label: str = "Group",
    value_label: str = "Value",
    use_color_palette: bool | None = None,
    color_palette: str | Sequence[str] | None = None,
    show_box: bool = True,
    show_violin: bool = False,
    show_jitter: bool = False,
    show_outliers: bool = True,
    label_outliers: bool = False,
    quantiles_type: int = 7,
    horizontal: bool = False,
    selectable: bool = True,
    seed: int = 42,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Build JASP's Boxplot (with optional box, symmetric violin, jittered points, outliers,
    outlier row labels, configurable `quantiles_type` 1..9, explicit `group_order`, and JASP `color_palette`).
    """
    if not show_box and not show_violin and not show_jitter:
        raise ValueError("box_plot requires at least one of show_box, show_violin, or show_jitter")
    group_label = decode_label(group_label)
    value_label = decode_label(value_label)
    q_method = _R_QUANTILE_METHODS.get(max(1, min(9, int(quantiles_type))), "linear")

    val_arr = np.asarray(values, dtype=np.float64)
    grp_list = [str(g) for g in groups]
    if len(grp_list) != len(val_arr) or len(val_arr) == 0:
        raise ValueError("groups and values must be non-empty and equal length")

    if row_ids is not None:
        if len(row_ids) != len(val_arr):
            raise ValueError("row_ids must match values length")
        rid_list = [int(r) for r in row_ids]
    else:
        rid_list = list(range(len(val_arr)))

    mask = np.isfinite(val_arr)
    val_arr = val_arr[mask]
    grp_list = [g for g, ok in zip(grp_list, mask.tolist()) if ok]
    rid_list = [r for r, ok in zip(rid_list, mask.tolist()) if ok]
    if len(val_arr) == 0:
        raise ValueError("box_plot requires at least one finite observation")

    obs_set = set(grp_list)
    unique_groups: list[str] = []
    if group_order is not None:
        for g in group_order:
            gs = str(g)
            if gs in obs_set and gs not in unique_groups:
                unique_groups.append(gs)
    for g in grp_list:
        if g not in unique_groups:
            unique_groups.append(g)

    use_pal = True if use_color_palette is None else bool(use_color_palette)
    pal = resolve_palette(color_palette) if use_pal else None
    color_scale = alt.Scale(domain=unique_groups, range=pal) if pal else alt.Undefined

    def _grp_color() -> Any:
        if not use_pal:
            return alt.value("#94a3b8")
        kw: dict[str, object] = {"legend": None, "sort": unique_groups}
        if color_scale is not alt.Undefined:
            kw["scale"] = color_scale
        return alt.Color("group:N", **kw)

    rng = np.random.default_rng(seed)
    violin_rows: list[dict[str, float | str]] = []
    box_rows: list[dict[str, float | str]] = []
    outlier_rows: list[dict[str, float | int | str]] = []
    outlier_lbl_rows: list[dict[str, float | str]] = []
    jitter_rows: list[dict[str, float | int | str]] = []
    max_outlier_labels = 100

    for g_idx, g_name in enumerate(unique_groups):
        g_pairs = [(v, r) for g, v, r in zip(grp_list, val_arr.tolist(), rid_list) if g == g_name]
        if not g_pairs:
            continue
        g_vals = np.array([v for v, _ in g_pairs], dtype=np.float64)
        g_rids = [r for _, r in g_pairs]

        if show_violin and len(g_vals) >= 2:
            lo, hi = float(g_vals.min()), float(g_vals.max())
            pad = max((hi - lo) * 0.12, 1e-3)
            grid = np.linspace(lo - pad, hi + pad, 64)
            dens = _gaussian_kde(g_vals, grid)
            peak = float(dens.max()) if float(dens.max()) > 0 else 1.0
            half_w = (dens / peak) * (0.34 if len(unique_groups) > 1 else 0.24)
            for xv, hw in zip(grid.tolist(), half_w.tolist()):
                violin_rows.append(
                    {
                        "group": g_name,
                        "value": xv,
                        "pos_lo": float(g_idx) - hw,
                        "pos_hi": float(g_idx) + hw,
                    }
                )

        q1, med, q3 = [float(x) for x in np.percentile(g_vals, [25, 50, 75], method=q_method)]
        iqr = q3 - q1
        fence_lo = q1 - 1.5 * iqr
        fence_hi = q3 + 1.5 * iqr
        inliers = g_vals[(g_vals >= fence_lo) & (g_vals <= fence_hi)]
        w_lo = min(q1, float(inliers.min())) if len(inliers) else q1
        w_hi = max(q3, float(inliers.max())) if len(inliers) else q3
        half_box = 0.09 if show_violin else (0.16 if len(unique_groups) > 1 else 0.12)
        if show_box:
            box_rows.append(
                {
                    "group": g_name,
                    "pos": float(g_idx),
                    "pos_lo": float(g_idx) - half_box,
                    "pos_hi": float(g_idx) + half_box,
                    "cap_lo": float(g_idx) - half_box * 0.5,
                    "cap_hi": float(g_idx) + half_box * 0.5,
                    "w_lo": w_lo,
                    "q1": q1,
                    "median": med,
                    "q3": q3,
                    "w_hi": w_hi,
                }
            )

        out_pairs = [(xv, rid) for xv, rid in zip(g_vals.tolist(), g_rids) if xv < fence_lo or xv > fence_hi]
        if show_box and show_outliers and not show_jitter:
            for xv, rid in out_pairs:
                row_o: dict[str, float | int | str] = {"group": g_name, "pos": float(g_idx), "value": xv}
                if selectable:
                    row_o["_row_id"] = rid
                outlier_rows.append(row_o)
        if label_outliers and out_pairs:
            lbl_pairs = sorted(out_pairs, key=lambda t: abs(t[0] - med), reverse=True)[:max_outlier_labels]
            for xv, rid in lbl_pairs:
                outlier_lbl_rows.append({"pos": float(g_idx), "value": xv, "label": str(rid + 1)})

        if show_jitter:
            jitters = rng.uniform(-0.10, 0.10, size=len(g_vals))
            for xv, jv, rid in zip(g_vals.tolist(), jitters.tolist(), g_rids):
                row_j: dict[str, float | int | str] = {
                    "group": g_name,
                    "pos": float(g_idx) + float(jv),
                    "value": xv,
                }
                if selectable:
                    row_j["_row_id"] = rid
                jitter_rows.append(row_j)

    tick_values = list(range(len(unique_groups)))
    label_expr = " || ".join(f"(datum.value == {i} ? {json.dumps(g)} : '')" for i, g in enumerate(unique_groups))
    grp_axis = alt.Axis(values=tick_values, labelExpr=label_expr, grid=False, title=group_label)
    grp_scale = alt.Scale(domain=[-0.5, len(unique_groups) - 0.5])

    layers: list[alt.Chart] = []

    def _pts_layer(rows_list: list[dict[str, float | int | str]], *, size: int, opacity: float, attach_axes: bool = False) -> alt.Chart:
        df_p = pl.DataFrame(rows_list)
        tt: list[alt.Tooltip] = [
            alt.Tooltip("group:N", title=group_label),
            alt.Tooltip("value:Q", format=".3f", title=value_label),
        ]
        if horizontal:
            px: Any = alt.X("value:Q", title=value_label, scale=alt.Scale(zero=False)) if attach_axes else "value:Q"
            py: Any = alt.Y("pos:Q", axis=grp_axis, scale=grp_scale) if attach_axes else "pos:Q"
        else:
            px = alt.X("pos:Q", axis=grp_axis, scale=grp_scale) if attach_axes else "pos:Q"
            py = alt.Y("value:Q", title=value_label, scale=alt.Scale(zero=False)) if attach_axes else "value:Q"
        if selectable:
            tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            return (
                alt.Chart(df_p)
                .mark_circle(clip=True)
                .encode(
                    x=px,
                    y=py,
                    color=_grp_color(),
                    opacity=alt.when(sel).then(alt.value(0.92)).otherwise(alt.value(0.25)),
                    size=alt.when(sel).then(alt.value(size + 24)).otherwise(alt.value(size)),
                    tooltip=tt,
                )
                .add_params(sel)
            )
        return (
            alt.Chart(df_p)
            .mark_circle(size=size, opacity=opacity, clip=True)
            .encode(x=px, y=py, color=_grp_color(), tooltip=tt)
        )

    axis_attached = False
    if horizontal:
        if violin_rows:
            layers.append(
                alt.Chart(pl.DataFrame(violin_rows))
                .mark_area(opacity=0.35, interpolate="monotone", clip=True)
                .encode(
                    x=alt.X("value:Q", title=value_label, scale=alt.Scale(zero=False)),
                    y=alt.Y("pos_lo:Q", axis=grp_axis, scale=grp_scale),
                    y2="pos_hi:Q",
                    detail=alt.Detail("group:N"),
                    color=_grp_color(),
                )
            )
            axis_attached = True
        if box_rows:
            box_df = pl.DataFrame(box_rows)
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=1.5)
                .encode(
                    x=alt.X("w_lo:Q", title=value_label, scale=alt.Scale(zero=False)),
                    x2="w_hi:Q",
                    y=alt.Y("pos:Q", axis=grp_axis, scale=grp_scale),
                    color=_grp_color(),
                )
            )
            axis_attached = True
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=1.5)
                .encode(x="w_lo:Q", y="cap_lo:Q", y2="cap_hi:Q", color=_grp_color())
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=1.5)
                .encode(x="w_hi:Q", y="cap_lo:Q", y2="cap_hi:Q", color=_grp_color())
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rect(opacity=0.82, strokeWidth=1.0)
                .encode(
                    x="q1:Q",
                    x2="q3:Q",
                    y="pos_lo:Q",
                    y2="pos_hi:Q",
                    color=_grp_color(),
                    tooltip=[
                        alt.Tooltip("group:N", title=group_label),
                        alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                        alt.Tooltip("median:Q", format=".3f", title="Median"),
                        alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                    ],
                )
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=2.2)
                .encode(x="median:Q", y="pos_lo:Q", y2="pos_hi:Q")
            )
    else:
        if violin_rows:
            layers.append(
                alt.Chart(pl.DataFrame(violin_rows))
                .mark_area(opacity=0.35, orient="horizontal", interpolate="monotone", clip=True)
                .encode(
                    x=alt.X("pos_lo:Q", axis=grp_axis, scale=grp_scale),
                    x2="pos_hi:Q",
                    y=alt.Y("value:Q", title=value_label, scale=alt.Scale(zero=False)),
                    detail=alt.Detail("group:N"),
                    color=_grp_color(),
                )
            )
            axis_attached = True
        if box_rows:
            box_df = pl.DataFrame(box_rows)
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=1.5)
                .encode(
                    x=alt.X("pos:Q", axis=grp_axis, scale=grp_scale),
                    y=alt.Y("w_lo:Q", title=value_label, scale=alt.Scale(zero=False)),
                    y2="w_hi:Q",
                    color=_grp_color(),
                )
            )
            axis_attached = True
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=1.5)
                .encode(x="cap_lo:Q", x2="cap_hi:Q", y="w_lo:Q", color=_grp_color())
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=1.5)
                .encode(x="cap_lo:Q", x2="cap_hi:Q", y="w_hi:Q", color=_grp_color())
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rect(opacity=0.82, strokeWidth=1.0)
                .encode(
                    x="pos_lo:Q",
                    x2="pos_hi:Q",
                    y="q1:Q",
                    y2="q3:Q",
                    color=_grp_color(),
                    tooltip=[
                        alt.Tooltip("group:N", title=group_label),
                        alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                        alt.Tooltip("median:Q", format=".3f", title="Median"),
                        alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                    ],
                )
            )
            layers.append(
                alt.Chart(box_df)
                .mark_rule(strokeWidth=2.2)
                .encode(x="pos_lo:Q", x2="pos_hi:Q", y="median:Q")
            )

    if jitter_rows:
        layers.append(_pts_layer(jitter_rows, size=28, opacity=0.55, attach_axes=not axis_attached))
        axis_attached = True
    elif outlier_rows:
        layers.append(_pts_layer(outlier_rows, size=38, opacity=0.8, attach_axes=not axis_attached))
        axis_attached = True

    if outlier_lbl_rows:
        lbl_df = pl.DataFrame(outlier_lbl_rows)
        lx = "value:Q" if horizontal else "pos:Q"
        ly = "pos:Q" if horizontal else "value:Q"
        layers.append(
            alt.Chart(lbl_df)
            .mark_text(align="left", dx=7, fontSize=10)
            .encode(x=lx, y=ly, text="label:N")
        )

    return alt.layer(*layers).properties(width=width, height=height)


def likert_plot(
    items: Sequence[str],
    categories: Sequence[str],
    percentages: Sequence[Sequence[float]] | np.ndarray,
    *,
    item_order: Sequence[str] | None = None,
    category_order: Sequence[str] | None = None,
    color_palette: str | Sequence[str] | None = None,
    show_labels: bool = True,
    x_label: str = "Percentage",
    y_label: str = "",
    width: int = 520,
    height: int | None = None,
) -> alt.LayerChart:
    """Build JASP's centered diverging stacked Likert plot with 0% reference rule and Low/Mid/High labels."""
    item_list = [decode_label(str(it)) for it in items]
    cat_list = [decode_label(str(c)) for c in categories]
    n_items, n_cats = len(item_list), len(cat_list)
    if n_items == 0 or n_cats < 2:
        raise ValueError("likert_plot requires non-empty items and at least 2 categories")

    mat = np.asarray(percentages, dtype=np.float64)
    if mat.shape != (n_items, n_cats):
        raise ValueError(f"percentages shape {mat.shape} != ({n_items}, {n_cats})")
    mat = np.where(np.isfinite(mat), np.maximum(mat, 0.0), 0.0)
    # Normalize proportions (0..1) to percentages (0..100) if row sums <= 1.05
    row_sums = mat.sum(axis=1)
    if float(row_sums.max()) > 0.0 and float(row_sums.max()) <= 1.05:
        mat = mat * 100.0

    y_order = [decode_label(str(x)) for x in item_order] if item_order is not None else item_list
    c_order = [decode_label(str(c)) for c in category_order] if category_order is not None else cat_list
    cat_idx = {c: i for i, c in enumerate(cat_list)}
    col_perm = [cat_idx[c] for c in c_order if c in cat_idx]
    if len(col_perm) != n_cats:
        col_perm = list(range(n_cats))
        c_order = cat_list
    mat = mat[:, col_perm]

    has_mid = (n_cats % 2) == 1
    mid_idx = n_cats // 2
    seg_rows: list[dict[str, object]] = []
    annot_rows: list[dict[str, object]] = []
    max_abs = 0.0

    for r_i, item_name in enumerate(item_list):
        row = mat[r_i]
        low_sum = float(row[:mid_idx].sum())
        mid_val = float(row[mid_idx]) if has_mid else 0.0
        high_sum = float(row[mid_idx + (1 if has_mid else 0) :].sum())
        cursor = -(low_sum + 0.5 * mid_val)
        max_abs = max(max_abs, abs(cursor), abs(high_sum + 0.5 * mid_val))
        for c_i, cat_name in enumerate(c_order):
            val = float(row[c_i])
            x0 = cursor
            x1 = cursor + val
            cursor = x1
            seg_rows.append(
                {
                    "item": item_name,
                    "category": cat_name,
                    "order": c_i,
                    "pct": val,
                    "x0": x0,
                    "x1": x1,
                }
            )
        if show_labels:
            annot_rows.append({"item": item_name, "x": -102.0, "label": f"{low_sum:.0f}%", "align": "left"})
            if has_mid:
                annot_rows.append({"item": item_name, "x": 0.0, "label": f"{mid_val:.0f}%", "align": "center"})
            annot_rows.append({"item": item_name, "x": 102.0, "label": f"{high_sum:.0f}%", "align": "right"})

    dom_lim = max(100.0, math.ceil(max_abs / 10.0) * 10.0)
    x_dom = [-dom_lim - (12.0 if show_labels else 0.0), dom_lim + (12.0 if show_labels else 0.0)]
    x_enc = alt.X("x0:Q", title=decode_label(x_label), scale=alt.Scale(domain=x_dom))
    y_enc = alt.Y("item:N", title=decode_label(y_label) or None, sort=y_order)

    pal = resolve_palette(color_palette)
    color_kw: dict[str, object] = {
        "title": None,
        "sort": c_order,
        "legend": alt.Legend(orient="bottom"),
    }
    if pal:
        color_kw["scale"] = alt.Scale(domain=c_order, range=pal)

    bars = (
        alt.Chart(pl.DataFrame(seg_rows))
        .mark_bar(height={"band": 0.65})
        .encode(
            x=x_enc,
            x2="x1:Q",
            y=y_enc,
            color=alt.Color("category:N", **color_kw),
            order=alt.Order("order:Q"),
            tooltip=[
                alt.Tooltip("item:N", title="Item"),
                alt.Tooltip("category:N", title="Response"),
                alt.Tooltip("pct:Q", format=".1f", title="%"),
            ],
        )
    )
    zero_rule = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, opacity=0.7)
        .encode(x="x:Q")
    )
    layers: list[alt.Chart] = [bars, zero_rule]
    if show_labels and annot_rows:
        left_rows = [r for r in annot_rows if r["align"] == "left"]
        mid_rows = [r for r in annot_rows if r["align"] == "center"]
        right_rows = [r for r in annot_rows if r["align"] == "right"]
        if left_rows:
            layers.append(
                alt.Chart(pl.DataFrame(left_rows))
                .mark_text(align="right", dx=-4, fontSize=10)
                .encode(x="x:Q", y=y_enc, text="label:N")
            )
        if mid_rows:
            layers.append(
                alt.Chart(pl.DataFrame(mid_rows))
                .mark_text(align="center", fontSize=10, fontWeight="bold")
                .encode(x="x:Q", y=y_enc, text="label:N")
            )
        if right_rows:
            layers.append(
                alt.Chart(pl.DataFrame(right_rows))
                .mark_text(align="left", dx=4, fontSize=10)
                .encode(x="x:Q", y=y_enc, text="label:N")
            )

    eff_height = height if height is not None else max(180, min(640, 44 * n_items + 60))
    return alt.layer(*layers).properties(width=width, height=eff_height)


def pareto_plot(
    categories: Sequence[str],
    counts: Sequence[float] | np.ndarray,
    *,
    category_label: str = "Category",
    count_label: str = "Count",
    cum_label: str = "Cumulative %",
    show_rule_80: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart:
    """Build a Pareto chart (descending frequency bars + independent right-axis cumulative % curve)."""
    cat_list = [decode_label(str(c)) for c in categories]
    cnt_arr = np.asarray(counts, dtype=np.float64)
    if len(cat_list) != len(cnt_arr) or len(cat_list) == 0:
        raise ValueError("categories and counts must be non-empty and equal length")

    order = np.argsort(-cnt_arr, kind="mergesort")
    sorted_cats = [cat_list[i] for i in order.tolist()]
    sorted_cnts = cnt_arr[order]
    total = float(np.sum(np.maximum(sorted_cnts, 0.0)))
    cum_pct = (np.cumsum(np.maximum(sorted_cnts, 0.0)) / total * 100.0) if total > 0.0 else np.zeros_like(sorted_cnts)

    df = pl.DataFrame(
        {
            "category": sorted_cats,
            "count": sorted_cnts.tolist(),
            "cum_pct": cum_pct.tolist(),
        }
    )
    x_enc = alt.X("category:N", title=decode_label(category_label), sort=sorted_cats)
    bars = (
        alt.Chart(df)
        .mark_bar(width={"band": 0.65}, opacity=0.82)
        .encode(
            x=x_enc,
            y=alt.Y("count:Q", title=decode_label(count_label), axis=alt.Axis(orient="left")),
            tooltip=[
                alt.Tooltip("category:N", title=decode_label(category_label)),
                alt.Tooltip("count:Q", format=".3g", title=decode_label(count_label)),
                alt.Tooltip("cum_pct:Q", format=".1f", title=decode_label(cum_label)),
            ],
        )
    )
    cum_line = (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2.0, color="#d55e00", clip=True)
        .encode(
            x=x_enc,
            y=alt.Y(
                "cum_pct:Q",
                title=decode_label(cum_label),
                scale=alt.Scale(domain=[0.0, 100.0]),
                axis=alt.Axis(orient="right"),
            ),
            tooltip=[
                alt.Tooltip("category:N", title=decode_label(category_label)),
                alt.Tooltip("cum_pct:Q", format=".1f", title=decode_label(cum_label)),
            ],
        )
    )
    right_layers: list[alt.Chart] = [cum_line]
    if show_rule_80:
        right_layers.insert(
            0,
            alt.Chart(pl.DataFrame({"y": [80.0]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2, color="#d55e00")
            .encode(y=alt.Y("y:Q", scale=alt.Scale(domain=[0.0, 100.0]), axis=None)),
        )
    right_group = alt.layer(*right_layers) if len(right_layers) > 1 else cum_line
    return (
        alt.layer(bars, right_group)
        .resolve_scale(y="independent")
        .properties(width=width, height=height)
    )


def pie_plot(
    categories: Sequence[str],
    counts: Sequence[float] | np.ndarray,
    *,
    category_order: Sequence[str] | None = None,
    category_label: str = "Category",
    color_palette: str | Sequence[str] | None = None,
    show_labels: bool = True,
    donut_inner_radius: int = 0,
    width: int = 380,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Build a theme-free Pie / Donut chart with percentage tooltips and optional slice labels."""
    cat_list = [decode_label(str(c)) for c in categories]
    cnt_arr = np.asarray(counts, dtype=np.float64)
    if len(cat_list) != len(cnt_arr) or len(cat_list) == 0:
        raise ValueError("categories and counts must be non-empty and equal length")

    cat_order = [decode_label(str(c)) for c in category_order] if category_order is not None else list(dict.fromkeys(cat_list))
    total = float(np.sum(np.maximum(cnt_arr, 0.0)))
    if total <= 0.0:
        raise ValueError("pie_plot requires positive counts")

    rows: list[dict[str, object]] = []
    for idx, (c, v) in enumerate(zip(cat_list, cnt_arr.tolist())):
        if math.isfinite(v) and v > 0.0:
            pct = v / total
            rows.append(
                {
                    "category": c,
                    "count": v,
                    "pct": pct,
                    "label": f"{pct * 100.0:.1f}%" if pct >= 0.04 else "",
                    "order": cat_order.index(c) if c in cat_order else idx,
                }
            )
    if not rows:
        raise ValueError("pie_plot requires at least one positive finite slice")

    df = pl.DataFrame(rows)
    outer_r = max(40, int(min(width, height) * 0.40))
    pal = resolve_palette(color_palette)
    color_kw: dict[str, object] = {"title": decode_label(category_label), "sort": cat_order}
    if pal:
        color_kw["scale"] = alt.Scale(domain=cat_order, range=pal)

    arc = (
        alt.Chart(df)
        .mark_arc(outerRadius=outer_r, innerRadius=max(0, int(donut_inner_radius)), strokeWidth=1.0)
        .encode(
            theta=alt.Theta("count:Q", stack=True),
            order=alt.Order("order:Q"),
            color=alt.Color("category:N", **color_kw),
            tooltip=[
                alt.Tooltip("category:N", title=decode_label(category_label)),
                alt.Tooltip("count:Q", format=".3g", title="Count"),
                alt.Tooltip("pct:Q", format=".1%", title="Share"),
            ],
        )
    )
    if not show_labels:
        return arc.properties(width=width, height=height)

    text_r = max(24, int(outer_r * 1.15))
    lbl = (
        alt.Chart(df)
        .mark_text(radius=text_r, fontSize=10)
        .encode(
            theta=alt.Theta("count:Q", stack=True),
            order=alt.Order("order:Q"),
            text="label:N",
        )
    )
    return alt.layer(arc, lbl).properties(width=width, height=height)


def correlation_matrix(
    data: Mapping[str, Sequence[float]] | pl.DataFrame,
    *,
    variables: Sequence[str] | None = None,
    method: str = "pearson",
    show_density: bool = True,
    show_regression: bool = True,
    width: int = 150,
    height: int = 130,
) -> alt.VConcatChart:
    """Build JASP's SPLOM Correlation Matrix (upper scatter + regression, diagonal hist/KDE, lower r tiles).

    Uses independent x/y scales across subpanels so variables on wildly different scales render cleanly.
    """
    if isinstance(data, pl.DataFrame):
        col_names = list(variables) if variables is not None else list(data.columns)
        cols = {c: np.asarray(data[c].to_list(), dtype=np.float64) for c in col_names}
    else:
        col_names = list(variables) if variables is not None else list(data.keys())
        cols = {c: np.asarray(data[c], dtype=np.float64) for c in col_names}

    p = len(col_names)
    if p < 2:
        raise ValueError("correlation_matrix requires at least 2 variables")
    disp_names = [decode_label(c) for c in col_names]

    def _corr_pair(a: np.ndarray, b: np.ndarray) -> float:
        m = np.isfinite(a) & np.isfinite(b)
        if int(m.sum()) < 2:
            return float("nan")
        xa, xb = a[m], b[m]
        if method.lower() == "spearman":
            xa = np.argsort(np.argsort(xa)).astype(np.float64)
            xb = np.argsort(np.argsort(xb)).astype(np.float64)
        sa = float(np.std(xa, ddof=1))
        sb = float(np.std(xb, ddof=1))
        if sa <= 0.0 or sb <= 0.0:
            return float("nan")
        return float(np.corrcoef(xa, xb)[0, 1])

    grid_rows: list[alt.HConcatChart] = []
    for i in range(p):
        row_panels: list[alt.Chart | alt.LayerChart] = []
        yi = cols[col_names[i]]
        for j in range(p):
            xj = cols[col_names[j]]
            if i == j:
                clean = yi[np.isfinite(yi)]
                if len(clean) == 0:
                    panel: alt.Chart | alt.LayerChart = (
                        alt.Chart(pl.DataFrame({"t": [disp_names[i]]}))
                        .mark_text(fontSize=11, fontWeight="bold")
                        .encode(text="t:N")
                        .properties(width=width, height=height)
                    )
                else:
                    counts, edges = np.histogram(clean, bins="auto", density=show_density)
                    if len(edges) == 2 and edges[0] == edges[1]:
                        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
                        counts, edges = np.histogram(clean, bins=edges, density=show_density)
                    hdf = pl.DataFrame(
                        {"b0": edges[:-1].tolist(), "b1": edges[1:].tolist(), "y": counts.astype(float).tolist()}
                    )
                    bars = (
                        alt.Chart(hdf)
                        .mark_bar(opacity=0.75)
                        .encode(
                            x=alt.X("b0:Q", bin=alt.Bin(binned=True), title=disp_names[j] if i == p - 1 else None),
                            x2="b1:Q",
                            y=alt.Y("y:Q", title=disp_names[i] if j == 0 else None),
                        )
                    )
                    if show_density and len(clean) >= 2:
                        g = np.linspace(float(edges[0]), float(edges[-1]), 80)
                        kdf = pl.DataFrame({"x": g.tolist(), "y": _gaussian_kde(clean, g).tolist()})
                        kde_l = alt.Chart(kdf).mark_line(strokeWidth=1.8, clip=True).encode(x="x:Q", y="y:Q")
                        panel = alt.layer(bars, kde_l).properties(width=width, height=height)
                    else:
                        panel = bars.properties(width=width, height=height)
            elif i < j:
                m = np.isfinite(xj) & np.isfinite(yi)
                xs, ys = xj[m], yi[m]
                if len(xs) == 0:
                    panel = (
                        alt.Chart(pl.DataFrame({"t": ["—"]}))
                        .mark_text(fontSize=11)
                        .encode(text="t:N")
                        .properties(width=width, height=height)
                    )
                else:
                    sdf = pl.DataFrame({"x": xs.tolist(), "y": ys.tolist()})
                    x_e = alt.X("x:Q", title=disp_names[j] if i == p - 1 else None, scale=alt.Scale(zero=False))
                    y_e = alt.Y("y:Q", title=disp_names[i] if j == 0 else None, scale=alt.Scale(zero=False))
                    pts = (
                        alt.Chart(sdf)
                        .mark_circle(size=24, opacity=0.65, clip=True)
                        .encode(
                            x=x_e,
                            y=y_e,
                            tooltip=[
                                alt.Tooltip("x:Q", format=".3f", title=disp_names[j]),
                                alt.Tooltip("y:Q", format=".3f", title=disp_names[i]),
                            ],
                        )
                    )
                    if show_regression and len(xs) >= 2 and float(np.std(xs)) > 0.0:
                        xm, ym = float(np.mean(xs)), float(np.mean(ys))
                        slope = float(np.sum((xs - xm) * (ys - ym)) / np.sum((xs - xm) ** 2))
                        inter = ym - slope * xm
                        gx = [float(xs.min()), float(xs.max())]
                        ldf = pl.DataFrame({"x": gx, "y": [inter + slope * gx[0], inter + slope * gx[1]]})
                        reg = alt.Chart(ldf).mark_line(strokeWidth=1.6, clip=True).encode(x=x_e, y=y_e)
                        panel = alt.layer(pts, reg).properties(width=width, height=height)
                    else:
                        panel = pts.properties(width=width, height=height)
            else:
                r_val = _corr_pair(xj, yi)
                lbl = f"r = {r_val:.3f}" if math.isfinite(r_val) else "r = NaN"
                tdf = pl.DataFrame({"x": [0.5], "y": [0.5], "label": [lbl]})
                panel = (
                    alt.Chart(tdf)
                    .mark_text(fontSize=12, fontWeight="bold")
                    .encode(
                        x=alt.X("x:Q", axis=alt.Axis(title=disp_names[j] if i == p - 1 else None, labels=False, ticks=False, grid=False, domain=False), scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("y:Q", axis=alt.Axis(title=disp_names[i] if j == 0 else None, labels=False, ticks=False, grid=False, domain=False), scale=alt.Scale(domain=[0, 1])),
                        text="label:N",
                    )
                    .properties(width=width, height=height)
                )
            row_panels.append(panel)
        grid_rows.append(alt.hconcat(*row_panels, spacing=6))

    return alt.vconcat(*grid_rows, spacing=6).resolve_scale(x="independent", y="independent")


def multi_series_interval(
    x: Sequence[Any],
    estimates: Sequence[float],
    series: Sequence[str],
    *,
    ci_lower: Sequence[float] | None = None,
    ci_upper: Sequence[float] | None = None,
    x_order: Sequence[str] | None = None,
    series_order: Sequence[str] | None = None,
    x_label: str = "Group",
    value_label: str = "Value",
    series_label: str = "Series",
    interval_label: str = "95% CI",
    connect: bool = True,
    ribbon: bool = False,
    color_palette: str | Sequence[str] | None = None,
    fix_zero: bool = False,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Build a multi-series interval / EMM / interaction plot (discrete errorbars or continuous CI ribbon)."""
    n = len(x)
    if n == 0 or len(estimates) != n or len(series) != n:
        raise ValueError("x, estimates, and series must be non-empty and equal length")
    has_ci = ci_lower is not None and ci_upper is not None
    if has_ci and (len(ci_lower) != n or len(ci_upper) != n):  # type: ignore[arg-type]
        raise ValueError("ci_lower and ci_upper must match x length")

    x_label = decode_label(x_label)
    value_label = decode_label(value_label)
    series_label = decode_label(series_label)
    interval_label = decode_label(interval_label)

    x_is_num = bool(ribbon) or all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in x)
    ser_list = [str(s) for s in series]
    obs_s = set(ser_list)
    s_ord: list[str] = []
    if series_order is not None:
        for s in series_order:
            ss = str(s)
            if ss in obs_s and ss not in s_ord:
                s_ord.append(ss)
    for s in ser_list:
        if s not in s_ord:
            s_ord.append(s)

    data: dict[str, list[Any]] = {
        "x": [float(v) for v in x] if x_is_num else [str(v) for v in x],
        "estimate": [float(v) for v in estimates],
        "series": ser_list,
    }
    if has_ci and ci_lower is not None and ci_upper is not None:
        data["ci_lo"] = [float(v) for v in ci_lower]
        data["ci_hi"] = [float(v) for v in ci_upper]
    df = pl.DataFrame(data)

    if x_is_num:
        x_enc: Any = alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False))
    else:
        obs_x = set(data["x"])
        x_ord: list[str] = []
        if x_order is not None:
            for xv in x_order:
                xs = str(xv)
                if xs in obs_x and xs not in x_ord:
                    x_ord.append(xs)
        for xv in data["x"]:
            if xv not in x_ord:
                x_ord.append(xv)
        x_enc = alt.X("x:N", title=x_label, sort=x_ord)

    y_title = f"{value_label} ({interval_label})" if (has_ci and interval_label) else value_label
    y_scale = alt.Scale(zero=fix_zero)

    pal = resolve_palette(color_palette)
    ckw: dict[str, Any] = {
        "title": series_label,
        "sort": s_ord,
        "legend": alt.Legend(title=series_label),
    }
    if pal:
        ckw["scale"] = alt.Scale(domain=s_ord, range=pal)
    c_enc = alt.Color("series:N", **ckw)

    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("series:N", title=series_label),
        alt.Tooltip("x:Q" if x_is_num else "x:N", title=x_label),
        alt.Tooltip("estimate:Q", format=".3f", title="Estimate"),
    ]
    if has_ci:
        tooltips.extend(
            [
                alt.Tooltip("ci_lo:Q", format=".3f", title="Lower"),
                alt.Tooltip("ci_hi:Q", format=".3f", title="Upper"),
            ]
        )

    layers: list[alt.Chart] = []
    if has_ci:
        if ribbon and x_is_num:
            layers.append(
                alt.Chart(df)
                .mark_area(opacity=0.18, clip=True)
                .encode(
                    x=x_enc,
                    y=alt.Y("ci_lo:Q", title=y_title, scale=y_scale),
                    y2="ci_hi:Q",
                    color=c_enc,
                )
            )
        else:
            layers.append(
                alt.Chart(df)
                .mark_errorbar(ticks={"size": 10}, rule={"strokeWidth": 1.5})
                .encode(
                    x=x_enc,
                    y=alt.Y("ci_lo:Q", title=y_title, scale=y_scale),
                    y2="ci_hi:Q",
                    color=c_enc,
                )
            )
    if connect:
        layers.append(
            alt.Chart(df)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(x=x_enc, y=alt.Y("estimate:Q", title=y_title, scale=y_scale), color=c_enc)
        )
    if not (ribbon and x_is_num):
        layers.append(
            alt.Chart(df)
            .mark_point(filled=True, size=75, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("estimate:Q", title=y_title, scale=y_scale),
                color=c_enc,
                tooltip=tooltips,
            )
        )
    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=width, height=height)
    )


def frequency_bar(
    categories: Sequence[str],
    counts: Sequence[float] | np.ndarray,
    *,
    groups: Sequence[str] | None = None,
    category_order: Sequence[str] | None = None,
    group_order: Sequence[str] | None = None,
    category_label: str = "Category",
    y_label: str = "Count",
    group_label: str = "Group",
    position: str = "dodge",
    color_palette: str | Sequence[str] | None = None,
    width: int = 460,
    height: int = 320,
) -> alt.Chart:
    """Build a theme-free categorical frequency bar chart (ungrouped, dodged, or stacked)."""
    cat_list = [decode_label(str(c)) for c in categories]
    cnt_arr = [float(v) for v in counts]
    if len(cat_list) == 0 or len(cat_list) != len(cnt_arr):
        raise ValueError("categories and counts must be non-empty and equal length")
    if position not in ("dodge", "stack"):
        raise ValueError("position must be 'dodge' or 'stack'")

    category_label = decode_label(category_label)
    y_label = decode_label(y_label)
    group_label = decode_label(group_label)

    obs_c = set(cat_list)
    c_ord: list[str] = []
    if category_order is not None:
        for c in category_order:
            cs = decode_label(str(c))
            if cs in obs_c and cs not in c_ord:
                c_ord.append(cs)
    for c in cat_list:
        if c not in c_ord:
            c_ord.append(c)

    x_enc = alt.X("category:N", title=category_label, sort=c_ord)

    if groups is None:
        df = pl.DataFrame({"category": cat_list, "value": cnt_arr})
        return (
            alt.Chart(df)
            .mark_bar(width={"band": 0.65}, opacity=0.82)
            .encode(
                x=x_enc,
                y=alt.Y("value:Q", title=y_label),
                tooltip=[
                    alt.Tooltip("category:N", title=category_label),
                    alt.Tooltip("value:Q", format=".3g", title=y_label),
                ],
            )
            .properties(width=width, height=height)
        )

    grp_list = [decode_label(str(g)) for g in groups]
    if len(grp_list) != len(cat_list):
        raise ValueError("groups must match categories length")
    obs_g = set(grp_list)
    g_ord: list[str] = []
    if group_order is not None:
        for g in group_order:
            gs = decode_label(str(g))
            if gs in obs_g and gs not in g_ord:
                g_ord.append(gs)
    for g in grp_list:
        if g not in g_ord:
            g_ord.append(g)

    df = pl.DataFrame({"category": cat_list, "group": grp_list, "value": cnt_arr})
    pal = resolve_palette(color_palette)
    ckw: dict[str, Any] = {
        "title": group_label,
        "sort": g_ord,
        "legend": alt.Legend(title=group_label),
    }
    if pal:
        ckw["scale"] = alt.Scale(domain=g_ord, range=pal)
    c_enc = alt.Color("group:N", **ckw)

    enc: dict[str, Any] = {
        "x": x_enc,
        "y": alt.Y("value:Q", title=y_label, stack="zero" if position == "stack" else None),
        "color": c_enc,
        "tooltip": [
            alt.Tooltip("category:N", title=category_label),
            alt.Tooltip("group:N", title=group_label),
            alt.Tooltip("value:Q", format=".3g", title=y_label),
        ],
    }
    if position == "dodge":
        enc["xOffset"] = alt.XOffset("group:N", sort=g_ord)

    return alt.Chart(df).mark_bar(opacity=0.82, clip=True).encode(**enc).properties(width=width, height=height)


def pair_bar_chart(
    label1: str,
    label2: str,
    mean1: float,
    mean2: float,
    se1: float,
    se2: float,
    n: int,
    *,
    error_type: Literal["ci", "se"] = "ci",
    ci_level: float = 0.95,
    fix_zero: bool = True,
    group_label: str = "Measure",
    value_label: str | None = None,
    se_label: str = "SE",
    width: int = 420,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Build JASP's Paired Samples bar chart with Morey/within-subjects SE or Student-t CI error bars.

    Gracefully omits error bars when `n < 2` or SEs are non-finite so emitted Vega-Lite JSON never
    contains raw `NaN` values. Pure NumPy/stdlib (zero SciPy dependency).
    """
    l1 = decode_label(str(label1))
    l2 = decode_label(str(label2))
    m1 = float(mean1)
    m2 = float(mean2)
    s1 = float(se1)
    s2 = float(se2)
    n_obs = int(n)
    val_lbl = decode_label(value_label) if value_label is not None else "Mean"

    ci_lo: list[float] | None = None
    ci_hi: list[float] | None = None
    if error_type == "se":
        lbl = decode_label(se_label)
        if n_obs >= 2 and math.isfinite(s1) and math.isfinite(s2):
            ci_lo = [m1 - s1, m2 - s2]
            ci_hi = [m1 + s1, m2 + s2]
    else:
        cl = float(ci_level)
        if math.isfinite(cl) and 1.0 < cl < 100.0:
            cl = cl / 100.0
        if not math.isfinite(cl) or cl <= 0.0 or cl >= 1.0:
            cl = 0.95
        lbl = f"{int(round(cl * 100))}% CI"
        if n_obs >= 2 and math.isfinite(s1) and math.isfinite(s2):
            crit = _t_crit(cl, max(n_obs - 1, 1))
            half1 = crit * s1
            half2 = crit * s2
            ci_lo = [m1 - half1, m2 - half2]
            ci_hi = [m1 + half1, m2 + half2]

    return bar_plot(
        groups=[l1, l2],
        estimates=[m1, m2],
        ci_lower=ci_lo,
        ci_upper=ci_hi,
        group_label=group_label,
        value_label=val_lbl,
        interval_label=lbl,
        fix_zero=fix_zero,
        width=width,
        height=height,
    )


def _rankdata_average(arr: np.ndarray) -> np.ndarray:
    """1-based average-tie ranks matching `scipy.stats.rankdata(..., method='average')` (pure NumPy)."""
    n = len(arr)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_arr[j + 1] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _safe_scale_vec(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Center and scale a finite 1D array to O(1) without overflow."""
    from .binning import _safe_mean_and_std

    mu, _ = _safe_mean_and_std(arr, ddof=1)
    if not math.isfinite(mu):
        mu = 0.0
    d = arr - mu
    s = float(np.max(np.abs(d))) if len(d) > 0 else 0.0
    if not math.isfinite(s) or s <= 0.0:
        return (np.zeros_like(arr, dtype=np.float64), mu, 0.0)
    return (d / s, mu, s)


def _safe_corrcoef_pair(xi: np.ndarray, xj: np.ndarray) -> float:
    if len(xi) < 2:
        return math.nan
    ui, _, si = _safe_scale_vec(xi)
    uj, _, sj = _safe_scale_vec(xj)
    if si <= 0.0 or sj <= 0.0:
        return math.nan
    denom = math.sqrt(float(np.dot(ui, ui)) * float(np.dot(uj, uj)))
    if denom <= 0.0 or not math.isfinite(denom):
        return math.nan
    return float(max(-1.0, min(1.0, float(np.dot(ui, uj)) / denom)))


def correlation_matrix_grid(
    columns: Sequence[np.ndarray | Sequence[float]],
    var_labels: Sequence[str],
    *,
    show_density: bool = True,
    stat_mat: np.ndarray | None = None,
    stat_prefix: str = "r",
    ci_lower_mat: np.ndarray | None = None,
    ci_upper_mat: np.ndarray | None = None,
    cell_size: int = 145,
    max_vars: int = 6,
    use_ranks: bool = False,
    lower_panels: Mapping[tuple[int, int], alt.TopLevelMixin] | None = None,
    upper_panels: Mapping[tuple[int, int], alt.TopLevelMixin] | None = None,
    scatter_upper: bool = False,
) -> alt.VConcatChart | None:
    """Build JASP's NxN correlation matrix grid (`selectable=False`, non-colliding subcharts).

    Supports:
    - Diagonal Sturges histogram + KDE curve (`show_density=True`) or bold variable name text
    - Lower-triangle (default) or upper-triangle (`scatter_upper=True`) OLS scatterplots with `clip=True`
    - Opposite-triangle correlation text (`stat_mat` + optional `[ci_lo, ci_hi]`) or custom sub-panels
      (`lower_panels` / `upper_panels`, e.g., Bayesian prior/posterior panels)
    - Rank transformation (`use_ranks=True`) using pure-NumPy average-tie ranks
    """
    from .binning import _safe_std, histogram_bin_edges
    from .diagnostics import histogram

    p = len(columns)
    if p < 2:
        return None
    eff_p = min(p, max(2, int(max_vars)))
    base_labels = [decode_label(str(lbl)) for lbl in var_labels[:eff_p]]
    labels = [f"Ranks of {lbl}" for lbl in base_labels] if use_ranks else base_labels

    def _scatter_cell(
        xc: np.ndarray,
        yc: np.ndarray,
        ax_x_title: str | None,
        ax_y_title: str | None,
    ) -> alt.Chart | alt.LayerChart:
        if len(xc) < 3:
            return (
                alt.Chart(pl.DataFrame([{"lbl": "n < 3"}]))
                .mark_text()
                .encode(text="lbl:N")
                .properties(width=cell_size, height=cell_size)
            )
        if use_ranks:
            xc = _rankdata_average(xc)
            yc = _rankdata_average(yc)
        pt_df = pl.DataFrame({"x": xc.tolist(), "y": yc.tolist()})
        x_e = alt.X("x:Q", title=ax_x_title or None, scale=alt.Scale(zero=False))
        y_e = alt.Y("y:Q", title=ax_y_title or None, scale=alt.Scale(zero=False))
        sub_layers: list[alt.Chart] = [
            alt.Chart(pt_df).mark_circle(size=22, opacity=0.6, clip=True).encode(x=x_e, y=y_e)
        ]
        if float(np.ptp(xc)) > 0.0:
            ux, mx, sx = _safe_scale_vec(xc)
            uy, my, sy = _safe_scale_vec(yc)
            if sx > 0.0:
                sxx = float(np.dot(ux, ux))
                slope_s = float(np.dot(ux, uy)) / sxx if sxx > 0.0 else 0.0
                gx = [float(xc.min()), float(xc.max())]
                gy = [
                    my + sy * slope_s * ((gx[0] - mx) / sx),
                    my + sy * slope_s * ((gx[1] - mx) / sx),
                ]
                sub_layers.append(
                    alt.Chart(pl.DataFrame({"x": gx, "y": gy}))
                    .mark_line(strokeWidth=1.5, clip=True)
                    .encode(x=x_e, y=y_e)
                )
        return alt.layer(*sub_layers).properties(width=cell_size, height=cell_size)

    def _stat_text_cell(i: int, j: int) -> alt.Chart:
        if stat_mat is not None:
            val = float(stat_mat[i, j])
        else:
            xv = np.asarray(columns[i], dtype=np.float64)
            yv = np.asarray(columns[j], dtype=np.float64)
            ok = np.isfinite(xv) & np.isfinite(yv)
            if int(np.sum(ok)) >= 3:
                xok, yok = xv[ok], yv[ok]
                if use_ranks:
                    xok = _rankdata_average(xok)
                    yok = _rankdata_average(yok)
                val = _safe_corrcoef_pair(xok, yok)
            else:
                val = math.nan
        txt = f"{stat_prefix} = {val:.3f}" if math.isfinite(val) else "NA"
        has_ci = (
            ci_lower_mat is not None
            and ci_upper_mat is not None
            and math.isfinite(float(ci_lower_mat[i, j]))
            and math.isfinite(float(ci_upper_mat[i, j]))
        )
        if has_ci and ci_lower_mat is not None and ci_upper_mat is not None:
            lo_v = float(ci_lower_mat[i, j])
            hi_v = float(ci_upper_mat[i, j])
            txt = f"{txt}\n[{lo_v:.3f}, {hi_v:.3f}]"
            return (
                alt.Chart(pl.DataFrame([{"lbl": txt}]))
                .mark_text(lineBreak="\n")
                .encode(text="lbl:N")
                .properties(width=cell_size, height=cell_size)
            )
        return (
            alt.Chart(pl.DataFrame([{"lbl": txt}]))
            .mark_text()
            .encode(text="lbl:N")
            .properties(width=cell_size, height=cell_size)
        )

    vrows: list[alt.HConcatChart] = []
    has_custom_panels = bool(lower_panels or upper_panels)
    for i in range(eff_p):
        hcells: list[alt.TopLevelMixin] = []
        for j in range(eff_p):
            if i == j:
                vals = np.asarray(columns[i], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if use_ranks and len(vals) > 0:
                    vals = _rankdata_average(vals)
                if show_density and len(vals) >= 3 and float(np.ptp(vals)) > 0.0:
                    sd_i = _safe_std(vals, ddof=1)
                    edges_i = (
                        histogram_bin_edges(vals, bin_width_type="sturges")[0]
                        if len(vals) >= 2 and math.isfinite(sd_i) and sd_i > 0.0
                        else None
                    )
                    hcells.append(
                        histogram(
                            vals,
                            bin_edges=edges_i,
                            show_density_curve=True,
                            x_label=labels[i] if i == eff_p - 1 else "",
                            y_label="Density" if j == 0 else "",
                            width=cell_size,
                            height=cell_size,
                        )
                    )
                else:
                    hcells.append(
                        alt.Chart(pl.DataFrame([{"lbl": labels[i]}]))
                        .mark_text(fontWeight="bold")
                        .encode(text="lbl:N")
                        .properties(width=cell_size, height=cell_size)
                    )
            elif (i < j and scatter_upper) or (i > j and not scatter_upper):
                xv = np.asarray(columns[j], dtype=np.float64)
                yv = np.asarray(columns[i], dtype=np.float64)
                ok = np.isfinite(xv) & np.isfinite(yv)
                hcells.append(
                    _scatter_cell(
                        xv[ok],
                        yv[ok],
                        labels[j] if i == eff_p - 1 else None,
                        labels[i] if j == 0 else None,
                    )
                )
            elif i > j and scatter_upper:
                panel = (lower_panels or {}).get((i, j))
                if panel is not None:
                    hcells.append(panel)
                else:
                    hcells.append(
                        alt.Chart(pl.DataFrame([{"lbl": ""}]))
                        .mark_text()
                        .encode(text="lbl:N")
                        .properties(width=cell_size, height=cell_size)
                    )
            else:
                panel = (upper_panels or {}).get((i, j))
                if panel is not None:
                    hcells.append(panel)
                else:
                    hcells.append(_stat_text_cell(i, j))
        vrows.append(alt.hconcat(*hcells, spacing=6))

    grid = alt.vconcat(*vrows, spacing=6)
    if has_custom_panels:
        return grid.resolve_scale(x="independent", y="independent", color="independent")
    return grid.resolve_scale(x="independent", y="independent")
