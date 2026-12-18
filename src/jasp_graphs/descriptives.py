"""Descriptives and distribution plots (`descriptives_interval`, `bar_plot`, `box_plot`, `qq_plot`, `raincloud`, `scatter`, `likert_plot`, `pareto_plot`, `pie_plot`, `correlation_matrix`) built with Altair / Vega-Lite."""

from __future__ import annotations

import json
import math
from statistics import NormalDist
from typing import Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl

from ._labels import decode_label
from ._palettes import resolve_palette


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


def descriptives_interval(
    groups: Sequence[str],
    estimates: Sequence[float],
    ci_lower: Sequence[float],
    ci_upper: Sequence[float],
    *,
    group_label: str = "Group",
    value_label: str = "Value",
    interval_label: str = "95% CI",
    connect_groups: bool = True,
    width: int = 420,
    height: int = 300,
) -> alt.LayerChart:
    """Build JASP's Descriptives Plot (group Mean/Median +/- CI/SE error bars + optional connecting line)."""
    if not (len(groups) == len(estimates) == len(ci_lower) == len(ci_upper)) or len(groups) == 0:
        raise ValueError("groups, estimates, ci_lower, and ci_upper must be non-empty and equal length")

    group_label = decode_label(group_label)
    value_label = decode_label(value_label)
    interval_label = decode_label(interval_label)

    df = pl.DataFrame(
        {
            "group": [str(g) for g in groups],
            "estimate": [float(v) for v in estimates],
            "ci_lo": [float(v) for v in ci_lower],
            "ci_hi": [float(v) for v in ci_upper],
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
    group_label: str = "Group",
    value_label: str = "Value",
    interval_label: str = "",
    fix_zero: bool = True,
    width: int = 420,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Build JASP's Bar Plot (bars with optional CI/SE error bars and optional zero-fixed axis)."""
    if len(groups) != len(estimates) or len(groups) == 0:
        raise ValueError("groups and estimates must be non-empty and equal length")

    group_label = decode_label(group_label)
    value_label = decode_label(value_label)
    interval_label = decode_label(interval_label)

    has_err = ci_lower is not None and ci_upper is not None
    if has_err and (len(ci_lower) != len(groups) or len(ci_upper) != len(groups)):
        raise ValueError("ci_lower and ci_upper must match groups length")

    data: dict[str, list[object]] = {
        "group": [str(g) for g in groups],
        "estimate": [float(v) for v in estimates],
    }
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("group:N", title=group_label),
        alt.Tooltip("estimate:Q", format=".3f", title="Mean"),
    ]
    if has_err:
        assert ci_lower is not None and ci_upper is not None
        data["ci_lo"] = [float(v) for v in ci_lower]
        data["ci_hi"] = [float(v) for v in ci_upper]
        tooltips.extend(
            [
                alt.Tooltip("ci_lo:Q", format=".3f", title="Lower"),
                alt.Tooltip("ci_hi:Q", format=".3f", title="Upper"),
            ]
        )

    df = pl.DataFrame(data)
    y_title = f"{value_label} ({interval_label})" if (has_err and interval_label) else value_label
    y_scale = alt.Scale(zero=fix_zero)
    x_enc = alt.X("group:N", title=group_label, sort=list(df["group"]))

    bars = (
        alt.Chart(df)
        .mark_bar(width={"band": 0.55}, opacity=0.85)
        .encode(
            x=x_enc,
            y=alt.Y("estimate:Q", title=y_title, scale=y_scale),
            color=alt.Color("group:N", legend=None),
            tooltip=tooltips,
        )
    )
    if not has_err:
        return bars.properties(width=width, height=height)

    err = (
        alt.Chart(df)
        .mark_errorbar(ticks={"size": 12}, rule={"strokeWidth": 1.5})
        .encode(
            x=x_enc,
            y=alt.Y("ci_lo:Q", title=y_title, scale=y_scale),
            y2="ci_hi:Q",
        )
    )
    return alt.layer(bars, err).properties(width=width, height=height)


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
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        sample_q = (vals - mu) / sd if sd > 0.0 else (vals - mu)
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

    lo = float(min(theo.min(), sample_sorted.min()))
    hi = float(max(theo.max(), sample_sorted.max()))
    ref_df = pl.DataFrame({"x": [lo, hi], "y": [lo, hi]})

    ref_line = (
        alt.Chart(ref_df)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5, opacity=0.75, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False)),
            y=alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False)),
        )
    )

    if selectable:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        pts = (
            alt.Chart(pts_df)
            .mark_circle(stroke="#0f172a", strokeWidth=0.6, clip=True)
            .encode(
                x=alt.X("theoretical:Q", title=x_label, scale=alt.Scale(zero=False)),
                y=alt.Y("sample:Q", title=y_label, scale=alt.Scale(zero=False)),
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
                x=alt.X("theoretical:Q", title=x_label, scale=alt.Scale(zero=False)),
                y=alt.Y("sample:Q", title=y_label, scale=alt.Scale(zero=False)),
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
                x=alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False)),
                y=alt.Y("lo:Q", title=y_label, scale=alt.Scale(zero=False)),
                y2="hi:Q",
            )
        )
    layers.extend([ref_line, pts])
    return alt.layer(*layers).properties(width=width, height=height)


def _gaussian_kde(vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Lightweight Silverman-rule Gaussian KDE using pure NumPy (zero SciPy dependency)."""
    n = len(vals)
    if n < 2:
        return np.zeros_like(grid)
    sd = float(np.std(vals, ddof=1))
    iqr = float(np.subtract(*np.percentile(vals, [75, 25])))
    sigma = min(sd, iqr / 1.34) if (sd > 0 and iqr > 0) else max(sd, 1e-6)
    bw = max(0.9 * sigma * (n ** (-0.2)), 1e-6)
    diff = (grid[:, None] - vals[None, :]) / bw
    dens = np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))
    return dens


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
        kw: dict[str, object] = {"legend": None}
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
            pad = max((hi - lo) * 0.15, 1e-3)
            grid = np.linspace(lo - pad, hi + pad, 64)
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
            q1, med, q3 = [float(x) for x in np.percentile(g_vals, [25, 50, 75])]
            iqr = q3 - q1
            inliers_lo = g_vals[g_vals >= q1 - 1.5 * iqr]
            inliers_hi = g_vals[g_vals <= q3 + 1.5 * iqr]
            w_lo = float(inliers_lo.min()) if len(inliers_lo) else float(g_vals.min())
            w_hi = float(inliers_hi.max()) if len(inliers_hi) else float(g_vals.max())
            box_rows.append(
                {
                    "group": g_name,
                    "pos": float(g_idx),
                    "pos_lo": float(g_idx) - 0.045,
                    "pos_hi": float(g_idx) + 0.045,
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
                .mark_circle(stroke="#0f172a", strokeWidth=0.6, clip=True)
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

    axis_attached = False
    if horizontal:
        if kde_rows:
            kde_df = pl.DataFrame(kde_rows)
            layers.append(
                alt.Chart(kde_df)
                .mark_area(opacity=0.45, interpolate="monotone", clip=True)
                .encode(
                    x=alt.X("value:Q", title=value_label, scale=alt.Scale(zero=False)),
                    y=alt.Y("pos_base:Q", axis=grp_axis, scale=grp_scale),
                    y2="pos_top:Q",
                    color=_grp_color(title=group_label),
                )
            )
            axis_attached = True
        if box_rows:
            box_df = pl.DataFrame(box_rows)
            bx = alt.X("w_lo:Q", title=value_label, scale=alt.Scale(zero=False)) if not axis_attached else "w_lo:Q"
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
                .mark_tick(thickness=2.2, size=12, orient="vertical")
                .encode(x="median:Q", y="pos:Q")
            )
        if pt_rows:
            px = alt.X("value:Q", title=value_label, scale=alt.Scale(zero=False)) if not axis_attached else "value:Q"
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
                    y=alt.Y("value:Q", title=value_label, scale=alt.Scale(zero=False)),
                    color=_grp_color(title=group_label),
                )
            )
            axis_attached = True
        if box_rows:
            box_df = pl.DataFrame(box_rows)
            bx = alt.X("pos:Q", axis=grp_axis, scale=grp_scale) if not axis_attached else "pos:Q"
            by = alt.Y("w_lo:Q", title=value_label, scale=alt.Scale(zero=False)) if not axis_attached else "w_lo:Q"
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
                .mark_tick(thickness=2.2, size=12, orient="horizontal")
                .encode(x="pos:Q", y="median:Q")
            )
        if pt_rows:
            px = alt.X("pos:Q", axis=grp_axis, scale=grp_scale) if not axis_attached else "pos:Q"
            py = alt.Y("value:Q", title=value_label, scale=alt.Scale(zero=False)) if not axis_attached else "value:Q"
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
    show_ci: bool = False,
    selectable: bool = True,
    width: int = 460,
    height: int = 340,
) -> alt.Chart | alt.LayerChart:
    """Build a theme-free scatter plot with standardized `_row_id` selection hooks,
    optional grouping with `group_order` / `color_palette`, and optional OLS regression line + CI band.
    """
    x_label = decode_label(x_label)
    y_label = decode_label(y_label)
    group_label = decode_label(group_label)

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

    data: dict[str, list[object]] = {"x": x_clean, "y": y_clean}
    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("x:Q", format=".3f", title=x_label),
        alt.Tooltip("y:Q", format=".3f", title=y_label),
    ]
    if selectable:
        data["_row_id"] = rids_clean
        tooltips.insert(0, alt.Tooltip("_row_id:Q", title="Row"))

    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False))
    y_enc = alt.Y("y:Q", title=y_label, scale=alt.Scale(zero=False))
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
        ckw: dict[str, object] = {"title": group_label, "sort": unique_groups}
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

    pts = alt.Chart(pl.DataFrame(data)).mark_circle(stroke="#0f172a", strokeWidth=0.6, clip=True).encode(**enc)
    if params:
        pts = pts.add_params(*params)

    if not add_regression:
        return pts.properties(width=width, height=height)

    # Compute OLS regression line (+ optional 95% confidence band)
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
        x_mean = float(np.mean(xs))
        sxx = float(np.sum((xs - x_mean) ** 2))
        if sxx <= 0.0:
            continue
        y_mean = float(np.mean(ys))
        slope = float(np.sum((xs - x_mean) * (ys - y_mean)) / sxx)
        intercept = y_mean - slope * x_mean
        grid = np.linspace(float(xs.min()), float(xs.max()), 50)
        yhat = intercept + slope * grid
        se_arr: np.ndarray | None = None
        if show_ci and len(xs) >= 3:
            resid = ys - (intercept + slope * xs)
            s2 = float(np.sum(resid * resid)) / float(len(xs) - 2)
            se_arr = np.sqrt(np.maximum(s2 * (1.0 / len(xs) + ((grid - x_mean) ** 2) / sxx), 0.0))
        for i, (xv, yv) in enumerate(zip(grid.tolist(), yhat.tolist())):
            r: dict[str, object] = {"x": xv, "y": yv}
            if g_name is not None:
                r["group"] = g_name
            if se_arr is not None:
                half = 1.959963984540054 * float(se_arr[i])
                r["lo"] = yv - half
                r["hi"] = yv + half
            reg_rows.append(r)

    if not reg_rows:
        return pts.properties(width=width, height=height)

    reg_df = pl.DataFrame(reg_rows)
    layers: list[alt.Chart] = []
    if show_ci and "lo" in reg_df.columns:
        band_enc: dict[str, object] = {"x": x_enc, "y": "lo:Q", "y2": "hi:Q"}
        if color_enc is not None:
            band_enc["color"] = color_enc
        layers.append(alt.Chart(reg_df).mark_area(opacity=0.18, clip=True).encode(**band_enc))

    layers.append(pts)
    line_enc: dict[str, object] = {"x": x_enc, "y": y_enc}
    if color_enc is not None:
        line_enc["color"] = color_enc
    layers.append(alt.Chart(reg_df).mark_line(strokeWidth=2.0, clip=True).encode(**line_enc))
    return alt.layer(*layers).properties(width=width, height=height)


def box_plot(
    groups: Sequence[str],
    values: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    group_order: Sequence[str] | None = None,
    group_label: str = "Group",
    value_label: str = "Value",
    color_palette: str | Sequence[str] | None = None,
    show_violin: bool = False,
    show_jitter: bool = False,
    show_outliers: bool = True,
    horizontal: bool = False,
    selectable: bool = True,
    seed: int = 42,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Build JASP's Boxplot (with optional symmetric violin, jittered points, outliers,
    explicit `group_order`, and JASP `color_palette`).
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

    pal = resolve_palette(color_palette)
    color_scale = alt.Scale(domain=unique_groups, range=pal) if pal else alt.Undefined

    def _grp_color() -> alt.Color:
        kw: dict[str, object] = {"legend": None}
        if color_scale is not alt.Undefined:
            kw["scale"] = color_scale
        return alt.Color("group:N", **kw)

    rng = np.random.default_rng(seed)
    violin_rows: list[dict[str, float | str]] = []
    box_rows: list[dict[str, float | str]] = []
    outlier_rows: list[dict[str, float | int | str]] = []
    jitter_rows: list[dict[str, float | int | str]] = []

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
            half_w = (dens / peak) * 0.34
            for xv, hw in zip(grid.tolist(), half_w.tolist()):
                violin_rows.append(
                    {
                        "group": g_name,
                        "value": xv,
                        "pos_lo": float(g_idx) - hw,
                        "pos_hi": float(g_idx) + hw,
                    }
                )

        q1, med, q3 = [float(x) for x in np.percentile(g_vals, [25, 50, 75])]
        iqr = q3 - q1
        fence_lo = q1 - 1.5 * iqr
        fence_hi = q3 + 1.5 * iqr
        inliers = g_vals[(g_vals >= fence_lo) & (g_vals <= fence_hi)]
        w_lo = float(inliers.min()) if len(inliers) else float(g_vals.min())
        w_hi = float(inliers.max()) if len(inliers) else float(g_vals.max())
        half_box = 0.16 if not show_violin else 0.09
        box_rows.append(
            {
                "group": g_name,
                "pos": float(g_idx),
                "pos_lo": float(g_idx) - half_box,
                "pos_hi": float(g_idx) + half_box,
                "w_lo": w_lo,
                "q1": q1,
                "median": med,
                "q3": q3,
                "w_hi": w_hi,
            }
        )

        if show_outliers and not show_jitter:
            for xv, rid in zip(g_vals.tolist(), g_rids):
                if xv < fence_lo or xv > fence_hi:
                    row_o: dict[str, float | int | str] = {"group": g_name, "pos": float(g_idx), "value": xv}
                    if selectable:
                        row_o["_row_id"] = rid
                    outlier_rows.append(row_o)

        if show_jitter:
            jitters = rng.uniform(-0.18, 0.18, size=len(g_vals))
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

    box_df = pl.DataFrame(box_rows)
    layers: list[alt.Chart] = []

    def _pts_layer(rows_list: list[dict[str, float | int | str]], *, size: int, opacity: float) -> alt.Chart:
        df_p = pl.DataFrame(rows_list)
        tt: list[alt.Tooltip] = [
            alt.Tooltip("group:N", title=group_label),
            alt.Tooltip("value:Q", format=".3f", title=value_label),
        ]
        px = "value:Q" if horizontal else "pos:Q"
        py = "pos:Q" if horizontal else "value:Q"
        if selectable:
            tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            return (
                alt.Chart(df_p)
                .mark_circle(stroke="#0f172a", strokeWidth=0.6, clip=True)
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

    if horizontal:
        if violin_rows:
            layers.append(
                alt.Chart(pl.DataFrame(violin_rows))
                .mark_area(opacity=0.35, interpolate="monotone", clip=True)
                .encode(
                    x=alt.X("value:Q", title=value_label, scale=alt.Scale(zero=False)),
                    y=alt.Y("pos_lo:Q", axis=grp_axis, scale=grp_scale),
                    y2="pos_hi:Q",
                    color=_grp_color(),
                )
            )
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
            .mark_tick(thickness=2.2, size=18, orient="vertical")
            .encode(x="median:Q", y="pos:Q")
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
                    color=_grp_color(),
                )
            )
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
            .mark_tick(thickness=2.2, size=18, orient="horizontal")
            .encode(x="pos:Q", y="median:Q")
        )

    if outlier_rows:
        layers.append(_pts_layer(outlier_rows, size=38, opacity=0.8))
    if jitter_rows:
        layers.append(_pts_layer(jitter_rows, size=28, opacity=0.55))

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
        .mark_arc(outerRadius=outer_r, innerRadius=max(0, int(donut_inner_radius)), stroke="#ffffff", strokeWidth=1.0)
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
