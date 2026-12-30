"""Shared theme-free Vega-Lite v6 Flexplot rendering core for `jasp-graphs`.

Lazily imported from `jasp_graphs` (`import jasp_graphs` does not load this module until accessed).
Pure Altair + Polars + NumPy (zero dependency on `jasp-sdk`, `jasp-stats`, `jasp-bayes`, or `scipy`).
Callers may optionally pass `smoother_fn` (e.g. `jasp_stats.fit_smoother_1d`) for custom LOESS /
polynomial smoothing, or rely on the built-in pure-NumPy LOESS/polynomial fallback.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Literal, Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl

from ._labels import decode_label
from ._palettes import discrete_color_scale, resolve_discrete_palette
from .binning import (
    _r_quantile_type7,
    _safe_mean_and_std,
    fft_gaussian_kde,
    histogram_bin_edges,
)
from .descriptives import _loess_1d_smooth, _t_crit, frequency_bar
from .diagnostics import histogram

SmootherFn = Callable[
    ...,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
]

FlexplotFitType = Literal["Loess", "Regression", "Quadratic", "Cubic", "None"]
FlexplotIntervalType = Literal["Quartiles", "Standard errors", "Standard deviations"]


def build_label_expr(levels: Sequence[str]) -> str:
    """Build a safe Vega-Lite axis `labelExpr` mapping integer ticks `0..k-1` to decoded level names."""
    expr = "''"
    for i in range(len(levels) - 1, -1, -1):
        expr = f"(datum.value == {i} ? {json.dumps(str(levels[i]))} : {expr})"
    return expr


def bin_continuous(
    values: np.ndarray | Sequence[float],
    n_bins: int = 3,
) -> tuple[list[str], list[str]]:
    """Bin a numeric array into ordered quantile intervals (`[a, b]`, `(b, c]`, `(c, d]`).

    Uses R type-7 quantiles (`_r_quantile_type7`) with equal-width fallback when ties collapse cuts.
    """
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return ([""] * len(arr), [])
    lo, hi = float(np.min(fin)), float(np.max(fin))
    if hi <= lo:
        lbl = f"{lo:.3g}"
        return ([lbl] * len(arr), [lbl])

    nb = max(2, int(n_bins))
    probs = [i / nb for i in range(1, nb)]
    cuts = _r_quantile_type7(fin, probs)
    edges = [lo] + [float(c) for c in cuts] + [hi]
    dedup = [edges[0]]
    for e in edges[1:]:
        if e > dedup[-1] + 1e-12:
            dedup.append(e)
    if len(dedup) < 3:
        dedup = np.linspace(lo, hi, nb + 1).tolist()

    k = len(dedup) - 1
    labels: list[str] = [
        f"{'[' if i == 0 else '('}{dedup[i]:.3g}, {dedup[i + 1]:.3g}]"
        for i in range(k)
    ]
    out: list[str] = []
    for v in arr.tolist():
        if not math.isfinite(v):
            out.append("")
            continue
        b_idx = k - 1
        for i in range(k):
            if v <= dedup[i + 1]:
                b_idx = i
                break
        out.append(labels[b_idx])
    return (out, labels)


def beeswarm_offsets(
    values: np.ndarray | Sequence[float],
    max_jitter: float,
    rng: np.random.Generator | int = 42,
) -> np.ndarray:
    """Density-proportional deterministic horizontal jitter matching Flexplot's beeswarm points."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0 or max_jitter <= 0.0:
        return np.zeros(n, dtype=np.float64)
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(int(rng))
    raw = gen.uniform(-max_jitter, max_jitter, size=n)
    if n < 3 or float(np.ptp(arr)) == 0.0:
        return raw
    try:
        xg, dg, _ = fft_gaussian_kde(arr, n_grid=128)
        peak = float(np.max(dg))
        if peak > 0.0:
            w = np.interp(arr, xg, dg) / peak
            return raw * np.clip(w, 0.15, 1.0)
    except ValueError:
        pass
    return raw


def compute_panel_summary(
    values: np.ndarray | Sequence[float],
    intervals: FlexplotIntervalType = "Quartiles",
    *,
    ci_level: float = 0.95,
) -> tuple[float, float, float]:
    """Return `(center, lo, hi)` for categorical predictor summaries matching Flexplot.

    - `"Quartiles"`: `(median, Q1, Q3)` via R type-7 quantile
    - `"Standard deviations"`: `(mean, mean - sd, mean + sd)`
    - `"Standard errors"`: `(mean, mean - t_crit * se, mean + t_crit * se)` (95% CI by default)
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return (math.nan, math.nan, math.nan)
    if intervals == "Quartiles":
        q1, med, q3 = _r_quantile_type7(arr, [0.25, 0.5, 0.75])
        return (float(med), float(q1), float(q3))
    mu, sd_v = _safe_mean_and_std(arr, ddof=1)
    if n < 2 or not math.isfinite(sd_v):
        return (mu, mu, mu)
    if intervals == "Standard deviations":
        return (mu, mu - sd_v, mu + sd_v)
    se_v = sd_v / math.sqrt(n)
    crit = _t_crit(ci_level, n - 1)
    return (mu, mu - crit * se_v, mu + crit * se_v)


def _default_smoother(
    x: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "loess",
    ci_level: float = 0.95,
    n_grid: int = 80,
    span: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Pure-NumPy 1D smoother (`loess`, `lm`/`regression`, `quadratic`, `cubic`) with pointwise t-CI."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    n = len(x_arr)
    if n < 2:
        return None
    x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
    if x_max <= x_min:
        return None
    m = method.strip().lower()
    if m == "none":
        return None

    x_grid = np.linspace(x_min, x_max, n_grid)
    n_uniq = int(np.unique(x_arr).size)

    if m in ("loess", "smooth", "gam"):
        if n < 4 or n_uniq < 3:
            m = "lm"
        else:
            y_hat, se_hat = _loess_1d_smooth(x_arr, y_arr, x_grid, span=span)
            crit = _t_crit(ci_level, max(1, n - 3))
            return (x_grid, y_hat, y_hat - crit * se_hat, y_hat + crit * se_hat)

    deg = 1
    if m == "quadratic":
        deg = min(2, n_uniq - 1)
    elif m == "cubic":
        deg = min(3, n_uniq - 1)

    x_mid = 0.5 * (x_min + x_max)
    x_half = 0.5 * (x_max - x_min)
    xs = (x_arr - x_mid) / x_half
    xg = (x_grid - x_mid) / x_half
    y_min, y_max = float(y_arr.min()), float(y_arr.max())
    y_mid = 0.5 * (y_min + y_max)
    y_scale = float(np.max(np.abs(y_arr - y_mid)))
    ys = (y_arr - y_mid) / y_scale if (y_scale > 0.0 and math.isfinite(y_scale)) else np.zeros_like(y_arr)

    X = np.vander(xs, N=deg + 1, increasing=True)
    Xg = np.vander(xg, N=deg + 1, increasing=True)
    beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
    y_hat_s = Xg @ beta
    y_hat = y_mid + y_hat_s * y_scale
    if n <= deg + 1:
        return (x_grid, y_hat, y_hat.copy(), y_hat.copy())

    resid = ys - (X @ beta)
    df_resid = max(1, n - (deg + 1))
    s2 = float(np.sum(resid * resid)) / df_resid
    try:
        xtx_inv = np.linalg.pinv(X.T @ X)
        var_pred = np.maximum(0.0, s2 * np.sum((Xg @ xtx_inv) * Xg, axis=1))
        se_hat = np.sqrt(var_pred) * y_scale
    except np.linalg.LinAlgError:
        se_hat = np.zeros_like(y_hat)
    crit = _t_crit(ci_level, df_resid)
    return (x_grid, y_hat, y_hat - crit * se_hat, y_hat + crit * se_hat)


def _method_key(fit_type: str) -> str:
    return {
        "loess": "loess",
        "regression": "lm",
        "lm": "lm",
        "linear": "lm",
        "quadratic": "quadratic",
        "cubic": "cubic",
        "none": "none",
    }.get(fit_type.strip().lower(), "loess")


def _label_override(override: str, default_val: str) -> str:
    return decode_label(override.strip()) if override.strip() else decode_label(default_val)


def _infer_numeric(series: pl.Series, numeric_cols: Mapping[str, bool] | None, col_name: str) -> bool:
    if numeric_cols is not None and col_name in numeric_cols:
        return bool(numeric_cols[col_name])
    return bool(series.dtype.is_numeric())


def _infer_levels(
    series: pl.Series,
    level_orders: Mapping[str, Sequence[str]] | None,
    col_name: str,
) -> tuple[list[str], list[str]]:
    raw_s = [str(v) for v in series.cast(pl.String).to_list()]
    present_set = set(raw_s)
    ordered: list[str] = []
    if level_orders is not None and col_name in level_orders:
        for lv in level_orders[col_name]:
            ls = str(lv)
            if ls in present_set and ls not in ordered:
                ordered.append(ls)
    elif isinstance(series.dtype, pl.Enum):
        for lv in series.dtype.categories.to_list():
            ls = str(lv)
            if ls in present_set and ls not in ordered:
                ordered.append(ls)
    for v in raw_s:
        if v not in ordered:
            ordered.append(v)
    return raw_s, ordered


def _invoke_smoother(
    smoother_fn: SmootherFn | None,
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    ci_level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if smoother_fn is None:
        return _default_smoother(x, y, method=method, ci_level=ci_level)
    try:
        return smoother_fn(x, y, method=method, ci_level=ci_level)
    except TypeError:
        return smoother_fn(x, y, method, ci_level)


def _render_flexplot_core(
    df: pl.DataFrame,
    dependent: str,
    variables: Sequence[str] = (),
    paneled_vars: Sequence[str] = (),
    *,
    display_names: Mapping[str, str] | None = None,
    numeric_cols: Mapping[str, bool] | None = None,
    level_orders: Mapping[str, Sequence[str]] | None = None,
    row_ids: Sequence[int] | None = None,
    selectable: bool = True,
    alpha: float = 0.4,
    jitx: float = 0.1,
    jity: float = 0.0,
    confidence: bool = False,
    ci_level: float = 0.95,
    fit_type: FlexplotFitType = "Loess",
    intervals: FlexplotIntervalType = "Quartiles",
    palette: str | Sequence[str] = "GGplot Default",
    bw: bool = False,
    ghost: bool = True,
    related: bool = False,
    pair_ids: Sequence[Any] | None = None,
    name_x: str = "",
    name_y: str = "",
    name_legend: str = "",
    name_cols: str = "",
    name_rows: str = "",
    n_bins: int = 3,
    width: int = 600,
    height: int = 450,
    seed: int = 42,
    smoother_fn: SmootherFn | None = None,
    override_smooth_curves: Mapping[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[alt.TopLevelMixin, int, int]:
    """Internal core returning `(chart, eff_width, eff_height)`."""
    if df.height == 0:
        raise ValueError("Dataset contains no rows.")

    vars_t = tuple(variables[:2])
    panels_t = tuple(paneled_vars[:2])
    used_cols = list(dict.fromkeys([dependent] + list(vars_t) + list(panels_t)))
    for c in used_cols:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in DataFrame.")

    # Resolve row_ids & optional pair_ids before complete-case filtering
    if row_ids is not None:
        if len(row_ids) != df.height:
            raise ValueError("row_ids must match DataFrame height")
        rid_col_vals = [int(r) for r in row_ids]
    elif "__row_id" in df.columns:
        rid_col_vals = [int(r) for r in df.get_column("__row_id").to_list()]
    elif "_row_id" in df.columns:
        rid_col_vals = [int(r) for r in df.get_column("_row_id").to_list()]
    else:
        rid_col_vals = list(range(df.height))

    work = df.select(used_cols).with_columns(pl.Series("__fg_rid", rid_col_vals, dtype=pl.Int64))
    if pair_ids is not None:
        if len(pair_ids) != df.height:
            raise ValueError("pair_ids must match DataFrame height")
        work = work.with_columns(pl.Series("__fg_pair", [str(p) for p in pair_ids], dtype=pl.String))

    mask = pl.lit(True)
    for c in used_cols:
        expr = pl.col(c).is_not_null()
        if work.schema[c].is_float():
            expr = expr & pl.col(c).is_finite()
        mask = mask & expr
    work = work.filter(mask)
    if work.height == 0:
        raise ValueError("No complete observations available for the selected variables.")

    rids_all = [int(r) for r in work.get_column("__fg_rid").to_list()]
    pair_all = work.get_column("__fg_pair").to_list() if "__fg_pair" in work.columns else None

    def _disp(col: str) -> str:
        if display_names is not None and col in display_names:
            return decode_label(str(display_names[col]))
        return decode_label(col)

    dep_s = work.get_column(dependent)
    dep_is_num = _infer_numeric(dep_s, numeric_cols, dependent)
    dep_disp = _disp(dependent)

    # ── Case 1: Univariate (0 predictors and 0 panels) ───────────────────────
    if not vars_t and not panels_t:
        x_lbl = _label_override(name_x, dep_disp)
        y_lbl = _label_override(name_y, "Count")
        if dep_is_num:
            y_arr = dep_s.cast(pl.Float64, strict=False).to_numpy()
            y_arr = y_arr[np.isfinite(y_arr)]
            if len(y_arr) < 1:
                raise ValueError(f"Variable '{dep_disp}' has no finite observations.")
            edges, _ = histogram_bin_edges(y_arr, bin_width_type="sturges")
            chart = histogram(y_arr, bin_edges=edges, x_label=x_lbl, y_label=y_lbl, width=width, height=height)
            return chart, width, height
        str_vals, cats = _infer_levels(dep_s, level_orders, dependent)
        counts = {c: 0 for c in cats}
        for sv in str_vals:
            counts[sv] = counts.get(sv, 0) + 1
        chart = frequency_bar(
            cats,
            [float(counts[c]) for c in cats],
            category_order=cats,
            category_label=x_lbl,
            y_label=y_lbl,
            width=width,
            height=height,
        )
        return chart, width, height

    # Prepare panel columns (up to 2: col_panel, row_panel)
    col_var = panels_t[0] if len(panels_t) >= 1 else ""
    row_var = panels_t[1] if len(panels_t) >= 2 else ""
    col_title = _label_override(name_cols, _disp(col_var) if col_var else "")
    row_title = _label_override(name_rows, _disp(row_var) if row_var else "")

    def _extract_binned_or_cat(col_name: str) -> tuple[list[str], list[str]]:
        s = work.get_column(col_name)
        if _infer_numeric(s, numeric_cols, col_name):
            return bin_continuous(s.cast(pl.Float64, strict=False).to_numpy(), n_bins=n_bins)
        return _infer_levels(s, level_orders, col_name)

    col_vals, col_levels = (
        _extract_binned_or_cat(col_var) if col_var else (["__all__"] * work.height, ["__all__"])
    )
    row_vals, row_levels = (
        _extract_binned_or_cat(row_var) if row_var else (["__all__"] * work.height, ["__all__"])
    )
    is_paneled = bool(col_var or row_var)
    multi_panel = len(col_levels) > 1 or len(row_levels) > 1

    # ── Case 2: 0 predictors + paneledVars -> paneled univariate ─────────────
    if not vars_t and is_paneled:
        x_lbl = _label_override(name_x, dep_disp)
        y_lbl = _label_override(name_y, "Count")
        cell_w = max(180, min(320, int(width // max(1, len(col_levels)))))
        cell_h = max(160, min(280, int(height // max(1, len(row_levels)))))

        if dep_is_num:
            all_y = dep_s.cast(pl.Float64, strict=False).to_numpy()
            edges, _ = histogram_bin_edges(all_y, bin_width_type="sturges")
            x_dom = [float(edges[0]), float(edges[-1])]
            vrows: list[alt.TopLevelMixin] = []
            for rl in row_levels:
                hcells: list[alt.Chart] = []
                for cl in col_levels:
                    idx_p = [i for i in range(work.height) if col_vals[i] == cl and row_vals[i] == rl]
                    title_parts = []
                    if col_var:
                        title_parts.append(f"{col_title}: {cl}")
                    if row_var:
                        title_parts.append(f"{row_title}: {rl}")
                    sub_y = all_y[idx_p]
                    cnts, _ = np.histogram(sub_y, bins=edges) if len(sub_y) > 0 else (np.zeros(len(edges) - 1), edges)
                    hdf = pl.DataFrame(
                        {"b0": edges[:-1].tolist(), "b1": edges[1:].tolist(), "count": [int(c) for c in cnts.tolist()]}
                    )
                    p = (
                        alt.Chart(hdf)
                        .mark_bar(opacity=0.82, clip=True)
                        .encode(
                            x=alt.X("b0:Q", bin=alt.Bin(binned=True), title=x_lbl, scale=alt.Scale(domain=x_dom)),
                            x2="b1:Q",
                            y=alt.Y("count:Q", title=y_lbl),
                        )
                        .properties(width=cell_w, height=cell_h)
                    )
                    if title_parts:
                        p = p.properties(title=" | ".join(title_parts))
                    hcells.append(p)
                vrows.append(alt.hconcat(*hcells, spacing=10) if len(hcells) > 1 else hcells[0])
            chart: alt.TopLevelMixin = alt.vconcat(*vrows, spacing=10) if len(vrows) > 1 else vrows[0]
            if multi_panel:
                chart = chart.resolve_scale(x="shared", y="shared")
            return chart, cell_w * len(col_levels) + 60, cell_h * len(row_levels) + 60

        all_s, cats = _infer_levels(dep_s, level_orders, dependent)
        vrows_c: list[alt.TopLevelMixin] = []
        for rl in row_levels:
            hcells_c: list[alt.Chart] = []
            for cl in col_levels:
                idx_p = [i for i in range(work.height) if col_vals[i] == cl and row_vals[i] == rl]
                title_parts = []
                if col_var:
                    title_parts.append(f"{col_title}: {cl}")
                if row_var:
                    title_parts.append(f"{row_title}: {rl}")
                cnt_map = {c: 0 for c in cats}
                for i in idx_p:
                    cnt_map[all_s[i]] = cnt_map.get(all_s[i], 0) + 1
                cdf = pl.DataFrame({"cat": cats, "count": [cnt_map[c] for c in cats]})
                p = (
                    alt.Chart(cdf)
                    .mark_bar(opacity=0.85, clip=True)
                    .encode(x=alt.X("cat:N", title=x_lbl, sort=cats), y=alt.Y("count:Q", title=y_lbl))
                    .properties(width=cell_w, height=cell_h)
                )
                if title_parts:
                    p = p.properties(title=" | ".join(title_parts))
                hcells_c.append(p)
            vrows_c.append(alt.hconcat(*hcells_c, spacing=10) if len(hcells_c) > 1 else hcells_c[0])
        chart = alt.vconcat(*vrows_c, spacing=10) if len(vrows_c) > 1 else vrows_c[0]
        if multi_panel:
            chart = chart.resolve_scale(y="shared")
        return chart, cell_w * len(col_levels) + 60, cell_h * len(row_levels) + 60

    # Predictors (1 or 2)
    x_var = vars_t[0]
    x_s = work.get_column(x_var)
    x_is_num = _infer_numeric(x_s, numeric_cols, x_var)
    x_label = _label_override(name_x, _disp(x_var))
    y_label = _label_override(name_y, dep_disp)

    grp_var = vars_t[1] if len(vars_t) >= 2 else ""
    grp_label = _label_override(name_legend, _disp(grp_var) if grp_var else "")
    if grp_var:
        grp_vals, grp_levels = _extract_binned_or_cat(grp_var)
    else:
        grp_vals, grp_levels = (["__all__"] * work.height, ["__all__"])
    has_grp = bool(grp_var)

    # ── Case 3: Categorical DV + Predictors (Association Plot) ───────────────
    if not dep_is_num:
        y_str, dep_levels = _infer_levels(dep_s, level_orders, dependent)
        if x_is_num:
            x_cat_vals, x_cat_levels = bin_continuous(x_s.cast(pl.Float64, strict=False).to_numpy(), n_bins=n_bins)
        else:
            x_cat_vals, x_cat_levels = _extract_binned_or_cat(x_var)

        c_scale = discrete_color_scale(dep_levels, palette, grayscale=bw)
        cell_w = max(220, min(460, int(width // max(1, len(col_levels)))))
        cell_h = max(200, min(360, int(height // max(1, len(row_levels)))))

        vrows_cat: list[alt.TopLevelMixin] = []
        for rl in row_levels:
            hcells_cat: list[alt.Chart] = []
            for cl in col_levels:
                idx_p = [i for i in range(work.height) if col_vals[i] == cl and row_vals[i] == rl]
                rows_bar: list[dict[str, Any]] = []
                for xv in x_cat_levels:
                    sub_idx = [i for i in idx_p if x_cat_vals[i] == xv]
                    tot = max(1, len(sub_idx))
                    for dv_lvl in dep_levels:
                        cnt = sum(1 for i in sub_idx if y_str[i] == dv_lvl)
                        rows_bar.append({"x": xv, "y_lvl": dv_lvl, "prop": cnt / tot, "count": cnt})
                bdf = pl.DataFrame(rows_bar)
                title_parts = []
                if col_var:
                    title_parts.append(f"{col_title}: {cl}")
                if row_var:
                    title_parts.append(f"{row_title}: {rl}")
                p = (
                    alt.Chart(bdf)
                    .mark_bar(opacity=0.88, clip=True)
                    .encode(
                        x=alt.X("x:N", title=x_label, sort=x_cat_levels),
                        xOffset=alt.XOffset("y_lvl:N", sort=dep_levels),
                        y=alt.Y("prop:Q", title=f"Proportion ({y_label})", scale=alt.Scale(domain=[0.0, 1.0])),
                        color=alt.Color(
                            "y_lvl:N",
                            title=y_label,
                            sort=dep_levels,
                            scale=c_scale,
                            legend=alt.Legend(title=y_label),
                        ),
                        tooltip=[
                            alt.Tooltip("x:N", title=x_label),
                            alt.Tooltip("y_lvl:N", title=y_label),
                            alt.Tooltip("count:Q", title="Count"),
                            alt.Tooltip("prop:Q", format=".3f", title="Proportion"),
                        ],
                    )
                    .properties(width=cell_w, height=cell_h)
                )
                if title_parts:
                    p = p.properties(title=" | ".join(title_parts))
                hcells_cat.append(p)
            vrows_cat.append(alt.hconcat(*hcells_cat, spacing=10) if len(hcells_cat) > 1 else hcells_cat[0])
        chart = alt.vconcat(*vrows_cat, spacing=10) if len(vrows_cat) > 1 else vrows_cat[0]
        if multi_panel:
            chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
        return chart, cell_w * len(col_levels) + 80, cell_h * len(row_levels) + 60

    # ── Case 4: Continuous DV + Predictors (+ Optional Panels) ───────────────
    y_all = dep_s.cast(pl.Float64, strict=False).to_numpy()
    y_min, y_max = float(np.min(y_all)), float(np.max(y_all))
    y_span = y_max - y_min if y_max > y_min else 1.0
    y_dom = [y_min - 0.08 * y_span, y_max + 0.08 * y_span]
    y_scale = alt.Scale(domain=y_dom, zero=False)
    rng = np.random.default_rng(seed)

    color_scale = discrete_color_scale(grp_levels, palette, grayscale=bw) if has_grp else None
    single_color = resolve_discrete_palette(palette, 1, grayscale=bw)[0] if bw else "#333333"
    method_key = _method_key(fit_type)
    eff_selectable = bool(selectable and not multi_panel)

    cell_w = width if not is_paneled else max(220, min(360, int(width // max(1, len(col_levels)))))
    cell_h = height if not is_paneled else max(200, min(320, int(height // max(1, len(row_levels)))))

    panel_coords = [(rl, cl) for rl in row_levels for cl in col_levels]
    ref_panel = panel_coords[len(panel_coords) // 2]

    # ── Subcase 4A: Categorical Primary X Predictor (Beeswarm + Intervals) ───
    if not x_is_num:
        x_vals, x_levels = _extract_binned_or_cat(x_var)
        tick_vals = list(range(len(x_levels)))
        x_axis = alt.Axis(values=tick_vals, labelExpr=build_label_expr(x_levels), grid=False, title=x_label)
        x_scale = alt.Scale(domain=[-0.5, len(x_levels) - 0.5])

        ref_summary_rows: list[dict[str, Any]] = []
        if ghost and multi_panel:
            r_rl, r_cl = ref_panel
            ref_idx = [i for i in range(work.height) if row_vals[i] == r_rl and col_vals[i] == r_cl]
            for gl in grp_levels:
                for xi, xl in enumerate(x_levels):
                    sub_y = np.array(
                        [y_all[i] for i in ref_idx if x_vals[i] == xl and grp_vals[i] == gl],
                        dtype=np.float64,
                    )
                    if len(sub_y) > 0:
                        c_v, _, _ = compute_panel_summary(sub_y, intervals, ci_level=ci_level)
                        ref_summary_rows.append({"x_pos": float(xi), "center": c_v, "grp": gl})

        vrows_b: list[alt.TopLevelMixin] = []
        for rl in row_levels:
            hcells_b: list[alt.LayerChart] = []
            for cl in col_levels:
                idx_p = [i for i in range(work.height) if row_vals[i] == rl and col_vals[i] == cl]
                pt_rows: list[dict[str, Any]] = []
                sum_rows: list[dict[str, Any]] = []
                rel_rows: list[dict[str, Any]] = []
                n_g = max(1, len(grp_levels))

                for g_i, gl in enumerate(grp_levels):
                    dodge = (g_i - 0.5 * (n_g - 1)) * (0.24 / max(1.0, n_g - 0.5)) if has_grp else 0.0
                    for xi, xl in enumerate(x_levels):
                        cell_i = [i for i in idx_p if x_vals[i] == xl and grp_vals[i] == gl]
                        if not cell_i:
                            continue
                        gv = y_all[cell_i]
                        max_j = min(0.28 / max(1, n_g), jitx)
                        j_x = beeswarm_offsets(gv, max_j, rng)
                        j_y = (
                            rng.uniform(-jity * 0.1 * y_span, jity * 0.1 * y_span, size=len(cell_i))
                            if jity > 0.0
                            else np.zeros(len(cell_i))
                        )
                        for loc_k, row_k in enumerate(cell_i):
                            px_val = float(xi) + dodge + float(j_x[loc_k])
                            py_val = float(y_all[row_k] + j_y[loc_k])
                            row_d: dict[str, Any] = {
                                "x_pos": px_val,
                                "x_lbl": xl,
                                "y": py_val,
                                "raw_y": float(y_all[row_k]),
                                "grp": gl,
                            }
                            if eff_selectable:
                                row_d["_row_id"] = int(rids_all[row_k])
                            pt_rows.append(row_d)
                            if related:
                                pid = str(pair_all[row_k]) if pair_all is not None else f"{gl}::{loc_k}"
                                rel_rows.append(
                                    {
                                        "x_pos": px_val,
                                        "x_idx": xi,
                                        "y": py_val,
                                        "pair": pid,
                                        "grp": gl,
                                    }
                                )
                        c_v, lo_v, hi_v = compute_panel_summary(gv, intervals, ci_level=ci_level)
                        sum_rows.append(
                            {
                                "x_pos": float(xi) + dodge,
                                "x_idx": xi,
                                "x_lbl": xl,
                                "center": c_v,
                                "lo": lo_v,
                                "hi": hi_v,
                                "grp": gl,
                            }
                        )

                layers_p: list[alt.Chart] = []

                # Related-pairs subject trajectory lines
                if related and rel_rows and len(x_levels) > 1:
                    rel_df = pl.DataFrame(rel_rows)
                    rel_enc: dict[str, Any] = {
                        "x": alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                        "y": alt.Y("y:Q", scale=y_scale, title=y_label),
                        "detail": alt.Detail("pair:N"),
                        "order": alt.Order("x_idx:Q"),
                    }
                    if has_grp and color_scale is not None:
                        rel_enc["color"] = alt.Color(
                            "grp:N",
                            title=grp_label,
                            sort=grp_levels,
                            scale=color_scale,
                            legend=alt.Legend(title=grp_label),
                        )
                    else:
                        rel_enc["color"] = alt.value(single_color)
                    layers_p.append(
                        alt.Chart(rel_df).mark_line(opacity=0.28, strokeWidth=1.0, clip=True).encode(**rel_enc)
                    )

                # Ghost reference line from middle panel
                if ghost and multi_panel and (rl, cl) != ref_panel and ref_summary_rows:
                    gdf = pl.DataFrame(ref_summary_rows)
                    layers_p.append(
                        alt.Chart(gdf)
                        .mark_line(color="#C30000", opacity=0.35, strokeDash=[5, 4], strokeWidth=1.8, clip=True)
                        .encode(
                            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                            y=alt.Y("center:Q", scale=y_scale, title=y_label),
                            detail=alt.Detail("grp:N"),
                        )
                    )

                if pt_rows:
                    pdf = pl.DataFrame(pt_rows)
                    pt_tt: list[alt.Tooltip] = [
                        alt.Tooltip("x_lbl:N", title=x_label),
                        alt.Tooltip("raw_y:Q", format=".3f", title=y_label),
                    ]
                    if eff_selectable:
                        pt_tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
                    pt_enc: dict[str, Any] = {
                        "x": alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                        "y": alt.Y("y:Q", scale=y_scale, title=y_label),
                        "tooltip": pt_tt,
                    }
                    if has_grp and color_scale is not None:
                        pt_enc["color"] = alt.Color(
                            "grp:N",
                            title=grp_label,
                            sort=grp_levels,
                            scale=color_scale,
                            legend=alt.Legend(title=grp_label),
                        )
                        pt_tt.insert(2 if eff_selectable else 1, alt.Tooltip("grp:N", title=grp_label))
                    else:
                        pt_enc["color"] = alt.value(single_color)

                    if eff_selectable:
                        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                        pt_enc["opacity"] = (
                            alt.when(sel)
                            .then(alt.value(max(0.1, alpha)))
                            .otherwise(alt.value(max(0.05, alpha * 0.25)))
                        )
                        layers_p.append(alt.Chart(pdf).mark_circle(size=40, clip=True).encode(**pt_enc).add_params(sel))
                    else:
                        layers_p.append(
                            alt.Chart(pdf).mark_circle(size=34, opacity=max(0.1, alpha), clip=True).encode(**pt_enc)
                        )

                if sum_rows:
                    sdf = pl.DataFrame(sum_rows)
                    s_col: Any = (
                        alt.Color(
                            "grp:N",
                            title=grp_label,
                            sort=grp_levels,
                            scale=color_scale,
                            legend=alt.Legend(title=grp_label),
                        )
                        if (has_grp and color_scale is not None)
                        else alt.value("#B22222" if not bw else "#111111")
                    )
                    if len(x_levels) > 1:
                        layers_p.append(
                            alt.Chart(sdf)
                            .mark_line(strokeWidth=1.8, opacity=0.85, clip=True)
                            .encode(
                                x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                                y=alt.Y("center:Q", scale=y_scale, title=y_label),
                                color=s_col,
                                order=alt.Order("x_idx:Q"),
                            )
                        )
                    layers_p.append(
                        alt.Chart(sdf)
                        .mark_rule(strokeWidth=2.2, clip=True)
                        .encode(
                            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                            y=alt.Y("lo:Q", scale=y_scale, title=y_label),
                            y2="hi:Q",
                            color=s_col,
                        )
                    )
                    layers_p.append(
                        alt.Chart(sdf)
                        .mark_point(filled=True, size=90, clip=True)
                        .encode(
                            x=alt.X("x_pos:Q", axis=x_axis, scale=x_scale, title=x_label),
                            y=alt.Y("center:Q", scale=y_scale, title=y_label),
                            color=s_col,
                            tooltip=[
                                alt.Tooltip("x_lbl:N", title=x_label),
                                alt.Tooltip("center:Q", format=".3f", title="Center"),
                                alt.Tooltip("lo:Q", format=".3f", title="Lower"),
                                alt.Tooltip("hi:Q", format=".3f", title="Upper"),
                            ],
                        )
                    )

                title_parts = []
                if col_var:
                    title_parts.append(f"{col_title}: {cl}")
                if row_var:
                    title_parts.append(f"{row_title}: {rl}")
                if not layers_p:
                    layers_p.append(alt.Chart(pl.DataFrame({"t": ["No data"]})).mark_text().encode(text="t:N"))
                panel_ch = alt.layer(*layers_p).properties(width=cell_w, height=cell_h)
                if title_parts:
                    panel_ch = panel_ch.properties(title=" | ".join(title_parts))
                hcells_b.append(panel_ch)
            vrows_b.append(alt.hconcat(*hcells_b, spacing=12) if len(hcells_b) > 1 else hcells_b[0])

        chart = alt.vconcat(*vrows_b, spacing=12) if len(vrows_b) > 1 else vrows_b[0]
        if has_grp:
            chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
        return chart, cell_w * len(col_levels) + 80, cell_h * len(row_levels) + 60

    # ── Subcase 4B: Continuous Primary X Predictor (Scatter + Smoother + Ghost) ─
    x_all = x_s.cast(pl.Float64, strict=False).to_numpy()
    x_min, x_max = float(np.min(x_all)), float(np.max(x_all))
    x_span = x_max - x_min if x_max > x_min else 1.0
    x_dom = [x_min - 0.05 * x_span, x_max + 0.05 * x_span]
    x_scale_q = alt.Scale(domain=x_dom, zero=False)

    smooth_by_panel: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if override_smooth_curves is not None:
        for rl, cl in panel_coords:
            s_rows: list[dict[str, Any]] = []
            for gl in grp_levels:
                curve = override_smooth_curves.get((rl, cl, gl))
                if curve is None:
                    continue
                xg, yh = curve
                for xv, yv in zip(np.asarray(xg).tolist(), np.asarray(yh).tolist()):
                    if math.isfinite(xv) and math.isfinite(yv):
                        s_rows.append({"x": float(xv), "y": float(yv), "lo": float(yv), "hi": float(yv), "grp": gl})
            smooth_by_panel[(rl, cl)] = s_rows
    elif method_key != "none":
        for rl, cl in panel_coords:
            idx_p = [i for i in range(work.height) if row_vals[i] == rl and col_vals[i] == cl]
            s_rows = []
            for gl in grp_levels:
                g_i = [i for i in idx_p if grp_vals[i] == gl]
                if len(g_i) < 2:
                    continue
                fit = _invoke_smoother(smoother_fn, x_all[g_i], y_all[g_i], method_key, ci_level)
                if fit is None:
                    continue
                xg, yh, clo, chi = fit
                for xv, yv, lv, hv in zip(
                    np.asarray(xg).tolist(),
                    np.asarray(yh).tolist(),
                    np.asarray(clo).tolist(),
                    np.asarray(chi).tolist(),
                ):
                    if math.isfinite(xv) and math.isfinite(yv) and math.isfinite(lv) and math.isfinite(hv):
                        s_rows.append({"x": float(xv), "y": float(yv), "lo": float(lv), "hi": float(hv), "grp": gl})
            smooth_by_panel[(rl, cl)] = s_rows

    ref_ghost_rows = (
        smooth_by_panel.get(ref_panel, [])
        if (ghost and multi_panel and (method_key != "none" or override_smooth_curves is not None))
        else []
    )

    vrows_s: list[alt.TopLevelMixin] = []
    for rl in row_levels:
        hcells_s: list[alt.LayerChart] = []
        for cl in col_levels:
            idx_p = [i for i in range(work.height) if row_vals[i] == rl and col_vals[i] == cl]
            layers_q: list[alt.Chart] = []

            if ref_ghost_rows and (rl, cl) != ref_panel:
                gdf = pl.DataFrame(ref_ghost_rows)
                layers_q.append(
                    alt.Chart(gdf)
                    .mark_line(color="#C30000", opacity=0.35, strokeDash=[5, 4], strokeWidth=1.8, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=x_label, scale=x_scale_q),
                        y=alt.Y("y:Q", title=y_label, scale=y_scale),
                        detail=alt.Detail("grp:N"),
                    )
                )

            if idx_p:
                jx = (
                    rng.uniform(-jitx * 0.08 * x_span, jitx * 0.08 * x_span, size=len(idx_p))
                    if jitx > 0.0
                    else np.zeros(len(idx_p))
                )
                jy = (
                    rng.uniform(-jity * 0.08 * y_span, jity * 0.08 * y_span, size=len(idx_p))
                    if jity > 0.0
                    else np.zeros(len(idx_p))
                )
                p_rows: list[dict[str, Any]] = []
                for loc_k, row_k in enumerate(idx_p):
                    r_p: dict[str, Any] = {
                        "x": float(x_all[row_k] + jx[loc_k]),
                        "y": float(y_all[row_k] + jy[loc_k]),
                        "raw_x": float(x_all[row_k]),
                        "raw_y": float(y_all[row_k]),
                        "grp": grp_vals[row_k],
                    }
                    if eff_selectable:
                        r_p["_row_id"] = int(rids_all[row_k])
                    p_rows.append(r_p)
                pdf = pl.DataFrame(p_rows)
                p_tt: list[alt.Tooltip] = [
                    alt.Tooltip("raw_x:Q", format=".3f", title=x_label),
                    alt.Tooltip("raw_y:Q", format=".3f", title=y_label),
                ]
                if eff_selectable:
                    p_tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
                p_enc: dict[str, Any] = {
                    "x": alt.X("x:Q", title=x_label, scale=x_scale_q),
                    "y": alt.Y("y:Q", title=y_label, scale=y_scale),
                    "tooltip": p_tt,
                }
                if has_grp and color_scale is not None:
                    p_enc["color"] = alt.Color(
                        "grp:N",
                        title=grp_label,
                        sort=grp_levels,
                        scale=color_scale,
                        legend=alt.Legend(title=grp_label),
                    )
                    p_enc["shape"] = alt.Shape(
                        "grp:N",
                        title=grp_label,
                        sort=grp_levels,
                        legend=alt.Legend(title=grp_label),
                    )
                    p_tt.append(alt.Tooltip("grp:N", title=grp_label))
                else:
                    p_enc["color"] = alt.value(single_color)

                if eff_selectable:
                    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                    p_enc["opacity"] = (
                        alt.when(sel)
                        .then(alt.value(max(0.1, alpha)))
                        .otherwise(alt.value(max(0.05, alpha * 0.25)))
                    )
                    layers_q.append(
                        alt.Chart(pdf).mark_point(filled=True, size=46, clip=True).encode(**p_enc).add_params(sel)
                    )
                else:
                    layers_q.append(
                        alt.Chart(pdf)
                        .mark_point(filled=True, size=38, opacity=max(0.1, alpha), clip=True)
                        .encode(**p_enc)
                    )

            s_rows = smooth_by_panel.get((rl, cl), [])
            if s_rows:
                sdf = pl.DataFrame(s_rows)
                if confidence and override_smooth_curves is None:
                    r_enc: dict[str, Any] = {
                        "x": alt.X("x:Q", title=x_label, scale=x_scale_q),
                        "y": alt.Y("lo:Q", title=y_label, scale=y_scale),
                        "y2": "hi:Q",
                    }
                    if has_grp and color_scale is not None:
                        r_enc["color"] = alt.Color(
                            "grp:N",
                            title=grp_label,
                            sort=grp_levels,
                            scale=color_scale,
                            legend=alt.Legend(title=grp_label),
                        )
                    else:
                        r_enc["color"] = alt.value("#444444")
                    layers_q.append(alt.Chart(sdf).mark_area(opacity=0.2, clip=True).encode(**r_enc))

                l_enc: dict[str, Any] = {
                    "x": alt.X("x:Q", title=x_label, scale=x_scale_q),
                    "y": alt.Y("y:Q", title=y_label, scale=y_scale),
                }
                if has_grp and color_scale is not None:
                    l_enc["color"] = alt.Color(
                        "grp:N",
                        title=grp_label,
                        sort=grp_levels,
                        scale=color_scale,
                        legend=alt.Legend(title=grp_label),
                    )
                else:
                    l_enc["color"] = alt.value("#1F5A9C" if not bw else "#111111")
                layers_q.append(alt.Chart(sdf).mark_line(strokeWidth=2.2, clip=True).encode(**l_enc))

            title_parts = []
            if col_var:
                title_parts.append(f"{col_title}: {cl}")
            if row_var:
                title_parts.append(f"{row_title}: {rl}")
            if not layers_q:
                layers_q.append(alt.Chart(pl.DataFrame({"t": ["No data"]})).mark_text().encode(text="t:N"))
            panel_ch = alt.layer(*layers_q).properties(width=cell_w, height=cell_h)
            if title_parts:
                panel_ch = panel_ch.properties(title=" | ".join(title_parts))
            hcells_s.append(panel_ch)
        vrows_s.append(alt.hconcat(*hcells_s, spacing=12) if len(hcells_s) > 1 else hcells_s[0])

    chart = alt.vconcat(*vrows_s, spacing=12) if len(vrows_s) > 1 else vrows_s[0]
    if has_grp:
        chart = chart.resolve_scale(color="shared", shape="shared").resolve_legend(color="shared", shape="shared")
    return chart, cell_w * len(col_levels) + 80, cell_h * len(row_levels) + 60


def build_flexplot_chart(
    df: pl.DataFrame,
    dependent: str,
    variables: Sequence[str] = (),
    paneled_vars: Sequence[str] = (),
    *,
    display_names: Mapping[str, str] | None = None,
    numeric_cols: Mapping[str, bool] | None = None,
    level_orders: Mapping[str, Sequence[str]] | None = None,
    row_ids: Sequence[int] | None = None,
    selectable: bool = True,
    alpha: float = 0.4,
    jitx: float = 0.1,
    jity: float = 0.0,
    confidence: bool = False,
    ci_level: float = 0.95,
    fit_type: FlexplotFitType = "Loess",
    intervals: FlexplotIntervalType = "Quartiles",
    palette: str | Sequence[str] = "GGplot Default",
    bw: bool = False,
    ghost: bool = True,
    related: bool = False,
    pair_ids: Sequence[Any] | None = None,
    name_x: str = "",
    name_y: str = "",
    name_legend: str = "",
    name_cols: str = "",
    name_rows: str = "",
    n_bins: int = 3,
    width: int = 600,
    height: int = 450,
    seed: int = 42,
    smoother_fn: SmootherFn | None = None,
    override_smooth_curves: Mapping[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> alt.TopLevelMixin:
    """Build a theme-free Vega-Lite v6 Flexplot covering 0/1/2 predictors and 0/1/2 panel variables.

    Accepts an optional `smoother_fn(x, y, method=..., ci_level=...) -> (xg, yhat, lo, hi) | None`
    callback so callers can inject `jasp_stats.fit_smoother_1d` without coupling `jasp-graphs` to
    `jasp-stats`. Falls back to built-in pure-NumPy LOESS / polynomial regression when omitted.
    """
    chart, _, _ = _render_flexplot_core(
        df,
        dependent,
        variables,
        paneled_vars,
        display_names=display_names,
        numeric_cols=numeric_cols,
        level_orders=level_orders,
        row_ids=row_ids,
        selectable=selectable,
        alpha=alpha,
        jitx=jitx,
        jity=jity,
        confidence=confidence,
        ci_level=ci_level,
        fit_type=fit_type,
        intervals=intervals,
        palette=palette,
        bw=bw,
        ghost=ghost,
        related=related,
        pair_ids=pair_ids,
        name_x=name_x,
        name_y=name_y,
        name_legend=name_legend,
        name_cols=name_cols,
        name_rows=name_rows,
        n_bins=n_bins,
        width=width,
        height=height,
        seed=seed,
        smoother_fn=smoother_fn,
        override_smooth_curves=override_smooth_curves,
    )
    return chart


def render_flexplot(
    df: pl.DataFrame,
    dependent: str,
    variables: Sequence[str] = (),
    paneled_vars: Sequence[str] = (),
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper around `build_flexplot_chart` returning `{"chart", "width", "height"}` or `{"error"}`."""
    try:
        chart, eff_w, eff_h = _render_flexplot_core(df, dependent, variables, paneled_vars, **kwargs)
        return {"chart": chart, "width": eff_w, "height": eff_h}
    except ValueError as exc:
        return {"error": str(exc)}


__all__ = [
    "FlexplotFitType",
    "FlexplotIntervalType",
    "SmootherFn",
    "beeswarm_offsets",
    "bin_continuous",
    "build_flexplot_chart",
    "build_label_expr",
    "compute_panel_summary",
    "render_flexplot",
]
