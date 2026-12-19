"""Diagnostic, model-evaluation, and summary plots (`histogram`, `heatmap`, `scree_plot`, `residuals_plot`, `roc_curve`, `forest_plot`, `trace_plot`)."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl

from ._labels import decode_label
from .descriptives import _gaussian_kde


def histogram(
    values: Sequence[float] | np.ndarray,
    *,
    bins: int | str = "auto",
    bin_edges: Sequence[float] | np.ndarray | None = None,
    density: bool = False,
    show_density_curve: bool = False,
    show_rug: bool = False,
    x_label: str = "Value",
    y_label: str | None = None,
    width: int = 440,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Build a pre-binned theme-free histogram with optional Gaussian KDE overlay."""
    x_label = decode_label(x_label)
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        raise ValueError("histogram requires at least one finite value")

    use_density = bool(density or show_density_curve)
    if bin_edges is not None:
        edges = np.asarray(bin_edges, dtype=np.float64)
        counts, edges = np.histogram(arr, bins=edges, density=use_density)
    else:
        counts, edges = np.histogram(arr, bins=bins, density=use_density)
        # Guard degenerate single-value arrays where np.histogram returns width-1 bin
        if len(edges) == 2 and edges[0] == edges[1]:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5], dtype=np.float64)
            counts, edges = np.histogram(arr, bins=edges, density=use_density)

    y_title = decode_label(y_label) if y_label is not None else ("Density" if use_density else "Counts")
    hist_df = pl.DataFrame(
        {
            "bin_start": edges[:-1].tolist(),
            "bin_end": edges[1:].tolist(),
            "y": counts.astype(float).tolist(),
        }
    )

    bars = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.82, strokeWidth=0.6)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=x_label),
            x2="bin_end:Q",
            y=alt.Y("y:Q", title=y_title),
            tooltip=[
                alt.Tooltip("bin_start:Q", format=".3f", title="Bin Start"),
                alt.Tooltip("bin_end:Q", format=".3f", title="Bin End"),
                alt.Tooltip("y:Q", format=".4f" if use_density else "d", title=y_title),
            ],
        )
    )
    layers: list[alt.Chart] = [bars]
    if show_density_curve and len(arr) >= 2:
        grid = np.linspace(float(edges[0]), float(edges[-1]), 160)
        kde_y = _gaussian_kde(arr, grid)
        kde_df = pl.DataFrame({"x": grid.tolist(), "y": kde_y.tolist()})
        layers.append(
            alt.Chart(kde_df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_label),
                y=alt.Y("y:Q", title=y_title),
                tooltip=[
                    alt.Tooltip("x:Q", format=".3f", title=x_label),
                    alt.Tooltip("y:Q", format=".4f", title=y_title),
                ],
            )
        )
    if show_rug:
        xr = np.quantile(arr, np.linspace(0.0, 1.0, 2000)) if len(arr) > 2000 else arr
        rug_df = pl.DataFrame({"x": xr.tolist(), "y": [0.0] * len(xr)})
        layers.append(
            alt.Chart(rug_df)
            .mark_tick(orient="vertical", thickness=1.0, size=8, opacity=0.55)
            .encode(x="x:Q", y="y:Q")
        )
    if len(layers) == 1:
        return bars.properties(width=width, height=height)
    return alt.layer(*layers).properties(width=width, height=height)


def heatmap(
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    values: Sequence[Sequence[float]] | Sequence[float] | np.ndarray,
    *,
    value_label: str = "Value",
    x_label: str = "",
    y_label: str = "",
    annotate: bool = True,
    value_format: str = ".2f",
    color_scheme: str = "redblue",
    domain_mid: float | None = 0.0,
    domain: tuple[float, float] | None = None,
    log_scale: bool = False,
    auto_text_color: bool = True,
    font_size: int = 11,
    width: int = 440,
    height: int = 360,
) -> alt.Chart | alt.LayerChart:
    """Build a theme-free matrix heatmap for correlations, contingency cells, loadings, or BF robustness grids."""
    r_labels = [decode_label(str(r)) for r in row_labels]
    c_labels = [decode_label(str(c)) for c in col_labels]
    nr, nc = len(r_labels), len(c_labels)
    if nr == 0 or nc == 0:
        raise ValueError("heatmap requires non-empty row_labels and col_labels")

    mat = np.asarray(values, dtype=np.float64)
    if mat.ndim == 1:
        if len(mat) != nr * nc:
            raise ValueError(f"1D values length {len(mat)} != {nr} * {nc}")
        mat = mat.reshape((nr, nc))
    elif mat.shape != (nr, nc):
        raise ValueError(f"values shape {mat.shape} != ({nr}, {nc})")

    value_label = decode_label(value_label)
    x_label = decode_label(x_label)
    y_label = decode_label(y_label)

    # Optional log10 transform for color mapping (e.g. BF10 robustness heatmaps centered at BF = 1 -> log10 = 0)
    if log_scale:
        plot_mat = np.where(np.isfinite(mat) & (mat > 0.0), np.log10(np.maximum(mat, 1e-300)), np.nan)
    else:
        plot_mat = mat

    finite_plot = plot_mat[np.isfinite(plot_mat)]
    if domain is not None:
        d_lo, d_hi = float(domain[0]), float(domain[1])
        if log_scale and d_lo > 0.0 and d_hi > 0.0:
            d_lo, d_hi = math.log10(d_lo), math.log10(d_hi)
    elif finite_plot.size > 0:
        d_lo, d_hi = float(finite_plot.min()), float(finite_plot.max())
    else:
        d_lo, d_hi = 0.0, 1.0

    scale_kw: dict[str, object] = {"scheme": color_scheme}
    eff_mid: float | None = None
    if domain is not None:
        scale_kw["domain"] = [d_lo, d_hi]
        if domain_mid is not None:
            mid_val = math.log10(domain_mid) if (log_scale and domain_mid > 0.0) else float(domain_mid)
            if d_lo < mid_val < d_hi:
                scale_kw["domainMid"] = mid_val
                eff_mid = mid_val
    elif domain_mid is not None:
        mid_val = 0.0 if log_scale else float(domain_mid)
        if finite_plot.size > 0 and d_lo < mid_val < d_hi:
            scale_kw["domainMid"] = mid_val
            eff_mid = mid_val

    def _tile_text_color(pv: float) -> str:
        # Contrast-safe text: white over saturated extremes of diverging scales or dark half of sequential scales.
        span = d_hi - d_lo
        if span <= 0.0:
            return "#0f172a"
        if eff_mid is not None:
            half = max(abs(d_hi - eff_mid), abs(eff_mid - d_lo), 1e-12)
            return "#ffffff" if abs(pv - eff_mid) / half >= 0.58 else "#0f172a"
        rel = (pv - d_lo) / span
        return "#ffffff" if rel >= 0.62 else "#0f172a"

    rows: list[dict[str, object]] = []
    for ri, r_lbl in enumerate(r_labels):
        for ci, c_lbl in enumerate(c_labels):
            v = float(mat[ri, ci])
            pv = float(plot_mat[ri, ci])
            if math.isfinite(v) and math.isfinite(pv):
                rows.append(
                    {
                        "row": r_lbl,
                        "col": c_lbl,
                        "value": v,
                        "plot_val": pv,
                        "text": format(v, value_format),
                        "text_color": _tile_text_color(pv),
                    }
                )
            else:
                rows.append(
                    {
                        "row": r_lbl,
                        "col": c_lbl,
                        "value": None,
                        "plot_val": None,
                        "text": "",
                        "text_color": "#0f172a",
                    }
                )

    df = pl.DataFrame(rows)
    x_enc = alt.X("col:N", title=x_label or None, sort=c_labels)
    y_enc = alt.Y("row:N", title=y_label or None, sort=r_labels)

    tiles = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=x_enc,
            y=y_enc,
            color=alt.Color(
                "plot_val:Q",
                title=f"log₁₀({value_label})" if log_scale else value_label,
                scale=alt.Scale(**scale_kw),
            ),
            tooltip=[
                alt.Tooltip("row:N", title=y_label or "Row"),
                alt.Tooltip("col:N", title=x_label or "Column"),
                alt.Tooltip("value:Q", format=value_format, title=value_label),
            ],
        )
    )
    if not annotate:
        return tiles.properties(width=width, height=height)

    if auto_text_color:
        labels = (
            alt.Chart(df)
            .mark_text(baseline="middle", fontSize=font_size)
            .encode(
                x=x_enc,
                y=y_enc,
                text="text:N",
                color=alt.Color("text_color:N", scale=None, legend=None),
            )
        )
        return alt.layer(tiles, labels).resolve_scale(color="independent").properties(width=width, height=height)

    labels = (
        alt.Chart(df)
        .mark_text(baseline="middle", fontSize=font_size)
        .encode(x=x_enc, y=y_enc, text="text:N")
    )
    return alt.layer(tiles, labels).properties(width=width, height=height)


def scree_plot(
    eigenvalues: Sequence[float] | np.ndarray,
    *,
    simulated_eigenvalues: Sequence[float] | np.ndarray | None = None,
    kaiser_threshold: float | None = 1.0,
    component_label: str = "Component / Factor",
    y_label: str = "Eigenvalue",
    data_label: str = "Data",
    sim_label: str = "Simulated (Parallel Analysis)",
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart:
    """Build a theme-free Scree Plot with optional Parallel Analysis and Kaiser reference lines."""
    eig = np.asarray(eigenvalues, dtype=np.float64)
    if len(eig) == 0:
        raise ValueError("scree_plot requires at least one eigenvalue")
    component_label = decode_label(component_label)
    y_label = decode_label(y_label)

    rows: list[dict[str, object]] = [
        {"component": i + 1, "eigenvalue": float(v), "series": data_label}
        for i, v in enumerate(eig.tolist())
        if math.isfinite(v)
    ]
    if simulated_eigenvalues is not None:
        sim = np.asarray(simulated_eigenvalues, dtype=np.float64)
        if len(sim) != len(eig):
            raise ValueError("simulated_eigenvalues must match eigenvalues length")
        rows.extend(
            {"component": i + 1, "eigenvalue": float(v), "series": sim_label}
            for i, v in enumerate(sim.tolist())
            if math.isfinite(v)
        )

    df = pl.DataFrame(rows)
    has_sim = simulated_eigenvalues is not None
    color_enc = alt.Color(
        "series:N",
        title="Source",
        legend=alt.Legend(title="Source") if has_sim else None,
    )
    x_enc = alt.X("component:Q", title=component_label, axis=alt.Axis(tickMinStep=1))
    y_enc = alt.Y("eigenvalue:Q", title=y_label)
    tt = [
        alt.Tooltip("series:N", title="Source"),
        alt.Tooltip("component:Q", title=component_label),
        alt.Tooltip("eigenvalue:Q", format=".3f", title=y_label),
    ]

    layers: list[alt.Chart] = []
    if kaiser_threshold is not None and math.isfinite(float(kaiser_threshold)):
        layers.append(
            alt.Chart(pl.DataFrame({"y": [float(kaiser_threshold)]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
            .encode(y=alt.Y("y:Q", title=y_label))
        )

    dash_enc = alt.StrokeDash(
        "series:N",
        title="Source",
        legend=alt.Legend(title="Source") if has_sim else None,
    )
    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            color=color_enc,
            strokeDash=dash_enc,
            tooltip=tt,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=65, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            color=color_enc,
            tooltip=tt,
        )
    )
    layers.extend([lines, pts])
    chart = alt.layer(*layers)
    if has_sim:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=width, height=height)


def residuals_plot(
    fitted: Sequence[float] | np.ndarray,
    residuals: Sequence[float] | np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    x_label: str = "Predicted Value",
    y_label: str = "Residuals",
    add_smooth: bool = True,
    zero_line: bool = True,
    selectable: bool = True,
    width: int = 460,
    height: int = 320,
) -> alt.LayerChart | alt.Chart:
    """Build a Residuals vs. Fitted diagnostic scatter plot with `_row_id` selection hooks."""
    x_label = decode_label(x_label)
    y_label = decode_label(y_label)
    x_arr = np.asarray(fitted, dtype=np.float64)
    y_arr = np.asarray(residuals, dtype=np.float64)
    if len(x_arr) != len(y_arr) or len(x_arr) == 0:
        raise ValueError("fitted and residuals must be non-empty and equal length")

    if row_ids is not None:
        if len(row_ids) != len(x_arr):
            raise ValueError("row_ids must match fitted length")
        rids = [int(r) for r in row_ids]
    else:
        rids = list(range(len(x_arr)))

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    xc = x_arr[mask]
    yc = y_arr[mask]
    rids_c = [r for r, ok in zip(rids, mask.tolist()) if ok]
    if len(xc) == 0:
        raise ValueError("residuals_plot requires at least one finite (fitted, residual) pair")

    pt_data: dict[str, list[object]] = {"fitted": xc.tolist(), "residual": yc.tolist()}
    tt: list[alt.Tooltip] = [
        alt.Tooltip("fitted:Q", format=".3f", title=x_label),
        alt.Tooltip("residual:Q", format=".3f", title=y_label),
    ]
    if selectable:
        pt_data["_row_id"] = rids_c
        tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
    pt_df = pl.DataFrame(pt_data)
    x_enc = alt.X("fitted:Q", title=x_label, scale=alt.Scale(zero=False))
    y_enc = alt.Y("residual:Q", title=y_label, scale=alt.Scale(zero=False))

    if selectable:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        pts = (
            alt.Chart(pt_df)
            .mark_circle(stroke="#0f172a", strokeWidth=0.6, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                size=alt.when(sel).then(alt.value(65)).otherwise(alt.value(36)),
                tooltip=tt,
            )
            .add_params(sel)
        )
    else:
        pts = alt.Chart(pt_df).mark_circle(size=42, opacity=0.75, clip=True).encode(x=x_enc, y=y_enc, tooltip=tt)

    layers: list[alt.Chart] = []
    if zero_line:
        layers.append(
            alt.Chart(pl.DataFrame({"y": [0.0]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
            .encode(y=alt.Y("y:Q", title=y_label))
        )
    layers.append(pts)

    if add_smooth and len(xc) >= 4 and float(xc.max() - xc.min()) > 0.0:
        # Nadaraya-Watson Gaussian smoother in pure NumPy
        span = float(xc.max() - xc.min())
        bw = max(span * 0.25, 1e-9)
        grid = np.linspace(float(xc.min()), float(xc.max()), 60)
        w = np.exp(-0.5 * ((grid[:, None] - xc[None, :]) / bw) ** 2)
        w_sum = np.maximum(w.sum(axis=1), 1e-12)
        y_smooth = (w @ yc) / w_sum
        sm_df = pl.DataFrame({"fitted": grid.tolist(), "residual": y_smooth.tolist()})
        layers.append(
            alt.Chart(sm_df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(x=x_enc, y=y_enc)
        )

    if len(layers) == 1:
        return layers[0].properties(width=width, height=height)
    return alt.layer(*layers).properties(width=width, height=height)


def roc_curve(
    fpr: Sequence[float] | np.ndarray | None = None,
    tpr: Sequence[float] | np.ndarray | None = None,
    *,
    curves: Mapping[str, tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] | None = None,
    x_label: str = "1 - Specificity (False Positive Rate)",
    y_label: str = "Sensitivity (True Positive Rate)",
    diagonal: bool = True,
    width: int = 420,
    height: int = 340,
) -> alt.LayerChart:
    """Build a theme-free ROC (or Precision-Recall) curve with optional chance diagonal."""
    x_label = decode_label(x_label)
    y_label = decode_label(y_label)

    rows: list[dict[str, object]] = []
    if curves is not None:
        for name, (xs, ys) in curves.items():
            xa = np.asarray(xs, dtype=np.float64)
            ya = np.asarray(ys, dtype=np.float64)
            if len(xa) != len(ya) or len(xa) == 0:
                raise ValueError(f"ROC curve '{name}' must have equal non-empty x/y arrays")
            for idx, (xv, yv) in enumerate(zip(xa.tolist(), ya.tolist())):
                if math.isfinite(xv) and math.isfinite(yv):
                    rows.append({"curve": str(name), "x": xv, "y": yv, "order": idx})
        multi = len(curves) > 1
    elif fpr is not None and tpr is not None:
        xa = np.asarray(fpr, dtype=np.float64)
        ya = np.asarray(tpr, dtype=np.float64)
        if len(xa) != len(ya) or len(xa) == 0:
            raise ValueError("fpr and tpr must be non-empty and equal length")
        for idx, (xv, yv) in enumerate(zip(xa.tolist(), ya.tolist())):
            if math.isfinite(xv) and math.isfinite(yv):
                rows.append({"curve": "ROC", "x": xv, "y": yv, "order": idx})
        multi = False
    else:
        raise ValueError("Provide either (fpr, tpr) or curves={name: (x, y)}")

    if not rows:
        raise ValueError("roc_curve requires at least one finite point")

    df = pl.DataFrame(rows)
    x_enc = alt.X("x:Q", title=x_label, scale=alt.Scale(domain=[0.0, 1.0]))
    y_enc = alt.Y("y:Q", title=y_label, scale=alt.Scale(domain=[0.0, 1.0]))

    layers: list[alt.Chart] = []
    if diagonal:
        diag_df = pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
        layers.append(
            alt.Chart(diag_df)
            .mark_line(strokeDash=[5, 4], opacity=0.6, strokeWidth=1.2)
            .encode(x=x_enc, y=y_enc)
        )

    enc: dict[str, object] = {
        "x": x_enc,
        "y": y_enc,
        "order": alt.Order("order:Q"),
        "tooltip": [
            alt.Tooltip("curve:N", title="Curve"),
            alt.Tooltip("x:Q", format=".3f", title=x_label),
            alt.Tooltip("y:Q", format=".3f", title=y_label),
        ],
    }
    if multi:
        enc["color"] = alt.Color("curve:N", title="Model", legend=alt.Legend(title="Model"))

    layers.append(alt.Chart(df).mark_line(strokeWidth=2.0, clip=True).encode(**enc))
    chart = alt.layer(*layers)
    if multi:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    return chart.properties(width=width, height=height)


def forest_plot(
    labels: Sequence[str],
    estimates: Sequence[float],
    ci_lower: Sequence[float],
    ci_upper: Sequence[float],
    *,
    groups: Sequence[str] | None = None,
    zero_line: bool = True,
    reference_value: float = 0.0,
    value_label: str = "Estimate",
    label_title: str = "Term",
    interval_label: str = "95% CI",
    width: int = 460,
    height: int | None = None,
) -> alt.LayerChart:
    """Build a horizontal forest plot of point estimates and credible/confidence intervals."""
    n = len(labels)
    if not (n == len(estimates) == len(ci_lower) == len(ci_upper)) or n == 0:
        raise ValueError("labels, estimates, ci_lower, and ci_upper must be non-empty and equal length")
    if groups is not None and len(groups) != n:
        raise ValueError("groups must match labels length")

    lbls = [decode_label(str(l)) for l in labels]
    value_label = decode_label(value_label)
    label_title = decode_label(label_title)
    interval_label = decode_label(interval_label)
    x_title = f"{value_label} ({interval_label})" if interval_label else value_label

    data: dict[str, list[object]] = {
        "label": lbls,
        "estimate": [float(v) for v in estimates],
        "ci_lo": [float(v) for v in ci_lower],
        "ci_hi": [float(v) for v in ci_upper],
    }
    if groups is not None:
        data["group"] = [decode_label(str(g)) for g in groups]

    df = pl.DataFrame(data)
    y_enc = alt.Y("label:N", title=label_title, sort=lbls)
    tt: list[alt.Tooltip] = [
        alt.Tooltip("label:N", title=label_title),
        alt.Tooltip("estimate:Q", format=".3f", title=value_label),
        alt.Tooltip("ci_lo:Q", format=".3f", title="Lower"),
        alt.Tooltip("ci_hi:Q", format=".3f", title="Upper"),
    ]
    color_kw: dict[str, object] = {}
    if groups is not None:
        color_kw["color"] = alt.Color("group:N", title="Group", legend=alt.Legend(title="Group"))
        tt.insert(1, alt.Tooltip("group:N", title="Group"))

    layers: list[alt.Chart] = []
    if zero_line:
        layers.append(
            alt.Chart(pl.DataFrame({"x": [float(reference_value)]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
            .encode(x=alt.X("x:Q", title=x_title))
        )

    layers.append(
        alt.Chart(df)
        .mark_errorbar(ticks={"size": 10}, rule={"strokeWidth": 1.6})
        .encode(
            y=y_enc,
            x=alt.X("ci_lo:Q", title=x_title, scale=alt.Scale(zero=False)),
            x2="ci_hi:Q",
            **color_kw,
        )
    )
    layers.append(
        alt.Chart(df)
        .mark_point(filled=True, size=80, clip=True)
        .encode(
            y=y_enc,
            x=alt.X("estimate:Q", title=x_title, scale=alt.Scale(zero=False)),
            tooltip=tt,
            **color_kw,
        )
    )
    chart = alt.layer(*layers)
    if groups is not None:
        chart = chart.resolve_scale(color="shared").resolve_legend(color="shared")
    eff_height = height if height is not None else max(180, min(640, 42 * n + 60))
    return chart.properties(width=width, height=eff_height)


def trace_plot(
    chains: Sequence[Sequence[float]] | np.ndarray,
    *,
    parameter_label: str = "Parameter",
    x_label: str = "Iteration",
    width: int = 480,
    height: int = 280,
) -> alt.Chart:
    """Build a multi-chain MCMC trace plot."""
    parameter_label = decode_label(parameter_label)
    x_label = decode_label(x_label)

    if isinstance(chains, np.ndarray) and chains.ndim == 2:
        chain_list = [chains[:, c].tolist() for c in range(chains.shape[1])]
    else:
        chain_list = [list(c) for c in chains]

    if not chain_list or any(len(c) == 0 for c in chain_list):
        raise ValueError("trace_plot requires non-empty chain sequences")

    rows: list[dict[str, object]] = []
    for c_idx, vals in enumerate(chain_list, start=1):
        c_name = f"Chain {c_idx}"
        for it_idx, v in enumerate(vals, start=1):
            fv = float(v)
            if math.isfinite(fv):
                rows.append({"iter": it_idx, "value": fv, "chain": c_name})

    df = pl.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=1.1, opacity=0.8, clip=True)
        .encode(
            x=alt.X("iter:Q", title=x_label),
            y=alt.Y("value:Q", title=parameter_label, scale=alt.Scale(zero=False)),
            color=alt.Color("chain:N", title="Chain"),
            tooltip=[
                alt.Tooltip("chain:N", title="Chain"),
                alt.Tooltip("iter:Q", title=x_label),
                alt.Tooltip("value:Q", format=".4f", title=parameter_label),
            ],
        )
        .properties(width=width, height=height)
    )
