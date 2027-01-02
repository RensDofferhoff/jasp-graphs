"""Signature JASP Bayesian statistical plots built with Altair / Vega-Lite."""

from __future__ import annotations

import math
from typing import Sequence

import altair as alt
import numpy as np
import polars as pl

from ._labels import decode_label
from .evidence import (
    BFType,
    Hypothesis,
    bf_display_value,
    bf_posterior_probs,
    bf_symbol,
    format_bf_text,
    hypothesis_labels,
    jeffreys_evidence_label,
    jeffreys_thresholds_df,
)


def bf_pizza(
    bf10: float,
    *,
    hypothesis: Hypothesis = "two-sided",
    size: int = 84,
) -> alt.Chart:
    """Build JASP's signature Bayes factor probability wheel (`data | H₁` vs `data | H₀`).

    Emits a clean theme-free Vega-Lite `arc` chart suitable for standalone display or
    composition into `prior_and_posterior`, `bf_robustness`, and `bf_sequential`.
    """
    p_h1, p_h0 = bf_posterior_probs(bf10)
    h1_lbl, h0_lbl = hypothesis_labels(hypothesis)
    df = pl.DataFrame(
        [
            {"hypothesis": f"data | {h1_lbl}", "prob": p_h1, "order": 0},
            {"hypothesis": f"data | {h0_lbl}", "prob": p_h0, "order": 1},
        ]
    )
    radius = max(16, int(size * 0.44))
    return (
        alt.Chart(df)
        .mark_arc(outerRadius=radius, strokeWidth=1.0)
        .encode(
            theta=alt.Theta("prob:Q", stack=True),
            order=alt.Order("order:Q"),
            color=alt.Color(
                "hypothesis:N",
                title=None,
                legend=alt.Legend(orient="right", labelFontSize=10, symbolSize=60),
            ),
            tooltip=[
                alt.Tooltip("hypothesis:N", title="Evidence"),
                alt.Tooltip("prob:Q", format=".1%", title="P(H | data)"),
            ],
        )
        .properties(width=size, height=size)
    )


def _summary_header(
    lines: list[str],
    *,
    bf10: float,
    hypothesis: Hypothesis,
    show_pizza: bool,
    width: int,
) -> alt.Chart | alt.HConcatChart:
    """Compact theme-free summary banner + optional BF pizza wheel."""
    text_df = pl.DataFrame(
        [{"line": line, "row": idx} for idx, line in enumerate(lines)]
    )
    text_width = max(180, width - 190) if show_pizza else width
    summary = (
        alt.Chart(text_df)
        .mark_text(align="left", baseline="middle", fontSize=11)
        .encode(
            x=alt.value(6),
            y=alt.Y("row:O", axis=None),
            text="line:N",
        )
        .properties(width=text_width, height=max(64, len(lines) * 18))
    )
    if not show_pizza:
        return summary
    pizza = bf_pizza(bf10, hypothesis=hypothesis, size=76)
    return alt.hconcat(summary, pizza, spacing=12).resolve_scale(color="independent")


def prior_and_posterior(
    x: Sequence[float] | np.ndarray,
    prior_density: Sequence[float] | np.ndarray,
    posterior_density: Sequence[float] | np.ndarray,
    *,
    bf10: float,
    log_bf10: float | None = None,
    median: float | None = None,
    ci_lower: float | None = None,
    ci_upper: float | None = None,
    ci_level: float = 0.95,
    prior_at_zero: float | None = None,
    posterior_at_zero: float | None = None,
    null_x: float = 0.0,
    median_prefix: str = "median",
    parameter_label: str = "Effect size δ",
    hypothesis: Hypothesis = "two-sided",
    bf_type: BFType = "BF10",
    show_pizza: bool = True,
    show_savage_dickey: bool = True,
    show_cri: bool = True,
    width: int = 480,
    height: int = 300,
) -> alt.LayerChart | alt.VConcatChart:
    """Build JASP's signature Prior and Posterior plot (curves, Savage–Dickey dots, CrI bar, pizza wheel)."""
    parameter_label = decode_label(parameter_label)

    x_arr = np.asarray(x, dtype=np.float64)
    prior_arr = np.asarray(prior_density, dtype=np.float64)
    post_arr = np.asarray(posterior_density, dtype=np.float64)
    if not (len(x_arr) == len(prior_arr) == len(post_arr)) or len(x_arr) < 2:
        raise ValueError("x, prior_density, and posterior_density must be same-length sequences of length >= 2")

    curves_df = pl.DataFrame(
        {
            "x": np.concatenate([x_arr, x_arr]).tolist(),
            "density": np.concatenate([prior_arr, post_arr]).tolist(),
            "curve": ["Prior"] * len(x_arr) + ["Posterior"] * len(x_arr),
        }
    )

    max_y = float(max(np.nanmax(prior_arr), np.nanmax(post_arr), 1e-9))
    y_top = max_y * (1.22 if (show_cri and ci_lower is not None and ci_upper is not None) else 1.1)

    lines = (
        alt.Chart(curves_df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title=parameter_label),
            y=alt.Y("density:Q", title="Density", scale=alt.Scale(domain=[0.0, y_top])),
            strokeDash=alt.StrokeDash(
                "curve:N",
                title=None,
                sort=["Posterior", "Prior"],
                scale=alt.Scale(domain=["Posterior", "Prior"], range=[[1, 0], [6, 4]]),
            ),
            color=alt.Color("curve:N", title=None, sort=["Posterior", "Prior"]),
            tooltip=[
                alt.Tooltip("curve:N", title="Distribution"),
                alt.Tooltip("x:Q", format=".3f", title=parameter_label),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
    )

    layers: list[alt.Chart] = [lines]

    # Savage–Dickey density ratio points at null_x (default delta = 0)
    if show_savage_dickey:
        nx = float(null_x)
        p0 = prior_at_zero
        q0 = posterior_at_zero
        if p0 is None and x_arr.min() <= nx <= x_arr.max():
            p0 = float(np.interp(nx, x_arr, prior_arr))
        if q0 is None and x_arr.min() <= nx <= x_arr.max():
            q0 = float(np.interp(nx, x_arr, post_arr))
        if p0 is not None and q0 is not None and math.isfinite(p0) and math.isfinite(q0):
            null_lbl = "0" if nx == 0.0 else f"{nx:g}"
            sd_df = pl.DataFrame(
                [
                    {"x": nx, "density": p0, "point": f"Prior at {null_lbl}"},
                    {"x": nx, "density": q0, "point": f"Posterior at {null_lbl}"},
                ]
            )
            sd_pts = (
                alt.Chart(sd_df)
                .mark_point(size=75, filled=True, strokeWidth=1.5, clip=True)
                .encode(
                    x="x:Q",
                    y="density:Q",
                    shape=alt.Shape("point:N", legend=None),
                    tooltip=[
                        alt.Tooltip("point:N", title="Savage–Dickey"),
                        alt.Tooltip("density:Q", format=".4f", title="Density"),
                    ],
                )
            )
            layers.append(sd_pts)

    # Credible interval whisker bar + median dot above the posterior peak
    if show_cri and ci_lower is not None and ci_upper is not None:
        bar_y = max_y * 1.12
        ci_pct = int(round(ci_level * 100))
        ci_df = pl.DataFrame([{"lo": float(ci_lower), "hi": float(ci_upper), "y": bar_y}])
        ci_rule = (
            alt.Chart(ci_df)
            .mark_rule(strokeWidth=2.0, clip=True)
            .encode(x="lo:Q", x2="hi:Q", y="y:Q")
        )
        ticks_df = pl.DataFrame(
            [
                {"x": float(ci_lower), "y": bar_y, "label": f"{ci_pct}% CI Lower"},
                {"x": float(ci_upper), "y": bar_y, "label": f"{ci_pct}% CI Upper"},
            ]
        )
        ci_ticks = (
            alt.Chart(ticks_df)
            .mark_tick(thickness=2.0, size=10, orient="vertical", clip=True)
            .encode(
                x="x:Q",
                y="y:Q",
                tooltip=["label:N", alt.Tooltip("x:Q", format=".3f", title="Value")],
            )
        )
        layers.extend([ci_rule, ci_ticks])
        if median is not None:
            med_df = pl.DataFrame([{"x": float(median), "y": bar_y, "label": "Posterior Median"}])
            med_pt = (
                alt.Chart(med_df)
                .mark_point(filled=True, size=65, clip=True)
                .encode(
                    x="x:Q",
                    y="y:Q",
                    tooltip=["label:N", alt.Tooltip("x:Q", format=".3f", title="Median")],
                )
            )
            layers.append(med_pt)

    main_chart = alt.layer(*layers).properties(width=width, height=height)
    if not show_pizza and not show_cri:
        return main_chart

    # Summary banner + pizza wheel
    sym = bf_symbol(bf_type, hypothesis)
    lines_text = [
        f"{sym} = {format_bf_text(bf10, bf_type, log_bf10=log_bf10)}  ({jeffreys_evidence_label(bf10, hypothesis)})",
    ]
    if bf_type == "BF10":
        lines_text.append(f"{bf_symbol('BF01', hypothesis)} = {format_bf_text(bf10, 'BF01', log_bf10=log_bf10)}")
    if show_cri and median is not None:
        if ci_lower is not None and ci_upper is not None:
            ci_pct = int(round(ci_level * 100))
            lines_text.append(
                f"{median_prefix} = {median:.3f}, {ci_pct}% CI: [{ci_lower:.3f}, {ci_upper:.3f}]"
            )
        else:
            lines_text.append(f"{median_prefix} = {median:.3f}")

    header = _summary_header(
        lines_text,
        bf10=bf10,
        hypothesis=hypothesis,
        show_pizza=show_pizza,
        width=width,
    )
    return alt.vconcat(header, main_chart, spacing=6).resolve_scale(
        color="independent", shape="independent", strokeDash="independent"
    )


def _add_jeffreys_layers(
    base_layers: list[alt.Chart],
    *,
    x_max: float,
    y_min: float,
    y_max: float,
    bf_type: BFType,
    hypothesis: Hypothesis,
) -> list[alt.Chart]:
    rules_df, labels_df = jeffreys_thresholds_df(
        y_min, y_max, bf_type=bf_type, hypothesis=hypothesis
    )
    out = list(base_layers)
    if rules_df.height > 0:
        null_df = rules_df.filter(pl.col("is_null"))
        other_df = rules_df.filter(~pl.col("is_null"))
        if other_df.height > 0:
            out.insert(
                0,
                alt.Chart(other_df)
                .mark_rule(strokeDash=[3, 3], opacity=0.35, strokeWidth=1.0)
                .encode(y="y:Q"),
            )
        if null_df.height > 0:
            out.insert(
                0,
                alt.Chart(null_df)
                .mark_rule(opacity=0.6, strokeWidth=1.2)
                .encode(y="y:Q"),
            )
    if labels_df.height > 0:
        lbl_df = labels_df.with_columns(pl.lit(float(x_max)).alias("x_edge"))
        out.append(
            alt.Chart(lbl_df)
            .mark_text(align="right", baseline="middle", dx=-4, fontSize=9.5, opacity=0.65)
            .encode(x="x_edge:Q", y="y:Q", text="evidence:N")
        )
    return out


def bf_robustness(
    rscale: Sequence[float] | np.ndarray,
    bf10: Sequence[float] | np.ndarray,
    *,
    log_bf10: Sequence[float] | np.ndarray | None = None,
    user_rscale: float = 0.7071067811865476,
    user_bf10: float | None = None,
    user_log_bf10: float | None = None,
    hypothesis: Hypothesis = "two-sided",
    bf_type: BFType = "BF10",
    show_evidence_bands: bool = True,
    show_max_bf: bool = True,
    show_pizza: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.VConcatChart:
    """Build JASP's signature Bayes Factor Robustness Check plot (curve + markers + Jeffreys bands)."""
    r_arr = np.asarray(rscale, dtype=np.float64)
    bf_arr = np.asarray(bf10, dtype=np.float64)
    if len(r_arr) != len(bf_arr) or len(r_arr) < 2:
        raise ValueError("rscale and bf10 must be same-length sequences of length >= 2")

    order = np.argsort(r_arr)
    r_arr = r_arr[order]
    bf_arr = bf_arr[order]
    log_arr = np.asarray(log_bf10, dtype=np.float64)[order] if log_bf10 is not None else None

    plot_bf_type: BFType = bf_type
    y_vals = [
        bf_display_value(float(v), plot_bf_type, log_bf10=float(log_arr[i]) if log_arr is not None else None)
        for i, v in enumerate(bf_arr)
    ]
    # If BF10/BF01 overflowed/underflowed float64 and finite log_bf10 is available, plot on log(BF10) axis.
    if plot_bf_type != "LogBF10" and any((not math.isfinite(y)) or y <= 0.0 for y in y_vals) and log_arr is not None:
        plot_bf_type = "LogBF10"
        y_vals = [float(v) for v in log_arr]

    safe_bf_col = [float(v) if math.isfinite(v) else None for v in bf_arr]
    curve_df = pl.DataFrame({"rscale": r_arr.tolist(), "y": y_vals, "bf10": safe_bf_col})
    y_title = bf_symbol(plot_bf_type, hypothesis)
    y_scale = alt.Scale(type="linear") if plot_bf_type == "LogBF10" else alt.Scale(type="log")

    line = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("rscale:Q", title="Cauchy prior width r"),
            y=alt.Y("y:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("rscale:Q", format=".3f", title="r"),
                alt.Tooltip("y:Q", format=".3f", title=y_title),
            ],
        )
    )

    # Highlight User, Wide (r = 1), Ultrawide (r = sqrt(2)), and Max BF
    marker_targets: list[tuple[str, float]] = [
        ("User prior", float(user_rscale)),
        ("Wide (r = 1)", 1.0),
        ("Ultrawide (r = √2)", math.sqrt(2.0)),
    ]
    marker_rows: list[dict[str, float | str]] = []
    for label, target_r in marker_targets:
        idx = int(np.argmin(np.abs(r_arr - target_r)))
        marker_rows.append(
            {
                "label": label,
                "rscale": float(r_arr[idx]),
                "y": float(y_vals[idx]),
            }
        )
    if show_max_bf:
        if bf_type == "BF01":
            best_idx = int(np.argmin(log_arr if log_arr is not None else bf_arr))
            max_sym = bf_symbol("BF01", hypothesis)
        else:
            best_idx = int(np.argmax(log_arr if log_arr is not None else bf_arr))
            max_sym = bf_symbol("BF10", hypothesis)
        marker_rows.append(
            {
                "label": f"Max {max_sym} (r = {r_arr[best_idx]:.3f})",
                "rscale": float(r_arr[best_idx]),
                "y": float(y_vals[best_idx]),
            }
        )

    markers_df = pl.DataFrame(marker_rows)
    pts = (
        alt.Chart(markers_df)
        .mark_point(filled=True, size=90, clip=True)
        .encode(
            x="rscale:Q",
            y="y:Q",
            color=alt.Color("label:N", title="Prior"),
            shape=alt.Shape("label:N", title="Prior"),
            tooltip=[
                alt.Tooltip("label:N", title="Marker"),
                alt.Tooltip("rscale:Q", format=".3f", title="r"),
                alt.Tooltip("y:Q", format=".3f", title=y_title),
            ],
        )
    )

    layers: list[alt.Chart] = [line, pts]
    if show_evidence_bands:
        y_min = min(y_vals)
        y_max = max(y_vals)
        # Ensure BF = 1 (or 0 on log scale) is always considered for band context.
        null_y = 0.0 if plot_bf_type == "LogBF10" else 1.0
        layers = _add_jeffreys_layers(
            layers,
            x_max=float(r_arr.max()),
            y_min=min(y_min, null_y),
            y_max=max(y_max, null_y),
            bf_type=plot_bf_type,
            hypothesis=hypothesis,
        )

    main_chart = alt.layer(*layers).properties(width=width, height=height)
    if not show_pizza:
        return main_chart

    ref_bf10 = (
        float(user_bf10)
        if user_bf10 is not None
        else float(bf_arr[int(np.argmin(np.abs(r_arr - user_rscale)))])
    )
    ref_log_bf10 = (
        float(user_log_bf10)
        if user_log_bf10 is not None
        else (float(log_arr[int(np.argmin(np.abs(r_arr - user_rscale)))]) if log_arr is not None else None)
    )
    hdr_sym = bf_symbol(bf_type, hypothesis)
    header = _summary_header(
        [
            f"User prior (r = {user_rscale:.3f}): {hdr_sym} = {format_bf_text(ref_bf10, bf_type, log_bf10=ref_log_bf10)}",
            jeffreys_evidence_label(ref_bf10, hypothesis),
        ],
        bf10=ref_bf10,
        hypothesis=hypothesis,
        show_pizza=True,
        width=width,
    )
    return alt.vconcat(header, main_chart, spacing=6).resolve_scale(
        color="independent", shape="independent"
    )


def bf_sequential(
    n: Sequence[int] | np.ndarray,
    bf10: Sequence[float] | np.ndarray,
    *,
    log_bf10: Sequence[float] | np.ndarray | None = None,
    hypothesis: Hypothesis = "two-sided",
    bf_type: BFType = "BF10",
    robustness_curves: dict[str, dict[str, Sequence[float] | Sequence[int] | np.ndarray | None]] | None = None,
    show_evidence_bands: bool = True,
    show_pizza: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.VConcatChart:
    """Build JASP's signature Sequential Analysis plot (cumulative BF + optional robustness curves + Jeffreys bands + pizza wheel)."""
    n_arr = np.asarray(n, dtype=np.int64)
    bf_arr = np.asarray(bf10, dtype=np.float64)
    if len(n_arr) != len(bf_arr) or len(n_arr) < 1:
        raise ValueError("n and bf10 must be same-length non-empty sequences")
    log_arr = np.asarray(log_bf10, dtype=np.float64) if log_bf10 is not None else None

    plot_bf_type: BFType = bf_type
    y_vals = [
        bf_display_value(float(v), plot_bf_type, log_bf10=float(log_arr[i]) if log_arr is not None else None)
        for i, v in enumerate(bf_arr)
    ]
    if plot_bf_type != "LogBF10" and any((not math.isfinite(y)) or y <= 0.0 for y in y_vals) and log_arr is not None:
        plot_bf_type = "LogBF10"
        y_vals = [float(v) for v in log_arr]

    y_title = bf_symbol(plot_bf_type, hypothesis)
    y_scale = alt.Scale(type="linear") if plot_bf_type == "LogBF10" else alt.Scale(type="log")

    all_y = list(y_vals)
    all_n = [int(v) for v in n_arr.tolist()]
    has_rob = bool(robustness_curves)
    if robustness_curves:
        rows_n: list[int] = list(all_n)
        rows_y: list[float] = list(y_vals)
        rows_prior: list[str] = ["User prior"] * len(all_n)
        for nm, rc in robustness_curves.items():
            if not rc or not rc.get("n"):
                continue
            rc_n = [int(v) for v in np.asarray(rc["n"], dtype=np.int64).tolist()]
            rc_bf = np.asarray(rc["bf10"], dtype=np.float64)
            rc_lbf = np.asarray(rc["log_bf10"], dtype=np.float64) if rc.get("log_bf10") is not None else None
            rc_y = [
                bf_display_value(float(v), plot_bf_type, log_bf10=float(rc_lbf[i]) if rc_lbf is not None else None)
                for i, v in enumerate(rc_bf)
            ]
            rows_n.extend(rc_n)
            rows_y.extend(rc_y)
            rows_prior.extend([str(nm)] * len(rc_n))
            all_y.extend(rc_y)
            all_n.extend(rc_n)
        seq_df = pl.DataFrame({"n": rows_n, "y": rows_y, "prior": rows_prior})
        line = (
            alt.Chart(seq_df)
            .mark_line(point=len(n_arr) <= 80, strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("n:Q", title="n"),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                color=alt.Color("prior:N", title="Prior"),
                strokeDash=alt.StrokeDash("prior:N", title="Prior"),
                tooltip=[
                    alt.Tooltip("prior:N", title="Prior"),
                    alt.Tooltip("n:Q", title="n"),
                    alt.Tooltip("y:Q", format=".3f", title=y_title),
                ],
            )
        )
    else:
        seq_df = pl.DataFrame({"n": all_n, "y": y_vals})
        line = (
            alt.Chart(seq_df)
            .mark_line(point=len(n_arr) <= 80, strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("n:Q", title="n"),
                y=alt.Y("y:Q", title=y_title, scale=y_scale),
                tooltip=[
                    alt.Tooltip("n:Q", title="n"),
                    alt.Tooltip("y:Q", format=".3f", title=y_title),
                ],
            )
        )

    layers: list[alt.Chart] = [line]
    if show_evidence_bands:
        null_y = 0.0 if plot_bf_type == "LogBF10" else 1.0
        fin_y = [v for v in all_y if math.isfinite(v)]
        layers = _add_jeffreys_layers(
            layers,
            x_max=float(max(all_n)),
            y_min=min(min(fin_y), null_y),
            y_max=max(max(fin_y), null_y),
            bf_type=plot_bf_type,
            hypothesis=hypothesis,
        )

    main_chart = alt.layer(*layers).properties(width=width, height=height)
    if not show_pizza:
        return main_chart

    final_bf10 = float(bf_arr[-1])
    final_log_bf10 = float(log_arr[-1]) if log_arr is not None else None
    hdr_sym = bf_symbol(bf_type, hypothesis)
    header = _summary_header(
        [
            f"Final (n = {int(n_arr[-1])}): {hdr_sym} = {format_bf_text(final_bf10, bf_type, log_bf10=final_log_bf10)}",
            jeffreys_evidence_label(final_bf10, hypothesis),
        ],
        bf10=final_bf10,
        hypothesis=hypothesis,
        show_pizza=True,
        width=width,
    )
    if has_rob:
        return alt.vconcat(header, main_chart, spacing=6).resolve_scale(
            color="independent", strokeDash="independent"
        )
    return alt.vconcat(header, main_chart, spacing=6).resolve_scale(color="independent")


def marginal_posterior(
    x: Sequence[float] | np.ndarray,
    density: Sequence[float] | np.ndarray,
    *,
    point_estimate: float | None = None,
    point_label: str = "Median",
    ci_lower: float | None = None,
    ci_upper: float | None = None,
    ci_level: float = 0.95,
    zero_line: bool = True,
    reference_value: float = 0.0,
    parameter_label: str = "Parameter",
    y_label: str = "Posterior Density",
    x_domain: tuple[float, float] | Sequence[float] | None = None,
    width: int = 460,
    height: int = 300,
) -> alt.LayerChart:
    """Build a theme-free marginal / model-averaged posterior density chart with CrI bar & point estimate."""
    x_arr = np.asarray(x, dtype=np.float64)
    d_arr = np.asarray(density, dtype=np.float64)
    if len(x_arr) != len(d_arr) or len(x_arr) < 2:
        raise ValueError("x and density must be equal length with >= 2 points")
    mask = np.isfinite(x_arr) & np.isfinite(d_arr)
    x_arr = x_arr[mask]
    d_arr = d_arr[mask]
    if len(x_arr) < 2:
        raise ValueError("marginal_posterior requires at least 2 finite points")

    parameter_label = decode_label(parameter_label)
    y_label = decode_label(y_label)
    point_label = decode_label(point_label)

    peak_y = float(np.max(d_arr))
    if not math.isfinite(peak_y) or peak_y <= 0.0:
        peak_y = 1.0

    x_scale = (
        alt.Scale(domain=[float(x_domain[0]), float(x_domain[1])], zero=False)
        if x_domain is not None and len(x_domain) == 2
        else alt.Scale(zero=False)
    )
    x_enc = alt.X("x:Q", title=parameter_label, scale=x_scale)
    y_enc = alt.Y("density:Q", title=y_label, scale=alt.Scale(zero=True))

    df = pl.DataFrame({"x": x_arr.tolist(), "density": d_arr.tolist()})
    layers: list[alt.Chart] = [
        alt.Chart(df)
        .mark_area(opacity=0.28, clip=True)
        .encode(x=x_enc, y=y_enc),
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("x:Q", format=".4f", title=parameter_label),
                alt.Tooltip("density:Q", format=".4f", title=y_label),
            ],
        ),
    ]

    if zero_line and math.isfinite(float(reference_value)):
        layers.append(
            alt.Chart(pl.DataFrame({"x": [float(reference_value)]}))
            .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2, clip=True)
            .encode(x=alt.X("x:Q", scale=x_scale))
        )

    ci_y = peak_y * 1.06
    ci_pct = int(round(ci_level * 100)) if ci_level <= 1.0 else int(round(ci_level))
    if (
        ci_lower is not None
        and ci_upper is not None
        and math.isfinite(float(ci_lower))
        and math.isfinite(float(ci_upper))
    ):
        ci_df = pl.DataFrame({"x": [float(ci_lower)], "x2": [float(ci_upper)], "y": [ci_y]})
        layers.append(
            alt.Chart(ci_df)
            .mark_rule(strokeWidth=2.2, clip=True)
            .encode(
                x=alt.X("x:Q", scale=x_scale),
                x2="x2:Q",
                y="y:Q",
                tooltip=[
                    alt.Tooltip("x:Q", format=".4f", title=f"{ci_pct}% CrI Lower"),
                    alt.Tooltip("x2:Q", format=".4f", title=f"{ci_pct}% CrI Upper"),
                ],
            )
        )

    if point_estimate is not None and math.isfinite(float(point_estimate)):
        pt_df = pl.DataFrame({"x": [float(point_estimate)], "y": [ci_y]})
        layers.append(
            alt.Chart(pt_df)
            .mark_point(filled=True, size=75, clip=True)
            .encode(
                x=alt.X("x:Q", scale=x_scale),
                y="y:Q",
                tooltip=[alt.Tooltip("x:Q", format=".4f", title=point_label)],
            )
        )

    return alt.layer(*layers).properties(width=width, height=height)
