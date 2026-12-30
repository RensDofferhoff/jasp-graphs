"""Shared theme-free Vega-Lite v6 time-series chart builders for `jasp-graphs`.

Lazily imported from `jasp_graphs` (`import jasp_graphs` does not load this module until accessed).
Zero dependency on `jasp-sdk`, `jasp-stats`, `jasp-bayes`, or `scipy`.
"""

from __future__ import annotations

import datetime
import math
from typing import Any, Literal, Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl

from ._labels import decode_label
from ._palettes import resolve_palette
from .binning import fft_gaussian_kde, histogram_bin_edges
from .formats import (
    temporal_tooltip,
    temporal_x_encoding,
    vl_axis_format_for_meta,
    vl_type_for_column,
)


def _format_time_value(value: Any, is_date: bool) -> Any:
    """Convert numeric UTC epoch seconds, `date`/`datetime`, or ISO strings into Vega-Lite values."""
    if not is_date:
        return float(value)
    if isinstance(value, str):
        return value
    if isinstance(value, datetime.datetime):
        dt = value.astimezone(datetime.timezone.utc) if value.tzinfo else value.replace(tzinfo=datetime.timezone.utc)
        if dt.microsecond:
            return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond:06d}".rstrip("0") + "Z"
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(value, datetime.date):
        return value.isoformat()
    sec = float(value)
    dt = datetime.datetime.fromtimestamp(sec, tz=datetime.timezone.utc)
    if dt.microsecond:
        return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond:06d}".rstrip("0") + "Z"
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _semantic_axis_kwargs(meta: Mapping[str, Any] | None, title: str) -> tuple[dict[str, Any], str]:
    decoded = decode_label(title)
    if not meta:
        return ({}, decoded)
    sem = meta.get("semantic") if isinstance(meta, Mapping) else getattr(meta, "semantic", None)
    dt_tag = meta.get("data_type") if isinstance(meta, Mapping) else getattr(meta, "data_type", None)
    if sem in ("currency", "percent", "unit", "fixed", "scientific") or dt_tag in ("duration", "time"):
        ax = vl_axis_format_for_meta(meta, title=decoded)
        eff_title = str(ax.pop("title", None) or decoded)
        return (ax, eff_title)
    return ({}, decoded)


def _tooltip_format_for_meta(meta: Mapping[str, Any] | None, default: str = ".4f") -> str:
    if not meta:
        return default
    sem = meta.get("semantic") if isinstance(meta, Mapping) else getattr(meta, "semantic", None)
    dec = meta.get("decimals") if isinstance(meta, Mapping) else getattr(meta, "decimals", None)
    if sem == "percent":
        return f".{dec if isinstance(dec, int) and not isinstance(dec, bool) and dec >= 0 else 1}%"
    if sem == "currency":
        if isinstance(dec, int) and not isinstance(dec, bool) and dec >= 0:
            return f",.{dec}f"
        cc = str((meta.get("currency_code") if isinstance(meta, Mapping) else getattr(meta, "currency_code", None)) or "").upper()
        return ",.0f" if cc in ("JPY", "KRW", "CLP", "ISK", "VND") else ",.2f"
    return default


def _to_finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def time_axis_encoding(
    field: str,
    title: str,
    is_date: bool = False,
    time_meta: Mapping[str, Any] | None = None,
    *,
    axis_format: str | None = None,
    domain: Sequence[Any] | None = None,
    zero: bool = False,
) -> tuple[alt.X, alt.Tooltip]:
    """Return a consistent, theme-free `(alt.X, alt.Tooltip)` pair for temporal or numeric time axes."""
    eff_title = decode_label(title)
    is_native_temporal = bool(
        is_date and time_meta is not None and vl_type_for_column(time_meta) == "temporal"
    )
    if is_native_temporal:
        return (
            temporal_x_encoding(field, title=eff_title, meta=time_meta, axis_format=axis_format, domain=domain),
            temporal_tooltip(field, title=eff_title, meta=time_meta, format=axis_format),
        )
    if is_date:
        x_kw: dict[str, Any] = {"title": eff_title}
        if axis_format is not None:
            x_kw["axis"] = alt.Axis(format=axis_format)
        if domain is not None:
            x_kw["scale"] = alt.Scale(domain=[_format_time_value(d, True) for d in domain])
        tt_kw: dict[str, Any] = {"title": eff_title}
        if axis_format is not None:
            tt_kw["format"] = axis_format
        return (alt.X(f"{field}:T", **x_kw), alt.Tooltip(f"{field}:T", **tt_kw))

    scale_kw: dict[str, Any] = {"zero": zero}
    if domain is not None:
        scale_kw["domain"] = [float(d) for d in domain]
    x_kw_q: dict[str, Any] = {"title": eff_title, "scale": alt.Scale(**scale_kw)}
    if axis_format is not None:
        x_kw_q["axis"] = alt.Axis(format=axis_format)
    return (
        alt.X(f"{field}:Q", **x_kw_q),
        alt.Tooltip(f"{field}:Q", format=axis_format or ".3f", title=eff_title),
    )


def ribbon_line_chart(
    t: Sequence[Any] | np.ndarray,
    mean: Sequence[float | None] | np.ndarray,
    *,
    lo: Sequence[float | None] | np.ndarray | None = None,
    hi: Sequence[float | None] | np.ndarray | None = None,
    ribbons: Sequence[
        tuple[Sequence[float | None] | np.ndarray, Sequence[float | None] | np.ndarray]
        | tuple[Sequence[float | None] | np.ndarray, Sequence[float | None] | np.ndarray, float]
        | Mapping[str, Any]
    ]
    | None = None,
    is_date: bool = False,
    time_meta: Mapping[str, Any] | None = None,
    y_meta: Mapping[str, Any] | None = None,
    x_label: str = "Time",
    y_label: str = "Value",
    line_label: str = "Mean",
    obs_t: Sequence[Any] | np.ndarray | None = None,
    obs_y: Sequence[float | None] | np.ndarray | None = None,
    obs_label: str = "Observed",
    obs_mode: Literal["points", "line", "both"] = "points",
    row_ids: Sequence[int] | None = None,
    selectable: bool = True,
    split_x: Any | None = None,
    hlines: Sequence[float] = (),
    vlines: Sequence[Any] = (),
    color_palette: str | Sequence[str] | None = None,
    title: str = "",
    width: int = 560,
    height: int = 320,
) -> alt.LayerChart:
    """Build a theme-free Vega-Lite v6 line chart with single or multi-level credible/confidence ribbons.

    Supports:
    - Single ribbon via `lo=` / `hi=`, or nested multi-level ribbons (e.g. 95% + 80% fan) via `ribbons=`
    - Optional observed series overlay as selectable `_row_id` points (`obs_mode="points"`),
      a separate historical line (`obs_mode="line"`), or both (`obs_mode="both"`)
    - Optional vertical split/forecast divider (`split_x`), extra `vlines`, and horizontal rules (`hlines`)
    """
    t_raw = list(t)
    mean_raw = list(mean)
    n = len(t_raw)
    if n == 0 or len(mean_raw) != n:
        raise ValueError("t and mean must be non-empty and equal length")

    t_fmt = [_format_time_value(tv, is_date) for tv in t_raw]
    mean_clean = [_to_finite_or_none(v) for v in mean_raw]
    t_dtype = pl.String if is_date else pl.Float64

    # Normalize ribbons list (outermost first -> innermost last)
    norm_ribbons: list[dict[str, Any]] = []
    if ribbons is not None:
        n_rib = len(ribbons)
        default_ops = (
            [0.28]
            if n_rib == 1
            else np.linspace(0.14, 0.28, n_rib).tolist()
        )
        for r_idx, item in enumerate(ribbons):
            if isinstance(item, Mapping):
                r_lo = [_to_finite_or_none(v) for v in item["lo"]]
                r_hi = [_to_finite_or_none(v) for v in item["hi"]]
                r_op = float(item.get("opacity", default_ops[r_idx]))
                r_t_raw = item.get("t")
                r_t = [_format_time_value(tv, is_date) for tv in r_t_raw] if r_t_raw is not None else t_fmt
            else:
                r_lo = [_to_finite_or_none(v) for v in item[0]]
                r_hi = [_to_finite_or_none(v) for v in item[1]]
                r_op = float(item[2]) if len(item) >= 3 else float(default_ops[r_idx])
                r_t = t_fmt
            if len(r_lo) != len(r_t) or len(r_hi) != len(r_t):
                raise ValueError("Each ribbon's lo and hi sequences must match t length")
            norm_ribbons.append({"t": r_t, "lo": r_lo, "hi": r_hi, "opacity": r_op})
    elif lo is not None and hi is not None:
        lo_clean = [_to_finite_or_none(v) for v in lo]
        hi_clean = [_to_finite_or_none(v) for v in hi]
        if len(lo_clean) != n or len(hi_clean) != n:
            raise ValueError("lo and hi must match t length")
        norm_ribbons.append({"t": t_fmt, "lo": lo_clean, "hi": hi_clean, "opacity": 0.28})

    # Compute y-axis domain spanning line, ribbons, observed values, and hlines
    all_y: list[float] = [v for v in mean_clean if v is not None]
    for rb in norm_ribbons:
        all_y.extend(v for v in rb["lo"] if v is not None)
        all_y.extend(v for v in rb["hi"] if v is not None)
    obs_y_clean: list[float | None] | None = None
    obs_t_fmt: list[Any] | None = None
    if obs_y is not None:
        obs_y_clean = [_to_finite_or_none(v) for v in obs_y]
        obs_t_raw = list(obs_t) if obs_t is not None else t_raw
        if len(obs_t_raw) != len(obs_y_clean):
            raise ValueError("obs_t and obs_y must have equal length")
        obs_t_fmt = [_format_time_value(tv, is_date) for tv in obs_t_raw]
        all_y.extend(v for v in obs_y_clean if v is not None)
    finite_hlines = [float(v) for v in hlines if math.isfinite(float(v))]
    all_y.extend(finite_hlines)
    if not all_y:
        all_y = [0.0, 1.0]

    y_lo, y_hi = float(min(all_y)), float(max(all_y))
    y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    y_scale = alt.Scale(domain=[y_lo - y_pad, y_hi + y_pad], zero=False)

    x_enc, x_tt = time_axis_encoding("t", x_label, is_date, time_meta)
    y_ax_kw, y_eff_title = _semantic_axis_kwargs(y_meta, y_label)
    y_tt_fmt = _tooltip_format_for_meta(y_meta, default=".4f")
    line_lbl = decode_label(line_label)
    obs_lbl = decode_label(obs_label)

    def _y_enc(field_name: str) -> alt.Y:
        if y_ax_kw:
            return alt.Y(f"{field_name}:Q", title=y_eff_title, scale=y_scale, axis=alt.Axis(**y_ax_kw))
        return alt.Y(f"{field_name}:Q", title=y_eff_title, scale=y_scale)

    layers: list[alt.Chart] = []

    # 1. Shaded ribbons (outermost first)
    for rb in norm_ribbons:
        rb_df = pl.DataFrame(
            {"t": rb["t"], "lo": rb["lo"], "hi": rb["hi"]},
            schema={"t": t_dtype, "lo": pl.Float64, "hi": pl.Float64},
        )
        layers.append(
            alt.Chart(rb_df)
            .mark_area(opacity=rb["opacity"], clip=True)
            .encode(x=x_enc, y=_y_enc("lo"), y2="hi:Q")
        )

    # 2. Horizontal and vertical reference / split lines
    if finite_hlines:
        hl_df = pl.DataFrame({"y_hl": finite_hlines})
        layers.append(
            alt.Chart(hl_df)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.2, opacity=0.75, clip=True)
            .encode(y=_y_enc("y_hl"))
        )

    v_vals_raw: list[Any] = []
    if split_x is not None:
        v_vals_raw.append(split_x)
    v_vals_raw.extend(vlines)
    if v_vals_raw:
        vl_df = pl.DataFrame(
            {"t": [_format_time_value(v, is_date) for v in v_vals_raw]},
            schema={"t": t_dtype},
        )
        layers.append(
            alt.Chart(vl_df)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.2, opacity=0.7, clip=True)
            .encode(x=x_enc)
        )

    # 3. Line(s) and optional observed overlay
    has_two_series = obs_y_clean is not None and obs_mode in ("line", "both")
    if has_two_series and obs_y_clean is not None and obs_t_fmt is not None:
        series_domain = [obs_lbl, line_lbl] if obs_lbl != line_lbl else [obs_lbl]
        pal = resolve_palette(color_palette)
        c_scale = alt.Scale(domain=series_domain, range=pal[: len(series_domain)]) if pal else alt.Scale(domain=series_domain)
        color_enc = alt.Color("series:N", title="Series", sort=series_domain, scale=c_scale, legend=alt.Legend(title="Series"))

        comb_rows: list[dict[str, Any]] = []
        step_i = 0
        for tv, yv in zip(obs_t_fmt, obs_y_clean):
            comb_rows.append({"step": step_i, "t": tv, "y": yv, "series": obs_lbl})
            step_i += 1
        for tv, mv in zip(t_fmt, mean_clean):
            comb_rows.append({"step": step_i, "t": tv, "y": mv, "series": line_lbl})
            step_i += 1
        comb_df = pl.DataFrame(
            comb_rows,
            schema={"step": pl.Int64, "t": t_dtype, "y": pl.Float64, "series": pl.String},
        )
        layers.append(
            alt.Chart(comb_df)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(
                x=x_enc,
                y=_y_enc("y"),
                color=color_enc,
                order=alt.Order("step:Q"),
                tooltip=[
                    alt.Tooltip("series:N", title="Series"),
                    x_tt,
                    alt.Tooltip("y:Q", format=y_tt_fmt, title=y_eff_title),
                ],
            )
        )

        if obs_mode == "both":
            rids_eff = list(row_ids) if row_ids is not None else list(range(len(obs_y_clean)))
            if len(rids_eff) != len(obs_y_clean):
                raise ValueError("row_ids must match obs_y length")
            pt_rows_both: list[dict[str, Any]] = []
            for tv, yv, rid in zip(obs_t_fmt, obs_y_clean, rids_eff):
                if yv is None:
                    continue
                rd: dict[str, Any] = {"t": tv, "y": yv, "series": obs_lbl}
                if selectable:
                    rd["_row_id"] = int(rid)
                pt_rows_both.append(rd)
            if pt_rows_both:
                pt_df = pl.DataFrame(pt_rows_both)
                tt_pt = [
                    alt.Tooltip("series:N", title="Series"),
                    x_tt,
                    alt.Tooltip("y:Q", format=y_tt_fmt, title=obs_lbl),
                ]
                if selectable:
                    tt_pt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
                    sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                    layers.append(
                        alt.Chart(pt_df)
                        .mark_circle(size=36, clip=True)
                        .encode(
                            x=x_enc,
                            y=_y_enc("y"),
                            color=color_enc,
                            opacity=alt.when(sel).then(alt.value(0.88)).otherwise(alt.value(0.25)),
                            tooltip=tt_pt,
                        )
                        .add_params(sel)
                    )
                else:
                    layers.append(
                        alt.Chart(pt_df)
                        .mark_circle(size=36, opacity=0.85, clip=True)
                        .encode(x=x_enc, y=_y_enc("y"), color=color_enc, tooltip=tt_pt)
                    )
        chart = (
            alt.layer(*layers)
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
            .properties(width=width, height=height)
        )
        return chart.properties(title=decode_label(title)) if title else chart

    # Single-series mean line (with lo/hi in tooltip when single ribbon aligns with t)
    line_rows: list[dict[str, Any]] = []
    has_aligned_rib = len(norm_ribbons) == 1 and len(norm_ribbons[0]["lo"]) == n
    for idx, (tv, mv) in enumerate(zip(t_fmt, mean_clean)):
        r_d: dict[str, Any] = {"step": idx, "t": tv, "mean": mv}
        if has_aligned_rib:
            r_d["lo"] = norm_ribbons[0]["lo"][idx]
            r_d["hi"] = norm_ribbons[0]["hi"][idx]
        line_rows.append(r_d)
    line_schema: dict[str, Any] = {"step": pl.Int64, "t": t_dtype, "mean": pl.Float64}
    if has_aligned_rib:
        line_schema["lo"] = pl.Float64
        line_schema["hi"] = pl.Float64
    line_df = pl.DataFrame(line_rows, schema=line_schema)
    line_tt: list[alt.Tooltip] = [x_tt, alt.Tooltip("mean:Q", format=y_tt_fmt, title=line_lbl)]
    if has_aligned_rib:
        line_tt.extend(
            [
                alt.Tooltip("lo:Q", format=y_tt_fmt, title="Lower"),
                alt.Tooltip("hi:Q", format=y_tt_fmt, title="Upper"),
            ]
        )
    layers.append(
        alt.Chart(line_df)
        .mark_line(strokeWidth=1.8, clip=True)
        .encode(x=x_enc, y=_y_enc("mean"), order=alt.Order("step:Q"), tooltip=line_tt)
    )

    # Optional observed points overlay (`obs_mode == "points"`)
    if obs_y_clean is not None and obs_t_fmt is not None:
        rids_eff = list(row_ids) if row_ids is not None else list(range(len(obs_y_clean)))
        if len(rids_eff) != len(obs_y_clean):
            raise ValueError("row_ids must match obs_y length")
        pt_rows: list[dict[str, Any]] = []
        for tv, yv, rid in zip(obs_t_fmt, obs_y_clean, rids_eff):
            if yv is None:
                continue
            r_p: dict[str, Any] = {"t": tv, "y": yv}
            if selectable:
                r_p["_row_id"] = int(rid)
            pt_rows.append(r_p)
        if pt_rows:
            pt_df = pl.DataFrame(pt_rows)
            pt_tt: list[alt.Tooltip] = [x_tt, alt.Tooltip("y:Q", format=y_tt_fmt, title=obs_lbl)]
            if selectable:
                pt_tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
                sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                layers.append(
                    alt.Chart(pt_df)
                    .mark_circle(size=36, clip=True)
                    .encode(
                        x=x_enc,
                        y=_y_enc("y"),
                        opacity=alt.when(sel).then(alt.value(0.85)).otherwise(alt.value(0.25)),
                        tooltip=pt_tt,
                    )
                    .add_params(sel)
                )
            else:
                layers.append(
                    alt.Chart(pt_df)
                    .mark_circle(size=36, opacity=0.82, clip=True)
                    .encode(x=x_enc, y=_y_enc("y"), tooltip=pt_tt)
                )

    chart = alt.layer(*layers).properties(width=width, height=height)
    return chart.properties(title=decode_label(title)) if title else chart


def time_series_chart(
    t: Sequence[Any] | np.ndarray,
    y: Sequence[float | None] | np.ndarray,
    *,
    row_ids: Sequence[int] | None = None,
    is_date: bool = False,
    time_meta: Mapping[str, Any] | None = None,
    y_meta: Mapping[str, Any] | None = None,
    x_label: str = "t",
    y_label: str = "Value",
    plot_type: Literal["points", "line", "both"] = "both",
    distribution: Literal["density", "histogram", "none"] = "none",
    smoother_xy: tuple[Sequence[Any] | np.ndarray, Sequence[float] | np.ndarray]
    | tuple[
        Sequence[Any] | np.ndarray,
        Sequence[float] | np.ndarray,
        Sequence[float] | np.ndarray,
        Sequence[float] | np.ndarray,
    ]
    | None = None,
    selectable: bool = True,
    title: str = "",
    width: int = 620,
    height: int = 320,
) -> alt.Chart | alt.LayerChart | alt.HConcatChart:
    """Build a theme-free Vega-Lite v6 Time Series Plot with optional smoother & right marginal distribution.

    Preserves missing-value gaps in line segments (`None` breaks lines cleanly) and attaches `_row_id`
    point brushing when `selectable=True` and `plot_type in ("points", "both")`.
    """
    t_raw = list(t)
    y_raw = list(y)
    n = len(t_raw)
    if n == 0 or len(y_raw) != n:
        raise ValueError("t and y must be non-empty and equal length")

    rids_eff = list(row_ids) if row_ids is not None else list(range(n))
    if len(rids_eff) != n:
        raise ValueError("row_ids must match t and y length")

    t_dtype = pl.String if is_date else pl.Float64
    line_rows: list[dict[str, Any]] = []
    pt_rows: list[dict[str, Any]] = []
    y_fin_list: list[float] = []
    for idx, (tv, yv, rid) in enumerate(zip(t_raw, y_raw, rids_eff)):
        t_val = _format_time_value(tv, is_date)
        yv_clean = _to_finite_or_none(yv)
        line_rows.append({"step": idx, "t": t_val, "y": yv_clean})
        if yv_clean is not None:
            y_fin_list.append(yv_clean)
            row_p: dict[str, Any] = {"step": idx, "t": t_val, "y": yv_clean}
            if selectable:
                row_p["_row_id"] = int(rid)
            pt_rows.append(row_p)

    if not y_fin_list:
        raise ValueError("time_series_chart requires at least one finite observation")

    y_fin = np.asarray(y_fin_list, dtype=np.float64)
    y_lo, y_hi = float(np.min(y_fin)), float(np.max(y_fin))
    y_pad = 0.05 * (y_hi - y_lo) if y_hi > y_lo else 1.0
    y_scale = alt.Scale(domain=[y_lo - y_pad, y_hi + y_pad], zero=False)

    x_enc, x_tt = time_axis_encoding("t", x_label, is_date, time_meta)
    y_ax_kw, y_eff_title = _semantic_axis_kwargs(y_meta, y_label)
    y_tt_fmt = _tooltip_format_for_meta(y_meta, default=".3f")
    y_enc = (
        alt.Y("y:Q", title=y_eff_title, scale=y_scale, axis=alt.Axis(**y_ax_kw))
        if y_ax_kw
        else alt.Y("y:Q", title=y_eff_title, scale=y_scale)
    )

    line_df = pl.DataFrame(line_rows, schema={"step": pl.Int64, "t": t_dtype, "y": pl.Float64})
    pt_df = pl.DataFrame(pt_rows)

    main_layers: list[alt.Chart] = []
    if smoother_xy is not None:
        sm_x = [_format_time_value(v, is_date) for v in smoother_xy[0]]
        sm_y = [_to_finite_or_none(v) for v in smoother_xy[1]]
        if len(smoother_xy) >= 4:
            sm_lo = [_to_finite_or_none(v) for v in smoother_xy[2]]
            sm_hi = [_to_finite_or_none(v) for v in smoother_xy[3]]
            sm_df = pl.DataFrame(
                {"t": sm_x, "y": sm_y, "lo": sm_lo, "hi": sm_hi},
                schema={"t": t_dtype, "y": pl.Float64, "lo": pl.Float64, "hi": pl.Float64},
            )
            y_lo_enc = (
                alt.Y("lo:Q", title=y_eff_title, scale=y_scale, axis=alt.Axis(**y_ax_kw))
                if y_ax_kw
                else alt.Y("lo:Q", title=y_eff_title, scale=y_scale)
            )
            main_layers.append(
                alt.Chart(sm_df)
                .mark_area(opacity=0.2, clip=True)
                .encode(x=x_enc, y=y_lo_enc, y2="hi:Q")
            )
        else:
            sm_df = pl.DataFrame({"t": sm_x, "y": sm_y}, schema={"t": t_dtype, "y": pl.Float64})
        sm_line_layer = alt.Chart(sm_df).mark_line(strokeWidth=2.0, strokeDash=[5, 3], clip=True).encode(x=x_enc, y=y_enc)
    else:
        sm_line_layer = None

    if plot_type in ("line", "both"):
        main_layers.append(
            alt.Chart(line_df)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(x=x_enc, y=y_enc, order=alt.Order("step:Q"))
        )
    if plot_type in ("points", "both"):
        tt: list[alt.Tooltip] = [x_tt, alt.Tooltip("y:Q", format=y_tt_fmt, title=y_eff_title)]
        if selectable:
            tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            main_layers.append(
                alt.Chart(pt_df)
                .mark_circle(size=42, clip=True)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    opacity=alt.when(sel).then(alt.value(0.9)).otherwise(alt.value(0.25)),
                    tooltip=tt,
                )
                .add_params(sel)
            )
        else:
            main_layers.append(
                alt.Chart(pt_df)
                .mark_circle(size=42, opacity=0.85, clip=True)
                .encode(x=x_enc, y=y_enc, tooltip=tt)
            )
    if sm_line_layer is not None:
        main_layers.append(sm_line_layer)

    main_w = width - 110 if distribution != "none" else width
    main_chart: alt.Chart | alt.LayerChart = (
        alt.layer(*main_layers).properties(width=main_w, height=height)
        if len(main_layers) > 1
        else main_layers[0].properties(width=main_w, height=height)
    )

    if distribution == "none" or len(y_fin) < 2:
        return main_chart.properties(title=decode_label(title)) if title else main_chart

    right_w = 96
    if distribution == "density" and float(np.ptp(y_fin)) > 0.0:
        yg, dg, _ = fft_gaussian_kde(y_fin, n_grid=128)
        dens_df = pl.DataFrame({"y": yg.tolist(), "d": dg.tolist()})
        area = (
            alt.Chart(dens_df)
            .mark_area(orient="horizontal", opacity=0.35, clip=True)
            .encode(
                x=alt.X("d:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y("y:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False), scale=y_scale),
            )
        )
        outline = (
            alt.Chart(dens_df)
            .mark_line(strokeWidth=1.5, clip=True)
            .encode(
                x=alt.X("d:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y("y:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False), scale=y_scale),
                order=alt.Order("y:Q"),
            )
        )
        right_panel: alt.Chart | alt.LayerChart = alt.layer(area, outline).properties(width=right_w, height=height)
    else:
        edges, _ = histogram_bin_edges(y_fin, bin_width_type="sturges")
        cnts, _ = np.histogram(y_fin, bins=edges)
        hist_df = pl.DataFrame(
            {
                "b0": edges[:-1].tolist(),
                "b1": edges[1:].tolist(),
                "count": [int(c) for c in cnts.tolist()],
            }
        )
        right_panel = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.65, clip=True)
            .encode(
                x=alt.X("count:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
                y=alt.Y(
                    "b0:Q",
                    bin=alt.Bin(binned=True),
                    title=None,
                    axis=alt.Axis(labels=False, ticks=False, grid=False),
                    scale=y_scale,
                ),
                y2="b1:Q",
            )
            .properties(width=right_w, height=height)
        )

    combined = alt.hconcat(main_chart, right_panel, spacing=6).resolve_scale(y="shared")
    return combined.properties(title=decode_label(title)) if title else combined


def acf_pacf_chart(
    lags: Sequence[int | float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    ci_upper: float | Sequence[float] | np.ndarray | None = None,
    ci_lower: float | Sequence[float] | np.ndarray | None = None,
    title: str = "",
    y_title: str = "ACF",
    *,
    x_title: str = "Lag",
    ci_lags: Sequence[int | float] | np.ndarray | None = None,
    show_ci: bool = True,
    style: Literal["stem", "bar"] = "stem",
    ci_color: str = "#0072B2",
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart:
    """Build a theme-free Vega-Lite v6 ACF / PACF correlogram with shaded & dashed ±CI bands.

    `ci_upper` may be a scalar float (white-noise constant bound) or a per-lag sequence
    (e.g., Bartlett MA(k-1) bounds). When `ci_lower` is `None`, symmetric `-ci_upper` is used.
    Pass `ci_lags` when confidence bounds apply to a subset of lags (e.g. positive lags while lag 0 is shown).
    """
    lag_arr = np.asarray(lags, dtype=np.float64)
    val_arr = np.asarray(values, dtype=np.float64)
    if len(lag_arr) == 0 or len(lag_arr) != len(val_arr):
        raise ValueError("lags and values must be non-empty and equal length")

    mask = np.isfinite(lag_arr) & np.isfinite(val_arr)
    lag_arr = lag_arr[mask]
    val_arr = val_arr[mask]
    if len(lag_arr) == 0:
        raise ValueError("acf_pacf_chart requires at least one finite (lag, value) pair")

    x_lbl = decode_label(x_title)
    y_lbl = decode_label(y_title)

    band_lags: list[float] = []
    band_upper: list[float] = []
    band_lower: list[float] = []
    if show_ci and ci_upper is not None:
        b_lags_arr = np.asarray(ci_lags, dtype=np.float64) if ci_lags is not None else lag_arr
        if np.ndim(ci_upper) == 0:
            up_v = float(ci_upper)
            up_arr = np.full(len(b_lags_arr), up_v, dtype=np.float64)
        else:
            up_arr = np.asarray(ci_upper, dtype=np.float64)
            if len(up_arr) != len(b_lags_arr):
                raise ValueError("ci_upper length must match ci_lags (or lags) length")
        if ci_lower is None:
            lo_arr = -up_arr
        elif np.ndim(ci_lower) == 0:
            lo_arr = np.full(len(b_lags_arr), float(ci_lower), dtype=np.float64)
        else:
            lo_arr = np.asarray(ci_lower, dtype=np.float64)
            if len(lo_arr) != len(b_lags_arr):
                raise ValueError("ci_lower length must match ci_lags (or lags) length")

        b_ok = np.isfinite(b_lags_arr) & np.isfinite(up_arr) & np.isfinite(lo_arr)
        band_lags = b_lags_arr[b_ok].tolist()
        band_upper = up_arr[b_ok].tolist()
        band_lower = lo_arr[b_ok].tolist()

    stem_df = pl.DataFrame(
        {
            "lag": [int(round(lg)) for lg in lag_arr.tolist()],
            "val": val_arr.tolist(),
            "zero": [0.0] * len(lag_arr),
        }
    )

    x_min = float(np.min(lag_arr)) - 0.4
    x_max = float(np.max(lag_arr)) + 0.4
    all_y = val_arr.tolist() + band_upper + band_lower + [0.0]
    y_lo = min(-0.1, float(min(all_y)) - 0.05)
    y_hi = max(0.1, float(max(all_y)) + 0.05)

    int_ticks = [int(round(lg)) for lg in lag_arr.tolist()]
    if len(int_ticks) > 15:
        step = max(1, int(math.ceil(len(int_ticks) / 10.0)))
        int_ticks = int_ticks[::step]

    x_axis = alt.Axis(values=int_ticks, format="d", title=x_lbl)
    x_scale = alt.Scale(domain=[x_min, x_max], zero=False)
    y_scale = alt.Scale(domain=[y_lo, y_hi], zero=False)
    x_enc = alt.X("lag:Q", axis=x_axis, scale=x_scale, title=x_lbl)

    layers: list[alt.Chart] = []
    if show_ci and band_lags:
        if len(band_lags) == 1:
            b_df = pl.DataFrame(
                {
                    "lag": [band_lags[0] - 0.35, band_lags[0] + 0.35],
                    "lower": [band_lower[0], band_lower[0]],
                    "upper": [band_upper[0], band_upper[0]],
                }
            )
        else:
            b_df = pl.DataFrame({"lag": band_lags, "lower": band_lower, "upper": band_upper})
        layers.append(
            alt.Chart(b_df)
            .mark_area(opacity=0.14, color=ci_color, clip=True)
            .encode(x=x_enc, y=alt.Y("lower:Q", scale=y_scale, title=y_lbl), y2="upper:Q")
        )
        layers.append(
            alt.Chart(b_df)
            .mark_line(strokeDash=[4, 3], strokeWidth=1.2, opacity=0.8, color=ci_color, clip=True)
            .encode(x=x_enc, y=alt.Y("upper:Q", scale=y_scale, title=y_lbl))
        )
        layers.append(
            alt.Chart(b_df)
            .mark_line(strokeDash=[4, 3], strokeWidth=1.2, opacity=0.8, color=ci_color, clip=True)
            .encode(x=x_enc, y=alt.Y("lower:Q", scale=y_scale, title=y_lbl))
        )

    # Zero reference line
    layers.append(
        alt.Chart(pl.DataFrame({"y0": [0.0]}))
        .mark_rule(opacity=0.5, strokeWidth=1.0, clip=True)
        .encode(y=alt.Y("y0:Q", scale=y_scale, title=y_lbl))
    )

    tt = [
        alt.Tooltip("lag:Q", format="d", title=x_lbl),
        alt.Tooltip("val:Q", format=".4f", title=y_lbl),
    ]
    if style == "bar":
        layers.append(
            alt.Chart(stem_df)
            .mark_bar(size=10, opacity=0.85, clip=True)
            .encode(x=x_enc, y=alt.Y("val:Q", scale=y_scale, title=y_lbl), tooltip=tt)
        )
    else:
        layers.append(
            alt.Chart(stem_df)
            .mark_rule(strokeWidth=2.0, clip=True)
            .encode(x=x_enc, y=alt.Y("zero:Q", scale=y_scale, title=y_lbl), y2="val:Q", tooltip=tt)
        )
        layers.append(
            alt.Chart(stem_df)
            .mark_circle(size=36, clip=True)
            .encode(x=x_enc, y=alt.Y("val:Q", scale=y_scale, title=y_lbl), tooltip=tt)
        )

    chart = alt.layer(*layers).properties(width=width, height=height)
    return chart.properties(title=decode_label(title)) if title else chart


def lag_plot_chart(
    x_lag: Sequence[float] | np.ndarray,
    y_curr: Sequence[float] | np.ndarray,
    lag: int = 1,
    x_title: str = "",
    y_title: str = "",
    smoother_xy: tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]
    | tuple[
        Sequence[float] | np.ndarray,
        Sequence[float] | np.ndarray,
        Sequence[float] | np.ndarray,
        Sequence[float] | np.ndarray,
    ]
    | None = None,
    *,
    row_ids: Sequence[int] | None = None,
    selectable: bool = True,
    y_meta: Mapping[str, Any] | None = None,
    title: str = "",
    width: int = 440,
    height: int = 380,
) -> alt.Chart | alt.LayerChart:
    """Build a theme-free Vega-Lite v6 Lag Plot (`y_t` vs `y_{t - lag}`) with optional smoother & CI band.

    `smoother_xy` may be `(x_grid, y_hat)` or `(x_grid, y_hat, ci_lo, ci_hi)`.
    """
    x_arr = np.asarray(x_lag, dtype=np.float64)
    y_arr = np.asarray(y_curr, dtype=np.float64)
    if len(x_arr) != len(y_arr) or len(x_arr) == 0:
        raise ValueError("x_lag and y_curr must be non-empty and equal length")

    if row_ids is not None:
        if len(row_ids) != len(x_arr):
            raise ValueError("row_ids must match x_lag length")
        rids = [int(r) for r in row_ids]
    else:
        rids = list(range(len(x_arr)))

    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    xc = x_arr[mask]
    yc = y_arr[mask]
    rids_c = [r for r, ok in zip(rids, mask.tolist()) if ok]
    if len(xc) < 1:
        raise ValueError("lag_plot_chart requires at least one finite (x_lag, y_curr) pair")

    # Resolve titles cleanly
    if x_title and y_title:
        ax_kw, eff_y = _semantic_axis_kwargs(y_meta, y_title)
        _, eff_x = _semantic_axis_kwargs(y_meta, x_title)
    elif y_title:
        ax_kw, base_y = _semantic_axis_kwargs(y_meta, y_title)
        eff_x = f"{base_y} (t - {int(lag)})"
        eff_y = f"{base_y} (t)"
    elif x_title:
        ax_kw, eff_x = _semantic_axis_kwargs(y_meta, x_title)
        eff_y = f"y (t)"
    else:
        ax_kw, _ = _semantic_axis_kwargs(y_meta, "y")
        eff_x = f"y (t - {int(lag)})"
        eff_y = "y (t)"

    tt_fmt = _tooltip_format_for_meta(y_meta, default=".3f")

    lo = float(min(np.min(xc), np.min(yc)))
    hi = float(max(np.max(xc), np.max(yc)))
    pad = 0.05 * (hi - lo) if hi > lo else 1.0
    dom = [lo - pad, hi + pad]
    x_scale = alt.Scale(domain=dom, zero=False)
    y_scale = alt.Scale(domain=dom, zero=False)

    x_enc = (
        alt.X("x:Q", title=eff_x, scale=x_scale, axis=alt.Axis(**ax_kw))
        if ax_kw
        else alt.X("x:Q", title=eff_x, scale=x_scale)
    )
    y_enc = (
        alt.Y("y:Q", title=eff_y, scale=y_scale, axis=alt.Axis(**ax_kw))
        if ax_kw
        else alt.Y("y:Q", title=eff_y, scale=y_scale)
    )

    pt_data: dict[str, Any] = {"x": xc.tolist(), "y": yc.tolist()}
    tt: list[alt.Tooltip] = [
        alt.Tooltip("x:Q", format=tt_fmt, title=eff_x),
        alt.Tooltip("y:Q", format=tt_fmt, title=eff_y),
    ]
    if selectable:
        pt_data["_row_id"] = rids_c
        tt.insert(0, alt.Tooltip("_row_id:Q", title="Row"))
    df = pl.DataFrame(pt_data)

    if selectable:
        sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
        pts: alt.Chart = (
            alt.Chart(df)
            .mark_circle(size=48, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                opacity=alt.when(sel).then(alt.value(0.85)).otherwise(alt.value(0.25)),
                tooltip=tt,
            )
            .add_params(sel)
        )
    else:
        pts = alt.Chart(df).mark_circle(size=48, opacity=0.82, clip=True).encode(x=x_enc, y=y_enc, tooltip=tt)

    layers: list[alt.Chart] = [pts]
    if smoother_xy is not None:
        sm_x = np.asarray(smoother_xy[0], dtype=np.float64)
        sm_y = np.asarray(smoother_xy[1], dtype=np.float64)
        if len(smoother_xy) >= 4:
            sm_lo = np.asarray(smoother_xy[2], dtype=np.float64)
            sm_hi = np.asarray(smoother_xy[3], dtype=np.float64)
            ok_sm = np.isfinite(sm_x) & np.isfinite(sm_y) & np.isfinite(sm_lo) & np.isfinite(sm_hi)
            if int(np.sum(ok_sm)) >= 2:
                fit_df = pl.DataFrame(
                    {
                        "x": sm_x[ok_sm].tolist(),
                        "y": sm_y[ok_sm].tolist(),
                        "lo": sm_lo[ok_sm].tolist(),
                        "hi": sm_hi[ok_sm].tolist(),
                    }
                )
                y_lo_enc = (
                    alt.Y("lo:Q", title=eff_y, scale=y_scale, axis=alt.Axis(**ax_kw))
                    if ax_kw
                    else alt.Y("lo:Q", title=eff_y, scale=y_scale)
                )
                layers.insert(
                    0,
                    alt.Chart(fit_df)
                    .mark_area(opacity=0.2, clip=True)
                    .encode(x=x_enc, y=y_lo_enc, y2="hi:Q"),
                )
                layers.append(
                    alt.Chart(fit_df)
                    .mark_line(strokeWidth=2.0, clip=True)
                    .encode(x=x_enc, y=y_enc)
                )
        else:
            ok_sm = np.isfinite(sm_x) & np.isfinite(sm_y)
            if int(np.sum(ok_sm)) >= 2:
                fit_df = pl.DataFrame({"x": sm_x[ok_sm].tolist(), "y": sm_y[ok_sm].tolist()})
                layers.append(
                    alt.Chart(fit_df)
                    .mark_line(strokeWidth=2.0, clip=True)
                    .encode(x=x_enc, y=y_enc)
                )

    chart: alt.Chart | alt.LayerChart = (
        alt.layer(*layers).properties(width=width, height=height)
        if len(layers) > 1
        else layers[0].properties(width=width, height=height)
    )
    return chart.properties(title=decode_label(title)) if title else chart


__all__ = [
    "acf_pacf_chart",
    "lag_plot_chart",
    "ribbon_line_chart",
    "time_axis_encoding",
    "time_series_chart",
]
