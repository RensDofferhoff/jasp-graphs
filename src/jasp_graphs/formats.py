"""Theme-free Vega-Lite v6 axis, format, and temporal encoding helpers for `jasp-graphs`."""

from __future__ import annotations

import json
import sys
from typing import Any, Mapping, Sequence

import altair as alt

from ._labels import decode_label

# ISO 4217 currency symbols & minor units (mirrored from jasp_arrow_meta/src/types.rs).
_CURRENCY_SYMBOLS: dict[str, str] = {
    "AED": "د.إ",
    "ARS": "$",
    "AUD": "A$",
    "BHD": ".د.ب",
    "BRL": "R$",
    "CAD": "CA$",
    "CHF": "CHF",
    "CLP": "$",
    "CNY": "¥",
    "COP": "$",
    "CZK": "Kč",
    "DKK": "kr",
    "EUR": "€",
    "GBP": "£",
    "HKD": "HK$",
    "HUF": "Ft",
    "IDR": "Rp",
    "ILS": "₪",
    "INR": "₹",
    "ISK": "kr",
    "JOD": "JD",
    "JPY": "¥",
    "KRW": "₩",
    "KWD": "د.ك",
    "MXN": "MX$",
    "MYR": "RM",
    "NOK": "kr",
    "NZD": "NZ$",
    "OMR": "ر.ع.",
    "PHP": "₱",
    "PLN": "zł",
    "RON": "lei",
    "RUB": "₽",
    "SAR": "﷼",
    "SEK": "kr",
    "SGD": "S$",
    "THB": "฿",
    "TND": "د.ت",
    "TRY": "₺",
    "TWD": "NT$",
    "UAH": "₴",
    "USD": "$",
    "VND": "₫",
    "ZAR": "R",
}

_ZERO_MINOR_CURRENCIES: frozenset[str] = frozenset(
    {
        "BIF",
        "CLP",
        "DJF",
        "GNF",
        "ISK",
        "JPY",
        "KMF",
        "KRW",
        "PYG",
        "RWF",
        "UGX",
        "VND",
        "VUV",
        "XAF",
        "XOF",
        "XPF",
    }
)
_THREE_MINOR_CURRENCIES: frozenset[str] = frozenset({"BHD", "IQD", "JOD", "KWD", "LYD", "OMR", "TND"})
_FIXED_DURATION_UNITS: frozenset[str] = frozenset({"ms", "s", "min", "h", "d"})


def _meta_get(meta: Any, key: str, default: Any = None) -> Any:
    if meta is None:
        return default
    if isinstance(meta, Mapping):
        return meta.get(key, default)
    return getattr(meta, key, default)


def _currency_minor_units(code: str | None) -> int:
    if not code:
        return 2
    u = code.strip().upper()
    if u in _ZERO_MINOR_CURRENCIES:
        return 0
    if u in _THREE_MINOR_CURRENCIES:
        return 3
    return 2


def _currency_display_prefix(code: str | None) -> str:
    if not code:
        return "$"
    u = code.strip().upper()
    sym = _CURRENCY_SYMBOLS.get(u, u)
    # Add a thin separator when the prefix ends in an ASCII letter (e.g. "CHF ", "SEK ").
    if sym and sym[-1].isascii() and sym[-1].isalpha():
        return f"{sym} "
    return sym


def _append_unit_hint(title: str | None, hint: str | None) -> str | None:
    if not hint:
        return title
    if not title:
        return hint
    if f"({hint})" in title:
        return title
    return f"{title} ({hint})"


def vl_type_for_column(meta_or_dtype: Any) -> str:
    """Map a `ColumnMeta`, metadata dict, Polars/PyArrow dtype, or wire type name to a Vega-Lite v6 field type.

    - `date` / `datetime` → `"temporal"`
    - `float64` / `int64` / `decimal` / `duration` / `time` → `"quantitative"`
    - `categorical` / `boolean` / `text` → `"ordinal"` when `measure == "ordinal"` (or ordered Arrow dict), else `"nominal"`
    """
    if meta_or_dtype is None:
        return "quantitative"

    # 1. String wire type or measurement level shorthand
    if isinstance(meta_or_dtype, str):
        s = meta_or_dtype.strip().lower()
        if s in ("date", "date32", "date64", "datetime", "timestamp", "temporal"):
            return "temporal"
        if s in ("float64", "float32", "double", "int64", "int32", "decimal", "decimal128", "duration", "time", "time64", "quantitative", "scale"):
            return "quantitative"
        if s == "ordinal":
            return "ordinal"
        if s in ("categorical", "dictionary", "boolean", "bool", "text", "utf8", "string", "nominal"):
            return "nominal"
        return "nominal"

    # 2. ColumnMeta dataclass or dict
    data_type = _meta_get(meta_or_dtype, "data_type")
    measure = _meta_get(meta_or_dtype, "measure")
    if isinstance(data_type, str):
        dt = data_type.strip().lower()
        m = measure.strip().lower() if isinstance(measure, str) else None
        if dt in ("date", "datetime"):
            return "temporal"
        if dt in ("float64", "int64", "decimal", "duration", "time"):
            return "quantitative"
        if dt in ("categorical", "boolean", "text"):
            return "ordinal" if m == "ordinal" else "nominal"

    # 3. Polars Series / DataType (instance or class)
    pl_mod = sys.modules.get("polars")
    if pl_mod is not None:
        obj = meta_or_dtype
        if isinstance(obj, pl_mod.Series):
            obj = obj.dtype
        is_pl_dtype = (
            isinstance(obj, pl_mod.DataType)
            or (isinstance(obj, type) and issubclass(obj, pl_mod.DataType))
        )
        if is_pl_dtype:
            if obj == pl_mod.Date or obj == pl_mod.Datetime or isinstance(obj, (pl_mod.Date, pl_mod.Datetime)):
                return "temporal"
            if (
                obj == pl_mod.Duration
                or isinstance(obj, pl_mod.Duration)
                or obj == pl_mod.Time
                or isinstance(obj, pl_mod.Time)
                or obj == pl_mod.Decimal
                or isinstance(obj, pl_mod.Decimal)
            ):
                return "quantitative"
            if isinstance(obj, pl_mod.DataType) and obj.is_numeric():
                return "quantitative"
            if isinstance(obj, type) and issubclass(
                obj,
                (
                    pl_mod.Float32,
                    pl_mod.Float64,
                    pl_mod.Int8,
                    pl_mod.Int16,
                    pl_mod.Int32,
                    pl_mod.Int64,
                    pl_mod.UInt8,
                    pl_mod.UInt16,
                    pl_mod.UInt32,
                    pl_mod.UInt64,
                ),
            ):
                return "quantitative"
            return "nominal"

    # 4. PyArrow DataType / Field
    pa_mod = sys.modules.get("pyarrow")
    if pa_mod is not None:
        obj = meta_or_dtype
        if isinstance(obj, pa_mod.Field):
            obj = obj.type
        if isinstance(obj, pa_mod.DataType):
            if pa_mod.types.is_date(obj) or pa_mod.types.is_timestamp(obj):
                return "temporal"
            if (
                pa_mod.types.is_floating(obj)
                or pa_mod.types.is_integer(obj)
                or pa_mod.types.is_decimal(obj)
                or pa_mod.types.is_duration(obj)
                or pa_mod.types.is_time(obj)
            ):
                return "quantitative"
            if pa_mod.types.is_dictionary(obj):
                return "ordinal" if getattr(obj, "ordered", False) else "nominal"
            return "nominal"

    if isinstance(measure, str):
        m = measure.strip().lower()
        if m == "ordinal":
            return "ordinal"
        if m == "nominal":
            return "nominal"
    return "quantitative"


def vl_axis_format_for_meta(
    meta: Any,
    *,
    title: str | None = None,
) -> dict[str, Any]:
    """Return clean, theme-free Vega-Lite v6 `axis` kwargs (`format`, `labelExpr`, `title`) for `meta`.

    Never emits theme styling properties (`labelColor`, `titleColor`, `gridColor`, fonts, etc.).
    """
    raw_title = title if title is not None else _meta_get(meta, "display_name")
    base_title = decode_label(str(raw_title)) if isinstance(raw_title, str) and raw_title else None

    if meta is None:
        return {"title": base_title} if base_title is not None else {}

    semantic = _meta_get(meta, "semantic")
    semantic = semantic.strip().lower() if isinstance(semantic, str) and semantic.strip() else None
    data_type = _meta_get(meta, "data_type")
    data_type = data_type.strip().lower() if isinstance(data_type, str) and data_type.strip() else None
    decimals = _meta_get(meta, "decimals")
    if not isinstance(decimals, int) or isinstance(decimals, bool) or decimals < 0:
        decimals = None

    axis: dict[str, Any] = {}

    if semantic == "currency":
        raw_cc = _meta_get(meta, "currency_code")
        code = raw_cc.strip().upper() if isinstance(raw_cc, str) and raw_cc.strip() else None
        prefix = _currency_display_prefix(code)
        dec = decimals if decimals is not None else _currency_minor_units(code)
        fmt_spec = f",.{dec}f"
        axis["labelExpr"] = (
            f"(datum.value < 0 ? '-' : '') + {json.dumps(prefix, ensure_ascii=False)}"
            f" + format(abs(datum.value), {json.dumps(fmt_spec)})"
        )
        eff_title = _append_unit_hint(base_title, code)
        if eff_title is not None:
            axis["title"] = eff_title
        return axis

    if semantic == "percent":
        dec = decimals if decimals is not None else 1
        axis["format"] = f".{dec}%"
        if base_title is not None:
            axis["title"] = base_title
        return axis

    if semantic == "scientific":
        dec = decimals if decimals is not None else 2
        axis["format"] = f".{dec}e"
        if base_title is not None:
            axis["title"] = base_title
        return axis

    if semantic == "fixed":
        dec = decimals if decimals is not None else 2
        axis["format"] = f".{dec}f"
        if base_title is not None:
            axis["title"] = base_title
        return axis

    if semantic == "unit":
        raw_unit = _meta_get(meta, "unit_label")
        unit = raw_unit.strip() if isinstance(raw_unit, str) and raw_unit.strip() else None
        if decimals is not None:
            axis["format"] = f".{decimals}f"
        eff_title = _append_unit_hint(base_title, unit)
        if eff_title is not None:
            axis["title"] = eff_title
        return axis

    if data_type == "date":
        raw_df = _meta_get(meta, "date_format")
        fmt = raw_df.strip() if isinstance(raw_df, str) and raw_df.strip().startswith("%") else "%Y-%m-%d"
        axis["format"] = fmt
        if base_title is not None:
            axis["title"] = base_title
        return axis

    if data_type == "datetime":
        raw_df = _meta_get(meta, "date_format")
        fmt = (
            raw_df.strip()
            if isinstance(raw_df, str) and raw_df.strip().startswith("%")
            else "%Y-%m-%d %H:%M"
        )
        axis["format"] = fmt
        raw_tz = _meta_get(meta, "timezone")
        tz = raw_tz.strip() if isinstance(raw_tz, str) and raw_tz.strip() else None
        eff_title = _append_unit_hint(base_title, tz)
        if eff_title is not None:
            axis["title"] = eff_title
        return axis

    if data_type == "time":
        # Time-of-day plotted quantitatively as seconds since midnight -> HH:MM:SS
        axis["labelExpr"] = (
            "pad(floor(((datum.value % 86400) + 86400) % 86400 / 3600), 2, '0', 'left') + ':' + "
            "pad(floor((((datum.value % 86400) + 86400) % 86400 % 3600) / 60), 2, '0', 'left')"
        )
        if base_title is not None:
            axis["title"] = base_title
        return axis

    if data_type == "duration":
        raw_du = _meta_get(meta, "duration_unit")
        du = raw_du.strip().lower() if isinstance(raw_du, str) and raw_du.strip() else None
        if du in _FIXED_DURATION_UNITS:
            if decimals is not None:
                axis["labelExpr"] = f"format(datum.value, {json.dumps(f'.{decimals}f')}) + {json.dumps(f' {du}')}"
            else:
                axis["labelExpr"] = f"datum.label + {json.dumps(f' {du}')}"
            eff_title = _append_unit_hint(base_title, du)
            if eff_title is not None:
                axis["title"] = eff_title
        else:
            if decimals is not None:
                axis["format"] = f".{decimals}f"
            if base_title is not None:
                axis["title"] = base_title
        return axis

    if decimals is not None:
        axis["format"] = f".{decimals}f"
    if base_title is not None:
        axis["title"] = base_title
    return axis


def _iso_temporal_format(meta: Any, override: str | None = None) -> str:
    if isinstance(override, str) and override.strip():
        return override.strip()
    raw_df = _meta_get(meta, "date_format")
    if isinstance(raw_df, str) and raw_df.strip().startswith("%"):
        return raw_df.strip()
    data_type = _meta_get(meta, "data_type")
    if isinstance(data_type, str) and data_type.strip().lower() == "datetime":
        return "%Y-%m-%d %H:%M"
    return "%Y-%m-%d"


def temporal_tooltip(
    field: str,
    title: str | None = None,
    meta: Any = None,
    *,
    format: str | None = None,
) -> alt.Tooltip:
    """Build a Vega-Lite v6 temporal tooltip with clean ISO date/datetime formatting."""
    eff_title = decode_label(title) if title is not None else None
    if eff_title is None:
        dn = _meta_get(meta, "display_name")
        eff_title = decode_label(str(dn)) if isinstance(dn, str) and dn else decode_label(field)
    fmt = _iso_temporal_format(meta, format)
    return alt.Tooltip(field, type="temporal", title=eff_title, format=fmt)


def temporal_x_encoding(
    field: str,
    title: str | None = None,
    meta: Any = None,
    *,
    axis_format: str | None = None,
    time_unit: str | None = None,
    nice: bool | None = None,
    domain: Sequence[Any] | None = None,
    **kwargs: Any,
) -> alt.X:
    """Convenience helper returning a theme-free temporal `alt.X` encoding for time-series / QC / scatter plots.

    Applies clean ISO date (`%Y-%m-%d`) or datetime (`%Y-%m-%d %H:%M`) axis formatting, D11
    label decoding, and optional timezone hint from `meta`. Pair with `mark_line(clip=True)` /
    `mark_point(clip=True)` and `temporal_tooltip(...)` (or use `temporal_line(...)`).
    """
    axis_kwargs = vl_axis_format_for_meta(meta, title=title)
    if axis_format is not None:
        axis_kwargs["format"] = axis_format
    elif "format" not in axis_kwargs:
        axis_kwargs["format"] = _iso_temporal_format(meta)

    eff_title = axis_kwargs.pop("title", None)
    if eff_title is None and title is not None:
        eff_title = decode_label(title)

    enc_kwargs: dict[str, Any] = dict(kwargs)
    if eff_title is not None:
        enc_kwargs["title"] = eff_title
    if axis_kwargs:
        enc_kwargs["axis"] = alt.Axis(**axis_kwargs)
    if time_unit is not None:
        enc_kwargs["timeUnit"] = time_unit

    scale_kwargs: dict[str, Any] = {}
    if nice is not None:
        scale_kwargs["nice"] = nice
    if domain is not None:
        scale_kwargs["domain"] = list(domain)
    if scale_kwargs:
        enc_kwargs["scale"] = alt.Scale(**scale_kwargs)

    return alt.X(field, type="temporal", **enc_kwargs)


def temporal_line(
    data: Any,
    x_field: str,
    y_field: str,
    *,
    x_title: str | None = None,
    y_title: str | None = None,
    x_meta: Any = None,
    y_meta: Any = None,
    color_field: str | None = None,
    color_title: str | None = None,
    show_points: bool = True,
    width: int = 480,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Theme-free temporal line (+ optional point) chart with `clip=True` and ISO tooltip formatting."""
    x_enc = temporal_x_encoding(x_field, title=x_title, meta=x_meta)
    y_axis = vl_axis_format_for_meta(y_meta, title=y_title)
    y_eff_title = y_axis.pop("title", None)
    if y_eff_title is None:
        y_eff_title = decode_label(y_title) if y_title is not None else decode_label(y_field)
    y_type = vl_type_for_column(y_meta) if y_meta is not None else "quantitative"
    y_kwargs: dict[str, Any] = {"type": y_type, "title": y_eff_title}
    if y_axis:
        y_kwargs["axis"] = alt.Axis(**y_axis)
    y_enc = alt.Y(y_field, **y_kwargs)

    tooltips: list[alt.Tooltip] = [
        temporal_tooltip(x_field, title=x_title, meta=x_meta),
        alt.Tooltip(y_field, type=y_type, title=y_eff_title),
    ]
    base_enc: dict[str, Any] = {"x": x_enc, "y": y_enc}
    if color_field is not None:
        c_title = decode_label(color_title) if color_title is not None else decode_label(color_field)
        base_enc["color"] = alt.Color(color_field, type="nominal", title=c_title)
        tooltips.append(alt.Tooltip(color_field, type="nominal", title=c_title))

    line = alt.Chart(data).mark_line(clip=True).encode(**base_enc)
    if not show_points:
        return line.encode(tooltip=tooltips).properties(width=width, height=height)

    points = alt.Chart(data).mark_point(clip=True, filled=True, size=48).encode(
        **base_enc,
        tooltip=tooltips,
    )
    return alt.layer(line, points).properties(width=width, height=height)
