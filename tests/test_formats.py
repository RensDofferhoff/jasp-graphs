"""Tests for Vega-Lite v6 type mapping, semantic axis formatters, and temporal encodings in `jasp-graphs`."""

from __future__ import annotations

import datetime
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import altair as alt
import polars as pl
import pytest

import jasp_graphs as jg

_FORBIDDEN_THEME_KEYS = frozenset(
    {
        "labelColor",
        "titleColor",
        "gridColor",
        "domainColor",
        "tickColor",
        "labelFont",
        "titleFont",
        "labelFontSize",
        "titleFontSize",
        "background",
        "font",
        "fontSize",
    }
)


def _assert_theme_free(obj: Any) -> None:
    if isinstance(obj, dict):
        leaked = _FORBIDDEN_THEME_KEYS.intersection(obj.keys())
        assert not leaked, f"Theme keys leaked into backend Vega-Lite spec: {sorted(leaked)}"
        # Altair's default theme emits only config.view.{continuousWidth,continuousHeight};
        # forbid any axis/title/legend/range/background theme config overrides.
        cfg = obj.get("config")
        if isinstance(cfg, dict):
            extra_cfg = set(cfg.keys()) - {"view"}
            assert not extra_cfg, f"Theme config leaked into backend Vega-Lite spec: {sorted(extra_cfg)}"
        for v in obj.values():
            _assert_theme_free(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_theme_free(item)


def _compile_vl6_node(specs: list[dict[str, Any]]) -> None:
    repo_root = Path(__file__).resolve().parents[4]
    vl_dirs = sorted((repo_root / "web" / "node_modules").glob("**/node_modules/vega-lite"))
    if not vl_dirs:
        pytest.skip("vega-lite node_modules not present")
    vl_v6 = [d for d in vl_dirs if "vega-lite@6" in str(d)]
    node_mods = str((vl_v6[0] if vl_v6 else vl_dirs[0]).parent)
    js_script = """
(async () => {
  const fs = require("fs");
  const path = require("path");
  const { pathToFileURL } = require("url");
  const nodeMods = process.env.NODE_PATH;
  const vlEntry = path.join(nodeMods, "vega-lite/build/index.js");
  const vegaEntry = fs.existsSync(path.join(nodeMods, "vega/build/vega.module.js"))
    ? path.join(nodeMods, "vega/build/vega.module.js")
    : path.join(nodeMods, "vega/build/vega.js");
  let vl, vega;
  try {
    vl = await import(pathToFileURL(vlEntry).href);
  } catch {
    vl = require("vega-lite");
  }
  try {
    const vm = await import(pathToFileURL(vegaEntry).href);
    vega = vm.default && vm.default.parse ? vm.default : vm;
  } catch {
    vega = require("vega");
  }
  const specs = JSON.parse(fs.readFileSync(0, "utf8"));
  let errs = 0, warns = 0;
  for (let i = 0; i < specs.length; i++) {
    const logger = {
      level: () => 4,
      warn: (...a) => { warns++; console.error("WARN", i, ...a); },
      error: (...a) => { errs++; console.error("ERR", i, ...a); },
      info: () => {}, debug: () => {}
    };
    const c = vl.compile(specs[i], { logger });
    vega.parse(c.spec);
  }
  if (errs > 0 || warns > 0) process.exit(1);
})();
"""
    env = dict(os.environ, NODE_PATH=node_mods)
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(specs, allow_nan=False),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Vega-Lite v6 compile errors/warnings:\n{proc.stderr}"


def test_vl_type_for_column_across_meta_polars_v3_and_strings() -> None:
    import jasp

    # ColumnMeta dataclass
    assert jg.vl_type_for_column(jasp.ColumnMeta("d", "D", "scale", "date")) == "temporal"
    assert jg.vl_type_for_column(jasp.ColumnMeta("dt", "DT", "scale", "datetime")) == "temporal"
    assert jg.vl_type_for_column(jasp.ColumnMeta("x", "X", "scale", "float64")) == "quantitative"
    assert jg.vl_type_for_column(jasp.ColumnMeta("n", "N", "scale", "int64")) == "quantitative"
    assert jg.vl_type_for_column(jasp.ColumnMeta("m", "M", "scale", "decimal")) == "quantitative"
    assert jg.vl_type_for_column(jasp.ColumnMeta("du", "DU", "scale", "duration")) == "quantitative"
    assert jg.vl_type_for_column(jasp.ColumnMeta("t", "T", "scale", "time")) == "quantitative"
    assert jg.vl_type_for_column(jasp.ColumnMeta("b", "B", "nominal", "boolean")) == "nominal"
    assert jg.vl_type_for_column(jasp.ColumnMeta("c", "C", "nominal", "categorical")) == "nominal"
    assert jg.vl_type_for_column(jasp.ColumnMeta("o", "O", "ordinal", "categorical")) == "ordinal"
    assert jg.vl_type_for_column(jasp.ColumnMeta("s", "S", "nominal", "text")) == "nominal"

    # Dicts (both wire names and canonical `jasp-table-v3` physical names)
    assert jg.vl_type_for_column({"data_type": "date", "measure": "scale"}) == "temporal"
    assert jg.vl_type_for_column({"data_type": "date32", "measure": "scale"}) == "temporal"
    assert jg.vl_type_for_column({"data_type": "timestamp", "measure": "scale"}) == "temporal"
    assert jg.vl_type_for_column({"data_type": "decimal128", "measure": "scale"}) == "quantitative"
    assert jg.vl_type_for_column({"data_type": "time64", "measure": "ordinal"}) == "quantitative"
    assert jg.vl_type_for_column({"data_type": "categorical", "measure": "ordinal"}) == "ordinal"
    assert jg.vl_type_for_column({"data_type": "dictionary", "measure": "ordinal"}) == "ordinal"
    assert jg.vl_type_for_column({"data_type": "dictionary", "measure": "nominal"}) == "nominal"
    assert jg.vl_type_for_column({"data_type": "utf8", "measure": "nominal"}) == "nominal"

    # Polars dtypes & Series
    assert jg.vl_type_for_column(pl.Date) == "temporal"
    assert jg.vl_type_for_column(pl.Datetime("us", "UTC")) == "temporal"
    assert jg.vl_type_for_column(pl.Duration("us")) == "quantitative"
    assert jg.vl_type_for_column(pl.Decimal(38, 6)) == "quantitative"
    assert jg.vl_type_for_column(pl.Int64) == "quantitative"
    assert jg.vl_type_for_column(pl.Boolean) == "nominal"
    assert jg.vl_type_for_column(pl.Enum(["A", "B"])) == "nominal"
    assert jg.vl_type_for_column(pl.Series("d", [datetime.date(2026, 1, 1)])) == "temporal"

    # Strings
    assert jg.vl_type_for_column("date") == "temporal"
    assert jg.vl_type_for_column("date32") == "temporal"
    assert jg.vl_type_for_column("datetime") == "temporal"
    assert jg.vl_type_for_column("timestamp") == "temporal"
    assert jg.vl_type_for_column("decimal128") == "quantitative"
    assert jg.vl_type_for_column("duration") == "quantitative"
    assert jg.vl_type_for_column("ordinal") == "ordinal"
    assert jg.vl_type_for_column("text") == "nominal"
    assert jg.vl_type_for_column("utf8") == "nominal"


def test_vl_axis_format_for_meta_all_semantics_and_theme_free() -> None:
    import jasp

    # Currency: USD ($), EUR (€), GBP (£), JPY (¥, 0 dec), CHF (ISO code + space)
    ax_usd = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("a", "Sales", "scale", "decimal", semantic="currency", currency_code="USD")
    )
    assert "$" in ax_usd["labelExpr"]
    assert ",.2f" in ax_usd["labelExpr"]
    assert ax_usd["title"] == "Sales (USD)"
    _assert_theme_free(ax_usd)

    ax_eur = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("a", "Revenue", "scale", "decimal", semantic="currency", currency_code="EUR")
    )
    assert "€" in ax_eur["labelExpr"]
    assert ax_eur["title"] == "Revenue (EUR)"
    _assert_theme_free(ax_eur)

    ax_gbp = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("a", "Price", "scale", "decimal", semantic="currency", currency_code="GBP")
    )
    assert "£" in ax_gbp["labelExpr"]

    ax_jpy = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("a", "Cost", "scale", "decimal", semantic="currency", currency_code="JPY")
    )
    assert "¥" in ax_jpy["labelExpr"]
    assert ",.0f" in ax_jpy["labelExpr"]

    ax_chf = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("a", "Balance", "scale", "decimal", semantic="currency", currency_code="CHF")
    )
    assert "CHF " in ax_chf["labelExpr"]

    # Percent
    ax_pct = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("p", "Rate", "scale", "float64", semantic="percent")
    )
    assert ax_pct == {"format": ".1%", "title": "Rate"}
    _assert_theme_free(ax_pct)

    # Unit (avoids duplicate suffix if title already contains it)
    ax_unit = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("u", "Diameter", "scale", "float64", semantic="unit", unit_label="mm")
    )
    assert ax_unit == {"title": "Diameter (mm)"}
    ax_unit_nodup = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("u", "Diameter (mm)", "scale", "float64", semantic="unit", unit_label="mm")
    )
    assert ax_unit_nodup == {"title": "Diameter (mm)"}

    # Date & Datetime
    ax_date = jg.vl_axis_format_for_meta(jasp.ColumnMeta("d", "Order Date", "scale", "date"))
    assert ax_date == {"format": "%Y-%m-%d", "title": "Order Date"}

    ax_dt = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("dt", "Timestamp", "scale", "datetime", timezone="Europe/Amsterdam")
    )
    assert ax_dt == {"format": "%Y-%m-%d %H:%M", "title": "Timestamp (Europe/Amsterdam)"}

    # Duration
    ax_dur = jg.vl_axis_format_for_meta(
        jasp.ColumnMeta("du", "Cycle Time", "scale", "duration", duration_unit="h")
    )
    assert " h" in ax_dur["labelExpr"]
    assert ax_dur["title"] == "Cycle Time (h)"
    _assert_theme_free(ax_dur)

    # Time of day
    ax_time = jg.vl_axis_format_for_meta(jasp.ColumnMeta("tm", "Shift Time", "scale", "time"))
    assert "labelExpr" in ax_time
    assert ax_time["title"] == "Shift Time"
    _assert_theme_free(ax_time)


def test_temporal_encodings_and_all_axis_formats_compile_in_vega_lite_v6() -> None:
    import jasp

    df_dates = pl.DataFrame(
        {
            "order_date": [datetime.date(2026, 1, 1), datetime.date(2026, 1, 8), datetime.date(2026, 1, 15)],
            "revenue": [1250.5, 1890.0, 1620.75],
            "rate": [0.125, 0.25, 0.18],
            "length": [10.2, 11.5, 10.8],
            "elapsed": [1.5, 2.25, 3.0],
            "tod_secs": [28800.0, 43200.0, 61200.0],
        }
    )
    df_ts = pl.DataFrame(
        {
            "ts": [
                datetime.datetime(2026, 1, 1, 9, 0, tzinfo=datetime.timezone.utc),
                datetime.datetime(2026, 1, 1, 12, 30, tzinfo=datetime.timezone.utc),
                datetime.datetime(2026, 1, 1, 16, 45, tzinfo=datetime.timezone.utc),
            ],
            "val": [100.0, 140.0, 125.0],
        }
    )

    m_date = jasp.ColumnMeta("order_date", "Order Date", "scale", "date")
    m_dt = jasp.ColumnMeta("ts", "Event Time", "scale", "datetime", timezone="Europe/Amsterdam")
    m_eur = jasp.ColumnMeta("revenue", "Revenue", "scale", "decimal", semantic="currency", currency_code="EUR")
    m_jpy = jasp.ColumnMeta("revenue", "Revenue", "scale", "decimal", semantic="currency", currency_code="JPY")
    m_chf = jasp.ColumnMeta("revenue", "Revenue", "scale", "decimal", semantic="currency", currency_code="CHF")
    m_pct = jasp.ColumnMeta("rate", "Conversion", "scale", "float64", semantic="percent")
    m_unit = jasp.ColumnMeta("length", "Width", "scale", "float64", semantic="unit", unit_label="mm")
    m_dur = jasp.ColumnMeta("elapsed", "Duration", "scale", "duration", duration_unit="h")
    m_time = jasp.ColumnMeta("tod_secs", "Clock", "scale", "time")

    c_line = jg.temporal_line(df_dates, "order_date", "revenue", x_meta=m_date, y_meta=m_eur)
    c_line_spec = c_line.to_dict()
    assert c_line_spec["layer"][0]["mark"]["clip"] is True
    assert c_line_spec["layer"][1]["mark"]["clip"] is True
    _assert_theme_free(c_line_spec)

    c_dt = (
        alt.Chart(df_ts)
        .mark_line(clip=True)
        .encode(
            x=jg.temporal_x_encoding("ts", "Event Time", meta=m_dt),
            y=alt.Y("val:Q", axis=alt.Axis(**jg.vl_axis_format_for_meta(m_chf))),
            tooltip=[jg.temporal_tooltip("ts", "Event Time", meta=m_dt), alt.Tooltip("val:Q")],
        )
    )
    c_jpy = (
        alt.Chart(df_dates)
        .mark_point(clip=True)
        .encode(
            x=jg.temporal_x_encoding("order_date", meta=m_date),
            y=alt.Y("revenue:Q", axis=alt.Axis(**jg.vl_axis_format_for_meta(m_jpy))),
        )
    )
    c_pct = (
        alt.Chart(df_dates)
        .mark_bar(clip=True)
        .encode(
            x=jg.temporal_x_encoding("order_date", meta=m_date),
            y=alt.Y("rate:Q", axis=alt.Axis(**jg.vl_axis_format_for_meta(m_pct))),
        )
    )
    c_unit = (
        alt.Chart(df_dates)
        .mark_line(clip=True)
        .encode(
            x=jg.temporal_x_encoding("order_date", meta=m_date),
            y=alt.Y("length:Q", axis=alt.Axis(**jg.vl_axis_format_for_meta(m_unit))),
        )
    )
    c_dur = (
        alt.Chart(df_dates)
        .mark_line(clip=True)
        .encode(
            x=jg.temporal_x_encoding("order_date", meta=m_date),
            y=alt.Y("elapsed:Q", axis=alt.Axis(**jg.vl_axis_format_for_meta(m_dur))),
        )
    )
    c_time = (
        alt.Chart(df_dates)
        .mark_point(clip=True)
        .encode(
            x=jg.temporal_x_encoding("order_date", meta=m_date),
            y=alt.Y("tod_secs:Q", axis=alt.Axis(**jg.vl_axis_format_for_meta(m_time))),
        )
    )

    specs = [c.to_dict() for c in (c_line, c_dt, c_jpy, c_pct, c_unit, c_dur, c_time)]
    for sp in specs:
        _assert_theme_free(sp)
        # Guarantee strict RFC 8259 JSON
        json.dumps(sp, allow_nan=False)

    _compile_vl6_node(specs)
