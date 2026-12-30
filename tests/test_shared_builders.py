"""Comprehensive unit, parity, lazy-import, and strict Vega-Lite v6 tests for new `jasp-graphs` builders."""

from __future__ import annotations

import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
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


def _to_strict_json_spec(chart: alt.TopLevelMixin) -> dict[str, Any]:
    spec = chart.to_dict()
    raw = json.dumps(spec, allow_nan=False)
    assert "jasp_zoom" not in raw, "Backend specs must NEVER emit jasp_zoom"
    return json.loads(raw)


def _assert_theme_free(obj: Any) -> None:
    if isinstance(obj, dict):
        leaked = _FORBIDDEN_THEME_KEYS.intersection(obj.keys())
        assert not leaked, f"Theme keys leaked into backend Vega-Lite spec: {sorted(leaked)}"
        cfg = obj.get("config")
        if isinstance(cfg, dict):
            extra_cfg = set(cfg.keys()) - {"view"}
            assert not extra_cfg, f"Theme config leaked into backend Vega-Lite spec: {sorted(extra_cfg)}"
        for v in obj.values():
            _assert_theme_free(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_theme_free(item)


def _assert_marks_clipped(obj: Any) -> None:
    """Verify every line/area/circle/point mark in newly generated specs sets `clip: true`."""
    if isinstance(obj, dict):
        mark = obj.get("mark")
        if isinstance(mark, str):
            assert mark not in ("line", "area", "circle", "point"), f"Unclipped mark string: {mark}"
        elif isinstance(mark, dict):
            mtype = mark.get("type")
            if mtype in ("line", "area", "circle", "point"):
                assert mark.get("clip") is True, f"Mark {mtype} missing clip=True: {mark}"
        for v in obj.values():
            _assert_marks_clipped(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_marks_clipped(item)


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


# ── 1. Lazy Import & Dependency Isolation ────────────────────────────────────


def test_lazy_imports_and_zero_external_deps() -> None:
    """`import jasp_graphs` does not eagerly load `timeseries`, `flexplot`, `jasp`, `jasp_stats`, `jasp_bayes`, or `scipy`."""
    code = """
import json, sys
import jasp_graphs as jg

before = {
    "timeseries_loaded": "jasp_graphs.timeseries" in sys.modules,
    "flexplot_loaded": "jasp_graphs.flexplot" in sys.modules,
    "jasp_loaded": "jasp" in sys.modules,
    "jasp_stats_loaded": "jasp_stats" in sys.modules,
    "jasp_bayes_loaded": "jasp_bayes" in sys.modules,
    "scipy_loaded": "scipy" in sys.modules,
}

# Trigger lazy loads via both submodule and top-level function access
_ = jg.ribbon_line_chart
after_ts = {
    "timeseries_loaded": "jasp_graphs.timeseries" in sys.modules,
    "flexplot_loaded": "jasp_graphs.flexplot" in sys.modules,
}

_ = jg.flexplot.build_flexplot_chart
after_all = {
    "timeseries_loaded": "jasp_graphs.timeseries" in sys.modules,
    "flexplot_loaded": "jasp_graphs.flexplot" in sys.modules,
    "jasp_loaded": "jasp" in sys.modules,
    "jasp_stats_loaded": "jasp_stats" in sys.modules,
    "jasp_bayes_loaded": "jasp_bayes" in sys.modules,
    "scipy_loaded": "scipy" in sys.modules,
}
print(json.dumps({"before": before, "after_ts": after_ts, "after_all": after_all}))
"""
    proc = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=True)
    res = json.loads(proc.stdout)
    assert res["before"] == {
        "timeseries_loaded": False,
        "flexplot_loaded": False,
        "jasp_loaded": False,
        "jasp_stats_loaded": False,
        "jasp_bayes_loaded": False,
        "scipy_loaded": False,
    }
    assert res["after_ts"] == {"timeseries_loaded": True, "flexplot_loaded": False}
    assert res["after_all"] == {
        "timeseries_loaded": True,
        "flexplot_loaded": True,
        "jasp_loaded": False,
        "jasp_stats_loaded": False,
        "jasp_bayes_loaded": False,
        "scipy_loaded": False,
    }


# ── 2. FFT Gaussian KDE & bw_nrd0 Parity ─────────────────────────────────────


def test_fft_gaussian_kde_integral_edges_and_scales() -> None:
    rng = np.random.default_rng(42)
    samp = rng.normal(5.0, 2.0, 300)

    xg, yg, bw = jg.fft_gaussian_kde(samp, n_grid=512, cut=3.0)
    assert len(xg) == 512 and len(yg) == 512
    assert bw == pytest.approx(jg.bw_nrd0(samp), rel=1e-12)
    assert float(np.min(yg)) >= 0.0
    assert float(np.trapezoid(yg, xg)) == pytest.approx(1.0, abs=0.01)

    # Custom bw & adjust
    xg2, yg2, bw2 = jg.fft_gaussian_kde(samp, n_grid=200, bw=0.5, adjust=2.0)
    assert len(xg2) == 256  # rounded up to next power of 2
    assert bw2 == pytest.approx(1.0, rel=1e-12)
    assert float(np.trapezoid(yg2, xg2)) == pytest.approx(1.0, abs=0.01)

    # Constant array & NaN/Inf filtering
    xg_c, yg_c, bw_c = jg.fft_gaussian_kde(np.array([5.0, 5.0, 5.0, math.nan, math.inf]), n_grid=64)
    assert bw_c > 0.0 and math.isfinite(bw_c)
    assert float(np.trapezoid(yg_c, xg_c)) == pytest.approx(1.0, abs=0.02)

    # Extreme scales produce zero RuntimeWarnings
    for scale in (1e200, 1e-200):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            xs, ys, bws = jg.fft_gaussian_kde(samp * scale, n_grid=256)
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        assert bws == pytest.approx(bw * scale, rel=1e-10)
        assert float(np.trapezoid(ys, xs)) == pytest.approx(1.0, abs=0.02)

    with pytest.raises(ValueError):
        jg.fft_gaussian_kde(np.array([1.0]))


def test_fft_gaussian_kde_matches_r_stats_density() -> None:
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript not installed")
    rng = np.random.default_rng(1234)
    vals = np.concatenate([rng.normal(-1.5, 0.7, 80), rng.normal(2.2, 1.1, 120)])
    csv_vals = ",".join(f"{v:.17g}" for v in vals.tolist())
    r_code = f"""
x <- c({csv_vals})
d <- density(x, n=512, cut=3)
cat(sprintf("%.17g\\n", d$bw))
cat(paste(sprintf("%.17g", d$x), collapse=","), "\\n")
cat(paste(sprintf("%.17g", d$y), collapse=","), "\\n")
"""
    proc = subprocess.run(["Rscript", "-e", r_code], text=True, capture_output=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.strip().splitlines()]
    r_bw = float(lines[0])
    r_x = np.array([float(v) for v in lines[1].split(",")], dtype=np.float64)
    r_y = np.array([float(v) for v in lines[2].split(",")], dtype=np.float64)

    py_x, py_y, py_bw = jg.fft_gaussian_kde(vals, n_grid=512, cut=3.0)
    assert py_bw == pytest.approx(r_bw, rel=1e-12)
    assert np.allclose(py_x, r_x, rtol=1e-12, atol=1e-12)
    # Linear-binned FFT density agrees tightly with R stats::density
    assert float(np.max(np.abs(py_y - r_y))) < 5e-4


# ── 3. Unified Palettes & CSS Color Sanitizer ────────────────────────────────


def test_palettes_and_sanitize_css_color() -> None:
    # Existing resolve_palette remains 100% backward compatible
    assert jg.resolve_palette(None) is None
    assert jg.resolve_palette("default") is None
    assert jg.resolve_palette("unknown_pal") is None
    assert jg.resolve_palette("colorblind") == jg.JASP_PALETTES["colorblind"]
    assert jg.resolve_palette("colorblindAlt") == jg.JASP_PALETTES["colorblindalt"]
    assert jg.resolve_palette(["#111111", "#222222"]) == ["#111111", "#222222"]

    # sanitize_css_color
    assert jg.sanitize_css_color("#ABC") == "#ABC"
    assert jg.sanitize_css_color("#1a2B3c") == "#1a2B3c"
    assert jg.sanitize_css_color("#1a2b3c80") == "#1a2b3c80"
    assert jg.sanitize_css_color("steelblue") == "#4682B4"
    assert jg.sanitize_css_color("RED") == "#E41A1C"
    assert jg.sanitize_css_color("grey50") == "#7F7F7F"
    assert jg.sanitize_css_color("gray0") == "#000000"
    assert jg.sanitize_css_color("grey100") == "#FFFFFF"
    assert jg.sanitize_css_color("gray25") == "#404040"
    assert jg.sanitize_css_color("rebeccapurple") == "rebeccapurple"
    assert jg.sanitize_css_color("not a color; alert(1)", fallback="#123456") == "#123456"
    assert jg.sanitize_css_color(None, fallback="#ABCDEF") == "#ABCDEF"
    assert jg.sanitize_css_color("   ", fallback="#ABCDEF") == "#ABCDEF"

    # resolve_discrete_palette across JASP, ggsci, tidyplots, grayscale, custom, cycling
    for name in (
        "jasppalette",
        "jasp",
        "colorblind",
        "colorblind2",
        "colorblind3",
        "colorblindalt",
        "GGplot Default",
        "Nature",
        "AAAS",
        "Lancet",
        "JCO",
        "Tron",
        "colors_discrete_friendly",
        "colors_discrete_okabeito",
        "colors_discrete_ibm",
        "colors_continuous_viridis",
        "gray",
    ):
        cols = jg.resolve_discrete_palette(name, 10)
        assert len(cols) == 10
        assert all(c.startswith("#") for c in cols)

    assert jg.resolve_discrete_palette("Nature", 1, grayscale=True) == ["#404040"]
    gs = jg.resolve_discrete_palette("Nature", 4, grayscale=True)
    assert len(gs) == 4 and gs[0] != gs[-1]
    assert jg.resolve_discrete_palette("Nature", 3, custom_colors=["red", "#00FF00"]) == [
        "#E41A1C",
        "#00FF00",
        "#E41A1C",
    ]

    # resolve_continuous_scheme
    assert jg.resolve_continuous_scheme("colors_continuous_magma") == "magma"
    assert jg.resolve_continuous_scheme("colors_diverging_blue2red") == "redblue"
    assert jg.resolve_continuous_scheme("viridis", grayscale=True) == "greys"
    assert jg.resolve_continuous_scheme("nonexistent") == "viridis"

    # discrete_color_scale
    sc = jg.discrete_color_scale(["A", "B", "C"], "Nature")
    assert sc.to_dict() == {"domain": ["A", "B", "C"], "range": jg.EXTRA_DISCRETE_PALETTES["nature"][:3]}


# ── 4. Time-Series Builders (`timeseries.py`) ────────────────────────────────


def test_timeseries_builders_and_node_vl6_compile() -> None:
    from jasp_graphs import timeseries as ts

    rng = np.random.default_rng(7)
    n = 24
    t_num = np.arange(1, n + 1, dtype=np.float64)
    y_obs = 10.0 + 0.3 * t_num + rng.normal(0.0, 0.8, n)
    y_with_na = y_obs.tolist()
    y_with_na[8] = math.nan
    mean_v = 10.0 + 0.3 * t_num
    lo95 = mean_v - 1.6
    hi95 = mean_v + 1.6
    lo80 = mean_v - 1.0
    hi80 = mean_v + 1.0
    rids = list(range(100, 100 + n))

    # Temporal timestamps (UTC epoch seconds + ISO strings + dates)
    base_dt = datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc)
    t_epochs = [(base_dt + datetime.timedelta(days=7 * i)).timestamp() for i in range(n)]
    t_dates = [datetime.date(2025, 1, 1) + datetime.timedelta(days=7 * i) for i in range(n)]
    date_meta = {"data_type": "date", "display_name": "Week"}
    eur_meta = {"data_type": "decimal", "semantic": "currency", "currency_code": "EUR"}

    # time_axis_encoding checks
    x_q, tt_q = ts.time_axis_encoding("t", "Step", is_date=False)
    assert x_q.to_dict()["type"] == "quantitative"
    assert tt_q.to_dict()["type"] == "quantitative"
    x_t, tt_t = ts.time_axis_encoding("t", "Week", is_date=True, time_meta=date_meta)
    assert x_t.to_dict()["type"] == "temporal"
    assert tt_t.to_dict()["format"] == "%Y-%m-%d"

    # 1. Single-ribbon BSTS-style chart with observed points & hlines
    c_rib_single = ts.ribbon_line_chart(
        t_num,
        mean_v,
        lo=lo95,
        hi=hi95,
        x_label="Time",
        y_label="State",
        obs_y=y_with_na,
        row_ids=rids,
        hlines=[12.0],
        title="Aggregated State",
    )

    # 2. Temporal single-ribbon chart with epoch seconds + currency meta + selectable=False
    c_rib_date = ts.ribbon_line_chart(
        t_epochs,
        mean_v * 100.0,
        lo=lo95 * 100.0,
        hi=hi95 * 100.0,
        is_date=True,
        time_meta=date_meta,
        y_meta=eur_meta,
        x_label="Week",
        y_label="Revenue",
        obs_y=(y_obs * 100.0).tolist(),
        selectable=False,
    )
    sp_rib_date = _to_strict_json_spec(c_rib_date)
    assert "_row_id" not in json.dumps(sp_rib_date)
    assert "jasp_select" not in json.dumps(sp_rib_date)

    # 3. Multi-level forecast fan chart (95% + 80% ribbons + historical observed + split_x)
    h = 8
    fc_t = np.arange(n + 1, n + h + 1, dtype=np.float64)
    fc_mean = 10.0 + 0.3 * fc_t
    fc_lo95 = fc_mean - np.linspace(0.9, 2.5, h)
    fc_hi95 = fc_mean + np.linspace(0.9, 2.5, h)
    fc_lo80 = fc_mean - np.linspace(0.5, 1.5, h)
    fc_hi80 = fc_mean + np.linspace(0.5, 1.5, h)
    c_fan_line = ts.ribbon_line_chart(
        fc_t,
        fc_mean,
        ribbons=[(fc_lo95, fc_hi95), (fc_lo80, fc_hi80)],
        x_label="Observation step",
        y_label="Forecast",
        line_label="Forecast",
        obs_t=t_num,
        obs_y=y_with_na,
        obs_mode="line",
        split_x=float(n),
        color_palette="colorblind",
    )
    c_fan_both = ts.ribbon_line_chart(
        fc_t,
        fc_mean,
        ribbons=[{"lo": fc_lo95, "hi": fc_hi95, "opacity": 0.14}, {"lo": fc_lo80, "hi": fc_hi80, "opacity": 0.28}],
        x_label="Observation step",
        y_label="Forecast",
        line_label="Predicted",
        obs_t=t_num,
        obs_y=y_obs,
        obs_mode="both",
        row_ids=rids,
        split_x=float(n),
    )

    c_rib_line_only = ts.ribbon_line_chart(
        t_dates,
        mean_v,
        is_date=True,
        time_meta=date_meta,
        x_label="Week",
        y_label="Trend",
        vlines=[t_dates[6], t_dates[15]],
        hlines=[13.5],
        selectable=False,
    )

    # 4. time_series_chart variants (none, density, histogram, smoother, date, points-only)
    c_ts_dens = ts.time_series_chart(
        t_dates,
        y_with_na,
        row_ids=rids,
        is_date=True,
        time_meta=date_meta,
        x_label="Week",
        y_label="Score",
        plot_type="both",
        distribution="density",
        smoother_xy=(t_dates, mean_v, lo80, hi80),
    )
    c_ts_hist = ts.time_series_chart(
        t_num,
        y_obs,
        x_label="t",
        y_label="Score",
        plot_type="line",
        distribution="histogram",
        selectable=False,
    )
    c_ts_pts = ts.time_series_chart(
        t_num,
        y_obs,
        row_ids=rids,
        plot_type="points",
        distribution="none",
        selectable=True,
    )
    assert "jasp_select" in json.dumps(_to_strict_json_spec(c_ts_pts))

    # 5. acf_pacf_chart variants (stem, bar, scalar CI, Bartlett CI with lag 0, 1-lag CI, no CI)
    lags_10 = np.arange(1, 11)
    acf_vals = np.array([0.75, 0.52, 0.31, 0.18, 0.05, -0.04, -0.11, -0.08, 0.02, 0.06])
    c_acf_stem = ts.acf_pacf_chart(lags_10, acf_vals, ci_upper=0.28, title="ACF Plot", y_title="ACF")
    c_acf_bar = ts.acf_pacf_chart(
        np.arange(0, 11),
        np.concatenate([[1.0], acf_vals]),
        ci_upper=np.linspace(0.20, 0.42, 10),
        ci_lags=lags_10,
        style="bar",
        y_title="ACF (Bartlett)",
    )
    c_acf_one = ts.acf_pacf_chart([1], [0.42], ci_upper=[0.30], y_title="PACF")
    c_acf_noci = ts.acf_pacf_chart(np.arange(1, 21), np.linspace(0.5, -0.2, 20), show_ci=False, y_title="PACF")

    # 6. lag_plot_chart variants (plain, 2-tuple smoother, 4-tuple CI smoother, non-selectable, semantic y_meta)
    c_lag_plain = ts.lag_plot_chart(y_obs[:-1], y_obs[1:], lag=1, y_title="Sales", selectable=False)
    assert "_row_id" not in json.dumps(_to_strict_json_spec(c_lag_plain))
    xg_lag = np.linspace(float(y_obs.min()), float(y_obs.max()), 40)
    c_lag_ci = ts.lag_plot_chart(
        y_obs[:-2],
        y_obs[2:],
        lag=2,
        y_title="Revenue",
        smoother_xy=(xg_lag, 0.9 * xg_lag + 1.0, 0.9 * xg_lag + 0.2, 0.9 * xg_lag + 1.8),
        row_ids=rids[2:],
        y_meta=eur_meta,
    )
    assert "jasp_select" in json.dumps(_to_strict_json_spec(c_lag_ci))
    c_lag_line = ts.lag_plot_chart(
        y_obs[:-1],
        y_obs[1:],
        lag=1,
        x_title="Prev",
        y_title="Curr",
        smoother_xy=(xg_lag, xg_lag),
    )

    charts = [
        c_rib_single,
        c_rib_date,
        c_fan_line,
        c_fan_both,
        c_rib_line_only,
        c_ts_dens,
        c_ts_hist,
        c_ts_pts,
        c_acf_stem,
        c_acf_bar,
        c_acf_one,
        c_acf_noci,
        c_lag_plain,
        c_lag_ci,
        c_lag_line,
    ]
    specs = []
    for ch in charts:
        sp = _to_strict_json_spec(ch)
        _assert_theme_free(sp)
        _assert_marks_clipped(sp)
        specs.append(sp)
    _compile_vl6_node(specs)


# ── 5. Pair Bar Chart & Correlation Matrix Grid (`descriptives.py`) ──────────


def test_pair_bar_chart_and_correlation_matrix_grid() -> None:
    from scipy import stats as sp_stats

    # pair_bar_chart: exact Student-t CI parity + SE + degenerate n<2/NaN safety
    c_ci = jg.pair_bar_chart("Pre", "Post", 10.0, 12.5, 0.8, 0.9, n=20, error_type="ci", ci_level=0.95)
    sp_ci = _to_strict_json_spec(c_ci)
    ds_rows = next(iter(sp_ci["datasets"].values()))
    crit_ref = float(sp_stats.t.ppf(0.975, df=19))
    assert ds_rows[0]["ci_lo"] == pytest.approx(10.0 - crit_ref * 0.8, abs=1e-10)
    assert ds_rows[1]["ci_hi"] == pytest.approx(12.5 + crit_ref * 0.9, abs=1e-10)

    c_se = jg.pair_bar_chart(
        "Pre", "Post", 10.0, 12.5, 0.8, 0.9, n=20, error_type="se", se_label="± SE", fix_zero=False
    )
    c_deg = jg.pair_bar_chart("Pre", "Post", 10.0, 12.5, math.nan, 0.9, n=1, error_type="ci")
    sp_deg = _to_strict_json_spec(c_deg)
    assert sp_deg["mark"]["type"] == "bar"  # error bars omitted cleanly, no NaN

    # correlation_matrix_grid
    rng = np.random.default_rng(19)
    a = rng.normal(0.0, 1.0, 40)
    b = 0.65 * a + rng.normal(0.0, 0.6, 40)
    c = -0.4 * a + rng.normal(5.0, 1.2, 40)

    assert jg.correlation_matrix_grid([a], ["A"]) is None

    smat = np.array([[1.0, 0.72, -0.38], [0.72, 1.0, -0.25], [-0.38, -0.25, 1.0]])
    ci_lo = smat - 0.15
    ci_hi = np.minimum(1.0, smat + 0.15)

    g_classic = jg.correlation_matrix_grid(
        [a, b, c], ["Var A", "Var B", "Var C"], show_density=True, stat_mat=smat, stat_prefix="r"
    )
    g_ci = jg.correlation_matrix_grid(
        [a, b, c],
        ["Var A", "Var B", "Var C"],
        show_density=False,
        stat_mat=smat,
        stat_prefix="τ",
        ci_lower_mat=ci_lo,
        ci_upper_mat=ci_hi,
    )
    g_ranks = jg.correlation_matrix_grid(
        [a, b, c], ["Var A", "Var B", "Var C"], use_ranks=True, show_density=True
    )
    assert g_ranks is not None
    assert "Ranks of Var A" in json.dumps(_to_strict_json_spec(g_ranks))

    # Bayesian-style upper scatter + custom lower_panels
    gx = np.linspace(-0.95, 0.95, 40)
    prior = np.full_like(gx, 0.5)
    post = np.exp(-0.5 * ((gx - 0.6) / 0.15) ** 2)
    post /= float(np.trapezoid(post, gx))
    lower_panels = {
        (1, 0): jg.prior_and_posterior(
            gx,
            prior,
            post,
            bf10=18.2,
            median=0.6,
            ci_lower=0.3,
            ci_upper=0.85,
            show_pizza=False,
            show_savage_dickey=False,
            show_cri=False,
            width=145,
            height=145,
        )
    }
    g_bayes = jg.correlation_matrix_grid(
        [a, b], ["Var A", "Var B"], show_density=True, scatter_upper=True, lower_panels=lower_panels
    )

    # Pure-NumPy average-tie rank parity with SciPy
    from jasp_graphs.descriptives import _rankdata_average

    tied = np.array([3.0, 1.0, 2.0, 2.0, 5.0, 1.0])
    assert np.allclose(_rankdata_average(tied), sp_stats.rankdata(tied, method="average"))

    # Extreme scale safety
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        g_ext = jg.correlation_matrix_grid([a * 1e200, b * 1e200], ["BigA", "BigB"])
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert g_ext is not None

    specs = []
    for ch in (c_ci, c_se, c_deg, g_classic, g_ci, g_ranks, g_bayes, g_ext):
        assert ch is not None
        sp = _to_strict_json_spec(ch)
        if ch is not g_bayes:
            _assert_theme_free(sp)
        _assert_marks_clipped(sp)
        specs.append(sp)
    _compile_vl6_node(specs)


# ── 6. Flexplot Shared Core (`flexplot.py`) ──────────────────────────────────


def test_flexplot_helpers_and_all_chart_modes() -> None:
    from scipy import stats as sp_stats

    from jasp_graphs import flexplot as fp

    # bin_continuous
    vals = np.linspace(0.0, 9.0, 30)
    binned, labels = fp.bin_continuous(vals, n_bins=3)
    assert len(binned) == 30 and len(labels) == 3
    assert labels[0].startswith("[") and labels[1].startswith("(") and labels[2].startswith("(")
    assert set(binned) == set(labels)

    const_b, const_l = fp.bin_continuous(np.array([4.0, 4.0, 4.0]), n_bins=3)
    assert const_l == ["4"] and const_b == ["4", "4", "4"]

    tied_b, tied_l = fp.bin_continuous(np.array([1.0, 1.0, 1.0, 1.0, 5.0]), n_bins=3)
    assert len(tied_l) == 3 and len(tied_b) == 5

    # compute_panel_summary parity
    rng = np.random.default_rng(99)
    s = rng.normal(10.0, 2.5, 45)
    med, q1, q3 = fp.compute_panel_summary(s, "Quartiles")
    assert med == pytest.approx(float(np.percentile(s, 50)), abs=1e-12)
    assert q1 == pytest.approx(float(np.percentile(s, 25)), abs=1e-12)
    assert q3 == pytest.approx(float(np.percentile(s, 75)), abs=1e-12)

    mu_sd, lo_sd, hi_sd = fp.compute_panel_summary(s, "Standard deviations")
    assert hi_sd - mu_sd == pytest.approx(float(np.std(s, ddof=1)), abs=1e-12)
    assert mu_sd - lo_sd == pytest.approx(float(np.std(s, ddof=1)), abs=1e-12)

    mu_se, lo_se, hi_se = fp.compute_panel_summary(s, "Standard errors")
    ref_half = float(sp_stats.t.ppf(0.975, df=len(s) - 1) * np.std(s, ddof=1) / math.sqrt(len(s)))
    assert hi_se - mu_se == pytest.approx(ref_half, abs=1e-10)

    # beeswarm_offsets & build_label_expr
    offs = fp.beeswarm_offsets(s, 0.25, rng=42)
    assert len(offs) == len(s) and float(np.max(np.abs(offs))) <= 0.25 + 1e-12
    lbl_expr = fp.build_label_expr(["Men's", 'Quote"A'])
    assert '"Men\'s"' in lbl_expr

    # Build rich dataset for all Flexplot modes
    n = 72
    df = pl.DataFrame(
        {
            "__row_id": list(range(10, 10 + n)),
            "y": (5.0 + 0.8 * rng.normal(0.0, 1.0, n) + np.repeat([0.0, 2.0, -1.0], n // 3)).tolist(),
            "x_num": rng.normal(10.0, 3.0, n).tolist(),
            "z_num": rng.uniform(0.0, 100.0, n).tolist(),
            "x_cat": (["Control", "Low Dose", "High Dose"] * (n // 3)),
            "grp": (["A", "B"] * (n // 2)),
            "panel_c": (["Site 1", "Site 2"] * (n // 2)),
            "panel_r": (["2024"] * (n // 2) + ["2025"] * (n // 2)),
            "y_cat": (["Yes", "No", "Maybe"] * (n // 3)),
            "subj": [f"S{i % (n // 3)}" for i in range(n)],
        }
    )

    # Case 1: Univariate numeric & categorical
    ch_u_num = fp.build_flexplot_chart(df, "y")
    ch_u_cat = fp.build_flexplot_chart(df, "y_cat", level_orders={"y_cat": ["Yes", "Maybe", "No"]})

    # Case 2: Paneled univariate numeric & categorical (plus single-level panel safety!)
    ch_pu_num = fp.build_flexplot_chart(df, "y", paneled_vars=["panel_c", "panel_r"])
    ch_pu_cat = fp.build_flexplot_chart(df, "y_cat", paneled_vars=["panel_c"])
    ch_pu_one = fp.build_flexplot_chart(df.filter(pl.col("panel_c") == "Site 1"), "y", paneled_vars=["panel_c"])

    # Case 3: Categorical DV + numeric/categorical predictor + panels
    ch_cat_num = fp.build_flexplot_chart(df, "y_cat", ["x_num"], palette="Nature")
    ch_cat_pan = fp.build_flexplot_chart(df, "y_cat", ["x_cat"], ["panel_c"], palette="JCO")

    # Case 4A: Continuous DV + categorical predictor + beeswarm + related-pairs + ghost + panels
    ch_4a_rel = fp.build_flexplot_chart(
        df,
        "y",
        ["x_cat"],
        intervals="Standard errors",
        related=True,
        pair_ids=df["subj"].to_list(),
        jitx=0.12,
        jity=0.05,
    )
    ch_4a_pan = fp.build_flexplot_chart(
        df,
        "y",
        ["x_cat", "grp"],
        ["panel_c", "panel_r"],
        intervals="Standard deviations",
        palette="Nature",
        ghost=True,
    )
    ch_4a_bw = fp.build_flexplot_chart(df, "y", ["x_cat", "grp"], bw=True, selectable=False)

    # Case 4B: Continuous DV + continuous predictor + all fit types + custom smoother_fn + ghost + override curves
    callback_calls = 0

    def custom_smoother(x: np.ndarray, y: np.ndarray, method: str = "loess", ci_level: float = 0.95):
        nonlocal callback_calls
        callback_calls += 1
        xg = np.linspace(float(x.min()), float(x.max()), 30)
        slope, intercept = np.polyfit(x, y, 1)
        yh = intercept + slope * xg
        return (xg, yh, yh - 0.5, yh + 0.5)

    ch_4b_cb = fp.build_flexplot_chart(
        df,
        "y",
        ["x_num", "grp"],
        fit_type="Loess",
        confidence=True,
        palette="AAAS",
        smoother_fn=custom_smoother,
    )
    assert callback_calls == 2  # once per group ("A", "B")

    ch_4b_loess_builtin = fp.build_flexplot_chart(
        df,
        "y",
        ["x_num"],
        fit_type="Loess",
        confidence=True,
    )
    ch_4b_quad = fp.build_flexplot_chart(df, "y", ["x_num"], fit_type="Quadratic", confidence=True)
    ch_4b_cubic = fp.build_flexplot_chart(df, "y", ["x_num"], fit_type="Cubic", confidence=True, bw=True)
    ch_4b_none = fp.build_flexplot_chart(df, "y", ["x_num"], fit_type="None")
    ch_4b_pan_num = fp.build_flexplot_chart(
        df,
        "y",
        ["x_num", "z_num"],
        ["panel_c"],
        fit_type="Regression",
        confidence=True,
        ghost=True,
        palette="Lancet",
    )
    # Sparse 2x2 panel grid with an empty cell (Site 2 + 2025 removed) & grouping
    df_sparse = df.filter(~((pl.col("panel_c") == "Site 2") & (pl.col("panel_r") == "2025")))
    ch_4b_sparse = fp.build_flexplot_chart(
        df_sparse,
        "y",
        ["x_num", "grp"],
        ["panel_c", "panel_r"],
        fit_type="Regression",
        ghost=False,
    )

    # Override smooth curves (as used by visual modeling linmod/glinmod)
    xg_ov = np.linspace(float(df["x_num"].min()), float(df["x_num"].max()), 20)
    res_ov = fp.render_flexplot(
        df,
        "y",
        ["x_num"],
        override_smooth_curves={("__all__", "__all__", "__all__"): (xg_ov, 5.0 + 0.2 * xg_ov)},
    )
    assert "chart" in res_ov and res_ov["width"] > 0 and res_ov["height"] > 0

    err_empty = fp.render_flexplot(df.head(0), "y")
    assert "error" in err_empty

    charts = [
        ch_u_num,
        ch_u_cat,
        ch_pu_num,
        ch_pu_cat,
        ch_pu_one,
        ch_cat_num,
        ch_cat_pan,
        ch_4a_rel,
        ch_4a_pan,
        ch_4a_bw,
        ch_4b_cb,
        ch_4b_loess_builtin,
        ch_4b_quad,
        ch_4b_cubic,
        ch_4b_none,
        ch_4b_pan_num,
        ch_4b_sparse,
        res_ov["chart"],
    ]
    specs = []
    for ch in charts:
        sp = _to_strict_json_spec(ch)
        _assert_theme_free(sp)
        _assert_marks_clipped(sp)
        specs.append(sp)
    _compile_vl6_node(specs)
