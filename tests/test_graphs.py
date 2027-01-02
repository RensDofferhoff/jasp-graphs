"""Unit and Hypothesis property-based tests for `jasp-graphs` Vega-Lite plot builders."""

from __future__ import annotations

import json
import math
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import jasp_graphs as jg


def _to_strict_json_spec(chart: alt.TopLevelMixin) -> dict:
    spec = chart.to_dict()
    # Guarantee RFC 8259 JSON cleanliness (no raw NaN / Inf).
    raw = json.dumps(spec, allow_nan=False)
    return json.loads(raw)


def test_evidence_labels_and_transforms() -> None:
    assert jg.hypothesis_labels("two-sided") == ("H₁", "H₀")
    assert jg.hypothesis_labels("greater") == ("H₊", "H₀")
    assert jg.hypothesis_labels("less") == ("H₋", "H₀")

    assert jg.bf_symbol("BF10", "two-sided") == "BF₁₀"
    assert jg.bf_symbol("BF10", "greater") == "BF₊₀"
    assert jg.bf_symbol("BF01", "two-sided") == "BF₀₁"
    assert jg.bf_symbol("LogBF10", "less") == "log(BF₋₀)"
    assert jg.bf_incl_symbol("BF10") == "BFᵢₙcₗ"
    assert jg.bf_incl_symbol("BF01") == "BFₑₓcₗ"
    assert jg.bf_incl_symbol("LogBF10") == "log(BFᵢₙcₗ)"

    assert jg.bf_display_value(4.0, "BF10") == pytest.approx(4.0)
    assert jg.bf_display_value(4.0, "BF01") == pytest.approx(0.25)
    assert jg.bf_display_value(4.0, "LogBF10") == pytest.approx(math.log(4.0))
    assert math.isnan(jg.bf_display_value(math.nan, "BF10", allow_nan=True))

    assert jg.jeffreys_evidence_label(1.0) == "No evidence"
    assert jg.jeffreys_evidence_label(2.5) == "Anecdotal for H₁"
    assert jg.jeffreys_evidence_label(5.0, "greater") == "Moderate for H₊"
    assert jg.jeffreys_evidence_label(15.0) == "Strong for H₁"
    assert jg.jeffreys_evidence_label(50.0) == "Very strong for H₁"
    assert jg.jeffreys_evidence_label(250.0) == "Extreme for H₁"
    assert jg.jeffreys_evidence_label(0.05) == "Strong for H₀"


def test_extreme_bayes_factors_overflow_and_underflow() -> None:
    """Overflowing (`inf`) and underflowing (`0.0`) Bayes factors with finite `log_bf10` never raise or emit NaN/Inf JSON."""
    # Helpers: overflow (bf10 = inf, finite log_bf10 = 3130.84)
    assert math.isinf(jg.bf_display_value(math.inf, "BF10", log_bf10=3130.84))
    assert jg.bf_display_value(math.inf, "BF01", log_bf10=3130.84) == 0.0
    assert jg.bf_display_value(math.inf, "LogBF10", log_bf10=3130.84) == pytest.approx(3130.84)
    assert jg.bf_posterior_probs(math.inf, log_bf10=3130.84) == (1.0, 0.0)
    assert jg.jeffreys_evidence_label(math.inf) == "Extreme for H₁"
    assert jg.format_bf_text(math.inf, "BF10", log_bf10=3130.84) == "∞"
    assert jg.format_bf_text(math.inf, "LogBF10", log_bf10=3130.84) == "3130.840"

    # Helpers: underflow (bf10 = 0.0, finite log_bf10 = -3130.84)
    assert jg.bf_display_value(0.0, "BF10", log_bf10=-3130.84) == 0.0
    assert math.isinf(jg.bf_display_value(0.0, "BF01", log_bf10=-3130.84))
    assert jg.bf_display_value(0.0, "LogBF10", log_bf10=-3130.84) == pytest.approx(-3130.84)
    assert jg.bf_posterior_probs(0.0, log_bf10=-3130.84) == (0.0, 1.0)
    assert jg.jeffreys_evidence_label(0.0) == "Extreme for H₀"
    assert jg.format_bf_text(0.0, "BF10", log_bf10=-3130.84) == "< 1e-300"

    # Prior & posterior with bf10 = inf
    x = np.linspace(-2.0, 2.0, 40)
    prior = np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)
    post = np.exp(-0.5 * ((x - 0.5) / 0.1) ** 2) / (0.1 * math.sqrt(2.0 * math.pi))
    for bf_type in ("BF10", "BF01", "LogBF10"):
        pp = jg.prior_and_posterior(
            x,
            prior,
            post,
            bf10=math.inf,
            log_bf10=3130.84,
            median=0.5,
            ci_lower=0.49,
            ci_upper=0.51,
            bf_type=bf_type,  # type: ignore[arg-type]
        )
        _to_strict_json_spec(pp)

    # Robustness & sequential automatically fall back to log_bf10 scale cleanly
    r = np.linspace(0.05, 1.5, 20)
    log_bfs = 3130.0 + 3.0 * np.exp(-r)
    inf_bfs = np.full_like(r, math.inf)
    rob = jg.bf_robustness(
        r,
        inf_bfs,
        log_bf10=log_bfs,
        user_rscale=math.sqrt(2.0) / 2.0,
        user_bf10=math.inf,
        user_log_bf10=3130.84,
        bf_type="BF10",
    )
    rob_spec = _to_strict_json_spec(rob)
    assert "log(BF₁₀)" in json.dumps(rob_spec, ensure_ascii=False)

    seq = jg.bf_sequential(
        np.arange(10, 210, 10),
        inf_bfs,
        log_bf10=log_bfs,
        bf_type="BF10",
    )
    seq_spec = _to_strict_json_spec(seq)
    assert "log(BF₁₀)" in json.dumps(seq_spec, ensure_ascii=False)


@settings(max_examples=80)
@given(bf10=st.floats(min_value=1e-250, max_value=1e250, allow_nan=False, allow_infinity=False))
def test_bf_posterior_probs_invariants(bf10: float) -> None:
    """Posterior probabilities under equal prior odds stay in [0, 1], sum to 1, and respect monotonicity."""
    p_h1, p_h0 = jg.bf_posterior_probs(bf10)
    assert 0.0 <= p_h1 <= 1.0
    assert 0.0 <= p_h0 <= 1.0
    assert (p_h1 + p_h0) == pytest.approx(1.0, abs=1e-12)
    if bf10 > 1.0:
        assert p_h1 >= p_h0
    elif bf10 < 1.0:
        assert p_h0 >= p_h1


def test_bf_pizza_spec_and_probabilities() -> None:
    chart = jg.bf_pizza(9.0, hypothesis="greater")
    spec = _to_strict_json_spec(chart)
    assert spec["mark"]["type"] == "arc"
    datasets = spec.get("datasets", {})
    rows = next(iter(datasets.values()))
    probs = {r["hypothesis"]: r["prob"] for r in rows}
    assert probs["data | H₊"] == pytest.approx(0.9, rel=1e-12)
    assert probs["data | H₀"] == pytest.approx(0.1, rel=1e-12)


@pytest.mark.parametrize("bf_type", ["BF10", "BF01", "LogBF10"])
@pytest.mark.parametrize("hypothesis", ["two-sided", "greater", "less"])
def test_prior_and_posterior_spec_valid(bf_type: str, hypothesis: str) -> None:
    x = np.linspace(-3.0, 3.0, 80)
    prior = np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)
    post = np.exp(-0.5 * ((x - 0.8) / 0.4) ** 2) / (0.4 * math.sqrt(2.0 * math.pi))

    chart = jg.prior_and_posterior(
        x,
        prior,
        post,
        bf10=12.4,
        median=0.8,
        ci_lower=0.02,
        ci_upper=1.58,
        hypothesis=hypothesis,  # type: ignore[arg-type]
        bf_type=bf_type,  # type: ignore[arg-type]
        show_pizza=True,
    )
    spec = _to_strict_json_spec(chart)
    assert "vconcat" in spec
    assert len(spec["vconcat"]) == 2
    assert "layer" in spec["vconcat"][1]
    assert len(spec["vconcat"][1]["layer"]) >= 4


@pytest.mark.parametrize("bf_type", ["BF10", "BF01", "LogBF10"])
def test_bf_robustness_and_sequential_specs(bf_type: str) -> None:
    r = np.linspace(0.05, 1.5, 30)
    bf = 1.0 + 18.0 * np.exp(-((r - 0.6) ** 2) / 0.2)

    rob = jg.bf_robustness(
        r,
        bf,
        user_rscale=math.sqrt(2.0) / 2.0,
        bf_type=bf_type,  # type: ignore[arg-type]
        show_evidence_bands=True,
        show_pizza=True,
    )
    rob_spec = _to_strict_json_spec(rob)
    assert "vconcat" in rob_spec
    assert "layer" in rob_spec["vconcat"][1]

    seq = jg.bf_sequential(
        np.arange(4, 34),
        bf,
        bf_type=bf_type,  # type: ignore[arg-type]
        show_evidence_bands=True,
        show_pizza=True,
    )
    seq_spec = _to_strict_json_spec(seq)
    assert "vconcat" in seq_spec
    assert "layer" in seq_spec["vconcat"][1]


def test_descriptives_interval_and_composability() -> None:
    chart = jg.descriptives_interval(
        groups=["Control", "Treatment"],
        estimates=[4.5, 5.8],
        ci_lower=[4.0, 5.2],
        ci_upper=[5.0, 6.4],
        group_label="Condition",
        value_label="Score",
    )
    spec = _to_strict_json_spec(chart)
    assert "layer" in spec
    assert len(spec["layer"]) == 3

    # Verify Altair composability (authors can layer extra annotations on top!)
    composed = chart + alt.Chart(pl.DataFrame({"y": [5.0]})).mark_rule().encode(y="y:Q")
    comp_spec = _to_strict_json_spec(composed)
    assert "layer" in comp_spec


@pytest.mark.parametrize("horizontal", [False, True])
def test_raincloud_vertical_and_horizontal(horizontal: bool) -> None:
    rng = np.random.default_rng(7)
    vals = np.concatenate([rng.normal(5.0, 1.0, 30), rng.normal(6.5, 1.4, 30)])
    grps = ["Men's"] * 30 + ["Women's"] * 30
    chart = jg.raincloud(grps, vals, group_label="Group", value_label="Score", horizontal=horizontal)
    spec = _to_strict_json_spec(chart)
    assert "layer" in spec
    assert len(spec["layer"]) == 5
    # Verify apostrophe group labels are safely JSON-quoted inside Vega labelExpr.
    assert '"Men\'s"' in json.dumps(spec)

    # Verify axes remain attached when density layer is disabled.
    no_kde = jg.raincloud(
        grps,
        vals,
        group_label="Group",
        value_label="Score",
        horizontal=horizontal,
        show_density=False,
    )
    no_kde_spec = _to_strict_json_spec(no_kde)
    assert "Score" in json.dumps(no_kde_spec)
    assert "Group" in json.dumps(no_kde_spec)


def test_scatter_and_raincloud_point_selection_params() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 1.0, 20)
    y = 0.8 * x + rng.normal(0.0, 0.5, 20)
    rids = list(range(100, 120))
    sc = jg.scatter(x, y, row_ids=rids, groups=["A"] * 10 + ["B"] * 10, x_label="X", y_label="Y")
    spec = _to_strict_json_spec(sc)
    param_names = {p["name"] for p in spec.get("params", [])}
    assert "jasp_select" in param_names
    ds_values = next(iter(spec["datasets"].values()))
    assert [row["_row_id"] for row in ds_values] == rids

    rc = jg.raincloud(["A"] * 10 + ["B"] * 10, y, row_ids=rids, group_label="G", value_label="Y")
    rc_spec = _to_strict_json_spec(rc)
    rc_params = {p["name"] for p in rc_spec.get("params", [])} | {
        p["name"] for layer in rc_spec["layer"] for p in layer.get("params", [])
    }
    assert "jasp_select" in rc_params


def test_jasp_graphs_decodes_d11_labels_inside_jasp_run_context(tmp_path: Path) -> None:
    """When called inside a `jasp-sdk` RunContext, plot builders decode D11 column tokens immediately."""
    import jasp

    ds, d2t = jasp.testing.make_encoded_dataset(
        {"Reaction Time (ms)": [1.0, 2.0, 3.0, 4.0], "Condition": ["A", "A", "B", "B"]},
        tmp_path / "tok_v3",
    )
    tok_y = d2t["Reaction Time (ms)"]
    tok_g = d2t["Condition"]
    captured_specs: list[str] = []

    @jasp.analysis("DecodeGraphsCheck")
    def check_analysis(data: jasp.Dataset, opts: dict) -> jasp.Report:
        # Build charts directly with tokens and inspect their raw Altair specs BEFORE run_analysis exits.
        c1 = jg.descriptives_interval(
            ["A", "B"], [1.5, 3.5], [1.0, 3.0], [2.0, 4.0], group_label=tok_g, value_label=tok_y
        )
        c2 = jg.raincloud(["A", "A", "B", "B"], [1.0, 2.0, 3.0, 4.0], group_label=tok_g, value_label=tok_y)
        c3 = jg.scatter([1.0, 2.0], [3.0, 4.0], x_label=tok_g, y_label=tok_y)
        captured_specs.extend(
            [json.dumps(c1.to_dict()), json.dumps(c2.to_dict()), json.dumps(c3.to_dict())]
        )
        return jasp.Report()

    jasp.run_analysis(check_analysis, ds, {})
    assert len(captured_specs) == 3
    for raw in captured_specs:
        assert "jasp_enc_hex_" not in raw
        assert "Reaction Time (ms)" in raw
        assert "Condition" in raw


def test_bar_plot_with_and_without_error_bars() -> None:
    chart_err = jg.bar_plot(
        ["Control", "Treatment"],
        [4.2, 6.1],
        ci_lower=[3.5, 5.4],
        ci_upper=[4.9, 6.8],
        group_label="Condition",
        value_label="Score",
        interval_label="95% CI",
        fix_zero=True,
    )
    spec_err = _to_strict_json_spec(chart_err)
    assert "layer" in spec_err and len(spec_err["layer"]) == 2

    chart_plain = jg.bar_plot(
        ["Control", "Treatment"],
        [4.2, 6.1],
        group_label="Condition",
        value_label="Score",
        fix_zero=False,
    )
    spec_plain = _to_strict_json_spec(chart_plain)
    assert spec_plain["mark"]["type"] == "bar"


def test_qq_plot_standard_and_with_ci_band() -> None:
    rng = np.random.default_rng(123)
    resids = rng.normal(0.0, 1.0, size=35)
    rids = list(range(10, 45))

    qq = jg.qq_plot(resids, row_ids=rids)
    spec = _to_strict_json_spec(qq)
    assert "layer" in spec and len(spec["layer"]) == 2
    qq_params = {p["name"] for p in spec.get("params", [])} | {
        p["name"] for layer in spec["layer"] for p in layer.get("params", [])
    }
    assert "jasp_select" in qq_params

    qq_ci = jg.qq_plot(resids, row_ids=rids, ci_level=0.95)
    spec_ci = _to_strict_json_spec(qq_ci)
    assert "layer" in spec_ci and len(spec_ci["layer"]) == 3


def test_diagnostics_builders_and_node_vega_lite_compile() -> None:
    """Verify histogram, heatmap, scree_plot, residuals_plot, roc_curve, forest_plot, trace_plot."""
    import os
    import subprocess

    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 1.0, 60)
    rids = list(range(1, 61))

    specs = [
        _to_strict_json_spec(jg.histogram(x, show_density_curve=True, x_label="Score")),
        _to_strict_json_spec(jg.histogram(x, density=False, x_label="Score")),
        _to_strict_json_spec(
            jg.heatmap(["A", "B"], ["X", "Y"], [[1.0, -0.45], [-0.45, 1.0]], value_label="r")
        ),
        _to_strict_json_spec(
            jg.heatmap(
                ["A", "B"],
                ["X", "Y"],
                [[1.0, 0.35], [0.35, 1.0]],
                value_label="r",
                domain=(-1.0, 1.0),
            )
        ),
        _to_strict_json_spec(
            jg.heatmap(["A", "B"], ["X", "Y"], [[1.0, 0.35], [0.35, 1.0]], value_label="r")
        ),
        _to_strict_json_spec(
            jg.scree_plot([3.2, 1.4, 0.8, 0.4], simulated_eigenvalues=[1.5, 1.2, 0.9, 0.6])
        ),
        _to_strict_json_spec(jg.residuals_plot(x, 0.2 * x + rng.normal(0, 0.5, 60), row_ids=rids)),
        _to_strict_json_spec(jg.roc_curve([0.0, 0.2, 0.6, 1.0], [0.0, 0.7, 0.92, 1.0])),
        _to_strict_json_spec(
            jg.roc_curve(
                curves={
                    "Model 1": ([0.0, 0.2, 1.0], [0.0, 0.75, 1.0]),
                    "Model 2": ([0.0, 0.3, 1.0], [0.0, 0.82, 1.0]),
                }
            )
        ),
        _to_strict_json_spec(
            jg.forest_plot(
                ["Intercept", "Age", "Treatment"],
                [1.2, -0.35, 0.85],
                [0.8, -0.60, 0.40],
                [1.6, -0.10, 1.30],
                groups=["Baseline", "Covariate", "Factor"],
            )
        ),
        _to_strict_json_spec(jg.trace_plot([rng.normal(0.5, 0.1, 50), rng.normal(0.5, 0.1, 50)])),
        _to_strict_json_spec(
            jg.heatmap(
                ["s1", "s2"],
                ["m1", "m2"],
                [[0.1, 1.0], [3.5, 45.0]],
                value_label="BF10",
                log_scale=True,
                auto_text_color=True,
            )
        ),
        _to_strict_json_spec(
            jg.box_plot(
                ["Zebra"] * 25 + ["Alpha"] * 25,
                np.concatenate([rng.normal(2.0, 0.8, 25), rng.normal(3.5, 1.1, 25)]),
                group_order=["Zebra", "Alpha"],
                color_palette="colorblind",
                show_violin=True,
                show_jitter=True,
            )
        ),
        _to_strict_json_spec(
            jg.box_plot(
                ["A"] * 20 + ["B"] * 20,
                np.concatenate([rng.normal(0.0, 1.0, 20), rng.normal(1.0, 1.0, 20)]),
                horizontal=True,
                selectable=False,
            )
        ),
        _to_strict_json_spec(
            jg.likert_plot(
                ["Q1", "Q2"],
                ["SD", "D", "N", "A", "SA"],
                [[10, 15, 25, 30, 20], [5, 10, 20, 40, 25]],
                color_palette="colorblind",
            )
        ),
        _to_strict_json_spec(jg.pareto_plot(["Bug", "Feature", "Docs", "Other"], [45, 30, 15, 10])),
        _to_strict_json_spec(jg.pie_plot(["A", "B", "C"], [50, 30, 20], color_palette="viridis")),
        _to_strict_json_spec(
            jg.correlation_matrix(
                {"X": x[:30], "Y": 0.6 * x[:30] + rng.normal(0, 0.5, 30), "Z": rng.normal(10, 2, 30)}
            )
        ),
        _to_strict_json_spec(
            jg.scatter(
                x[:30],
                0.7 * x[:30] + rng.normal(0, 0.4, 30),
                groups=["G2"] * 15 + ["G1"] * 15,
                group_order=["G2", "G1"],
                color_palette="colorblindAlt",
                add_regression=True,
                show_ci=True,
                selectable=False,
            )
        ),
    ]

    repo_root = Path(__file__).resolve().parents[4]
    vl_dirs = sorted((repo_root / "web" / "node_modules").glob("**/node_modules/vega-lite"))
    if not vl_dirs:
        pytest.skip("vega-lite node_modules not present")
    # Prefer Vega-Lite v6 (ESM in Node 22) when both v5 and v6 are installed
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
        input=json.dumps(specs),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Vega-Lite compile errors/warnings:\n{proc.stderr}"


def test_audit_fixes_heatmap_bf01_show_cri_and_qq_beta_bands() -> None:
    from scipy.stats import beta as scipy_beta, norm as scipy_norm

    # 1. heatmap all-positive omits domainMid when domain doesn't span 0, preserves domainMid for domain=(-1, 1)
    hm_nodom = _to_strict_json_spec(
        jg.heatmap(["A", "B"], ["A", "B"], [[1.0, 0.4], [0.4, 1.0]], value_label="r")
    )
    hm_nodom_json = json.dumps(hm_nodom)
    assert "domainMid" not in hm_nodom_json

    hm_dom = _to_strict_json_spec(
        jg.heatmap(
            ["A", "B"],
            ["A", "B"],
            [[1.0, 0.4], [0.4, 1.0]],
            value_label="r",
            domain=(-1.0, 1.0),
        )
    )
    color_scale = hm_dom["layer"][0]["encoding"]["color"]["scale"]
    assert color_scale["domain"] == [-1.0, 1.0]
    assert color_scale["domainMid"] == 0.0

    # 2. bf_robustness with bf_type="BF01" selects argmin(log_bf10) and labels Max BF₀₁
    r = np.array([0.05, 0.5, 1.0, 1.5])
    log_bfs = np.array([-0.14, -1.2, -1.7, -1.99])  # max BF01 is at r=1.5
    rob01 = jg.bf_robustness(
        r,
        np.exp(log_bfs),
        log_bf10=log_bfs,
        user_rscale=0.707,
        bf_type="BF01",
        hypothesis="two-sided",
    )
    rob01_json = json.dumps(_to_strict_json_spec(rob01), ensure_ascii=False)
    assert "Max BF₀₁ (r = 1.500)" in rob01_json
    assert "Max BF₁₀" not in rob01_json

    # 3. prior_and_posterior show_cri / show_pizza behavior
    x = np.linspace(-3.0, 3.0, 60)
    prior = np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)
    post = np.exp(-0.5 * ((x - 0.8) / 0.4) ** 2) / (0.4 * math.sqrt(2.0 * math.pi))
    no_info = jg.prior_and_posterior(
        x,
        prior,
        post,
        bf10=5.0,
        median=0.8,
        ci_lower=0.1,
        ci_upper=1.5,
        show_pizza=False,
        show_cri=False,
    )
    no_info_spec = _to_strict_json_spec(no_info)
    assert "vconcat" not in no_info_spec

    pizza_only = jg.prior_and_posterior(
        x,
        prior,
        post,
        bf10=5.0,
        median=0.8,
        ci_lower=0.1,
        ci_upper=1.5,
        show_pizza=True,
        show_cri=False,
    )
    pizza_only_json = json.dumps(_to_strict_json_spec(pizza_only))
    assert "median =" not in pizza_only_json

    # 4. qq_plot asymmetric Beta order-statistic CI bands match Stirling (1982) / SciPy to < 1e-10
    rng = np.random.default_rng(123)
    samp = rng.normal(size=10)
    qq = jg.qq_plot(samp, ci_level=0.95)
    qq_spec = _to_strict_json_spec(qq)
    band_ds_name = qq_spec["layer"][0]["data"]["name"]
    band_rows = qq_spec["datasets"][band_ds_name]
    alpha = 0.05
    for idx, row in enumerate(band_rows, start=1):
        exp_lo = float(scipy_norm.ppf(scipy_beta.ppf(0.5 * alpha, idx, 10 - idx + 1)))
        exp_hi = float(scipy_norm.ppf(scipy_beta.ppf(1.0 - 0.5 * alpha, idx, 10 - idx + 1)))
        assert row["lo"] == pytest.approx(exp_lo, abs=1e-10)
        assert row["hi"] == pytest.approx(exp_hi, abs=1e-10)


def test_sdk_upgrade_null_x_selectable_false_clip_and_group_order() -> None:
    # 1. prior_and_posterior with custom null_x = 0.5 and median_prefix
    theta = np.linspace(0.01, 0.99, 60)
    prior = np.ones_like(theta)
    post = 6.0 * theta * (1.0 - theta)
    pp = jg.prior_and_posterior(
        theta,
        prior,
        post,
        bf10=3.5,
        median=0.52,
        ci_lower=0.25,
        ci_upper=0.78,
        null_x=0.5,
        median_prefix="median θ",
        parameter_label="Population proportion θ",
    )
    pp_spec = _to_strict_json_spec(pp)
    pp_json = json.dumps(pp_spec, ensure_ascii=False)
    assert "Prior at 0.5" in pp_json
    assert "Posterior at 0.5" in pp_json
    assert "median θ = 0.520" in pp_json
    assert pp_spec["vconcat"][1]["layer"][0]["mark"]["clip"] is True

    # 2. raincloud / qq_plot / scatter with selectable=False omit _row_id entirely
    rng = np.random.default_rng(9)
    vals = rng.normal(0.0, 1.0, 20)
    grps = ["Zebra"] * 10 + ["Alpha"] * 10
    rc_non_sel = _to_strict_json_spec(
        jg.raincloud(grps, vals, group_order=["Zebra", "Alpha"], color_palette="colorblind", selectable=False)
    )
    assert "_row_id" not in json.dumps(rc_non_sel)
    assert "jasp_select" not in json.dumps(rc_non_sel)
    assert rc_non_sel["layer"][0]["mark"]["clip"] is True

    qq_non_sel = _to_strict_json_spec(jg.qq_plot(vals, selectable=False))
    assert "_row_id" not in json.dumps(qq_non_sel)

    sc_non_sel = _to_strict_json_spec(jg.scatter(vals, vals * 2.0, selectable=False))
    assert "_row_id" not in json.dumps(sc_non_sel)

    # 3. heatmap auto_text_color sets white on extreme cells and dark on middle cells
    hm_spec = _to_strict_json_spec(
        jg.heatmap(["A", "B"], ["A", "B"], [[1.0, 0.0], [0.0, -1.0]], domain=(-1.0, 1.0), auto_text_color=True)
    )
    hm_rows = next(iter(hm_spec["datasets"].values()))
    by_val = {r["value"]: r["text_color"] for r in hm_rows}
    assert by_val[1.0] == "#ffffff"
    assert by_val[-1.0] == "#ffffff"
    assert by_val[0.0] == "#0f172a"

    # 4. Explicit color.sort preservation on reversed-appearance groups + use_color_palette=False
    rev_grps = ["1", "0", "0", "1"] * 5
    rc_rev = _to_strict_json_spec(jg.raincloud(rev_grps, vals, group_order=["0", "1"], selectable=False))
    assert rc_rev["layer"][0]["encoding"]["color"]["sort"] == ["0", "1"]
    bp_nopal = _to_strict_json_spec(
        jg.box_plot(rev_grps, vals, group_order=["0", "1"], use_color_palette=False, color_palette="colorblind")
    )
    rect_layers = [ly for ly in bp_nopal["layer"] if (ly.get("mark") == "rect" or (isinstance(ly.get("mark"), dict) and ly["mark"].get("type") == "rect"))]
    assert rect_layers and rect_layers[0]["encoding"]["color"] == {"value": "#94a3b8"}


def test_pretty_breaks_histogram_bin_edges_and_gaussian_kde() -> None:
    # Classic JASP contNormal ranges snap cleanly to integer breaks matching R base::pretty
    assert jg.pretty_breaks(-3.024, 2.179, n=7, min_n=1).tolist() == [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    assert jg.pretty_breaks(-2.337, 3.356, n=7, min_n=1).tolist() == [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    assert jg.pretty_breaks(0.0, 0.0, n=7, min_n=1).tolist() == [-1.0, 0.0]

    # Automatic histogram rules use pretty breaks covering [min, max]; manual stays exact
    x = np.linspace(-3.024, 2.179, 42)
    for method in ("sturges", "scott", "doane", "fd"):
        edges, capped = jg.histogram_bin_edges(x, bin_width_type=method)
        assert not capped
        assert edges[0] <= float(x.min())
        assert edges[-1] >= float(x.max())
        # Pretty steps are uniform and clean
        diffs = np.diff(edges)
        assert np.allclose(diffs, diffs[0], rtol=1e-12)
    edges_m, capped_m = jg.histogram_bin_edges(x, bin_width_type="manual", manual_bins=10)
    assert not capped_m
    assert len(edges_m) == 11
    assert edges_m[0] == pytest.approx(float(x.min()))
    assert edges_m[-1] == pytest.approx(float(x.max()))

    # FD 10,000 cap
    extreme = np.concatenate([np.linspace(0.0, 1e-4, 500), np.array([1e6])])
    edges_fd, capped_fd = jg.histogram_bin_edges(extreme, bin_width_type="fd")
    assert capped_fd is True
    assert len(edges_fd) == 10_001

    # Shared Gaussian KDE integrates to ~1
    rng = np.random.default_rng(7)
    samp = rng.normal(0.0, 1.0, 200)
    grid = np.linspace(-5.0, 5.0, 401)
    dens = jg.gaussian_kde(samp, grid)
    assert float(np.trapezoid(dens, grid)) == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("scale", [1e99, 1e200, 1e-100, 1e-200])
def test_extreme_scale_plots_no_overflow_warnings(scale: float) -> None:
    import warnings

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, 50) * scale
    y = (x * 0.5) + rng.normal(0.0, 0.2, 50) * scale

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        h = jg.histogram(x, show_density_curve=True)
        q = jg.qq_plot(x, standardize=True)
        sc = jg.scatter(x, y, add_regression=True, show_ci=True)
        sc_m = jg.scatter(x, y, plot_above="density", plot_right="histogram")
        edges, _ = jg.histogram_bin_edges(x, bin_width_type="scott")
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert h.to_dict() is not None
    assert q.to_dict() is not None
    assert sc.to_dict() is not None
    assert sc_m.to_dict() is not None
    assert len(edges) >= 2


def test_w7_raincloud_tails_bf_sequential_labels_and_qq_clamping() -> None:
    """Regression tests for raincloud 3*bw KDE tails, BF sequential Anecdotal centering, and Q-Q line clamping."""
    import os
    import subprocess

    # 1. Raincloud KDE tails extend by 3 * bw_nrd0 beyond [min, max] and taper smoothly to ~0
    rng = np.random.default_rng(2027)
    g1 = rng.normal(250.0, 22.0, 20)
    g2 = rng.normal(230.0, 30.0, 20)
    rc_v = jg.raincloud(["Zebra"] * 20 + ["Alpha"] * 20, np.concatenate([g1, g2]), group_order=["Zebra", "Alpha"])
    rc_v_spec = _to_strict_json_spec(rc_v)
    kde_ds = rc_v_spec["datasets"][rc_v_spec["layer"][0]["data"]["name"]]
    for g_name, arr in (("Zebra", g1), ("Alpha", g2)):
        rows = [r for r in kde_ds if r["group"] == g_name]
        assert len(rows) == 128
        bw = jg.bw_nrd0(arr)
        assert rows[0]["value"] == pytest.approx(float(arr.min()) - 3.0 * bw, rel=1e-9)
        assert rows[-1]["value"] == pytest.approx(float(arr.max()) + 3.0 * bw, rel=1e-9)
        # Tapered ends are < 1% of half-violin peak height (0.34)
        assert (rows[0]["pos_top"] - rows[0]["pos_base"]) / 0.34 < 0.01
        assert (rows[-1]["pos_top"] - rows[-1]["pos_base"]) / 0.34 < 0.01
    assert rc_v_spec["layer"][0]["encoding"]["y"]["scale"]["nice"] == 5
    assert rc_v_spec["layer"][0]["encoding"]["y"]["axis"]["tickCount"] == 5

    diff_vals = rng.normal(-1.8, 1.1, 16)
    rc_h = jg.raincloud(["pair_a - pair_b"] * 16, diff_vals, horizontal=True)
    rc_h_spec = _to_strict_json_spec(rc_h)
    assert rc_h_spec["layer"][0]["encoding"]["x"]["scale"]["nice"] == 5
    assert rc_h_spec["layer"][0]["encoding"]["x"]["axis"]["tickCount"] == 5

    # 2. BF sequential Jeffreys labels sit at true band midpoints (sqrt(1/3), sqrt(3)) with baseline="middle"
    _, lbl_bf10 = jg.jeffreys_thresholds_df(0.6989, 8.5e7, bf_type="BF10", hypothesis="two-sided")
    pos_bf10 = dict(zip(lbl_bf10["evidence"].to_list(), lbl_bf10["y"].to_list()))
    assert pos_bf10["Anecdotal (H₁)"] == pytest.approx(math.sqrt(3.0), rel=1e-12)
    assert pos_bf10["Anecdotal (H₀)"] == pytest.approx(math.sqrt(1.0 / 3.0), rel=1e-12)

    _, lbl_bf01 = jg.jeffreys_thresholds_df(3.6e-9, 1.307, bf_type="BF01", hypothesis="greater")
    pos_bf01 = dict(zip(lbl_bf01["evidence"].to_list(), lbl_bf01["y"].to_list()))
    assert pos_bf01["Anecdotal (H₀)"] == pytest.approx(math.sqrt(3.0), rel=1e-12)
    assert pos_bf01["Anecdotal (H₊)"] == pytest.approx(math.sqrt(1.0 / 3.0), rel=1e-12)

    _, lbl_log = jg.jeffreys_thresholds_df(-0.35, 2.0, bf_type="LogBF10", hypothesis="two-sided")
    pos_log = dict(zip(lbl_log["evidence"].to_list(), lbl_log["y"].to_list()))
    assert pos_log["Anecdotal (H₁)"] == pytest.approx(0.5 * math.log(3.0), rel=1e-12)
    assert pos_log["Anecdotal (H₀)"] == pytest.approx(-0.5 * math.log(3.0), rel=1e-12)

    # Extreme overflow safeguard (no 10**309 OverflowError)
    jg.jeffreys_thresholds_df(1.0, 1.5e308, bf_type="BF10", hypothesis="two-sided")

    seq_bf10 = jg.bf_sequential(np.arange(2, 61), np.geomspace(0.7, 8.5e7, 59), bf_type="BF10", hypothesis="two-sided")
    seq_bf01 = jg.bf_sequential(np.arange(1, 61), np.geomspace(0.76, 2.8e8, 60), bf_type="BF01", hypothesis="greater")
    seq_bf10_spec = _to_strict_json_spec(seq_bf10)
    seq_bf01_spec = _to_strict_json_spec(seq_bf01)
    for sp in (seq_bf10_spec, seq_bf01_spec):
        text_layers = [
            ly for ly in sp["vconcat"][1]["layer"]
            if isinstance(ly.get("mark"), dict) and ly["mark"].get("type") == "text"
        ]
        assert len(text_layers) == 1
        assert text_layers[0]["mark"]["baseline"] == "middle"

    # 3. Q-Q reference line clamped strictly to [min(theo), max(theo)] despite extreme outlier
    outlier_vals = np.array(
        [-0.87, -0.68, -0.61, -0.53, -0.51, -0.45, -0.34, -0.28, -0.23, -0.20, -0.02, 0.06, 0.32, 0.39, 0.64, 3.42]
    )
    qq_out = jg.qq_plot(outlier_vals, standardize=False, ci_level=0.95)
    qq_spec = _to_strict_json_spec(qq_out)
    # Layer 0 = CI band, Layer 1 = ref_line, Layer 2 = points
    ref_rows = qq_spec["datasets"][qq_spec["layer"][1]["data"]["name"]]
    pts_rows = qq_spec["datasets"][qq_spec["layer"][2]["data"]["name"]]
    theo_vals = [r["theoretical"] for r in pts_rows]
    assert ref_rows[0]["x"] == pytest.approx(min(theo_vals), rel=1e-12)
    assert ref_rows[1]["x"] == pytest.approx(max(theo_vals), rel=1e-12)
    assert ref_rows[1]["x"] < 2.0
    assert qq_spec["layer"][2]["encoding"]["x"]["scale"]["nice"] == 5
    assert qq_spec["layer"][2]["encoding"]["y"]["scale"]["nice"] == 5
    assert qq_spec["layer"][2]["encoding"]["y"]["axis"]["tickCount"] == 5

    # Strict Node VL6 compile check (0 errors, 0 warnings) on all generated specs
    specs = [
        rc_v_spec,
        rc_h_spec,
        _to_strict_json_spec(jg.raincloud(["A"] * 10, diff_vals[:10], show_density=False)),
        seq_bf10_spec,
        seq_bf01_spec,
        _to_strict_json_spec(jg.bf_sequential(np.arange(2, 20), np.geomspace(0.7, 50.0, 18), bf_type="LogBF10")),
        qq_spec,
        _to_strict_json_spec(jg.qq_plot(outlier_vals, standardize=True, ci_level=None, selectable=False)),
    ]
    repo_root = Path(__file__).resolve().parents[4]
    vl_dirs = sorted((repo_root / "web" / "node_modules").glob("**/node_modules/vega-lite"))
    if not vl_dirs:
        pytest.skip("vega-lite node_modules not present")
    vl_v6 = [d for d in vl_dirs if "vega-lite@6" in str(d)]
    node_mods = str((vl_v6[0] if vl_v6 else vl_dirs[0]).parent)
    js_script = """
(async () => {
  const fs = require("fs"), path = require("path"), { pathToFileURL } = require("url");
  const nm = process.env.NODE_PATH;
  const vl = await import(pathToFileURL(path.join(nm, "vega-lite/build/index.js")).href);
  const vm = await import(pathToFileURL(path.join(nm, "vega/build/vega.module.js")).href);
  const vega = vm.default && vm.default.parse ? vm.default : vm;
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
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(specs, allow_nan=False),
        text=True,
        capture_output=True,
        env=dict(os.environ, NODE_PATH=node_mods),
        check=False,
    )
    assert proc.returncode == 0, f"Vega-Lite v6 compile errors/warnings:\n{proc.stderr}"
