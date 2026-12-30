"""Shared JASP grammar-of-graphics builders emitting theme-free Altair / Vega-Lite charts."""

from __future__ import annotations

import importlib
from typing import Any

from ._labels import decode_label
from ._palettes import (
    CONTINUOUS_SCHEME_MAP,
    EXTRA_DISCRETE_PALETTES,
    JASP_PALETTES,
    R_NAMED_COLORS,
    discrete_color_scale,
    resolve_continuous_scheme,
    resolve_discrete_palette,
    resolve_palette,
    sanitize_css_color,
)
from .bayesian import bf_pizza, bf_robustness, bf_sequential, marginal_posterior, prior_and_posterior
from .binning import bw_nrd0, fft_gaussian_kde, gaussian_kde, histogram_bin_edges, pretty_breaks
from .descriptives import (
    bar_plot,
    box_plot,
    correlation_matrix,
    correlation_matrix_grid,
    descriptives_interval,
    frequency_bar,
    likert_plot,
    multi_series_interval,
    pair_bar_chart,
    pareto_plot,
    pie_plot,
    qq_plot,
    raincloud,
    scatter,
)
from .diagnostics import (
    forest_plot,
    heatmap,
    histogram,
    residuals_plot,
    roc_curve,
    scree_plot,
    trace_plot,
)
from .evidence import (
    BFType,
    Hypothesis,
    bf_display_value,
    bf_incl_symbol,
    bf_posterior_probs,
    bf_symbol,
    format_bf_text,
    hypothesis_labels,
    jeffreys_evidence_label,
    jeffreys_thresholds_df,
)
from .formats import (
    temporal_line,
    temporal_tooltip,
    temporal_x_encoding,
    vl_axis_format_for_meta,
    vl_type_for_column,
)

# Lazily loaded heavy submodules & their exported symbols (keeps `import jasp_graphs` fast)
_LAZY_SUBMODULES: frozenset[str] = frozenset({"flexplot", "timeseries"})
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # timeseries
    "time_axis_encoding": ("timeseries", "time_axis_encoding"),
    "ribbon_line_chart": ("timeseries", "ribbon_line_chart"),
    "time_series_chart": ("timeseries", "time_series_chart"),
    "acf_pacf_chart": ("timeseries", "acf_pacf_chart"),
    "lag_plot_chart": ("timeseries", "lag_plot_chart"),
    # flexplot
    "beeswarm_offsets": ("flexplot", "beeswarm_offsets"),
    "bin_continuous": ("flexplot", "bin_continuous"),
    "build_flexplot_chart": ("flexplot", "build_flexplot_chart"),
    "build_label_expr": ("flexplot", "build_label_expr"),
    "compute_panel_summary": ("flexplot", "compute_panel_summary"),
    "render_flexplot": ("flexplot", "render_flexplot"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        submod_name, attr_name = target
        mod = importlib.import_module(f".{submod_name}", __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals().keys()))


__all__ = [
    "BFType",
    "CONTINUOUS_SCHEME_MAP",
    "EXTRA_DISCRETE_PALETTES",
    "Hypothesis",
    "JASP_PALETTES",
    "R_NAMED_COLORS",
    "acf_pacf_chart",
    "bar_plot",
    "beeswarm_offsets",
    "bf_display_value",
    "bf_incl_symbol",
    "bf_pizza",
    "bf_posterior_probs",
    "bf_robustness",
    "bf_sequential",
    "bf_symbol",
    "bin_continuous",
    "box_plot",
    "build_flexplot_chart",
    "build_label_expr",
    "bw_nrd0",
    "compute_panel_summary",
    "correlation_matrix",
    "correlation_matrix_grid",
    "decode_label",
    "descriptives_interval",
    "discrete_color_scale",
    "fft_gaussian_kde",
    "flexplot",
    "forest_plot",
    "format_bf_text",
    "frequency_bar",
    "gaussian_kde",
    "heatmap",
    "histogram",
    "histogram_bin_edges",
    "hypothesis_labels",
    "jeffreys_evidence_label",
    "jeffreys_thresholds_df",
    "lag_plot_chart",
    "likert_plot",
    "marginal_posterior",
    "multi_series_interval",
    "pair_bar_chart",
    "pareto_plot",
    "pie_plot",
    "pretty_breaks",
    "prior_and_posterior",
    "qq_plot",
    "raincloud",
    "render_flexplot",
    "residuals_plot",
    "resolve_continuous_scheme",
    "resolve_discrete_palette",
    "resolve_palette",
    "ribbon_line_chart",
    "roc_curve",
    "sanitize_css_color",
    "scatter",
    "scree_plot",
    "temporal_line",
    "temporal_tooltip",
    "temporal_x_encoding",
    "time_axis_encoding",
    "time_series_chart",
    "timeseries",
    "trace_plot",
    "vl_axis_format_for_meta",
    "vl_type_for_column",
]
