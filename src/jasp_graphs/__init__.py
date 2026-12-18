"""Shared JASP grammar-of-graphics builders emitting theme-free Altair / Vega-Lite charts."""

from ._labels import decode_label
from ._palettes import JASP_PALETTES, resolve_palette
from .bayesian import bf_pizza, bf_robustness, bf_sequential, prior_and_posterior
from .descriptives import (
    bar_plot,
    box_plot,
    correlation_matrix,
    descriptives_interval,
    likert_plot,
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
    bf_posterior_probs,
    bf_symbol,
    format_bf_text,
    hypothesis_labels,
    jeffreys_evidence_label,
    jeffreys_thresholds_df,
)

__all__ = [
    "BFType",
    "Hypothesis",
    "JASP_PALETTES",
    "bar_plot",
    "bf_display_value",
    "bf_pizza",
    "bf_posterior_probs",
    "bf_robustness",
    "bf_sequential",
    "bf_symbol",
    "box_plot",
    "correlation_matrix",
    "decode_label",
    "descriptives_interval",
    "forest_plot",
    "format_bf_text",
    "heatmap",
    "histogram",
    "hypothesis_labels",
    "jeffreys_evidence_label",
    "jeffreys_thresholds_df",
    "likert_plot",
    "pareto_plot",
    "pie_plot",
    "prior_and_posterior",
    "qq_plot",
    "raincloud",
    "residuals_plot",
    "resolve_palette",
    "roc_curve",
    "scatter",
    "scree_plot",
    "trace_plot",
]
