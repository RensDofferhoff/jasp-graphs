# jasp-graphs

Reusable, theme-free Grammar-of-Graphics (Altair / Vega-Lite) statistical plot builders for NEO JASP.

Part of the NEO JASP Python SDK alongside [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk).

## Highlights
- Theme-free Altair / Vega-Lite v6 statistical plot builders (`descriptives_interval`, `bar_plot`, `histogram`, `boxplot`, `qq_plot`, `raincloud`, `scatter`, `heatmap`, `scree_plot`, `residuals_plot`, `roc_curve`, `forest_plot`, `trace_plot`, `prior_and_posterior`, `bf_robustness`, `bf_sequential`, `bf_pizza`, and shared palettes).
- Full interactivity in `@jasp/results-ui` (APA/Dark theming, live Plot Editor controls, point brushing/selection via `_row_id`, automatic Arrow IPC sidecars >3,000 rows).

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
pytest tests
```
