# jasp-graphs

Reusable, theme-free Grammar-of-Graphics (**Altair / Vega-Lite v6**) statistical plot builders for NEO JASP (zero SciPy dependency).

Part of the NEO JASP Python SDK alongside [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) ([Python SDK Quickstart](https://github.com/RensDofferhoff/jasp-sdk/blob/main/docs/QUICKSTART.md)).

- **Documentation:** Read the **[Python Plotting Guide](docs/PLOTTING_GUIDE.md)** for how `jasp-graphs` works with `@jasp/results-ui`, all 21 chart builders, custom Altair recipes, and Vega-Lite v6 rules.

## Highlights
- **21 theme-free Vega-Lite v6 statistical plot builders:**
  - Descriptives: `descriptives_interval`, `bar_plot`, `qq_plot`, `raincloud`, `scatter`, `box_plot`, `likert_plot`, `pareto_plot`, `pie_plot`, `correlation_matrix`.
  - Diagnostics: `histogram`, `heatmap`, `scree_plot`, `residuals_plot`, `roc_curve`, `forest_plot`, `trace_plot`.
  - Bayesian: `prior_and_posterior`, `bf_robustness`, `bf_sequential`, `bf_pizza`, plus Jeffreys evidence helpers and shared JASP palettes (`JASP_PALETTES`, `resolve_palette`).
- **Full `@jasp/results-ui` interactivity:** Automatic APA Light / Dark / Compact theming, live Plot Editor controls, zoom/pan, `_row_id` point brushing → Desktop filters, and automatic Arrow IPC sidecars (`> 3,000` rows).

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
pytest tests
```
