# Python Plotting Guide (`jasp-graphs`)

`jasp-graphs` provides 21 theme-free, APA-ready **Altair / Vega-Lite v6** statistical plot builders for NEO JASP with **zero SciPy dependency** (pure `altair` + `numpy` + `polars`).

---

## 1. How the Plot Architecture Works

```text
jasp-graphs / Altair (Python)         jasp.Report.plot()                 @jasp/results-ui (WebEngine)
──────────────────────────────  ───►  ──────────────────────────  ───►   ───────────────────────────────
Theme-free Vega-Lite v6 Chart         • to_dict(validate=False)          • APA Light / Dark / Compact theme
• clip=True on curves/points          • >3,000 rows -> .arrow sidecar    • Live Plot Editor (<16 ms, no rerun)
• _row_id + jasp_select               • D11 label decoding               • Auto-injected jasp_zoom & pan
• Optional JASP color_palette         • Stamps rowCount & selectable     • SVG (<=3k) / WebGPU -> Canvas (>3k)
                                                                         • Point brushing -> Desktop Filter
```

**Why this matters when writing plots:**
1. **Stay theme-free:** Don't hardcode `background`, font families, or `configure_axis()` colors — `@jasp/results-ui` applies the active APA Light / Dark / Compact theme dynamically.
2. **Never emit `jasp_zoom`:** The frontend injects and hoists `jasp_zoom` automatically across unit, layered, and marginal concat layouts.
3. **Always clip marks (`clip=True`):** Curves, KDE ridges, regression bands, and scatter points must set `clip=True` so zooming or setting custom axis min/max in the Plot Editor never draws outside the plot frame.
4. **Preserve factor level order:** Always pass `group_order=jasp.factor_levels(df[col])` so non-alphabetical Arrow Dictionary orders (`["High", "Medium", "Low"]`) stay intact.
5. **Enable brushing with `_row_id`:** Pass `row_ids=df["__row_id"].to_list()` (from `view.to_polars(include_row_id=True)`) and `selectable=True`. When `selectable=False`, `_row_id` is omitted so the selection bar never appears on synthetic/summary plots.
6. **Large datasets (`> 3,000` rows):** Keep your Polars/Pandas DataFrame attached to the Altair chart — `report.plot()` automatically externalizes tables above `3,000` rows to uncompressed Arrow IPC sidecars (`JASP_PLOT_ARROW_MIN_ROWS`) decoded in the browser via `@uwdata/flechette`.

---

## 2. Complete Chart Catalog (21 Builders)

### Descriptives & Distributions (`jasp_graphs.descriptives`)

| Function | Purpose & Key Arguments | Brushing (`_row_id`) |
|---|---|---|
| `descriptives_interval(groups, estimates, ci_lower, ci_upper, ...)` | Group means/estimates with error bars & optional connecting line | — |
| `bar_plot(groups, estimates, ci_lower=None, ci_upper=None, fix_zero=True, ...)` | Bar chart with optional CI error bars | — |
| `qq_plot(residuals, row_ids=None, standardize=True, ci_level=None, ...)` | Normal Q-Q plot with exact asymmetric Beta order-statistic CI bands | Yes |
| `raincloud(groups, values, row_ids=None, group_order=None, horizontal=False, ...)` | Half-violin KDE ridge + boxplot + deterministic jittered points | Yes |
| `scatter(x, y, row_ids=None, groups=None, add_regression=False, show_ci=False, ...)` | Scatter plot with optional per-group OLS line + 95% CI ribbon | Yes |
| `box_plot(groups, values, row_ids=None, show_violin=False, show_jitter=False, ...)` | Boxplot with optional violin overlay, jitter, and outlier selection | Yes |
| `likert_plot(items, categories, percentages, ...)` | Diverging/stacked Likert percentage bar chart | — |
| `pareto_plot(categories, counts, show_rule_80=True, ...)` | Sorted count bars + cumulative % line + 80% reference rule | — |
| `pie_plot(categories, counts, donut_inner_radius=0, ...)` | Pie or donut chart with optional labels | — |
| `correlation_matrix(data, variables=None, method="pearson", ...)` | Scatterplot matrix (SPLOM) with diagonal densities & OLS lines | — |
| `correlation_matrix_grid(columns, var_labels, stat_mat=None, use_ranks=False, scatter_upper=False, lower_panels=None, ...)` | Configurable NxN correlation grid (diagonal hist+KDE, OLS scatter, precomputed stat/CI or custom panels, rank transform) | — |
| `pair_bar_chart(label1, label2, mean1, mean2, se1, se2, n, error_type="ci", ci_level=0.95, ...)` | Paired-samples mean bar chart with within-subjects SE or Student-t CI error bars | — |

### Time-Series Charts (`jasp_graphs.timeseries`, lazily loaded)

| Function | Purpose & Key Arguments | Brushing (`_row_id`) |
|---|---|---|
| `time_axis_encoding(field, title, is_date=False, time_meta=None, ...)` | Consistent `(alt.X, alt.Tooltip)` for temporal or numeric time axes | — |
| `ribbon_line_chart(t, mean, lo=None, hi=None, ribbons=None, obs_t=None, obs_y=None, split_x=None, hlines=(), vlines=(), ...)` | Line + single or multi-level credible/confidence ribbons + optional observed overlay & forecast divider | Optional |
| `time_series_chart(t, y, plot_type="both", distribution="none", smoother_xy=None, ...)` | Observed time series (NA-gap preserving) with optional smoother & right marginal density/histogram | Yes |
| `acf_pacf_chart(lags, values, ci_upper=None, ci_lower=None, ci_lags=None, style="stem", ...)` | ACF / PACF correlogram with shaded & blue dashed ±CI bands | — |
| `lag_plot_chart(x_lag, y_curr, lag=1, x_title="", y_title="", smoother_xy=None, ...)` | Lag scatter plot (`y_t` vs `y_{t-lag}`) with optional smoother & CI ribbon | Yes |

### Flexplot Core (`jasp_graphs.flexplot`, lazily loaded)

| Function | Purpose & Key Arguments | Brushing (`_row_id`) |
|---|---|---|
| `build_flexplot_chart(df, dependent, variables=(), paneled_vars=(), fit_type="Loess", intervals="Quartiles", ghost=True, related=False, smoother_fn=None, ...)` | Pure Altair/Polars/NumPy Flexplot (0/1/2 predictors, 0/1/2 panels, beeswarm, ghost lines, related pairs, custom `smoother_fn` callback) | Single-panel |
| `render_flexplot(df, dependent, variables=(), paneled_vars=(), **kwargs)` | Wrapper returning `{"chart", "width", "height"}` or `{"error"}` | Single-panel |
| `bin_continuous(values, n_bins=3)` / `compute_panel_summary(values, intervals=...)` / `beeswarm_offsets(...)` / `build_label_expr(...)` | Shared binning, interval summaries, beeswarm jitter, and Vega axis `labelExpr` helpers | — |

### Shared Binning & Palettes (`jasp_graphs.binning`, `jasp_graphs._palettes`)
- `pretty_breaks()`, `histogram_bin_edges()`, `bw_nrd0()`, `gaussian_kde()`, `fft_gaussian_kde()` (exact R `stats::density` linear-binning + FFT Gaussian convolution).
- `JASP_PALETTES` / `resolve_palette(name)`: `"colorblind"` (Okabe-Ito, 8), `"colorblindalt"` (Tol, 9), `"viridis"` (8), `"ggplot2"` (8), `"gray"`/`"grey"` (6), custom hex sequence, or `None`/`"default"` (theme default).
- `EXTRA_DISCRETE_PALETTES`, `CONTINUOUS_SCHEME_MAP`, `R_NAMED_COLORS`, `sanitize_css_color()`, `resolve_discrete_palette()`, `resolve_continuous_scheme()`, `discrete_color_scale()`.

### Diagnostics & Model Evaluation (`jasp_graphs.diagnostics`)

| Function | Purpose & Key Arguments | Brushing (`_row_id`) |
|---|---|---|
| `histogram(values, bins="auto", bin_edges=None, density=False, show_density_curve=False, ...)` | Pre-binned histogram (`bin=alt.Bin(binned=True)`) + optional KDE overlay | — |
| `heatmap(row_labels, col_labels, values, color_scheme="redblue", domain_mid=0.0, log_scale=False, ...)` | Annotated matrix heatmap with contrast-safe auto text color | — |
| `scree_plot(eigenvalues, simulated_eigenvalues=None, kaiser_threshold=1.0, ...)` | Factor/PCA scree plot with optional parallel-analysis line | — |
| `residuals_plot(fitted, residuals, row_ids=None, add_smooth=True, zero_line=True, ...)` | Residuals vs. fitted with Nadaraya-Watson Gaussian smoother | Yes |
| `roc_curve(fpr=None, tpr=None, curves=None, diagonal=True, ...)` | Single or multi-model ROC curve with chance diagonal | — |
| `forest_plot(labels, estimates, ci_lower, ci_upper, groups=None, zero_line=True, ...)` | Coefficient / effect-size forest plot with CIs | — |
| `trace_plot(chains, parameter_label="Parameter", ...)` | Multi-chain MCMC convergence trace plot | — |

### Bayesian Plots & Evidence Helpers (`jasp_graphs.bayesian`, `jasp_graphs.evidence`)

| Function | Purpose |
|---|---|
| `prior_and_posterior(x, prior_density, posterior_density, bf10=..., median=..., ci_lower=..., ci_upper=..., ...)` | Prior vs. posterior density with Savage-Dickey dots, CrI whisker, and BF pizza wheel |
| `bf_robustness(rscale, bf10, user_rscale=0.7071, show_evidence_bands=True, show_max_bf=True, ...)` | Cauchy prior-width robustness curve with Jeffreys bands & max-BF marker |
| `bf_sequential(n, bf10, show_evidence_bands=True, ...)` | Sequential BF trajectory with Jeffreys evidence bands |
| `bf_pizza(bf10, hypothesis="two-sided", size=84)` | Standalone Bayesian evidence probability wheel |
| `jeffreys_evidence_label()`, `bf_symbol()`, `format_bf_text()`, `bf_posterior_probs()` | Shared Jeffreys labeling & formatting helpers |

---

## 3. Examples

### Canonical Plots

```python
import jasp_graphs as jg

# 1. Interactive raincloud plot with _row_id brushing
chart_rc = jg.raincloud(
    groups=df["group"].to_list(),
    values=df["score"].to_numpy(),
    row_ids=df["__row_id"].to_list(),
    group_order=["Control", "Treatment"],
    group_label="Condition",
    value_label="Score",
    color_palette="colorblind",
    selectable=True,
)

# 2. Bayesian prior & posterior with Savage-Dickey ratio and BF pizza
chart_pp = jg.prior_and_posterior(
    x=grid,
    prior_density=prior_y,
    posterior_density=post_y,
    bf10=14.2,
    median=0.62,
    ci_lower=0.21,
    ci_upper=1.03,
    prior_at_zero=0.45,
    posterior_at_zero=0.032,
    parameter_label="Effect size δ",
    bf_type="BF10",
)

# 3. Diagnostic residuals vs. fitted plot
chart_res = jg.residuals_plot(
    fitted=y_hat,
    residuals=resid,
    row_ids=row_ids,
    add_smooth=True,
    selectable=True,
)
```

### Writing a Custom Altair Plot Safely

```python
import altair as alt
import polars as pl

df_plot = pl.DataFrame({
    "x": x_vals,
    "y": y_vals,
    "lo": ci_lo,
    "hi": ci_hi,
    "_row_id": row_ids,
})

sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)

ribbon = (
    alt.Chart(df_plot)
    .mark_area(opacity=0.2, clip=True)
    .encode(x=alt.X("x:Q", title="Predictor"), y=alt.Y("lo:Q", title="Outcome"), y2="hi:Q")
)
pts = (
    alt.Chart(df_plot)
    .mark_circle(size=50, clip=True)
    .encode(
        x="x:Q",
        y="y:Q",
        opacity=alt.condition(sel, alt.value(0.9), alt.value(0.2)),
        tooltip=[alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f")],
    )
    .add_params(sel)
)

chart = (ribbon + pts).properties(width=460, height=320)
report.plot("custom_fit", "Custom Model Fit", chart)
```

---

## 4. Validation & Performance

- In production, `jasp-sdk` serializes charts with `chart.to_dict(validate=False)` (avoiding ~50–120 ms/plot Python `jsonschema` overhead). Set `JASP_ALTAIR_VALIDATE=1` during development if you want Python-side schema checks.
- Always run strict Node `vega-lite@6` + `vega.parse()` compilation in tests (built into `jasp-test-headless` and `verify_py_module.sh`) and target **0 errors, 0 warnings**.

---

## 5. Level-2 Custom Plot Recipes (SVG, PNG & Extensible Formats)

For diagrams or specialized plots that do not fit Vega-Lite (e.g., SEM path diagrams, network layouts, custom rasters, `matplotlib` figures, or future 3D formats), use the **closure-free custom plot recipe API** in `jasp-sdk` (see runnable demo in `python/modules/jasp-data-demo/src/jasp_data_demo/custom_plots_demo.py`):

1. Register a top-level pure drawing function with `@jasp.plot_recipe(name, format="svg"|"png", resizable=True, params=[...])`.
2. Pass small structured inputs via `args={...}` (strictly plain JSON — closures/DataFrames are rejected) and large tables via `data={"points": df}` (saved as Arrow IPC sidecars).
3. Set `resizable=False` to opt out of default drag-to-resize controls (by default `resizable=True` so PNG recipes always re-render crisply at new sizes and 300 DPI).
4. Return raw `bytes` or SVG `str` directly — or use optional clearly-named helpers (`jasp.rgba_array_to_png(rgba, dpi=ctx.dpi)` with zero plotting deps, or `jasp.matplotlib_render_helper(fig, ctx)` when your module depends on `matplotlib`).

```python
import numpy as np
import polars as pl
import jasp

# Example A: Resizable SVG recipe with custom Plot Editor parameters
@jasp.plot_recipe(
    "sem_path",
    format="svg",
    resizable=True,
    params=[
        jasp.plot_param("layout", "Layout", choices=["horizontal", "tree", "circle"], default="horizontal"),
        jasp.plot_param("show_weights", "Show weights", default=True),
        jasp.plot_param("accent_color", "Accent color", default="#1D4ED8", color=True),
    ],
)
def draw_sem_path(args: dict, data: dict[str, pl.DataFrame], ctx: jasp.PlotRenderContext) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ctx.width}" height="{ctx.height}">'
        f'<rect width="100%" height="100%" fill="{ctx.background}"/>'
        f'<text x="16" y="32" fill="{ctx.params["accent_color"]}">{args["label"]} ({ctx.params["layout"]})</text>'
        "</svg>"
    )

# Example B: Resizable PNG recipe reading an Arrow sidecar (matplotlib helper or pure NumPy)
@jasp.plot_recipe(
    "density_png",
    format="png",
    resizable=True,
    params=[jasp.plot_param("bandwidth", "Bandwidth", default=0.45, min=0.15, max=1.2, step=0.05)],
)
def draw_density_png(args: dict, data: dict[str, pl.DataFrame], ctx: jasp.PlotRenderContext) -> bytes:
    pts = data["points"]  # Polars DataFrame reloaded from recipes/<key>_points.arrow
    rgba = np.full((ctx.pixel_height, ctx.pixel_width, 4), 255, dtype=np.uint8)
    # ... draw into rgba or use `jasp.matplotlib_render_helper(fig, ctx)` ...
    return jasp.rgba_array_to_png(rgba, dpi=ctx.dpi)

# Register recipes on MODULE so worker `plot_render` can re-render even after reopening `.jasp`:
# MODULE = jasp.JaspModule(..., plot_recipes={"sem_path": draw_sem_path, "density_png": draw_density_png})

# Inside your analysis:
report.custom_plot("sem", "Path Diagram", recipe="sem_path", args={"label": "Model 1"}, width=480, height=280)
report.custom_plot("dens", "Density Heatmap", recipe="density_png", args={}, data={"points": pts_df}, width=440, height=340)
```
