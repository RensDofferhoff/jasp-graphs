"""Bayes factor transforms, Jeffreys evidence thresholds, and hypothesis labels for `jasp-graphs`."""

from __future__ import annotations

import math
from typing import Literal

import polars as pl

BFType = Literal["BF10", "BF01", "LogBF10"]
Hypothesis = Literal["two-sided", "greater", "less"]

# Classic Jeffreys (1961) / Lee & Wagenmakers (2013) evidence cutoffs on the BF10 scale.
_JEFFREYS_CUTOFFS: tuple[float, ...] = (1.0 / 100.0, 1.0 / 30.0, 1.0 / 10.0, 1.0 / 3.0, 1.0, 3.0, 10.0, 30.0, 100.0)


def hypothesis_labels(hypothesis: Hypothesis = "two-sided") -> tuple[str, str]:
    """Return `(alt_label, null_label)` matching JASP notation (`H₁`/`H₊`/`H₋` vs `H₀`)."""
    if hypothesis == "greater":
        return ("H₊", "H₀")
    if hypothesis == "less":
        return ("H₋", "H₀")
    return ("H₁", "H₀")


def bf_symbol(bf_type: BFType = "BF10", hypothesis: Hypothesis = "two-sided") -> str:
    """Return formatted Bayes factor symbol for titles and axes."""
    if hypothesis == "greater":
        h1 = "₊"
    elif hypothesis == "less":
        h1 = "₋"
    else:
        h1 = "₁"

    if bf_type == "BF01":
        return f"BF₀{h1}"
    if bf_type == "LogBF10":
        return f"log(BF{h1}₀)"
    return f"BF{h1}₀"


def bf_incl_symbol(bf_type: BFType = "BF10") -> str:
    """Return formatted inclusion Bayes factor symbol (`BFᵢₙcₗ`, `BFₑₓcₗ`, or `log(BFᵢₙcₗ)`)."""
    if bf_type == "BF01":
        return "BFₑₓcₗ"
    if bf_type == "LogBF10":
        return "log(BFᵢₙcₗ)"
    return "BFᵢₙcₗ"


def _safe_exp(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    if x >= 709.78:
        return float("inf")
    if x <= -745.0:
        return 0.0
    return math.exp(x)


def bf_display_value(
    bf10: float,
    bf_type: BFType = "BF10",
    *,
    log_bf10: float | None = None,
    allow_nan: bool = False,
) -> float:
    """Convert raw `BF10` into the requested display scale (`BF10`, `BF01`, or `LogBF10`).

    Handles float64 overflow (`bf10 == inf`) and underflow (`bf10 == 0.0`) gracefully,
    preferring exact `log_bf10` when provided. Pass `allow_nan=True` for table cells
    that should return `float('nan')` instead of raising on invalid/missing BFs.
    """
    has_log = log_bf10 is not None and not math.isnan(log_bf10)
    if math.isnan(bf10) or bf10 < 0.0:
        if has_log:
            bf10 = _safe_exp(float(log_bf10))  # type: ignore[arg-type]
        elif allow_nan:
            return float("nan")
        else:
            raise ValueError(f"bf10 must be non-negative and non-NaN (got {bf10!r})")
    if bf_type == "LogBF10":
        if has_log:
            return float(log_bf10)  # type: ignore[arg-type]
        if math.isinf(bf10):
            return float("inf")
        if bf10 == 0.0:
            return float("-inf")
        return math.log(bf10)
    if bf_type == "BF01":
        if has_log:
            return _safe_exp(-float(log_bf10))  # type: ignore[arg-type]
        if math.isinf(bf10):
            return 0.0
        if bf10 == 0.0:
            return float("inf")
        return 1.0 / bf10
    if has_log:
        return _safe_exp(float(log_bf10))  # type: ignore[arg-type]
    return float(bf10)


def bf_posterior_probs(bf10: float, *, log_bf10: float | None = None) -> tuple[float, float]:
    """Return `(P(H1 | data), P(H0 | data))` under equal prior odds without float overflow."""
    if math.isnan(bf10) or bf10 < 0.0:
        raise ValueError(f"bf10 must be non-negative and non-NaN (got {bf10!r})")
    if math.isinf(bf10):
        return (1.0, 0.0)
    if bf10 == 0.0:
        return (0.0, 1.0)
    log_bf = (
        float(log_bf10)
        if (log_bf10 is not None and math.isfinite(log_bf10))
        else math.log(bf10)
    )
    if log_bf >= 0.0:
        inv = math.exp(-log_bf) if log_bf < 745.0 else 0.0
        p_h1 = 1.0 / (1.0 + inv)
        p_h0 = inv / (1.0 + inv)
    else:
        exp_val = math.exp(log_bf) if log_bf > -745.0 else 0.0
        p_h1 = exp_val / (1.0 + exp_val)
        p_h0 = 1.0 / (1.0 + exp_val)
    return (p_h1, p_h0)


def jeffreys_evidence_label(bf10: float, hypothesis: Hypothesis = "two-sided") -> str:
    """Return the Jeffreys evidence classification string for a given `BF10`."""
    h1_lbl, h0_lbl = hypothesis_labels(hypothesis)
    if bf10 == 1.0:
        return "No evidence"
    if bf10 == 0.0:
        return f"Extreme for {h0_lbl}"
    if bf10 > 1.0:
        mag = bf10
        target = h1_lbl
    else:
        mag = 1.0 / bf10
        target = h0_lbl

    if mag < 3.0:
        strength = "Anecdotal"
    elif mag < 10.0:
        strength = "Moderate"
    elif mag < 30.0:
        strength = "Strong"
    elif mag < 100.0:
        strength = "Very strong"
    else:
        strength = "Extreme"
    return f"{strength} for {target}"


def jeffreys_thresholds_df(
    y_min: float,
    y_max: float,
    *,
    bf_type: BFType = "BF10",
    hypothesis: Hypothesis = "two-sided",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return `(rules_df, labels_df)` for Jeffreys evidence bands within `[y_min, y_max]`."""
    h1_lbl, h0_lbl = hypothesis_labels(hypothesis)
    # On BF01 scale, values > 1 favor H0; on BF10/LogBF10, values > 1 (> 0) favor H1.
    top_lbl, bot_lbl = (h0_lbl, h1_lbl) if bf_type == "BF01" else (h1_lbl, h0_lbl)

    def _to_y(bf_pos: float) -> float:
        return math.log(bf_pos) if bf_type == "LogBF10" else bf_pos

    lo_bound = min(y_min, y_max)
    hi_bound = max(y_min, y_max)

    rule_rows: list[dict[str, float | bool]] = []
    for c in _JEFFREYS_CUTOFFS:
        yv = _to_y(c)
        if lo_bound <= yv <= hi_bound:
            rule_rows.append({"y": yv, "is_null": math.isclose(c, 1.0)})

    # Band intervals on BF scale: (low, high, label, is_bounded)
    band_specs = [
        (1.0, 3.0, f"Anecdotal ({top_lbl})", True),
        (3.0, 10.0, f"Moderate ({top_lbl})", True),
        (10.0, 30.0, f"Strong ({top_lbl})", True),
        (30.0, 100.0, f"Very strong ({top_lbl})", True),
        (100.0, 1e6, f"Extreme ({top_lbl})", False),
        (1.0 / 3.0, 1.0, f"Anecdotal ({bot_lbl})", True),
        (1.0 / 10.0, 1.0 / 3.0, f"Moderate ({bot_lbl})", True),
        (1.0 / 30.0, 1.0 / 10.0, f"Strong ({bot_lbl})", True),
        (1.0 / 100.0, 1.0 / 30.0, f"Very strong ({bot_lbl})", True),
        (1e-6, 1.0 / 100.0, f"Extreme ({bot_lbl})", False),
    ]

    label_rows: list[dict[str, float | str]] = []
    for b_lo, b_hi, lbl, is_bounded in band_specs:
        band_y_lo = _to_y(b_lo)
        band_y_hi = _to_y(b_hi)
        y_lo = max(band_y_lo, lo_bound)
        y_hi = min(band_y_hi, hi_bound)
        if y_hi <= y_lo + 1e-12:
            continue
        if is_bounded:
            if bf_type == "LogBF10":
                y_mid = 0.5 * (band_y_lo + band_y_hi)
            else:
                y_mid = math.sqrt(b_lo * b_hi)
        else:
            if bf_type == "LogBF10":
                y_mid = 0.5 * (y_lo + y_hi)
            elif b_lo >= 1.0:
                if hi_bound >= b_hi:
                    eff_hi = b_hi
                elif hi_bound > 0.0:
                    nice_hi = 10.0 ** math.ceil(math.log10(hi_bound))
                    eff_hi = min(b_hi, max(y_hi, nice_hi))
                else:
                    eff_hi = y_hi
                y_mid = math.sqrt(b_lo * eff_hi)
            else:
                if lo_bound <= b_lo:
                    eff_lo = b_lo
                elif lo_bound > 0.0:
                    nice_lo = 10.0 ** math.floor(math.log10(lo_bound))
                    eff_lo = max(b_lo, min(y_lo, nice_lo))
                else:
                    eff_lo = y_lo
                y_mid = math.sqrt(eff_lo * b_hi)
        label_rows.append({"y": y_mid, "evidence": lbl})

    rules_df = (
        pl.DataFrame(rule_rows)
        if rule_rows
        else pl.DataFrame(schema={"y": pl.Float64, "is_null": pl.Boolean})
    )
    labels_df = (
        pl.DataFrame(label_rows)
        if label_rows
        else pl.DataFrame(schema={"y": pl.Float64, "evidence": pl.String})
    )
    return rules_df, labels_df


def format_bf_text(
    bf10: float, bf_type: BFType = "BF10", *, log_bf10: float | None = None
) -> str:
    """Format a Bayes factor cleanly for compact plot summary annotations."""
    val = bf_display_value(bf10, bf_type, log_bf10=log_bf10)
    if math.isinf(val):
        return "∞" if val > 0 else "-∞"
    if bf_type == "LogBF10":
        return f"{val:.3f}"
    if val == 0.0:
        return "< 1e-300"
    if val >= 1000.0 or val < 0.001:
        return f"{val:.2e}"
    return f"{val:.3f}"
