"""Shared JASP color palette, continuous scheme, and CSS color sanitizer helpers for `jasp-graphs`."""

from __future__ import annotations

import re
from typing import Sequence

import altair as alt
import numpy as np

JASP_PALETTES: dict[str, list[str]] = {
    "colorblind": [
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#999999",
    ],
    "colorblindalt": [
        "#332288",
        "#88CCEE",
        "#44AA99",
        "#117733",
        "#999933",
        "#DDCC77",
        "#CC6677",
        "#882255",
        "#AA4499",
    ],
    "viridis": [
        "#440154",
        "#46327E",
        "#365C8D",
        "#277F8E",
        "#1FA187",
        "#4AC16D",
        "#A0DA39",
        "#FDE725",
    ],
    "ggplot2": [
        "#F8766D",
        "#CD9600",
        "#7CAE00",
        "#00BE67",
        "#00BFC4",
        "#00A9FF",
        "#C77CFF",
        "#FF61CC",
    ],
    "gray": [
        "#222222",
        "#525252",
        "#737373",
        "#969696",
        "#BDBDBD",
        "#D9D9D9",
    ],
    "grey": [
        "#222222",
        "#525252",
        "#737373",
        "#969696",
        "#BDBDBD",
        "#D9D9D9",
    ],
}

EXTRA_DISCRETE_PALETTES: dict[str, list[str]] = {
    # JASP palettes
    "jasppalette": ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"],
    "jasp": ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#333333"],
    "blue": ["#08519C", "#3182BD", "#6BAED6", "#9ECAE1", "#C6DBEF", "#EFF3FF"],
    "colorblind": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"],
    "colorblind2": ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"],
    "colorblind3": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#333333"],
    "grandbudapest": ["#F1BB7B", "#FD6467", "#5B1A18", "#D67236", "#E6A0C4", "#C6CDF7", "#D8A499", "#7294D4"],
    "sportsteamsnba": ["#1D428A", "#CE1141", "#007A33", "#FDB927", "#552583", "#007AC1", "#EF3B24", "#002B5C"],
    # ggsci / Flexplot palettes
    "ggplot default": ["#F8766D", "#00BA38", "#619CFF", "#C77CFF", "#00BFC4", "#B79F00", "#F564E3", "#00B0F6"],
    "nature": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000"],
    "aaas": ["#3B4992", "#EE0000", "#008B45", "#631879", "#008280", "#BB0021", "#5F559B", "#A20056"],
    "lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#ADB6B6"],
    "jco": ["#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC", "#003C67", "#8F7700", "#3B3B3B"],
    "tron": ["#FF410D", "#6EE2FF", "#F7C530", "#95CC5E", "#D0DFE6", "#F79D1E", "#748AA6", "#2CA02C"],
    "dark": ["#FF410D", "#6EE2FF", "#F7C530", "#95CC5E", "#D0DFE6", "#F79D1E"],
    # tidyplots discrete palettes
    "colors_discrete_friendly": ["#0072B2", "#56B4E9", "#009E73", "#F5C710", "#E69F00", "#D55E00", "#CC79A7"],
    "colors_discrete_friendly_long": [
        "#0072B2",
        "#56B4E9",
        "#009E73",
        "#F5C710",
        "#E69F00",
        "#D55E00",
        "#CC79A7",
        "#999999",
        "#000000",
    ],
    "colors_discrete_seaside": ["#8D99AE", "#2B2D42", "#EF233C", "#D90429", "#EDF2F4", "#457B9D", "#1D3557"],
    "colors_discrete_apple": ["#FF3B30", "#007AFF", "#34C759", "#FF9500", "#AF52DE", "#5AC8FA", "#FF2D55", "#FFCC00"],
    "colors_discrete_okabeito": ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"],
    "colors_discrete_ibm": ["#648FFF", "#785EF0", "#DC267F", "#FE6100", "#FFB000"],
    "colors_discrete_metro": ["#0078D4", "#E74856", "#00CC6A", "#FFB900", "#8764B8", "#00B7C3", "#F7630C"],
    "colors_discrete_candy": ["#3B82F6", "#EC4899", "#10B981", "#F59E0B", "#8B5CF6", "#06B6D4", "#EF4444"],
    "colors_discrete_alger": ["#000000", "#1A5B5B", "#ACC8BE", "#F4AB5C", "#D1422F"],
    "colors_discrete_rainbow": ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00", "#A65628", "#F781BF"],
    "gray": ["#222222", "#555555", "#7F7F7F", "#A6A6A6", "#C7C7C7", "#E0E0E0"],
    "grey": ["#222222", "#555555", "#7F7F7F", "#A6A6A6", "#C7C7C7", "#E0E0E0"],
}

CONTINUOUS_SCHEME_MAP: dict[str, str] = {
    "viridis": "viridis",
    "colors_continuous_viridis": "viridis",
    "colors_continuous_magma": "magma",
    "colors_continuous_inferno": "inferno",
    "colors_continuous_plasma": "plasma",
    "colors_continuous_cividis": "cividis",
    "colors_continuous_rocket": "inferno",
    "colors_continuous_mako": "tealblues",
    "colors_continuous_turbo": "turbo",
    "colors_continuous_bluepinkyellow": "plasma",
    "colors_diverging_blue2red": "redblue",
    "colors_diverging_blue2brown": "brownbluegreen",
    "colors_diverging_burd": "redblue",
    "colors_diverging_buylrd": "redyellowblue",
    "colors_diverging_spectral": "spectral",
    "colors_diverging_icefire": "blueorange",
    "gray": "greys",
    "grey": "greys",
    "blue": "blues",
    "colorblind": "viridis",
    "colorblind2": "viridis",
    "colorblind3": "viridis",
    "colorblindalt": "viridis",
    "ggplot2": "blues",
    "grandbudapest": "magma",
    "jasppalette": "viridis",
    "jasp": "viridis",
}

R_NAMED_COLORS: dict[str, str] = {
    "black": "#000000",
    "white": "#FFFFFF",
    "gray": "#808080",
    "grey": "#808080",
    "lightgray": "#D3D3D3",
    "lightgrey": "#D3D3D3",
    "darkgray": "#A9A9A9",
    "darkgrey": "#A9A9A9",
    "red": "#E41A1C",
    "blue": "#377EB8",
    "green": "#4DAF4A",
    "orange": "#FF7F00",
    "purple": "#984EA3",
    "yellow": "#FFD92F",
    "pink": "#F781BF",
    "brown": "#A65628",
    "cyan": "#00CED1",
    "magenta": "#FF00FF",
    "navy": "#000080",
    "teal": "#008080",
    "gold": "#FFD700",
    "darkred": "#8B0000",
    "darkblue": "#00008B",
    "darkgreen": "#006400",
    "steelblue": "#4682B4",
    "firebrick": "#B22222",
    "forestgreen": "#228B22",
    "royalblue": "#4169E1",
    "tomato": "#FF6347",
    "coral": "#FF7F50",
    "salmon": "#FA8072",
    "khaki": "#F0E68C",
    "violet": "#EE82EE",
    "indigo": "#4B0082",
    "turquoise": "#40E0D0",
    "skyblue": "#87CEEB",
    "dodgerblue": "#1E90FF",
    "seagreen": "#2E8B57",
    "grey50": "#7F7F7F",
    "gray50": "#7F7F7F",
    "grey70": "#B3B3B3",
    "gray70": "#B3B3B3",
    "grey80": "#CCCCCC",
    "gray80": "#CCCCCC",
}

# Underscore aliases for direct drop-in compatibility with existing module imports
_EXTRA_DISCRETE_PALETTES = EXTRA_DISCRETE_PALETTES
_CONTINUOUS_SCHEME_MAP = CONTINUOUS_SCHEME_MAP
_R_NAMED_COLORS = R_NAMED_COLORS


def resolve_palette(palette: str | Sequence[str] | None) -> list[str] | None:
    """Resolve a JASP named palette or explicit color sequence, or return `None` for theme-free default."""
    if palette is None:
        return None
    if isinstance(palette, str):
        key = palette.strip().lower()
        if not key or key == "default":
            return None
        return list(JASP_PALETTES[key]) if key in JASP_PALETTES else None
    colors = [str(c) for c in palette if str(c).strip()]
    return colors if colors else None


def sanitize_css_color(color: str | None, fallback: str = "#000000") -> str:
    """Resolve CSS / R named or hex color string safely (`#RGB`, `#RRGGBB`, `#RRGGBBAA`, R names, `greyNN`/`grayNN`)."""
    if not color:
        return fallback
    s = str(color).strip()
    if not s:
        return fallback
    if re.match(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})$", s):
        return s
    low = s.lower()
    if low in R_NAMED_COLORS:
        return R_NAMED_COLORS[low]
    # Handle R greyNN / grayNN (0..100)
    m = re.match(r"^gr[ae]y(\d{1,3})$", low)
    if m:
        pct = max(0, min(100, int(m.group(1))))
        v = int(round(pct * 2.55))
        return f"#{v:02X}{v:02X}{v:02X}"
    if re.match(r"^[a-zA-Z]+$", s):
        return low
    return fallback


def resolve_discrete_palette(
    name: str | Sequence[str] | None,
    n: int,
    *,
    custom_colors: Sequence[str] | None = None,
    grayscale: bool = False,
) -> list[str]:
    """Return `n` hex colors for discrete groups (honoring JASP/ggsci/tidyplots palettes, custom colors, and grayscale)."""
    n_eff = max(1, int(n))
    if grayscale:
        if n_eff == 1:
            return ["#404040"]
        shades = np.linspace(35, 200, n_eff)
        return [f"#{int(round(v)):02X}{int(round(v)):02X}{int(round(v)):02X}" for v in shades]
    if custom_colors:
        cleaned = [sanitize_css_color(c) for c in custom_colors if str(c).strip()]
        if cleaned:
            return [cleaned[i % len(cleaned)] for i in range(n_eff)]
    if isinstance(name, (list, tuple)):
        cleaned_seq = [sanitize_css_color(str(c)) for c in name if str(c).strip()]
        if cleaned_seq:
            return [cleaned_seq[i % len(cleaned_seq)] for i in range(n_eff)]
    key = (str(name) if name else "colorblind").strip().lower()
    if key in EXTRA_DISCRETE_PALETTES:
        pal = EXTRA_DISCRETE_PALETTES[key]
        return [pal[i % len(pal)] for i in range(n_eff)]
    pal_jg = resolve_palette("colorblindalt" if key == "colorblind2" else key)
    if pal_jg:
        return [pal_jg[i % len(pal_jg)] for i in range(n_eff)]
    if key in CONTINUOUS_SCHEME_MAP:
        scheme_pal = EXTRA_DISCRETE_PALETTES.get(
            "gray" if "grey" in CONTINUOUS_SCHEME_MAP[key] else "colorblind"
        )
        if scheme_pal:
            return [scheme_pal[i % len(scheme_pal)] for i in range(n_eff)]
    fallback = EXTRA_DISCRETE_PALETTES["colorblind"]
    return [fallback[i % len(fallback)] for i in range(n_eff)]


def resolve_continuous_scheme(name: str | None, *, grayscale: bool = False) -> str:
    """Map JASP / tidyplots / Flexplot palette name to a valid Vega-Lite continuous color scheme."""
    if grayscale:
        return "greys"
    key = (name or "viridis").strip().lower()
    return CONTINUOUS_SCHEME_MAP.get(key, "viridis")


def discrete_color_scale(
    domain: Sequence[str],
    palette_name: str | Sequence[str] | None = "colorblind",
    *,
    custom_colors: Sequence[str] | None = None,
    grayscale: bool = False,
) -> alt.Scale:
    """Build an explicit Vega-Lite `alt.Scale(domain=..., range=...)` for discrete groups."""
    dom = [str(d) for d in domain]
    rng = resolve_discrete_palette(
        palette_name, len(dom), custom_colors=custom_colors, grayscale=grayscale
    )
    return alt.Scale(domain=dom, range=rng)
