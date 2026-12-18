"""Shared JASP color palette helpers for `jasp-graphs`."""

from __future__ import annotations

from typing import Sequence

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
