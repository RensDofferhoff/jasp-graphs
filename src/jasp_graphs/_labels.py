"""Optional D11 column-token label decoding for `jasp-graphs` (zero hard dependency on `jasp-sdk`)."""

from __future__ import annotations

_TOKEN_PREFIX = "jasp_enc_hex_"


def decode_label(text: str) -> str:
    """Decode D11 JASP column tokens when running inside a `jasp-sdk` `RunContext`.

    When `jasp-graphs` is used standalone (or when `text` contains no D11 token prefix),
    returns `text` unchanged with zero overhead.
    """
    if _TOKEN_PREFIX not in text:
        return text
    try:
        import jasp

        return jasp.decode(text)
    except Exception:
        return text
