"""Brand palette for the Hyena Industries Savana interface, as a Rich Theme.

Hex values come from `Hyena-Industries-Website/design.md`. They map onto
named styles so view code references intent (`[brand]`, `[meta]`, `[ok]`)
rather than hardcoded hex.
"""

from __future__ import annotations

from rich.console import Console
from rich.theme import Theme

BRAND = Theme({
    "ink": "#1F1B16",
    "ink_soft": "#3D372F",
    "muted": "#6B655C",
    "muted_soft": "#8C8578",
    "accent": "#CC785C",
    "accent_hover": "#B5664B",
    "accent_wash": "#F2DDD2",
    "surface": "#FAF7F2",
    "border": "#E2DACB",
    "border_strong": "#C9BFA9",
    "active": "#5C7C5A",
    "planned": "#7A6A8E",
    "eyebrow": "bold #8C8578",
    "title": "bold #1F1B16",
    "brand": "bold #CC785C",
    "help": "#8C8578",
    "meta": "#6B655C",
    "ok": "bold #5C7C5A",
    "fail": "bold #CC785C",
    "prompt": "bold #CC785C",
    "prompt.default": "#8C8578",
    "prompt.choices": "#6B655C",
})


def make_console() -> Console:
    """Build a Rich console with the brand theme."""
    return Console(theme=BRAND, highlight=False)
