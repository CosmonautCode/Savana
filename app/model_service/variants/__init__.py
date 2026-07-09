"""Named size presets: 10m, 75m, 250m, 1b."""

from app.model_service.variants.registry import (
    get_variant,
    list_variants,
)

__all__ = ["get_variant", "list_variants"]
