"""Image effects - compatibility layer re-exporting from specialized modules."""

from core.processing.effects.filters import (
    invert_colors as invert_image_colors,
    bilateral_denoise,
    deblur_image,
)

__all__ = [
    'invert_image_colors',
    'bilateral_denoise',
    'deblur_image',
]
