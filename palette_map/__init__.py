"""
Recolour images to the wplace palette.

Matching is CIEDE2000; dithering diffuses error in OKLab. See palette_map/metric.py for why
those are two different spaces.

  from palette_map import Palette, map_image
  palette = Palette.wplace()
  out = map_image(rgb, alpha, palette, dither=True)

The command line lives in palette_map.cli; palette_map.py at the repo root is a thin wrapper
around it.
"""

__version__ = "0.5.4"

from .colour import (
    CIELab,
    OKLab,
    U8Image,
    U8Mask,
    oklab_to_oklch,
    srgb_to_cielab,
    srgb_to_oklab,
)
from .dither import map_dithered, map_flat, map_image
from .metric import assign_distinct, build_lut, delta_e2000, nearest_indices
from .palette import PALETTE, Palette
from .reduce import limit_palette

__all__ = [
    "__version__",
    "PALETTE",
    "Palette",
    "map_image",
    "map_flat",
    "map_dithered",
    "limit_palette",
    "delta_e2000",
    "nearest_indices",
    "assign_distinct",
    "build_lut",
    "srgb_to_oklab",
    "srgb_to_cielab",
    "oklab_to_oklch",
    "U8Image",
    "U8Mask",
    "OKLab",
    "CIELab",
]
