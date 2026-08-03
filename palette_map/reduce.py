# palette_map/reduce.py
"""
Restricting the palette to the colours an image actually uses.

Each distinct source colour is matched to its nearest palette entry and contributes its pixel
count to that entry's weight, so "most used" means most used by area rather than by how many
distinct colours happen to land nearby.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .colour import U8Image, U8Mask, srgb_to_cielab
from .dither import unique_visible
from .metric import nearest_indices
from .palette import Palette

# Auto-K keeps adding colours until this share of the image's pixels is covered.
COVERAGE_TARGET = 0.95
MIN_COLOURS = 2


def usage_weights(rgb: U8Image, alpha: U8Mask, palette: Palette) -> NDArray[np.float64]:
    """
    Estimate how much of the image each palette entry would be responsible for.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
      palette: the {@link Palette} to weigh
    Returns:
      float64 array [P] of pixel counts attributed to each entry
    """
    uniques, counts, _inverse = unique_visible(rgb, alpha)
    if uniques.shape[0] == 0:
        return np.zeros(len(palette), dtype=np.float64)

    nearest = nearest_indices(srgb_to_cielab(uniques), palette)
    return np.bincount(
        nearest, weights=counts.astype(np.float64), minlength=len(palette)
    ).astype(np.float64, copy=False)


def auto_k(weights: NDArray[np.float64]) -> int:
    """
    Choose how many colours to keep: the fewest that cover COVERAGE_TARGET of the pixels.

    Args:
      weights: float64 array [P] from {@link usage_weights}
    Returns:
      number of colours, at least MIN_COLOURS and at most the palette size
    """
    total = float(weights.sum())
    if total <= 0.0:
        return MIN_COLOURS

    descending = np.sort(weights)[::-1]
    cumulative = np.cumsum(descending)
    reached = int(np.searchsorted(cumulative, COVERAGE_TARGET * total, side="left")) + 1
    return int(max(MIN_COLOURS, min(reached, weights.size)))


def limit_palette(
    rgb: U8Image, alpha: U8Mask, palette: Palette, k: Optional[int] = None
) -> tuple[Palette, int]:
    """
    Restrict a palette to its most-used entries for this image.

    An explicit k is honoured exactly rather than being capped by {@link auto_k}, so asking for 16
    colours returns 16 whenever the palette holds that many.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
      palette: the {@link Palette} to restrict
      k: number of colours to keep, or None to pick automatically via {@link auto_k}
    Returns:
      tuple of (restricted {@link Palette}, the k actually used)
    """
    weights = usage_weights(rgb, alpha, palette)
    chosen_k = auto_k(weights) if k is None else int(k)
    chosen_k = int(max(MIN_COLOURS, min(chosen_k, len(palette))))

    # Ties broken by palette order so the same image always yields the same subset.
    order = np.argsort(-weights, kind="stable")[:chosen_k]
    return palette.subset(np.sort(order)), chosen_k


__all__ = [
    "COVERAGE_TARGET",
    "MIN_COLOURS",
    "usage_weights",
    "auto_k",
    "limit_palette",
]
