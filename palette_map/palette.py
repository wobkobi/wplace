# palette_map/palette.py
"""
The wplace palette and the views onto it that the mapper needs.

Colour names are wplace's own, so their US spellings ("Gray") are data and stay as written.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from .colour import CIELab, OKLab, srgb_to_cielab, srgb_to_oklab

PALETTE: List[Tuple[str, str]] = [
    ("#ed1c24", "Red"),
    ("#d18078", "Peach"),
    ("#fa8072", "Light Red"),
    ("#9b5249", "Dark Peach"),
    ("#fab6a4", "Light Peach"),
    ("#e45c1a", "Dark Orange"),
    ("#684634", "Dark Brown"),
    ("#ffc5a5", "Light Beige"),
    ("#d18051", "Dark Beige"),
    ("#ff7f27", "Orange"),
    ("#7b6352", "Dark Tan"),
    ("#f8b277", "Beige"),
    ("#d6b594", "Light Tan"),
    ("#9c846b", "Tan"),
    ("#dba463", "Light Brown"),
    ("#95682a", "Brown"),
    ("#f6aa09", "Gold"),
    ("#9c8431", "Dark Goldenrod"),
    ("#6d643f", "Dark Stone"),
    ("#948c6b", "Stone"),
    ("#cdc59e", "Light Stone"),
    ("#c5ad31", "Goldenrod"),
    ("#f9dd3b", "Yellow"),
    ("#e8d45f", "Light Goldenrod"),
    ("#fffabc", "Light Yellow"),
    ("#4a6b3a", "Dark Olive"),
    ("#87ff5e", "Light Green"),
    ("#5a944a", "Olive"),
    ("#84c573", "Light Olive"),
    ("#13e67b", "Green"),
    ("#0eb968", "Dark Green"),
    ("#13e1be", "Light Teal"),
    ("#0c816e", "Dark Teal"),
    ("#bbfaf2", "Light Cyan"),
    ("#10aea6", "Teal"),
    ("#60f7f2", "Cyan"),
    ("#0f799f", "Dark Cyan"),
    ("#7dc7ff", "Light Blue"),
    ("#4093e4", "Blue"),
    ("#333941", "Dark Slate"),
    ("#28509e", "Dark Blue"),
    ("#6d758d", "Slate"),
    ("#99b1fb", "Light Indigo"),
    ("#b3b9d1", "Light Slate"),
    ("#b5aef1", "Light Slate Blue"),
    ("#7a71c4", "Slate Blue"),
    ("#4a4284", "Dark Slate Blue"),
    ("#6b50f6", "Indigo"),
    ("#4d31b8", "Dark Indigo"),
    ("#e09ff9", "Light Purple"),
    ("#780c99", "Dark Purple"),
    ("#aa38b9", "Purple"),
    ("#cb007a", "Dark Pink"),
    ("#ec1f80", "Pink"),
    ("#f38da9", "Light Pink"),
    ("#600018", "Deep Red"),
    ("#a50e1e", "Dark Red"),
    ("#000000", "Black"),
    ("#3c3c3c", "Dark Gray"),
    ("#787878", "Gray"),
    ("#aaaaaa", "Medium Gray"),
    ("#d2d2d2", "Light Gray"),
    ("#ffffff", "White"),
]


def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    """
    Parse '#rgb' or '#rrggbb' into an (r, g, b) tuple.

    Args:
      hex_str: colour string, with or without a leading '#', case-insensitive
    Returns:
      tuple of three ints in 0..255
    Raises:
      ValueError: if the string is not 3 or 6 hex digits
    """
    s = hex_str.strip().lstrip("#").lower()
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"expected '#rgb' or '#rrggbb', got {hex_str!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def rgb_to_hex(rgb: Sequence[int]) -> str:
    """
    Format an RGB triple as '#rrggbb'.

    Args:
      rgb: sequence of three values in 0..255
    Returns:
      lowercase hex string
    """
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


@dataclass(frozen=True, eq=False)
class Palette:
    """
    A palette plus the precomputed views the mapper works from.

    `cielab` drives matching via CIEDE2000; `oklab` is what the dither loop does its error
    arithmetic in. Both derive from `rgb`, so they cannot drift apart.
    """

    rgb: NDArray[np.uint8]  # (P, 3)
    names: Tuple[str, ...]

    @staticmethod
    def wplace() -> "Palette":
        """
        Build the full wplace palette.

        Returns:
          a new {@link Palette} of all 63 colours
        """
        return Palette.from_pairs(PALETTE)

    @staticmethod
    def from_pairs(pairs: Sequence[Tuple[str, str]]) -> "Palette":
        """
        Build a Palette from (hex, name) pairs.

        Args:
          pairs: sequence of ('#rrggbb', 'Name')
        Returns:
          a new {@link Palette}
        """
        rgb = np.array([hex_to_rgb(h) for h, _ in pairs], dtype=np.uint8)
        return Palette(rgb=rgb, names=tuple(name for _, name in pairs))

    def __len__(self) -> int:
        return int(self.rgb.shape[0])

    @cached_property
    def cielab(self) -> CIELab:
        """CIELab rows (P, 3), the matching space."""
        return srgb_to_cielab(self.rgb).reshape(-1, 3)

    @cached_property
    def oklab(self) -> OKLab:
        """OKLab rows (P, 3), the error-diffusion space."""
        return srgb_to_oklab(self.rgb).reshape(-1, 3)

    @cached_property
    def hexes(self) -> Tuple[str, ...]:
        """Palette colours as '#rrggbb' strings, in index order."""
        return tuple(rgb_to_hex(row) for row in self.rgb)

    @cached_property
    def lut(self) -> NDArray[np.int32]:
        """
        OKLab-indexed nearest-colour table, built on first use and cached to disk.

        Imported here rather than at module scope so palette and metric stay free of a runtime
        import cycle.
        """
        from .metric import build_lut

        return build_lut(self)

    @cached_property
    def pair_lut(self) -> NDArray[np.int32]:
        """
        Per-cell blend pair and solved ratio for the dither loop, cached to disk.

        Holds (ratio8 << 16) | (first << 8) | second where blending two entries beats the single
        nearest one - ratio8 is round(255 * weight of `first`) - and -1 elsewhere.
        """
        from .metric import build_pair_lut

        return build_pair_lut(self)

    def subset(self, indices: NDArray[np.integer]) -> "Palette":
        """
        Restrict to a subset of entries, preserving the given order.

        Args:
          indices: integer array of positions into this palette
        Returns:
          a new {@link Palette} holding only those entries
        """
        idx = np.asarray(indices, dtype=np.int64)
        return Palette(
            rgb=self.rgb[idx].copy(),
            names=tuple(self.names[int(i)] for i in idx),
        )

    def name_of(self, hex_code: str) -> str:
        """
        Look up a colour name by hex string.

        Args:
          hex_code: '#rrggbb' string
        Returns:
          the palette name, or '?' if the colour is not in this palette
        """
        try:
            return self.names[self.hexes.index(hex_code)]
        except ValueError:
            return "?"


__all__ = ["PALETTE", "Palette", "hex_to_rgb", "rgb_to_hex"]
