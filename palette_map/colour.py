# palette_map/colour.py
"""
Colour space conversions.

Two spaces are in play and they do different jobs:

  OKLab  - the space the dither loop works in. Error diffusion adds a residual vector and relies
           on a spatial mix of palette colours averaging out to the target, so it needs a space
           that behaves linearly under blending. OKLab is built for that.
  CIELab - exists only to feed CIEDE2000, which is what picks the nearest palette colour.

OKLab values are scaled by 100 throughout, so L reads on a 0..100 scale like CIELab rather than
0..1. Every OKLab function here returns and expects that scaling.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

U8Image = NDArray[np.uint8]  # (H, W, 3)
U8Mask = NDArray[np.uint8]  # (H, W)
OKLab = NDArray[np.float32]  # (..., 3), L scaled to 0..100
CIELab = NDArray[np.float32]  # (..., 3), D65

# Björn Ottosson's linear sRGB <-> LMS and LMS' <-> OKLab matrices.
_LMS_FROM_LINEAR = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_OKLAB_FROM_LMS = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
_LMS_FROM_OKLAB = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ],
    dtype=np.float64,
)
_LINEAR_FROM_LMS = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=np.float64,
)

# Linear sRGB > XYZ (D65) and the D65 white point.
_XYZ_FROM_LINEAR = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# CIE standard constants for the Lab transfer function.
_LAB_EPSILON = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0

OKLAB_SCALE = 100.0


def _as_unit_rgb(rgb: np.ndarray) -> np.ndarray:
    """
    Coerce RGB input to float64 in 0..1.

    Integer dtypes are treated as 0..255 and scaled; floating point is taken as already 0..1.
    The rule keys off dtype rather than the observed value range, so a dark image cannot be
    interpreted differently from a bright one.

    Args:
      rgb: array[...,3], integer 0..255 or float 0..1
    Returns:
      float64 array[...,3] in 0..1
    """
    arr = np.asarray(rgb)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float64) / 255.0
    return arr.astype(np.float64)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """
    Undo the sRGB transfer function.

    Args:
      srgb: array of non-linear values in 0..1
    Returns:
      float64 array of the same shape, linear light
    """
    s = np.asarray(srgb, dtype=np.float64)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """
    Apply the sRGB transfer function.

    Args:
      linear: array of linear-light values in 0..1
    Returns:
      float64 array of the same shape, non-linear
    """
    v = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1.0 / 2.4) - 0.055)


def srgb_to_oklab(rgb: np.ndarray) -> OKLab:
    """
    Convert sRGB to OKLab, scaled so L runs 0..100.

    Args:
      rgb: array[...,3], integer 0..255 or float 0..1
    Returns:
      float32 array[...,3], shape preserved
    """
    linear = srgb_to_linear(_as_unit_rgb(rgb))
    # Cube root pulls LMS into the roughly uniform domain OKLab is defined on.
    lms_nonlinear = np.cbrt(linear @ _LMS_FROM_LINEAR.T)
    lab = lms_nonlinear @ _OKLAB_FROM_LMS.T
    return (lab * OKLAB_SCALE).astype(np.float32, copy=False)


def oklab_to_linear(lab: OKLab) -> np.ndarray:
    """
    Convert OKLab to linear sRGB. Values fall outside 0..1 when the input is out of gamut.

    Args:
      lab: array[...,3] OKLab with L on a 0..100 scale
    Returns:
      float64 array[...,3], linear light, unclipped
    """
    scaled = np.asarray(lab, dtype=np.float64) / OKLAB_SCALE
    lms = (scaled @ _LMS_FROM_OKLAB.T) ** 3
    return lms @ _LINEAR_FROM_LMS.T


def oklab_to_srgb(lab: OKLab) -> np.ndarray:
    """
    Convert OKLab back to sRGB, clipped into gamut.

    Args:
      lab: array[...,3] OKLab with L on a 0..100 scale
    Returns:
      float64 array[...,3] in 0..1
    """
    return np.clip(linear_to_srgb(oklab_to_linear(lab)), 0.0, 1.0)


def oklab_to_oklch(lab: OKLab) -> NDArray[np.float32]:
    """
    Convert OKLab to cylindrical form.

    Args:
      lab: array[...,3] OKLab
    Returns:
      float32 array[...,3] of (L, chroma, hue in degrees 0..360)
    """
    arr = np.asarray(lab, dtype=np.float32)
    chroma = np.hypot(arr[..., 1], arr[..., 2])
    hue = (np.degrees(np.arctan2(arr[..., 2], arr[..., 1])) + 360.0) % 360.0
    return np.stack([arr[..., 0], chroma, hue], axis=-1).astype(np.float32, copy=False)


def _linear_to_cielab(linear: np.ndarray) -> CIELab:
    """
    Convert linear sRGB to CIELab (D65).

    Args:
      linear: array[...,3] of linear-light values
    Returns:
      float32 array[...,3]
    """
    ratio = (linear @ _XYZ_FROM_LINEAR.T) / _D65_WHITE
    f = np.where(
        ratio > _LAB_EPSILON,
        np.cbrt(np.maximum(ratio, 0.0)),
        (_LAB_KAPPA * ratio + 16.0) / 116.0,
    )
    lightness = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([lightness, a, b], axis=-1).astype(np.float32, copy=False)


def srgb_to_cielab(rgb: np.ndarray) -> CIELab:
    """
    Convert sRGB to CIELab (D65). Feeds CIEDE2000; nothing else needs it.

    Args:
      rgb: array[...,3], integer 0..255 or float 0..1
    Returns:
      float32 array[...,3], shape preserved
    """
    return _linear_to_cielab(srgb_to_linear(_as_unit_rgb(rgb)))


def oklab_to_cielab(lab: OKLab) -> CIELab:
    """
    Convert OKLab straight to CIELab without a round trip through 8-bit sRGB.

    Used when building the lookup table, where the grid is defined in OKLab but has to be scored
    with CIEDE2000. Negative linear values (out-of-gamut cells) clamp to zero, which keeps the Lab
    transfer function real-valued and leaves such cells matching the nearest in-gamut colour.

    Args:
      lab: array[...,3] OKLab with L on a 0..100 scale
    Returns:
      float32 array[...,3]
    """
    return _linear_to_cielab(np.maximum(oklab_to_linear(lab), 0.0))


__all__ = [
    "U8Image",
    "U8Mask",
    "OKLab",
    "CIELab",
    "OKLAB_SCALE",
    "srgb_to_linear",
    "linear_to_srgb",
    "srgb_to_oklab",
    "oklab_to_linear",
    "oklab_to_srgb",
    "oklab_to_oklch",
    "srgb_to_cielab",
    "oklab_to_cielab",
]
