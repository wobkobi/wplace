# palette_map/images.py
"""Loading, resizing and saving RGBA images."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from .colour import U8Image, U8Mask

RESAMPLERS = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def resampler_from_name(name: str) -> Image.Resampling:
    """
    Map a filter name to its Pillow enum.

    Args:
      name: one of the keys of RESAMPLERS
    Returns:
      the matching Pillow resampling filter
    Raises:
      ValueError: if the name is not a known filter
    """
    try:
        return RESAMPLERS[name]
    except KeyError:
        raise ValueError(
            f"unknown resampler {name!r}; expected one of {', '.join(sorted(RESAMPLERS))}"
        ) from None


def load_rgba(path: Path) -> Tuple[U8Image, U8Mask]:
    """
    Load an image as separate colour and alpha arrays.

    Args:
      path: file to read
    Returns:
      tuple of (uint8 RGB [H,W,3], uint8 alpha [H,W])
    """
    with Image.open(path) as handle:
        arr = np.array(handle.convert("RGBA"), dtype=np.uint8)
    return arr[..., :3], arr[..., 3]


def save_png(path: Path, rgb: U8Image, alpha: U8Mask) -> None:
    """
    Write colour and alpha arrays out as a PNG.

    Args:
      path: destination file; parent directories are created if missing
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    Image.fromarray(rgba, mode="RGBA").save(path)


def resize_to_height(
    rgb: U8Image, alpha: U8Mask, cap: int, resampler: Image.Resampling
) -> Tuple[U8Image, U8Mask, bool]:
    """
    Shrink an image so its height is at most `cap`, preserving aspect ratio.

    Shrink only: an image already at or under the cap is returned untouched. Colour and alpha are
    resampled together as one RGBA image so a filter that mixes neighbouring pixels cannot slide
    the alpha edge out of step with the colour underneath it.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
      cap: maximum output height in pixels
      resampler: Pillow filter to resize with
    Returns:
      tuple of (rgb, alpha, whether a resize happened)
    """
    height, width, _ = rgb.shape
    if cap <= 0 or height <= cap:
        return rgb, alpha, False

    new_height = int(cap)
    new_width = max(1, round(width * cap / height))
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    resized = np.array(
        Image.fromarray(rgba, mode="RGBA").resize(
            (new_width, new_height), resample=resampler
        ),
        dtype=np.uint8,
    )
    return resized[..., :3], resized[..., 3], True


__all__ = [
    "RESAMPLERS",
    "IMAGE_SUFFIXES",
    "resampler_from_name",
    "load_rgba",
    "save_png",
    "resize_to_height",
]
