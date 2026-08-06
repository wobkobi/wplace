# palette_map/dither.py
"""
Mapping an image onto a palette, with or without dithering.

Undithered is fully vectorised: each distinct source colour is matched once and the result is
scattered back through the inverse index.

Dithered is serpentine Floyd-Steinberg with the residual diffused in all three OKLab channels.
Diffusing lightness alone discards the hue and chroma error entirely, which bands gradients.

The inner loop works on plain Python lists rather than numpy scalars: indexing a numpy array
element by element costs more than the arithmetic around it (5.9 us/px against 2.5).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from .colour import U8Image, U8Mask, srgb_to_cielab, srgb_to_oklab
from .metric import LUT_AB_LIMIT, LUT_L_MAX, LUT_SIZE, assign_distinct
from .palette import Palette

# Floyd-Steinberg weights, as (dx, dy, weight) for a left-to-right pass.
_FS_KERNEL: Tuple[Tuple[int, int, float], ...] = (
    (1, 0, 7.0 / 16.0),
    (-1, 1, 3.0 / 16.0),
    (0, 1, 5.0 / 16.0),
    (1, 1, 1.0 / 16.0),
)

# 8x8 Bayer thresholds in (0,1), for rendering paired cells at their solved ratio. Ordered
# thresholding is spatially memoryless: over any window the share of pixels below a ratio equals
# the ratio, so the rendered average equals the solved mix by construction.
_BAYER8: Tuple[Tuple[float, ...], ...] = tuple(
    tuple((v + 0.5) / 64.0 for v in row)
    for row in (
        (0, 32, 8, 40, 2, 34, 10, 42),
        (48, 16, 56, 24, 50, 18, 58, 26),
        (12, 44, 4, 36, 14, 46, 6, 38),
        (60, 28, 52, 20, 62, 30, 54, 22),
        (3, 35, 11, 43, 1, 33, 9, 41),
        (51, 19, 59, 27, 49, 17, 57, 25),
        (15, 47, 7, 39, 13, 45, 5, 37),
        (63, 31, 55, 23, 61, 29, 53, 21),
    )
)

# Per-channel cap on diffused error, in OKLab*100 units. Without it a run of out-of-gamut pixels
# compounds its own residual and smears a visible trail.
#
# Loosening it improves blurred CIEDE2000 on every dithered image (2.911 at 6, 2.268 at 16), but
# that is the wrong judge: the residual then wanders further before saturating, and in a near-black
# region it lands on the only entries carrying the source's hue, all far lighter. T3nuxFX's dark
# navy goes 28.9% purple entries at 6 to 43.8% at 12 - closer on average, visibly more purple.
# Raise it only alongside a way to keep dark regions off the chromatic entries.
#
# Both tables are indexed by the source PLUS the accumulated residual, so what a table decides for
# a colour is not reliably what that colour gets: over the XP grass the residual carries the lookup
# a mean 9.44 cells away, and only 46% of correctly-paired pixels still land on their pair. Looking
# the blend up by the source alone honours the table but strands the diffusion in palette holes
# (KH3 1.52 > 3.30 blurred CIEDE2000), so any fix there is a redesign rather than a switch.
#
# {@link LUT_AB_LIMIT} must cover the sRGB gamut plus this, so the two move together.
ERROR_CLAMP = 6.0

# Dark-source handling, in OKLab*100 units. Two mechanisms, tuned together.
#
# Chroma does not shrink with lightness, so a near-black pixel can report a chroma it is far too
# dark to show: T3nuxFX's navy is L 3-8 with nominal chroma up to 49, while the only entries
# carrying that hue are vivid violets around L* 32. Matching it faithfully renders the region as
# Black plus loud violet speckle, and it gets louder as the source gets darker. Fixes keyed on the
# looked-up cell all fail, because the table is indexed after diffusion error is added; both
# mechanisms here key on the SOURCE pixel, which the loop reads before any error arrives.
#
# SOURCE_CHROMA_FADE_L scales the source's a,b toward zero below this lightness (square-root ramp,
# so mid-darks keep most of their chroma), so the invisible-chroma demand is never generated at
# all. DARK_SOURCE_L / DARK_ENTRY_LIFT / DARK_ENTRY_PENALTY then penalise entries far lighter than
# a dark source at choice time, recovering the darkness the fade alone cannot - unbiased lightness
# error still diffuses upward into the palette's dark gap.
#
# Together they beat either alone and are smoother than the unmodified loop on a navy-to-blue
# gradient, where each alone sharpened it. Exact palette colours still map to themselves.
SOURCE_CHROMA_FADE_L = 32.0
DARK_SOURCE_L = 24.0
DARK_ENTRY_LIFT = 12.0
DARK_ENTRY_PENALTY = 1.5


def pack_rgb(rgb: np.ndarray) -> NDArray[np.int32]:
    """
    Fold RGB triples into one integer each, so they can be sorted as scalars.

    np.unique with axis=0 takes a void-view lexsort over the rows, which costs seconds on a
    multi-megapixel image. The plain 1-D path gives identical groupings for far less.

    Args:
      rgb: uint8 array [...,3]
    Returns:
      int32 array [...] holding r<<16 | g<<8 | b
    """
    wide = np.asarray(rgb, dtype=np.int32)
    return (wide[..., 0] << 16) | (wide[..., 1] << 8) | wide[..., 2]


def unpack_rgb(packed: NDArray[np.integer]) -> U8Image:
    """
    Undo {@link pack_rgb}.

    Args:
      packed: integer array [...] of packed colours
    Returns:
      uint8 array [...,3]
    """
    values = np.asarray(packed)
    return np.stack(
        [(values >> 16) & 0xFF, (values >> 8) & 0xFF, values & 0xFF], axis=-1
    ).astype(np.uint8, copy=False)


def unique_visible(
    rgb: U8Image, alpha: U8Mask
) -> Tuple[U8Image, NDArray[np.int64], NDArray[np.int64]]:
    """
    Collapse the visible pixels to their distinct colours.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]; only alpha > 0 counts as visible
    Returns:
      tuple of (unique colours [U,3] uint8, counts [U] int64, inverse index [Nvisible] int64)
    """
    visible = alpha > 0
    if not np.any(visible):
        empty_u8 = np.zeros((0, 3), dtype=np.uint8)
        empty_i64 = np.zeros((0,), dtype=np.int64)
        return empty_u8, empty_i64, empty_i64

    packed = pack_rgb(rgb[visible].reshape(-1, 3))
    uniques, inverse, counts = np.unique(
        packed, return_inverse=True, return_counts=True
    )
    return (
        unpack_rgb(uniques),
        counts.astype(np.int64, copy=False),
        inverse.reshape(-1).astype(np.int64, copy=False),
    )


def map_flat(rgb: U8Image, alpha: U8Mask, palette: Palette) -> U8Image:
    """
    Map without dithering: each distinct colour takes one palette entry.

    Cost scales with the palette and the number of distinct colours, not the pixel count. This is
    the pixel-art path, so it matches through {@link assign_distinct} to keep shading steps apart.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
      palette: the {@link Palette} to map onto
    Returns:
      uint8 image [H,W,3]; pixels with alpha == 0 are copied through untouched
    """
    out = rgb.copy()
    uniques, counts, inverse = unique_visible(rgb, alpha)
    if uniques.shape[0] == 0:
        return out

    chosen = assign_distinct(srgb_to_cielab(uniques), palette, counts)
    out[alpha > 0] = palette.rgb[chosen[inverse]]
    return out


def map_dithered(rgb: U8Image, alpha: U8Mask, palette: Palette) -> U8Image:
    """
    Map with serpentine Floyd-Steinberg error diffusion in OKLab.

    Rows alternate direction, which stops the residual from consistently dragging toward one
    side and producing directional streaks. Transparent pixels neither take a colour nor receive
    error, so a shape's edge does not bleed into the background.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
      palette: the {@link Palette} to map onto
    Returns:
      uint8 image [H,W,3]; pixels with alpha == 0 are copied through untouched
    """
    height, width, _ = rgb.shape
    out = rgb.copy()
    if height == 0 or width == 0 or not np.any(alpha > 0):
        return out

    source = srgb_to_oklab(rgb).astype(np.float64, copy=True)

    # Fade invisible chroma out of near-black sources before any error exists - see
    # {@link SOURCE_CHROMA_FADE_L}.
    fade = np.sqrt(np.clip(source[..., 0] / SOURCE_CHROMA_FADE_L, 0.0, 1.0))
    source[..., 1] *= fade
    source[..., 2] *= fade

    # Flat Python containers for the hot loop; see the module comment on why.
    lut = palette.lut.reshape(-1).tolist()
    pairs = palette.pair_lut.reshape(-1).tolist()
    pal_oklab = [tuple(float(v) for v in row) for row in palette.oklab]
    pal_light = [row[0] for row in pal_oklab]
    entry_count = len(pal_oklab)
    pal_rgb = palette.rgb

    last = LUT_SIZE - 1
    step_l = LUT_L_MAX / last
    step_ab = (2.0 * LUT_AB_LIMIT) / last

    indices = np.zeros((height, width), dtype=np.int32)
    # Error rows are padded by one on each side so neighbour writes never need a bounds check.
    next_error = [[0.0, 0.0, 0.0] for _ in range(width + 2)]

    for y in range(height):
        row_lab = source[y].tolist()
        row_alpha = alpha[y].tolist()
        current_error = next_error
        next_error = [[0.0, 0.0, 0.0] for _ in range(width + 2)]
        row_out = [0] * width

        left_to_right = (y % 2) == 0
        xs = range(width) if left_to_right else range(width - 1, -1, -1)
        direction = 1 if left_to_right else -1

        for x in xs:
            if not row_alpha[x]:
                continue

            pixel = row_lab[x]
            carried = current_error[x + 1]
            lightness = pixel[0] + carried[0]
            green_red = pixel[1] + carried[1]
            blue_yellow = pixel[2] + carried[2]

            # Quantise to the nearest grid cell, clamping out-of-gamut values to the edge.
            i = int(lightness / step_l + 0.5)
            j = int((green_red + LUT_AB_LIMIT) / step_ab + 0.5)
            k = int((blue_yellow + LUT_AB_LIMIT) / step_ab + 0.5)
            i = 0 if i < 0 else (last if i > last else i)
            j = 0 if j < 0 else (last if j > last else j)
            k = 0 if k < 0 else (last if k > last else k)

            cell = (i * LUT_SIZE + j) * LUT_SIZE + k
            packed = pairs[cell]

            # Sources darker than DARK_SOURCE_L resist entries far lighter than themselves. Keyed
            # on the source's own lightness, not the error-adjusted one - that is the whole trick.
            dark_u = 0.0
            source_l = pixel[0]
            if source_l < DARK_SOURCE_L:
                dark_u = 1.0 - source_l / DARK_SOURCE_L

            if packed < 0:
                choice = lut[cell]
                if dark_u > 0.0 and pal_light[choice] > source_l + DARK_ENTRY_LIFT:
                    # The table's pick is too light for this dark source: re-search every entry
                    # with the lightness penalty in force. Rare, so the scan stays off the hot path.
                    best_distance = 1e18
                    for entry in range(entry_count):
                        candidate = pal_oklab[entry]
                        distance = (
                            (lightness - candidate[0]) ** 2
                            + (green_red - candidate[1]) ** 2
                            + (blue_yellow - candidate[2]) ** 2
                        )
                        over = pal_light[entry] - (source_l + DARK_ENTRY_LIFT)
                        if over > 0.0:
                            penalty = DARK_ENTRY_PENALTY * dark_u * over
                            distance += penalty * penalty
                        if distance < best_distance:
                            best_distance = distance
                            choice = entry
            else:
                # This cell is better served by mixing two entries than by any single one. An
                # ordered Bayer threshold renders the solved ratio directly, so the local average
                # hits it by construction. Choosing by error proximity instead sounds equivalent
                # but is not: in deep holes {@link ERROR_CLAMP} truncates the correction before it
                # can pull the mix far enough and the average lands several L* too light. The
                # residual is still diffused, which neighbouring unpaired cells rely on.
                first = (packed >> 8) & 0xFF
                second = packed & 0xFF
                near, far = pal_oklab[first], pal_oklab[second]
                to_first = (
                    (lightness - near[0]) ** 2
                    + (green_red - near[1]) ** 2
                    + (blue_yellow - near[2]) ** 2
                )
                to_second = (
                    (lightness - far[0]) ** 2
                    + (green_red - far[1]) ** 2
                    + (blue_yellow - far[2]) ** 2
                )
                # An exact hit snaps, so palette-colour input stays a no-op whatever the
                # threshold says.
                if to_first <= 1e-9:
                    choice = first
                elif to_second <= 1e-9:
                    choice = second
                else:
                    weight_first = ((packed >> 16) & 0xFF) / 255.0
                    threshold = _BAYER8[y & 7][x & 7]
                    choice = first if threshold < weight_first else second
            row_out[x] = choice
            target = pal_oklab[choice]

            err_l = lightness - target[0]
            err_a = green_red - target[1]
            err_b = blue_yellow - target[2]
            if err_l > ERROR_CLAMP:
                err_l = ERROR_CLAMP
            elif err_l < -ERROR_CLAMP:
                err_l = -ERROR_CLAMP
            if err_a > ERROR_CLAMP:
                err_a = ERROR_CLAMP
            elif err_a < -ERROR_CLAMP:
                err_a = -ERROR_CLAMP
            if err_b > ERROR_CLAMP:
                err_b = ERROR_CLAMP
            elif err_b < -ERROR_CLAMP:
                err_b = -ERROR_CLAMP

            for dx, dy, weight in _FS_KERNEL:
                # Mirror the horizontal offset on right-to-left rows.
                nx = x + dx * direction
                if not (0 <= nx < width):
                    continue
                bucket = (current_error if dy == 0 else next_error)[nx + 1]
                bucket[0] += err_l * weight
                bucket[1] += err_a * weight
                bucket[2] += err_b * weight

        indices[y] = row_out

    visible = alpha > 0
    out[visible] = pal_rgb[indices[visible]]
    return out


def map_image(
    rgb: U8Image, alpha: U8Mask, palette: Palette, *, dither: bool
) -> U8Image:
    """
    Map an image onto a palette.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
      palette: the {@link Palette} to map onto
      dither: True for {@link map_dithered}, False for {@link map_flat}
    Returns:
      uint8 image [H,W,3]
    """
    return (
        map_dithered(rgb, alpha, palette) if dither else map_flat(rgb, alpha, palette)
    )


__all__ = [
    "ERROR_CLAMP",
    "pack_rgb",
    "unpack_rgb",
    "unique_visible",
    "map_flat",
    "map_dithered",
    "map_image",
]
