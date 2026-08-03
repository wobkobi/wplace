# palette_map/dither.py
"""
Mapping an image onto a palette, with or without dithering.

Undithered is fully vectorised: each distinct source colour is matched once and the result is
scattered back through the inverse index.

Dithered is serpentine Floyd-Steinberg with the residual diffused in all three OKLab channels.
Diffusing lightness alone (as the previous implementation did) discards the hue and chroma error
entirely, which is what caused colour gradients to band.

The inner loop deliberately works on plain Python lists rather than numpy scalars. Indexing a
numpy array element by element costs more than the arithmetic around it: the same loop measured
5.9 us/px through numpy scalars against 2.5 us/px through lists.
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
# the ratio, so the rendered average equals the solved mix by construction - which error-proximity
# choice does not achieve in deep palette holes (see the paired branch in {@link map_dithered}).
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
# It has to be loose enough for the palette's holes. Rendering a colour the palette cannot reach
# needs the residual to swing about as far as the hole is deep, so that the choice flips to the
# far entry and the two average out; capped tighter than that, the error saturates first and the
# diffusion never gets there. Swept over six dithered images: mean blurred CIEDE2000 is 2.911 at
# 6, 2.488 at 10, 2.319 at 12 and 2.268 at 16, and by that measure every image improves.
#
# It is still 6, because blurred error is the wrong judge here. Loosening it lets the residual
# wander further before it saturates, and in a near-black region that wandering lands on the only
# entries carrying the source's hue - all of which are far lighter than it. T3nuxFX's dark navy
# goes from 28.9% purple entries at 6 to 43.8% at 12: the average is closer and it reads visibly
# more purple. Per-pixel p99 does not catch it either (25.2 to 29.2), because the problem is which
# colours are used rather than how far any one pixel is off.
#
# Raise it only alongside a way to keep dark regions off the chromatic entries. Nothing keyed on
# the cell works, since the table is indexed after the error is added and by then a near-black
# pixel no longer looks near-black.
#
# That last sentence is the general shape of this loop's limits, not a detail of near-blacks. Both
# tables are indexed by the source PLUS the accumulated residual, so what a table decides for a
# colour is not reliably what that colour gets. Measured over the XP grass: the residual carries
# the lookup a mean 9.44 cells away, so of the 70% of pixels whose source sits in a cell the
# solver paired correctly, only 46% still land there - the rest read whatever pair the drifted
# cell happens to hold. It is why a solved mix can be right in the table and absent from the
# image, and it is the same mechanism behind the near-black violet above, the sky's Indigo
# speckle and aidan's mouth texture.
#
# Looking the blend up by the source instead does honour the table (the XP grass recovers its
# goldenrod, 4.5% to 14.2% against the old build's 16.4%, and its hue error halves), but removing
# the residual from that lookup costs far more elsewhere: KH3 goes 1.52 to 3.30 blurred CIEDE2000
# and T3nuxFX 2.70 to 4.10, because the diffusion loses the feedback it needs in palette holes.
# Any fix here has to keep that feedback, so it is a redesign rather than a switch.
#
# {@link LUT_AB_LIMIT} must cover the sRGB gamut plus this, so the two move together.
ERROR_CLAMP = 6.0

# Dark-source handling, in OKLab*100 units. Two mechanisms, tuned together.
#
# CIELab and OKLab chroma do not shrink with lightness, so a near-black pixel can report a large
# chroma it is far too dark to show: T3nuxFX's navy is L 3-8 with nominal chroma up to 49. The
# palette has exactly one entry below L* 18 (Black), and the only entries carrying that hue are
# vivid violets around L* 32, so matching that invisible chroma faithfully renders a near-black
# region as Black plus loud violet speckle - and the region gets LOUDER as the source gets darker.
#
# Every fix keyed on the looked-up cell fails, because the table is indexed after diffusion error
# is added and by then a near-black source no longer looks near-black. Both mechanisms here key
# on the SOURCE pixel instead, which the loop reads before any error arrives:
#
# SOURCE_CHROMA_FADE_L: below this source lightness the source's a,b are scaled toward zero
# (square-root ramp, so mid-dark colours keep most of their chroma) before diffusion begins. The
# invisible-chroma demand is then never generated at all. Swept {10,15,20,25,32} x {linear,sqrt}
# against a five-image regression gate: sqrt/32 cuts loud-violet entries in T3nuxFX's dark region
# from 23.5% of pixels to 6.5% and halves them across the whole image, for +0.075 mean blurred
# CIEDE2000 on the regression set. Linear at the same threshold overshoots (shadow +0.48).
#
# DARK_SOURCE_L / DARK_ENTRY_LIFT / DARK_ENTRY_PENALTY: at choice time, when the source is
# darker than DARK_SOURCE_L, entries whose lightness exceeds source + DARK_ENTRY_LIFT pay a
# penalty that grows toward black. This recovers the darkness the fade alone cannot (mean output
# L* in the dark region 13.1 > 12.5 against a source of 5.9), because unbiased lightness error
# still diffuses upward into the palette's dark gap.
#
# Combined they beat either alone: the fade quiets the violet, the penalty restores the level,
# and on a synthetic navy-to-blue gradient the pair is SMOOTHER than the unmodified loop (max
# 4px lightness step 4.42 vs 5.48) where each mechanism alone sharpened it. Exact palette
# colours still map to themselves under both, so idempotence holds.
SOURCE_CHROMA_FADE_L = 32.0
DARK_SOURCE_L = 24.0
DARK_ENTRY_LIFT = 12.0
DARK_ENTRY_PENALTY = 1.5


def pack_rgb(rgb: np.ndarray) -> NDArray[np.int32]:
    """
    Fold RGB triples into one integer each, so they can be sorted as scalars.

    np.unique with axis=0 takes a void-view lexsort over the rows, which on a multi-megapixel
    image costs seconds. Packing to a single column and using the plain 1-D path is far cheaper
    and gives identical groupings.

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

    Colours are matched once each, so cost scales with the palette and the number of distinct
    colours rather than with the pixel count. This is the pixel-art path, so it matches through
    {@link assign_distinct} to avoid collapsing separate shading steps onto one entry.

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
    # {@link SOURCE_CHROMA_FADE_L}. Applied to the source rather than at lookup time, because
    # after error accumulates a near-black pixel no longer looks near-black to the table.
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

            # Sources darker than DARK_SOURCE_L resist entries far lighter than themselves.
            # Keyed on the source's own lightness, not the error-adjusted one - that is the
            # whole trick; see the dark-source comment at the top of the module.
            dark_u = 0.0
            source_l = pixel[0]
            if source_l < DARK_SOURCE_L:
                dark_u = 1.0 - source_l / DARK_SOURCE_L

            if packed < 0:
                choice = lut[cell]
                if dark_u > 0.0 and pal_light[choice] > source_l + DARK_ENTRY_LIFT:
                    # The table's pick is too light for this dark source: re-search all
                    # entries with the lightness penalty in force. Rare (dark pixels whose
                    # nearest entry is far lighter), so the full scan stays off the hot path.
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
                # This cell is better served by mixing two entries than by any single one. The
                # solved mixing ratio is stored with the pair, and an ordered Bayer threshold
                # renders it directly: over any window the share of picks equals the ratio, so
                # the local average hits the solved mix by construction. Choosing by error
                # proximity instead sounds equivalent but is not - in deep palette holes
                # {@link ERROR_CLAMP} truncates the correction before it can pull the mix far
                # enough, and the average lands several L* too light (T3nuxFX's navy +4.6,
                # aidan's shadows +4.9; both within +0.7 rendered this way). The residual is
                # still diffused, which neighbouring unpaired cells rely on.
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
                # An exact hit on either entry snaps to it, so palette-colour input stays a
                # no-op whatever the threshold says (idempotence).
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
