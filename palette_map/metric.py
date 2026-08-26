# palette_map/metric.py
"""
Colour matching: CIEDE2000 and the lookup table built from it.

CIEDE2000 beats Euclidean OKLab on the sample corpus - it roughly halves mean hue error on flat
pixel art and keeps pure greys grey unaided. The correction terms below sit on top of it, each
swept against the corpus rather than picked by eye. kL stays at the standard 1: lowering it fixes
highlights that drop to a darker entry, but lets a chromatic candidate beat the muted one a
desaturated region needs.

Cost does not matter - the metric runs only when building the table, which is cached to disk.
"""

from __future__ import annotations

import hashlib
import heapq
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .colour import oklab_to_cielab

# These take CIELab rows but coerce internally, so any float width is fine.
LabLike = NDArray[np.floating]

# Penalty per unit of CIELab chroma a candidate adds beyond the source's own chroma. Zero unless
# the candidate is *more* chromatic, so nothing already at the right saturation is affected.
#
# CIEDE2000 alone trades saturation for a better lightness match, which over a large flat region
# reads as the colour gaining saturation: a #495c6b armour panel (chroma 13) matched Dark Blue at
# chroma 45. Swept area-weighted over the sample corpus, since the colours covering the most pixels
# overshoot hardest. Every value in [0.086, 0.092] is byte-identical across the corpus, so 0.089 is
# the centre of that window. Do not raise past ~0.13 - at 0.14 ana's #2f2f2f falls off Dark Slate
# onto Dark Gray, the shading collapse this palette is worst at.
CHROMA_RESTRAINT = 0.089

if TYPE_CHECKING:  # avoids a circular import at runtime
    from .palette import Palette

# Lookup table geometry, spanning OKLab because that is the space the dither loop accumulates error
# in, so lookups need no conversion in the hot path. A lookup rounds to the nearest cell centre, so
# at 64 cells per axis it picks a different entry than exact matching for 7% of random sRGB colours
# (mean 0.59 CIEDE2000 worse). 128 halves both but costs 36s to build against 0.5s for no visible
# difference on the sample photos, and every --limit run would pay it: a subset table cannot be
# translated from its parent's, since dropping entries moves 20-30% of cells to a new winner.
LUT_BITS = 6
LUT_SIZE = 1 << LUT_BITS  # 64 cells per axis
LUT_L_MAX = 100.0
# The sRGB gamut reaches |a| 27.6 and |b| 31.0, and a diffused value can push ERROR_CLAMP (6) past
# that, so the worst excursion is 37. Anything beyond clamps to the edge cell. Tracks ERROR_CLAMP -
# raising that without raising this clips the residual at the table's edge and quietly undoes it.
LUT_AB_LIMIT = 38.0

# How much of the gap between two source colours may be spent keeping them on separate entries.
#
# Nearest-match alone collapses shading steps. The allowance scales with how far apart the two
# *sources* are rather than being flat, because the failure modes pull opposite ways: ana's #4a4749
# and #2f2f2f are separate tones worth keeping apart, while juno's #fde6d3 and #fff7e7 are the same
# cream and forcing them apart would invent a difference the source does not have.
#
# Swept 0.20-0.50 - a straight trade of colours kept against error, no knee anywhere, so 0.30 is a
# middle rather than a measured best. Undithered path only; error diffusion already spreads colours
# across the palette, so applying it there would fight the diffusion.
DISTINCTNESS_FRACTION = 0.30

# Where the distinctness move is not allowed to send a neutral source.
#
# The move is chosen on cost alone, which lets it undo {@link CHROMA_RESTRAINT} - leaving the
# neutral axis is a qualitatively different move from sliding along it, and cost does not say so.
# A 256-level grey ramp is the worst case: its losers land on Slate, Dark Tan and Tan, banding blue
# and tan through input with no hue in it. NEUTRAL_SOURCE_CHROMA gates which sources this binds;
# applying it to every source costs four times as much detail, since chromatic sources do have a
# hue and moving along it is what distinctness is for.
#
# The ceiling is a threshold against discrete palette chroma, so only the window matters: above
# Dark Slate at 5.8 (ana's #2f2f2f must reach it) and below Slate Blue at 13.1 (the ramp must not).
NEUTRAL_SOURCE_CHROMA = 2.0
NEUTRAL_MOVE_CEILING = 9.5

# The same leak one step out from neutral. A muted source is not hueless, so the gate above lets it
# move, and cost alone sends it somewhere far more saturated - ashe's #495c6b at chroma 11.4 loses
# Dark Slate and lands on Dark Blue at 48.6, which the metric scores as an improvement while a
# muted grey-blue turns vivid on screen. Binds where {@link CHROMA_RESTRAINT} cannot, since that
# scores the first choice and the move happens afterwards.
MOVE_CHROMA_HEADROOM = 16.0

# How much better a two-entry blend must be than the best single entry before the dither loop is
# restricted to that blend. See {@link build_pair_lut}.
#
# Diffusion picks the entry nearest a running error, which says nothing about hue. Where the
# palette has no colour of the right hue at that lightness it settles on a close-enough compromise
# instead of alternating between two entries that average to the target - KH3's navy #0f2650 takes
# Dark Slate Blue at 14.22 over a Black/Dark Blue blend 0.86 away with the right hue. What solving
# the blend up front buys is accuracy, not hue.
#
# Swept 0-3 over six dithered images: flat around the minimum, and no cost in speckle anywhere in
# that range. Below 0.05 nearly every cell pairs, leaving no room to reach a third entry.
BLEND_GAIN = 0.15
# Entries considered as blend partners, by cost. All pairs among them are solved, so this is
# quadratic: 6 gives 15 pairs per cell. It has to reach past the entries that merely score well -
# Black ranks 4th or 5th for the dark navies it renders, so at 4 that pair was never scored and
# they came back purple. Past 6 partners get far enough away that blurred CIEDE2000 climbs.
BLEND_TOPK = 6

# Penalty per unit of CIELab chroma a blend gives up against the cell it is standing in for.
#
# A blend is a chord between two hues, so it passes inside the chroma circle and any pair is less
# saturated than three entries could reach. Ranking on CIEDE2000 alone walks into that, because the
# metric under-weights chroma next to lightness: KH3's blues came out 3.90 chroma flat, turning
# grey. Scoring the shortfall costs nothing elsewhere - preserving chroma also lands closer
# overall. Only a shortfall is penalised; overshoot is already {@link CHROMA_RESTRAINT}'s job.
BLEND_CHROMA_KEEP = 0.5

# Most CIELab chroma either half of a pair may carry beyond the cell it stands in for.
#
# Scoring the blend is not enough, because a mix hides what it is made of: to reach a dark navy's
# chroma the solver pairs Black with Indigo at chroma 96 against the cell's 34, and the average
# comes out right while the texture is loud violet speckle. Same rule as
# {@link CHROMA_RESTRAINT}, applied to what the pair is built from rather than where it lands.
# Tighter than 25 refuses too many pairs, cells fall back to a single entry, and the purple this
# exists to avoid comes back.
BLEND_PARTNER_HEADROOM = 30.0

# Lightness below which chroma stops being worth chasing, for the shortfall term above.
#
# CIELab's a*/b* do not shrink with L*, so a near-black can report a chroma it is far too dark to
# show - T3nuxFX's navy #020237 is L* 3 at chroma 36, and nothing in the palette carries that below
# L* 31.8. An unweighted shortfall spends the whole lightness budget reaching for it and renders
# the region mid-purple. Swept at 10, 20, 25, 35: flat from 20 up, so 25 is the middle.
BLEND_CHROMA_VISIBLE_L = 25.0

# How badly a single entry must fit before a cell is allowed to blend at all.
#
# {@link BLEND_GAIN} is nearly always satisfied by some margin, so on its own it pairs almost every
# cell. Pairing a cell the palette already covers is not free: the loop can then only choose
# between those two entries, so neighbouring cells across a smooth gradient hand off between
# different pairs and it bands. Requiring the single entry to be genuinely poor confines pairing to
# actual palette holes, which is what it was for.
#
# Judge this on whole-image purple, not inside a blue-hue mask - the mask covers under 6% of KH3
# and optimising it sent whole-image purple the other way without showing up.
BLEND_SINGLE_FLOOR = 8.0

# Neutral partners considered per cell, alongside the {@link BLEND_TOPK} cost-ranked pairs.
#
# A muted colour is best rendered as its correct-hue entry mixed with a neutral, but cost ranking
# rarely surfaces that pair: for a muddy navy the six cheapest entries are all chromatic, several
# violet, and CIEDE2000 rates a violet-tinted mix level with a correct-hue one. So each cell also
# pairs every top-{@link BLEND_TOPK} entry with its nearest near-neutral entries by lightness
# (palette chroma below BLEND_NEUTRAL_CHROMA), scored identically. A muted-cell hue penalty was
# tried instead and failed - dH between the two mixes is too small, so it mostly unpaired good
# pairs while barely moving the violet share.
BLEND_NEUTRAL_PARTNERS = 3
BLEND_NEUTRAL_CHROMA = 16.0

# What a blue or near-neutral cell pays for reaching a violet-ward entry, in the dither tables.
#
# CIEDE2000 picks Dark Slate Blue (hue 300) for a navy around hue 288 because it is near-exact on
# lightness and chroma and only ~12 degrees off on hue - and that hue error is what reads as
# indigo. The same entry also collects near-neutral darks, whose nominal hue means nothing at
# chroma 10. So a blue-hued cell with real chroma, or a near-neutral one at any hue, pays to cross
# the boundary, ramping with distance past it; entries below VIOLET_MIN_CHROMA are exempt so Dark
# Slate and Slate - the greys this steers work toward - are never touched.
#
# Swept 0 to 40, saturating at 20, with nothing traded: violet share and blurred CIEDE2000 both
# improve across the sample images. Dither tables only, never the flat path's cost, so pixel art is
# byte-identical by construction and genuinely violet sources are unaffected.
VIOLET_PENALTY = 20.0
VIOLET_HUE_LO, VIOLET_HUE_HI = 296.0, 350.0
VIOLET_MIN_CHROMA = 20.0
VIOLET_RAMP_DEGREES = 20.0
BLUE_HUE_LO, BLUE_HUE_HI = 260.0, 296.0
BLUE_MIN_CHROMA = 12.0
NEUTRAL_CELL_CHROMA = 18.0


def _violet_bias(cell_lab: np.ndarray, palette: "Palette") -> NDArray[np.float64]:
    """
    Cost a blue or near-neutral cell pays per violet-ward entry - see {@link VIOLET_PENALTY}.

    Args:
      cell_lab: CIELab rows [N,3] of the cells being scored
      palette: the {@link Palette} being matched against
    Returns:
      float64 array [N,P] to add to the cost, zero wherever the rule does not apply
    """
    if VIOLET_PENALTY <= 0.0:
        return np.zeros((cell_lab.shape[0], len(palette)), dtype=np.float64)

    pal_lab = palette.cielab.astype(np.float64)
    pal_hue = (np.degrees(np.arctan2(pal_lab[:, 2], pal_lab[:, 1])) + 360.0) % 360.0
    pal_chroma = np.hypot(pal_lab[:, 1], pal_lab[:, 2])
    violet = (
        (pal_hue >= VIOLET_HUE_LO)
        & (pal_hue <= VIOLET_HUE_HI)
        & (pal_chroma > VIOLET_MIN_CHROMA)
    )
    shape = np.where(
        violet,
        np.clip((pal_hue - VIOLET_HUE_LO) / VIOLET_RAMP_DEGREES + 0.3, 0.0, 1.0),
        0.0,
    )

    rows = cell_lab.astype(np.float64)
    cell_hue = (np.degrees(np.arctan2(rows[:, 2], rows[:, 1])) + 360.0) % 360.0
    cell_chroma = np.hypot(rows[:, 1], rows[:, 2])
    blue = (cell_hue >= BLUE_HUE_LO) & (cell_hue <= BLUE_HUE_HI) & (cell_chroma > BLUE_MIN_CHROMA)
    protected = blue | (cell_chroma <= NEUTRAL_CELL_CHROMA)
    return VIOLET_PENALTY * np.where(protected[:, None], shape[None, :], 0.0)

# Chroma above which a cell is left to plain diffusion instead of being paired.
#
# Where a cell is more saturated than anything in the palette, the only pair reaching its chroma is
# a blue with a violet, so the region alternates near-binary and reads purple however finely it is
# dithered. Unpaired, diffusion spreads it across more entries and uses less of the violet.
# WindowsXP's sky is the case: chroma 83 against a most-saturated blue of 48.6. Below 70 this
# starts refusing pairs that were doing real work.
BLEND_CHROMA_CEILING = 70.0

# Above this many distinct colours, distinctness is meaningless (the palette is saturated) and
# the full (U,P) matrix the greedy pass needs would be large, so fall back to plain matching.
_DISTINCT_MAX_SOURCES = 4096

_SOURCE_CHUNK = 4096

_CACHE_DIR = Path(__file__).resolve().parent / "_lut_cache"


def _delta_e2000_core(
    l1: np.ndarray,
    a1: np.ndarray,
    b1: np.ndarray,
    l2: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
) -> NDArray[np.float64]:
    """
    CIEDE2000 over broadcastable channel arrays, with kL = kC = kH = 1.

    Shared by the matrix and pairwise forms so there is exactly one copy of the formulation. The
    hue-mean and rotation terms are where implementations usually go wrong, so both follow the CIE
    definition branch for branch.

    Args:
      l1: lightness of the first colour
      a1: green-red axis of the first colour
      b1: blue-yellow axis of the first colour
      l2: lightness of the second colour
      a2: green-red axis of the second colour
      b2: blue-yellow axis of the second colour
    Returns:
      float64 array of colour differences, broadcast to the common shape
    """
    chroma1, chroma2 = np.hypot(a1, b1), np.hypot(a2, b2)
    chroma_mean = 0.5 * (chroma1 + chroma2)
    # G expands the a axis for low-chroma pairs, which is what makes near-neutrals behave.
    g = 0.5 * (1.0 - np.sqrt(chroma_mean**7 / (chroma_mean**7 + 25.0**7)))

    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    delta_l = l2 - l1
    delta_c = c2p - c1p

    chroma_product = c1p * c2p
    delta_h = h2p - h1p
    delta_h = np.where(delta_h > 180.0, delta_h - 360.0, delta_h)
    delta_h = np.where(delta_h < -180.0, delta_h + 360.0, delta_h)
    delta_h = np.where(chroma_product == 0.0, 0.0, delta_h)
    delta_hp = 2.0 * np.sqrt(chroma_product) * np.sin(np.radians(0.5 * delta_h))

    l_mean = 0.5 * (l1 + l2)
    c_mean = 0.5 * (c1p + c2p)

    hue_sum = h1p + h2p
    hue_gap = np.abs(h1p - h2p)
    h_mean = np.where(
        chroma_product == 0.0,
        hue_sum,
        np.where(
            hue_gap <= 180.0,
            0.5 * hue_sum,
            np.where(hue_sum < 360.0, 0.5 * (hue_sum + 360.0), 0.5 * (hue_sum - 360.0)),
        ),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_mean - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_mean))
        + 0.32 * np.cos(np.radians(3.0 * h_mean + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_mean - 63.0))
    )

    s_l = 1.0 + (0.015 * (l_mean - 50.0) ** 2) / np.sqrt(20.0 + (l_mean - 50.0) ** 2)
    s_c = 1.0 + 0.045 * c_mean
    s_h = 1.0 + 0.015 * c_mean * t

    # Rotation term, which corrects the blue region where hue and chroma errors interact.
    theta = 30.0 * np.exp(-(((h_mean - 275.0) / 25.0) ** 2))
    r_c = 2.0 * np.sqrt(c_mean**7 / (c_mean**7 + 25.0**7))
    r_t = -np.sin(np.radians(2.0 * theta)) * r_c

    term_l = delta_l / s_l
    term_c = delta_c / s_c
    term_h = delta_hp / s_h
    # Clamped at zero because the rotation term can drive a tiny negative through float error.
    return np.sqrt(
        np.maximum(0.0, term_l**2 + term_c**2 + term_h**2 + r_t * term_c * term_h)
    )


def delta_e2000(lab_a: LabLike, lab_b: LabLike) -> NDArray[np.float64]:
    """
    CIEDE2000 between every row of lab_a and every row of lab_b.

    Args:
      lab_a: CIELab array [N,3]
      lab_b: CIELab array [P,3]
    Returns:
      float64 array [N,P] of colour differences
    """
    a_rows = np.asarray(lab_a, dtype=np.float64).reshape(-1, 3)
    b_rows = np.asarray(lab_b, dtype=np.float64).reshape(-1, 3)
    return _delta_e2000_core(
        a_rows[:, None, 0],
        a_rows[:, None, 1],
        a_rows[:, None, 2],
        b_rows[None, :, 0],
        b_rows[None, :, 1],
        b_rows[None, :, 2],
    )


def delta_e2000_pairwise(lab_a: LabLike, lab_b: LabLike) -> NDArray[np.float64]:
    """
    CIEDE2000 between matching rows of two equally long arrays.

    Use this whenever colours are already paired up, rather than calling {@link delta_e2000} row by
    row in a Python loop.

    Args:
      lab_a: CIELab array [N,3]
      lab_b: CIELab array [N,3]
    Returns:
      float64 array [N] of colour differences
    Raises:
      ValueError: if the two arrays are different lengths
    """
    a_rows = np.asarray(lab_a, dtype=np.float64).reshape(-1, 3)
    b_rows = np.asarray(lab_b, dtype=np.float64).reshape(-1, 3)
    if a_rows.shape != b_rows.shape:
        raise ValueError(
            f"pairwise needs matching shapes, got {a_rows.shape} and {b_rows.shape}"
        )
    return _delta_e2000_core(
        a_rows[:, 0],
        a_rows[:, 1],
        a_rows[:, 2],
        b_rows[:, 0],
        b_rows[:, 1],
        b_rows[:, 2],
    )


def _cost_matrix(rows: np.ndarray, palette: "Palette") -> NDArray[np.float64]:
    """
    Score every source colour against every palette entry.

    Chroma for the restraint term is taken in CIELab on both sides, the same space the metric
    works in, so the two are on one scale and no conversion is needed.

    Args:
      rows: CIELab array [N,3]
      palette: the {@link Palette} to match against
    Returns:
      float64 array [N,P] of costs
    """
    pal_lab = palette.cielab
    cost = delta_e2000(rows, pal_lab)
    if CHROMA_RESTRAINT:
        pal_chroma = np.hypot(pal_lab[:, 1], pal_lab[:, 2]).astype(np.float64)
        src_chroma = np.hypot(rows[:, 1], rows[:, 2])
        cost = cost + CHROMA_RESTRAINT * np.maximum(
            0.0, pal_chroma[None, :] - src_chroma[:, None]
        )
    return cost


def _match(src_cielab: LabLike, palette: "Palette") -> NDArray[np.int32]:
    """
    Take the cheapest candidate per source, chunked to bound the (N,P) temporaries.

    Args:
      src_cielab: CIELab array [N,3]
      palette: the {@link Palette} to match against
    Returns:
      int32 array [N] of palette indices
    """
    rows = np.asarray(src_cielab, dtype=np.float64).reshape(-1, 3)
    out = np.empty(rows.shape[0], dtype=np.int32)
    for start in range(0, rows.shape[0], _SOURCE_CHUNK):
        stop = start + _SOURCE_CHUNK
        out[start:stop] = _cost_matrix(rows[start:stop], palette).argmin(axis=1)
    return out


def assign_distinct(
    src_cielab: LabLike,
    palette: "Palette",
    counts: NDArray[np.integer],
    fraction: float = DISTINCTNESS_FRACTION,
) -> NDArray[np.int32]:
    """
    Match colours while trying to keep distinct sources on distinct palette entries.

    Plain nearest-match collapses shading: two source tones close to the same entry both take it
    and a visible step disappears. Sources are handled most-used first, so a large flat region
    keeps its best match. How far a colour may be nudged scales with its distance from the colour
    already holding the entry - see {@link DISTINCTNESS_FRACTION}.

    Args:
      src_cielab: CIELab array [U,3] of distinct source colours
      palette: the {@link Palette} to match against
      counts: pixel count per source colour [U], used for the ordering
      fraction: share of the source-to-source difference that may be spent staying distinct
    Returns:
      int32 array [U] of palette indices
    """
    rows = np.asarray(src_cielab, dtype=np.float64).reshape(-1, 3)
    if fraction <= 0.0 or rows.shape[0] > _DISTINCT_MAX_SOURCES:
        return _match(rows, palette)

    cost = _cost_matrix(rows, palette)
    best = cost.argmin(axis=1).astype(np.int32)
    ranked = cost.argsort(axis=1)
    order = np.argsort(-np.asarray(counts).reshape(-1), kind="stable")

    # An entry's holder is never reassigned, so for nearly every source the colour it will contest
    # against is known before the loop starts: the first source in `order` whose best match is that
    # entry. Batching those gaps matters - measured per collision they were 66% of this function's
    # runtime. The exception is an entry claimed by a source that *moved* onto it.
    leader: dict[int, int] = {}
    for i in order:
        entry = int(best[i])
        if entry not in leader:
            leader[entry] = int(i)
    rival_of = np.array([leader[int(e)] for e in best], dtype=np.int64)
    batched_gap = delta_e2000_pairwise(rows, rows[rival_of])

    pal_lab = palette.cielab.astype(np.float64)
    pal_chroma = np.hypot(pal_lab[:, 1], pal_lab[:, 2])
    src_chroma = np.hypot(rows[:, 1], rows[:, 2])
    is_neutral = src_chroma < NEUTRAL_SOURCE_CHROMA

    out = best.copy()
    # Palette entry > the source colour holding it, so the gap between the two can be measured.
    holder: dict[int, int] = {}
    pending: list[int] = []
    for i in order:
        i = int(i)
        first = int(best[i])
        if first not in holder:
            holder[first] = i
        else:
            pending.append(i)

    # Which colour moves matters more than which arrives first. A free entry near a contested one
    # is scarce, and serving colliders in arrival order hands it to whichever happened to be
    # largest. Priced by pixels times the CIEDE2000 given up, so a large region is only exiled when
    # nothing smaller can free the entry - on wild robot that costs 1,691 px-dE against 44,389 for
    # the same one extra colour kept. Lazily reheaped: a source's price only changes when the entry
    # it was aiming at gets taken, so a stale head is re-priced rather than the queue rebuilt.
    weights = np.asarray(counts, dtype=np.float64).reshape(-1)
    queue: list[tuple[float, int, int]] = []
    for i in pending:
        target = _cheapest_free(ranked[i], holder)
        if target >= 0:
            heapq.heappush(queue, (weights[i] * (cost[i, target] - cost[i, best[i]]), i, target))

    while queue:
        _, i, target = heapq.heappop(queue)
        if target in holder:  # taken since this was priced, so re-price against what is left
            target = _cheapest_free(ranked[i], holder)
            if target >= 0:
                heapq.heappush(
                    queue, (weights[i] * (cost[i, target] - cost[i, best[i]]), i, target)
                )
            continue
        first = int(best[i])
        if (
            cost[i, target] <= cost[i, first] + fraction * float(batched_gap[i])
            and not (is_neutral[i] and pal_chroma[target] > NEUTRAL_MOVE_CEILING)
            and pal_chroma[target] <= src_chroma[i] + MOVE_CHROMA_HEADROOM
        ):
            out[i] = target
            holder[target] = i
        # Only the cheapest free entry is worth considering, so a rejection means this source
        # shares rather than falling through to a worse one.
    return out


def _cheapest_free(order_row: NDArray[np.integer], holder: dict[int, int]) -> int:
    """
    The first entry in a source's cost order that nothing holds yet.

    Args:
      order_row: palette indices for one source, cheapest first
      holder: entries already claimed, keyed by palette index
    Returns:
      the palette index, or -1 if every entry is taken
    """
    for j in order_row:
        candidate = int(j)
        if candidate not in holder:
            return candidate
    return -1


def nearest_indices(src_cielab: LabLike, palette: "Palette") -> NDArray[np.int32]:
    """
    Pick the closest palette entry for each source colour.

    CIEDE2000 plus the {@link CHROMA_RESTRAINT} term. Takes CIELab rather than RGB so callers reach
    it without a lossy round trip.

    Args:
      src_cielab: CIELab array [N,3]
      palette: the {@link Palette} to match against
    Returns:
      int32 array [N] of palette indices
    """
    return _match(src_cielab, palette)


def _lut_axes() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Build the OKLab sample positions along the L axis and the a/b axes.

    Returns:
      tuple of (lightness values [LUT_SIZE], chroma-axis values [LUT_SIZE])
    """
    lightness = np.linspace(0.0, LUT_L_MAX, LUT_SIZE, dtype=np.float64)
    chroma_axis = np.linspace(-LUT_AB_LIMIT, LUT_AB_LIMIT, LUT_SIZE, dtype=np.float64)
    return lightness, chroma_axis


def _cache_path(palette: "Palette", kind: str = "lut") -> Path:
    """
    Cache filename for one of a palette's tables, keyed by its colours and the grid geometry.

    Every constant that changes a table's contents is in the key, so a tuning change produces a new
    filename rather than silently reusing a stale table.

    Args:
      palette: the {@link Palette} the table is for
      kind: which table, since a palette has more than one
    Returns:
      path to the .npy file, which may not exist yet
    """
    digest = hashlib.sha256(
        np.ascontiguousarray(palette.rgb, dtype=np.uint8).tobytes()
        + f"|{LUT_SIZE}|{LUT_L_MAX}|{LUT_AB_LIMIT}|{CHROMA_RESTRAINT}"
        f"|{kind}|{BLEND_GAIN}|{BLEND_TOPK}|{BLEND_CHROMA_KEEP}"
        f"|{BLEND_PARTNER_HEADROOM}|{BLEND_CHROMA_VISIBLE_L}|{BLEND_SINGLE_FLOOR}"
        f"|{BLEND_CHROMA_CEILING}|{BLEND_NEUTRAL_PARTNERS}|{BLEND_NEUTRAL_CHROMA}"
        f"|{VIOLET_PENALTY}|{VIOLET_HUE_LO}|{VIOLET_HUE_HI}|{VIOLET_MIN_CHROMA}"
        f"|{VIOLET_RAMP_DEGREES}|{BLUE_HUE_LO}|{BLUE_HUE_HI}|{BLUE_MIN_CHROMA}"
        f"|{NEUTRAL_CELL_CHROMA}".encode()
    ).hexdigest()[:16]
    return _CACHE_DIR / f"{kind}_{digest}.npy"


def build_lut(palette: "Palette") -> NDArray[np.int32]:
    """
    Build (or load) the OKLab-indexed nearest-palette-colour table.

    Every cell centre converts OKLab > CIELab and scores with CIEDE2000, so both paths use the same
    metric - but they agree only to within one grid cell, since a colour near a cell boundary can
    round to a neighbour whose winner differs (about 6% of random sRGB colours, a mean 0.5 CIEDE2000
    worse). Out-of-gamut cells resolve to the nearest in-gamut match, which is where a clamped
    diffusion error should land. Cached to disk per palette; a corrupt file is rebuilt, not raised.

    Args:
      palette: the {@link Palette} to build for
    Returns:
      int32 array [LUT_SIZE, LUT_SIZE, LUT_SIZE] of palette indices
    """
    path = _cache_path(palette)
    if path.is_file():
        try:
            cached = np.load(path)
            if cached.shape == (LUT_SIZE, LUT_SIZE, LUT_SIZE):
                return cached.astype(np.int32, copy=False)
        except (OSError, ValueError):
            pass  # fall through and rebuild

    lightness, chroma_axis = _lut_axes()
    grid = np.stack(
        np.meshgrid(lightness, chroma_axis, chroma_axis, indexing="ij"), axis=-1
    ).reshape(-1, 3)

    out = np.empty(grid.shape[0], dtype=np.int32)
    for start in range(0, grid.shape[0], _SOURCE_CHUNK):
        chunk_lab = oklab_to_cielab(grid[start : start + _SOURCE_CHUNK])
        # The dither tables carry the violet bias; the flat path's _match does not, so pixel art
        # is unaffected - see {@link VIOLET_PENALTY}.
        cost = _cost_matrix(chunk_lab, palette) + _violet_bias(chunk_lab, palette)
        out[start : start + _SOURCE_CHUNK] = cost.argmin(axis=1)
    lut = out.reshape(LUT_SIZE, LUT_SIZE, LUT_SIZE)

    _store_lut(path, lut)
    return lut


def build_pair_lut(palette: "Palette") -> NDArray[np.int32]:
    """
    Build (or load) the per-cell blend pair that beats matching a single entry.

    For each grid cell this solves, over the {@link BLEND_TOPK} cheapest entries, which pair and
    what mixing ratio lands closest - and stores BOTH. Storing only the pair and trusting diffusion
    to rediscover the ratio fails in deep palette holes, where
    {@link palette_map.dither.ERROR_CLAMP} truncates the correction and the rendered average lands
    several L* too light; the paired branch in map_dithered renders the stored ratio instead.

    The ratio is solved in OKLab, which behaves sensibly under blending, then scored in CIELab with
    CIEDE2000 like every other comparison here.

    Args:
      palette: the {@link Palette} to build for
    Returns:
      int32 array [LUT_SIZE, LUT_SIZE, LUT_SIZE] holding (ratio8 << 16) | (first << 8) | second
      where ratio8 is round(255 * weight of `first`), or -1 where a single entry is good enough
    """
    path = _cache_path(palette, kind="pair8")
    if path.is_file():
        try:
            cached = np.load(path)
            if cached.shape == (LUT_SIZE, LUT_SIZE, LUT_SIZE):
                return cached.astype(np.int32, copy=False)
        except (OSError, ValueError):
            pass  # fall through and rebuild

    lightness, chroma_axis = _lut_axes()
    grid = np.stack(
        np.meshgrid(lightness, chroma_axis, chroma_axis, indexing="ij"), axis=-1
    ).reshape(-1, 3)
    pal_oklab = palette.oklab.astype(np.float64)
    pal_chroma = np.hypot(palette.cielab[:, 1], palette.cielab[:, 2]).astype(np.float64)
    partners = min(BLEND_TOPK, len(palette))
    neutral_entries = np.flatnonzero(pal_chroma < BLEND_NEUTRAL_CHROMA)
    neutral_light = palette.cielab[neutral_entries, 0].astype(np.float64)
    neutral_take = min(BLEND_NEUTRAL_PARTNERS, len(neutral_entries))
    out = np.full(grid.shape[0], -1, dtype=np.int32)

    for start in range(0, grid.shape[0], _SOURCE_CHUNK):
        cells = grid[start : start + _SOURCE_CHUNK]
        cell_lab = oklab_to_cielab(cells)
        bias = _violet_bias(cell_lab, palette)
        cost = _cost_matrix(cell_lab, palette) + bias
        alone = cost.min(axis=1)
        ranked = np.argpartition(cost, partners - 1, axis=1)[:, :partners]

        cell_chroma = np.hypot(cell_lab[:, 1], cell_lab[:, 2]).astype(np.float64)
        # How much of a cell's chroma is actually visible at its lightness - see
        # {@link BLEND_CHROMA_VISIBLE_L}.
        chroma_visible = np.clip(
            cell_lab[:, 0].astype(np.float64) / BLEND_CHROMA_VISIBLE_L, 0.0, 1.0
        )
        # Per cell, the near-neutral entries nearest in lightness - the grey half of the
        # blue-plus-grey pairs; see {@link BLEND_NEUTRAL_PARTNERS}.
        light_gap = np.abs(
            cell_lab[:, 0].astype(np.float64)[:, None] - neutral_light[None, :]
        )
        nearest_neutrals = neutral_entries[
            np.argpartition(light_gap, neutral_take - 1, axis=1)[:, :neutral_take]
        ]

        best_de = np.full(cells.shape[0], np.inf)
        best_pair = np.full(cells.shape[0], -1, dtype=np.int32)

        def consider(a_idx, b_idx):
            """Score the (a, b) pair per cell and fold it into the running best."""
            nonlocal best_de, best_pair
            a_ok, b_ok = pal_oklab[a_idx], pal_oklab[b_idx]
            span = a_ok - b_ok
            length = np.einsum("ij,ij->i", span, span)
            # Project the cell onto the segment between the two entries: the closest point on
            # it is the best mix, and clamping to 0..1 keeps it a real blend of the two.
            ratio = np.clip(
                np.divide(
                    np.einsum("ij,ij->i", cells - b_ok, span),
                    length,
                    out=np.zeros_like(length),
                    where=length > 1e-12,
                ),
                0.0,
                1.0,
            )
            mixed_lab = oklab_to_cielab(b_ok + ratio[:, None] * span)
            # Chroma the blend gives up against the cell. CIEDE2000 weights this too lightly to
            # stop a pair greying a saturated region out - see {@link BLEND_CHROMA_KEEP}.
            shortfall = np.maximum(
                0.0,
                cell_chroma - np.hypot(mixed_lab[:, 1], mixed_lab[:, 2]).astype(np.float64),
            )
            rows = np.arange(cells.shape[0])
            de = (
                delta_e2000_pairwise(cell_lab, mixed_lab)
                + BLEND_CHROMA_KEEP * chroma_visible * shortfall
                # Scaled by how much of each member the mix actually uses, so a pair that only
                # touches a violet lightly pays only lightly.
                + ratio * bias[rows, a_idx]
                + (1.0 - ratio) * bias[rows, b_idx]
            )
            # Refuse a partner far more chromatic than the cell, however good the average looks -
            # see {@link BLEND_PARTNER_HEADROOM}. An entry paired with itself is no blend.
            invalid = (
                np.maximum(pal_chroma[a_idx], pal_chroma[b_idx])
                > cell_chroma + BLEND_PARTNER_HEADROOM
            ) | (a_idx == b_idx)
            de = np.where(invalid, np.inf, de)
            closer = de < best_de
            best_de = np.where(closer, de, best_de)
            ratio8 = np.clip(np.round(ratio * 255.0), 0, 255).astype(np.int32)
            best_pair = np.where(
                closer,
                (ratio8 << 16) | (a_idx.astype(np.int32) << 8) | b_idx.astype(np.int32),
                best_pair,
            )

        for first in range(partners):
            for second in range(first + 1, partners):
                consider(ranked[:, first], ranked[:, second])
        # The grey half: every ranked entry against each cell's nearest neutrals, so a muted
        # colour can mix its correct-hue entry with a grey instead of a wrong-hue chromatic.
        for first in range(partners):
            for second in range(neutral_take):
                consider(ranked[:, first], nearest_neutrals[:, second])
        worth_it = (
            np.isfinite(best_de)
            & ((alone - best_de) > BLEND_GAIN)
            & (alone > BLEND_SINGLE_FLOOR)
            & (cell_chroma <= BLEND_CHROMA_CEILING)
        )
        out[start : start + _SOURCE_CHUNK] = np.where(worth_it, best_pair, -1)

    pair_lut = out.reshape(LUT_SIZE, LUT_SIZE, LUT_SIZE)
    _store_lut(path, pair_lut)
    return pair_lut


def _store_lut(path: Path, lut: NDArray[np.int32]) -> None:
    """
    Write a table to the cache without exposing a partial file.

    np.save is not atomic, and folder mode runs several images at once, so two workers can write
    the same path together and leave a torn file. os.replace is atomic within a filesystem.

    Args:
      path: final cache path
      lut: table to write
    """
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(temp, lut)
        os.replace(temp, path)
    except OSError:
        pass  # a read-only install still works, just without the cache


__all__ = [
    "LUT_BITS",
    "LUT_SIZE",
    "LUT_L_MAX",
    "LUT_AB_LIMIT",
    "CHROMA_RESTRAINT",
    "DISTINCTNESS_FRACTION",
    "assign_distinct",
    "delta_e2000",
    "delta_e2000_pairwise",
    "nearest_indices",
    "build_lut",
    "build_pair_lut",
]
