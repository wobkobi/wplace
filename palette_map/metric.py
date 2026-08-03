# palette_map/metric.py
"""
Colour matching: CIEDE2000 and the lookup table built from it.

CIEDE2000 was chosen over Euclidean OKLab on measurement across the sample corpus: on flat pixel
art it roughly halves mean hue error, and on dithered photos the two are near-tied. It also keeps
pure greys grey unaided, because its S_C term already penalises chroma differences between
near-neutral pairs.

Corrections sit on top of it, each swept against the sample images rather than picked by eye.
{@link CHROMA_RESTRAINT} stops muted colours coming back over-saturated.
{@link DISTINCTNESS_FRACTION} stops separate shading steps collapsing onto one entry, and
{@link NEUTRAL_MOVE_CEILING} stops that move putting a hue into input that has none.
{@link BLEND_GAIN} decides when the dithered path should mix two entries rather than repeat one,
which is what keeps a colour's hue when the palette has nothing of that hue at that lightness.

The metric's kL factor stays at the standard 1. Lowering it weights lightness more, which fixes
highlights that drop to a darker entry, but it also lets a chromatic candidate with good lightness
beat the muted one a desaturated region needs. A joint sweep of kL against CHROMA_RESTRAINT found
no pair that satisfies both, so neither is traded for the other.

The metric is expensive, which does not matter: it runs only when building the lookup table, and
that table is cached to disk. Every per-pixel lookup afterwards is an array index.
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

# Penalty per unit of CIELab chroma that a candidate adds beyond the source's own chroma.
#
# CIEDE2000 alone will trade saturation for a better lightness match. Across a large flat
# near-neutral region that reads as the colour visibly gaining saturation: a #495c6b armour panel
# (CIELab chroma 13) matched Dark Blue at chroma 45, more than three times the original. The term
# is zero unless a candidate is *more* chromatic than the source, so nothing already at the right
# saturation is affected.
#
# Swept over the 272,955 distinct colours in the sample corpus. 0.04 is where that armour flips
# back, and per distinct colour the overshoot is already near zero by 0.05.
#
# Weighted by area rather than per distinct colour it is not, because the colours covering the
# most pixels are the ones that overshoot hardest. On the pixel test suite, area-weighted chroma
# overshoot is +3.58 at 0.05 and -0.88 at 0.09; on the sprites it falls +0.61 to +0.29. The cost
# is +0.18 mean CIEDE2000 on the suite and +0.02 on the sprites, and mean colours kept per sprite
# goes up rather than down (15.74 to 15.84).
#
# Every value in [0.086227, 0.091835] produces byte-identical output across the whole corpus, so
# there is no third decimal to find - the edges are one 42px region of winston and one 117px
# region of baptiste, not a property of the palette. 0.089 is the centre of that window, which is
# the most a value here can be justified. Do not raise it past ~0.13: at 0.14 ana's #2f2f2f falls
# off Dark Slate onto Dark Gray, which is the shading collapse this palette is worst at.
#
# Chroma is measured in CIELab on both sides, the same space the metric runs in, so the two are
# on one scale and no conversion is needed.
CHROMA_RESTRAINT = 0.089

if TYPE_CHECKING:  # avoids a circular import at runtime
    from .palette import Palette

# Lookup table geometry. The grid spans OKLab, because that is the space the dither loop
# accumulates error in, so lookups need no conversion in the hot path.
#
# A lookup rounds to the nearest cell centre, so the table only approximates the exact match: at
# 64 cells per axis it picks a different entry than exact matching for 6.99% of random sRGB
# colours, a mean 0.59 CIEDE2000 worse where they differ. 128 halves both (3.44%, 0.28) but costs
# 36s to build against 0.5s, and --limit builds a fresh table per subset because a subset table
# cannot be translated from its parent's - dropping entries moves 20-30% of cells to a winner the
# parent's table cannot predict. The finer grid measured no visible difference on the sample
# photos, so it is not worth making every --limit run pay for it.
LUT_BITS = 6
LUT_SIZE = 1 << LUT_BITS  # 64 cells per axis
LUT_L_MAX = 100.0
# The sRGB gamut reaches a in [-23.3, 27.6] and b in [-31.0, 19.8], measured over 300k random
# colours. The limit must also cover a diffused value pushed past the gamut, which ERROR_CLAMP
# bounds at 6 per channel, so the worst excursion is 31.0 + 6 = 37.0. 38 covers it with a little
# margin; every unit above that is grid resolution spent on space no colour can occupy. Anything
# beyond clamps to the edge cell.
#
# This tracks ERROR_CLAMP: raising that without raising this would clip the residual at the
# table's edge and quietly undo it.
LUT_AB_LIMIT = 38.0

# How much of the gap between two source colours may be spent keeping them on separate entries.
#
# Nearest-match alone collapses shading steps: across the sample sprites it kept 14.5 colours per
# image against the previous implementation's 15.6. The allowance is a fraction of how far apart
# the two *sources* are, rather than a fixed amount, because the two failure modes pull opposite
# ways. Ana's #4a4749 and #2f2f2f are 8.5 apart and clearly separate tones, so flattening them
# into one grey loses real shading; juno's #fde6d3 and #fff7e7 are nearly the same cream, so
# forcing them apart would invent a difference that is not in the source. Scaling by the source
# gap handles both from one rule.
#
# A flat allowance tuned for the same Ana case keeps fewer colours at a slightly worse mean,
# which is what motivated scaling it by the gap instead.
#
# There is no optimum to find: swept from 0.20 to 0.50 this is a straight trade, more colours kept
# for more error, with no knee anywhere (0.20 keeps 12.60 at 5.198 mean CIEDE2000, 0.30 keeps
# 12.94 at 5.222, 0.50 keeps 13.57 at 5.280). 0.30 is a middle, not a measured best, and moving it
# is a judgement about which of the two matters more. Ana's #2f2f2f holds Dark Slate all the way
# down to 0.05, so that case no longer bounds this from below.
#
# Only the undithered path uses this. Error diffusion already spreads colours across the palette,
# so applying it there would fight the diffusion rather than help it.
#
# Since colliders are served cheapest-first rather than largest-first (see assign_distinct), a
# cheap mover can take the last free entry and leave an expensive one sharing, so this trades
# slightly further toward accuracy than it used to at the same value. The ramp-steps fixture is
# the visible edge of that: it keeps 24 of its 32 steps here and needs 0.45 to keep 25, which
# costs the sample corpus 0.05 mean CIEDE2000 for 0.4 more colours per image. 0.30 is kept
# because the corpus gains on both axes at this value and only the synthetic fixture does not.
DISTINCTNESS_FRACTION = 0.30

# Where the distinctness move is not allowed to send a neutral source.
#
# The move above is chosen on cost alone, which lets it undo {@link CHROMA_RESTRAINT}: leaving the
# neutral axis is a qualitatively different move from sliding along it, and cost does not say so.
# A 256-level grey ramp is the worst case - 256 sources contesting six neutral entries - and the
# losers land on Slate, Dark Tan and Tan, putting a visible blue or tan band through input that
# has no hue in it at all.
#
# NEUTRAL_SOURCE_CHROMA is what counts as having no hue to preserve, so the gate binds only those
# sources. Applying it to every source instead costs four times as much detail for the same fix
# (12.43 colours kept per image against 13.03, from an ungated 13.11), because chromatic sources
# do have a hue and moving along it is exactly what distinctness is for. The ramp is fixed at
# every value swept from 1 to 8, since its greys sit at chroma 0, so the only thing this trades
# is how much else gets caught: 2.0 keeps 13.03 colours per image against 12.83 at 6.0, while
# still covering a tint too faint to read as a hue.
#
# NEUTRAL_MOVE_CEILING is a threshold against palette chroma, which is discrete, so every value
# between two entries behaves identically. The entries either side are Dark Slate at 5.8, which
# ana's #2f2f2f must still reach to keep her dark tones apart, and Slate Blue at 13.1, which the
# ramp's greys must not. 9.5 is the centre of that window; nothing in (5.8, 13.1) differs.
NEUTRAL_SOURCE_CHROMA = 2.0
NEUTRAL_MOVE_CEILING = 9.5

# The same leak one step out from neutral. A muted source is not hueless, so the gate above lets it
# move, and cost alone will happily send it somewhere far more saturated - CIEDE2000 rates the
# vivid entry as *closer*, which is what {@link CHROMA_RESTRAINT} exists to argue with, and the
# move re-opens the hole the restraint closed. Ashe's `#495c6b` at chroma 11.4 wants Dark Slate at
# 5.8, loses it to a darker grey, and lands on Dark Blue at 48.6: the metric calls that an
# improvement (12.3 to 10.8) while a muted grey-blue turns vivid blue on screen.
#
# So a move may add chroma, but not without limit. This binds where the restraint alone cannot,
# because the restraint scores the first choice and the move happens afterwards.
MOVE_CHROMA_HEADROOM = 16.0

# How much better a two-entry blend must be than the best single entry before the dither loop is
# restricted to that blend. See {@link build_pair_lut}.
#
# Error diffusion picks the nearest entry to a running error, and nothing in that says which
# entry has the right hue. Where the palette has no colour of the right hue at the right
# lightness, "nearest" is a compromise on hue that is close enough to keep the residual small, so
# the diffusion settles on it instead of alternating between two entries that would average to
# the target. KH3's dark navy #0f2650 is the case: Dark Slate Blue scores 14.22 and wins, while a
# Black and Dark Blue blend sits 0.86 away and is the right hue.
#
# Solving the blend up front and letting diffusion choose only within it fixes that. Measured on
# the KH3 tower, against no pairing: purple entries in blue regions 21.1% > 10.5%, hue drift
# +4.7 > +2.1 degrees, and blurred CIEDE2000 2.34 > 2.01. Every dithered sample image improves.
# Swept from 0 to 3 over six dithered sample images. Mean blurred CIEDE2000 bottoms out at 0.15
# (2.226) and is flat either side - 0.05 gives 2.231, 0.25 gives 2.228, and only past 0.4 does it
# climb. There is no cost in speckle anywhere in that range: per-pixel p99 and the share of
# isolated single pixels are unchanged. Below 0.05 nearly every cell pairs, which gives the
# diffusion no room to reach a third entry.
#
# What this buys is accuracy, not hue. Pairing leaves the share of purple entries in KH3's blue
# regions where it was; an earlier version appeared to cut it, but that was the blends greying
# the region out rather than correcting it, and it went away once BLEND_CHROMA_KEEP stopped the
# desaturation.
BLEND_GAIN = 0.15
# Entries considered as blend partners, by cost. All pairs among them are solved, so this is
# quadratic: 6 gives 15 pairs per cell.
#
# It has to reach past the entries that merely score well. The pair that renders a dark navy is
# Black and Dark Blue, but for #0f2650 Black ranks 4th and for #153365 it ranks 5th - both
# outside a top-4 window - so at 4 that pair was never even scored and the cell fell back to the
# single Dark Slate Blue, which is why dark blues came back purple. Widening it to 6 puts purple
# entries in KH3's blue regions at 8.8% against 17.6%, and blue entries at 70.1% against 61.7%.
# Past 6 it stops helping and starts costing: 8 reaches for partners far enough away that blurred
# CIEDE2000 climbs from 1.72 to 1.94.
BLEND_TOPK = 6

# Penalty per unit of CIELab chroma a blend gives up against the cell it is standing in for.
#
# A blend of two entries is a straight line between them, and a chord between two hues passes
# inside the chroma circle, so any pair is less saturated than what three entries could reach.
# Ranking pairs on CIEDE2000 alone walks straight into that, because the metric under-weights
# chroma next to lightness: on KH3's blue regions the chosen pairs came out 3.90 chroma flat
# against the source, turning blues grey, while the same image without pairing sat at 0.34.
#
# Scoring the shortfall directly fixes it, and costs nothing elsewhere - blurred CIEDE2000 is
# 1.66 with this against 1.80 without, so preserving chroma also lands closer overall. Swept on
# KH3: 0.25 recovers most of it (-1.03), 0.5 gets to -0.72, and past 1.0 it flattens while the
# pairs drift toward more saturated partners than the cell wants.
#
# Only a shortfall is penalised. A blend that overshoots is already handled by
# {@link CHROMA_RESTRAINT}, which is in the cost this is added to.
BLEND_CHROMA_KEEP = 0.5

# Most CIELab chroma either half of a pair may carry beyond the cell it stands in for.
#
# Scoring the blend's chroma is not enough, because a mix hides what it is made of. To reach a
# dark navy's chroma the solver would pair Black with Indigo, which is chroma 96 against the
# cell's 34: the average comes out right and the texture is a loud violet speckled through a
# region that should read as a smooth blue gradient. This is the same rule as
# {@link CHROMA_RESTRAINT}, applied to what the pair is built from rather than where it lands.
#
# Swept on KH3: rejecting partners more than 30 over the cell drops loud violet entries in the
# worst region from 10.5% to 7.1% and improves blurred CIEDE2000 at the same time (1.71 to 1.66),
# since a pair that overshoots chroma that far was not a good answer either. Tighter than 25
# backfires - too many pairs are refused, cells fall back to a single entry, and the purple the
# pairing existed to avoid comes back (14.7% at 20).
BLEND_PARTNER_HEADROOM = 30.0

# Lightness below which chroma stops being worth chasing, for the shortfall term above.
#
# CIELab's a* and b* axes do not shrink with L*, so a near-black colour can report a large chroma
# it is far too dark to show. T3nuxFX's navy is #020237: L* 3, chroma 36. Nothing in the palette
# carries that chroma below Dark Slate Blue at L* 31.8, so an unweighted shortfall term spends the
# whole lightness budget reaching for it and renders a near-black region as mid-purple - those
# pixels came back at L* 26.3 against a source of 4.6, and 81.3% of them landed on a purple entry.
#
# Fading the term out below this fixes it without touching the case it was added for, since KH3's
# blues sit at L* 13 to 22 and keep most of their weight: T3nuxFX's dark pixels go to 29.6% purple
# at L* 11.9, and KH3's blue regions stay at 9.4%. Both images' blurred CIEDE2000 improve. Swept
# at 10, 20, 25 and 35 - it is flat from 20 up, and 25 is the middle of that.
BLEND_CHROMA_VISIBLE_L = 25.0

# How badly a single entry must fit before a cell is allowed to blend at all.
#
# {@link BLEND_GAIN} asks whether a pair beats one entry, which is nearly always true by some
# margin, so on its own it pairs almost every cell. Pairing a cell the palette already covers well
# is not free: the loop can then only choose between those two entries, and across a smooth
# gradient neighbouring cells hand off between different pairs, which shows up as flat patches
# with visible seams. On aidan's skin that took blurred CIEDE2000 from 0.92 to 1.07 and raised a
# banding measure - excess lightness gradient over the source's - by 55%.
#
# Requiring the single entry to be genuinely poor first confines pairing to actual palette holes,
# which is what it was for. 8 pairs 68k of 262k cells rather than 92k, and balances the two things
# that pull against each other: aidan's skin recovers most of the way (1.02 and banding 0.170,
# against 1.07/0.187 pairing everything and 0.92/0.121 pairing nothing), while T3nuxFX keeps the
# lower purple share that pairing exists to buy (13.8%, against 16.0% at a floor of 12 and 31.2%
# with no pairing).
#
# Judge this against purple across the whole image, not inside a blue-hue mask. The mask covers
# under 6% of KH3 and optimising it sent whole-image purple the other way without showing up.
BLEND_SINGLE_FLOOR = 8.0

# Neutral partners considered for every cell, alongside the {@link BLEND_TOPK} cost-ranked pairs.
#
# A muted colour is best rendered as its correct-hue saturated entry mixed with a NEUTRAL - blue
# plus grey - but the cost ranking rarely surfaces that pair: for a muddy navy the six cheapest
# entries are all chromatic, several of them violets, and CIEDE2000 scores a violet-tinted mix
# level with a correct-hue one because it underweights hue. So each cell also considers pairing
# every top-{@link BLEND_TOPK} entry with its BLEND_NEUTRAL_PARTNERS nearest near-neutral entries
# by lightness (palette chroma below BLEND_NEUTRAL_CHROMA), scored identically.
#
# Measured on T3nuxFX: Dark Slate Blue's share of the navy falls 28.6% to 8.2%, replaced by
# Black and Dark Blue; navy blurred CIEDE2000 improves ~1.4 at every radius and the whole image
# 3.28 to 2.70, with the five regression images and the WindowsXP sky unchanged to noise. A
# muted-cell hue penalty was swept as the alternative and failed - dH between a violet mix and a
# correct mix is small, so the penalty mostly UNPAIRED good pairs (KH3 +0.31 to +0.64, shadow
# +0.25 to +0.95) while barely moving the violet share.
BLEND_NEUTRAL_PARTNERS = 3
BLEND_NEUTRAL_CHROMA = 16.0

# What a blue or near-neutral cell pays for reaching a violet-ward entry, in the dither tables.
#
# CIEDE2000 picks Dark Slate Blue (hue 300, chroma 41.8) for a navy around hue 288 because it is
# nearly exact on lightness and chroma and only ~12 degrees off on hue - and that hue error is
# exactly what reads as indigo. The same entry also collects near-neutral dark pixels, whose
# nominal hue means nothing at chroma 10 but whose cost is dominated by lightness. Measured on
# KH3: 10.3% of the image landed on the violet family, 86% of that Dark Slate Blue, and 56% of
# those pixels came from sources at chroma 20 or below.
#
# So a cell that is blue-hued with real chroma, or near-neutral at any hue, pays to cross the
# blue-to-violet boundary; the penalty ramps with how far past the boundary an entry sits, and
# ignores entries below VIOLET_MIN_CHROMA so Dark Slate (hue 265, chroma 5.8) and Slate (280,
# 14.3) - the greys this is trying to send work toward - are never touched. Error then goes into
# chroma and lightness instead of hue, which is the trade a person makes looking at it.
#
# Swept 0 to 40, saturating at 20. Nothing is traded: KH3's violet share falls 10.3% to 7.3% and
# its blurred CIEDE2000 IMPROVES 1.62 to 1.52, WindowsXP 26.9% to 23.0% at 3.62 to 3.48,
# T3nuxFX 9.5% to 7.1%, and five more sample images improve. In KH3's dark scene the entry mix
# shifts Dark Slate Blue 10% to 6% and Dark Slate 10% to 14% - a grey where a violet was.
#
# This lives in the two dither tables only, never in the flat path's cost, so pixel art is
# byte-identical by construction. Genuinely violet sources are unaffected: #704b96 and #aa38b9
# render violet-family at the same rate as before, and every violet entry maps to itself.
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
# Pairing restricts the loop to two entries, and where a cell is more saturated than anything in
# the palette the only pair that reaches its chroma is a blue with a violet - so the region comes
# out as a near-binary alternation, about 45% of it a vivid violet, which reads as purple however
# finely it is dithered. Unpaired, the diffusion spreads the same colour across more entries and
# uses noticeably less of the violet.
#
# WindowsXP's sky is the case: chroma 83, against a most-saturated blue of 48.6. Above this
# ceiling those three sky images drop from 12.6% to 9.2% loud-violet pixels and their blurred
# error improves, while the eleven other dithered images are unchanged (1.77 to 1.78). Lower than
# 70 starts refusing pairs that were doing real work and the others degrade.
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

    Use this whenever colours are already paired up. Calling {@link delta_e2000} row by row in a
    Python loop instead is the mistake that made the previous implementation slow enough to need
    multiprocessing.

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

    Plain nearest-match collapses colours: two source tones close to the same palette entry both
    take it, and a shading step that was visible in the source disappears. Across the sample
    sprites that cost about one colour per image against the previous implementation.

    Sources are handled most-used first, so a large flat region keeps its best match and smaller
    details are the ones nudged aside. How far a colour may be nudged scales with how far it sits
    from the colour already holding the entry, so genuinely separate tones are worth moving for
    and near-identical ones are left to share. See {@link DISTINCTNESS_FRACTION}.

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

    # An entry's holder is assigned once and never reassigned, so for nearly every source the
    # colour it will contest against is known before the loop starts: the first source in `order`
    # whose best match is that entry. Batch those gaps in one call, because measured per
    # collision they were 66% of this function's runtime (2,397 calls, 236ms of 356ms on amgus).
    # The exception is an entry claimed by a source that *moved* onto it rather than matching it,
    # which the loop falls back to measuring directly.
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

    # Which colour moves matters more than which one arrives first. A free entry near a
    # contested one is scarce, and serving colliders in arrival order hands it to whichever
    # happened to be largest: on wild robot an 11,100px source was exiled 4.0 CIEDE2000 onto
    # Dark Gray to leave Dark Slate with a source that fits it 6.3 worse, when a 1,300px source
    # could have vacated the same entry for 1.3. Moving the cheapest first costs 1,691 px-dE
    # against 44,389 for the same one extra colour kept.
    #
    # Priced by pixels times the CIEDE2000 given up, so a large region is only exiled when
    # nothing smaller can free the entry. Lazily reheaped: a source's price only changes when
    # the entry it was aiming at gets taken, so a stale head is re-priced and pushed back
    # rather than the whole queue being rebuilt.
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

    CIEDE2000 plus the {@link CHROMA_RESTRAINT} term. Takes CIELab rather than RGB so callers
    reach it without a lossy round trip: the undithered path converts unique colours straight
    from sRGB, the table builder converts its grid from OKLab.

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

    Every constant that changes a table's contents is in the key, so a tuning change produces a
    new filename rather than silently reusing a stale table.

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

    Every cell centre converts OKLab > CIELab and scores with CIEDE2000, so both paths use the
    same metric. They agree to within one grid cell, not exactly: a lookup rounds to the nearest
    cell centre, and a colour sitting near a cell boundary can round to a neighbour whose winner
    differs. Measured over 200k random sRGB colours the two disagree on about 6% of them, and
    where they do the chosen entry is a mean 0.5 CIEDE2000 worse than the exact match. Cells
    outside the sRGB gamut resolve to the nearest in-gamut match, which is what a clamped
    diffusion error should land on.

    Building costs a few seconds, so the result is cached to disk per palette. A corrupt or
    unreadable cache file is rebuilt rather than raising.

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
    what mixing ratio lands closest to the cell - and stores BOTH. An earlier version stored
    only the pair and trusted error diffusion to rediscover the ratio; in deep palette holes it
    never does, because {@link palette_map.dither.ERROR_CLAMP} truncates the correction and the
    rendered average lands several L* too light. Measured on T3nuxFX's navy region: +4.6 L*
    against the source with the rediscovered ratio, +1.9 for the old build that sampled a solved
    ratio directly. Rendering the stored ratio by ordered threshold (see the paired branch in
    map_dithered) restores the solved average by construction.

    The optimal ratio is solved in OKLab, the space the loop accumulates error in and the one
    that behaves sensibly under blending, then scored in CIELab with CIEDE2000 like every other
    comparison here.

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
            # Chroma the blend gives up against the cell. Scored here rather than left to
            # CIEDE2000, which weights it too lightly to stop a pair greying a saturated
            # region out - see {@link BLEND_CHROMA_KEEP}.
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
            # Refuse a partner far more chromatic than the cell, however good the average
            # looks - see {@link BLEND_PARTNER_HEADROOM}. A pair of an entry with itself is
            # no blend at all.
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
    the same path together and leave a torn file behind. Writing to a per-process temporary name
    and renaming makes the swap atomic, since os.replace is atomic within a filesystem.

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
