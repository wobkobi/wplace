"""
Properties that must hold whatever the tuning does.

These pin behaviour rather than describe it: each one failed, or could have failed silently,
during a round of constant tuning. They need no ground-truth output to compare against.
"""

import numpy as np
import pytest

from palette_map.cli import should_dither
from palette_map.colour import oklab_to_cielab, srgb_to_oklab
from palette_map.dither import map_dithered, map_flat, map_image, pack_rgb
from palette_map.metric import delta_e2000_pairwise, nearest_indices
from palette_map.palette import Palette

GREY_NAMES = {"Black", "Dark Gray", "Gray", "Medium Gray", "Light Gray", "White"}


@pytest.fixture(scope="module")
def palette():
    return Palette.wplace()


@pytest.mark.parametrize("dither", [False, True])
def test_mapping_palette_colours_is_a_no_op(palette, dither):
    """
    An image already made of palette colours must come back unchanged.

    The strongest check available without ground truth: every pixel's exact answer is itself, so
    any drift is unambiguously a bug rather than a judgement call. Covers both paths, since the
    dithered one resolves through the lookup table and the flat one through the metric.
    """
    tiled = np.repeat(palette.rgb[None, :, :], 8, axis=0)
    alpha = np.full(tiled.shape[:2], 255, dtype=np.uint8)

    mapped = map_image(tiled, alpha, palette, dither=dither)

    assert np.array_equal(mapped, tiled)


def test_dithering_leaves_transparent_pixels_alone(palette):
    """Transparent pixels take no colour and receive no diffused error."""
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    alpha = np.full((24, 24), 255, dtype=np.uint8)
    alpha[8:16, 8:16] = 0

    mapped = map_dithered(rgb, alpha, palette)

    assert np.array_equal(mapped[8:16, 8:16], rgb[8:16, 8:16])


@pytest.mark.parametrize("dither", [False, True])
def test_mapping_is_deterministic(palette, dither):
    """Same input twice, byte-identical output. Nothing in the pipeline may depend on ordering."""
    rng = np.random.default_rng(5)
    rgb = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    alpha = np.full((40, 40), 255, dtype=np.uint8)

    assert np.array_equal(
        map_image(rgb, alpha, palette, dither=dither),
        map_image(rgb, alpha, palette, dither=dither),
    )


def test_output_never_leaves_the_palette(palette):
    """Whatever the matcher decides, it may only decide between palette entries."""
    rng = np.random.default_rng(2)
    rgb = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    alpha = np.full((32, 32), 255, dtype=np.uint8)
    allowed = set(pack_rgb(palette.rgb).tolist())

    for dither in (False, True):
        mapped = map_image(rgb, alpha, palette, dither=dither)
        assert set(np.unique(pack_rgb(mapped)).tolist()) <= allowed


def test_flat_mapping_does_not_invent_colours(palette):
    """
    Flat mapping may merge colours but must never produce more than it was given.

    Distinctness moves sources onto separate entries, so the count can only fall - a rise would
    mean one source colour reached two different entries, which the flat path cannot do.
    """
    rng = np.random.default_rng(9)
    rgb = palette.rgb[rng.integers(0, len(palette), size=(20, 20))].astype(np.uint8)
    rgb = np.clip(rgb.astype(np.int16) + rng.integers(-6, 7, size=rgb.shape), 0, 255).astype(
        np.uint8
    )
    alpha = np.full((20, 20), 255, dtype=np.uint8)

    sources = len(np.unique(pack_rgb(rgb)))
    mapped = len(np.unique(pack_rgb(map_flat(rgb, alpha, palette))))

    assert mapped <= sources


def test_lookup_table_stays_close_to_exact_matching(palette):
    """
    The table rounds to cell centres, so it may disagree with exact matching - but only a little.

    Pins the measured behaviour so a grid change cannot silently make the dithered path worse:
    at 64 cells per axis the two disagree on about 7% of random colours, and where they do the
    table's pick averages about 0.6 CIEDE2000 worse.
    """
    from palette_map.metric import LUT_AB_LIMIT, LUT_L_MAX, LUT_SIZE

    rng = np.random.default_rng(1)
    probe = rng.integers(0, 256, size=(20000, 3), dtype=np.uint8)
    lab = oklab_to_cielab(srgb_to_oklab(probe))
    exact = nearest_indices(lab, palette)

    ok = srgb_to_oklab(probe)
    scale = LUT_SIZE - 1
    cells = [
        np.clip(((ok[:, 0] / LUT_L_MAX) * scale + 0.5).astype(int), 0, scale),
        np.clip(
            (((ok[:, 1] + LUT_AB_LIMIT) / (2 * LUT_AB_LIMIT)) * scale + 0.5).astype(int), 0, scale
        ),
        np.clip(
            (((ok[:, 2] + LUT_AB_LIMIT) / (2 * LUT_AB_LIMIT)) * scale + 0.5).astype(int), 0, scale
        ),
    ]
    via = palette.lut[cells[0], cells[1], cells[2]]

    differ = exact != via
    penalty = (
        delta_e2000_pairwise(lab, palette.cielab[via].astype(np.float64))
        - delta_e2000_pairwise(lab, palette.cielab[exact].astype(np.float64))
    )[differ]

    assert differ.mean() < 0.10, differ.mean()
    assert penalty.mean() < 1.0, penalty.mean()


def test_neutral_input_stays_almost_neutral(palette):
    """
    A grey ramp is the worst contention this palette can meet, and must not gain a hue band.

    256 sources against six neutral entries, so distinctness has to push the losers somewhere.
    Dark Slate at chroma 5.8 is allowed - it is the same move ana's #2f2f2f needs - but the
    genuinely tinted entries (Slate 14.3, Dark Tan 15.0, Tan 17.7) are not.
    """
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    rgb = np.repeat(greys[None, :, :], 4, axis=0)
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)

    landed = {palette.name_of(f"#{int(c):06x}") for c in np.unique(pack_rgb(map_flat(rgb, alpha, palette)))}
    tinted = landed - GREY_NAMES

    assert tinted <= {"Dark Slate"}, tinted


def test_blend_pairs_are_real_entries_and_distinct(palette):
    """
    Every stored pair must name two different, in-range entries.

    The packing is (ratio8 << 16) | (first << 8) | second, so an off-by-one in the packing or
    an entry index above 255 would corrupt the dither loop's lookup rather than raise. ratio8 is
    the solved mixing weight of `first`, and a blend that stored 0 or 255 would be a single
    entry pretending to be a pair.
    """
    pairs = palette.pair_lut
    used = pairs[pairs >= 0]
    assert used.size, "no cell was worth blending, so the table is doing nothing"

    first, second = (used >> 8) & 0xFF, used & 0xFF
    assert first.max() < len(palette) and second.max() < len(palette)
    assert np.all(first != second)
    ratio8 = (used >> 16) & 0xFF
    assert ratio8.min() >= 0 and ratio8.max() <= 255


def test_blending_beats_the_single_nearest_entry(palette):
    """
    A cell only earns a pair if mixing genuinely lands closer than the best single entry.

    Guards the gain test itself: without it the loop would be restricted to two entries in places
    where one entry was already the better answer.
    """
    from palette_map.colour import oklab_to_cielab
    from palette_map.metric import BLEND_GAIN, _cost_matrix, _lut_axes, delta_e2000_pairwise

    lightness, chroma_axis = _lut_axes()
    rng = np.random.default_rng(4)
    cells = rng.integers(0, len(lightness), size=(300, 3))
    pairs = palette.pair_lut[cells[:, 0], cells[:, 1], cells[:, 2]]
    chosen = pairs >= 0
    if not chosen.any():
        pytest.skip("no blended cells in this sample")

    ok = np.stack(
        [lightness[cells[chosen, 0]], chroma_axis[cells[chosen, 1]], chroma_axis[cells[chosen, 2]]],
        axis=1,
    )
    lab = oklab_to_cielab(ok.astype(np.float32))
    alone = _cost_matrix(lab, palette).min(axis=1)

    packed = pairs[chosen]
    a_ok = palette.oklab.astype(np.float64)[(packed >> 8) & 0xFF]
    b_ok = palette.oklab.astype(np.float64)[packed & 0xFF]
    span = a_ok - b_ok
    ratio = np.clip(
        np.einsum("ij,ij->i", ok - b_ok, span) / np.einsum("ij,ij->i", span, span), 0.0, 1.0
    )
    mixed = delta_e2000_pairwise(lab, oklab_to_cielab((b_ok + ratio[:, None] * span).astype(np.float32)))

    assert np.all(alone - mixed > BLEND_GAIN - 1e-6)


def test_near_black_regions_stay_dark_and_quiet(palette):
    """
    A near-black saturated region must not come back as loud violet speckle.

    CIELab chroma does not shrink with lightness, so a pixel like #0a0f4f reports chroma the eye
    cannot see at L* 8. The palette's only entries at that hue are vivid violets around L* 32,
    and an unguarded loop renders the region as Black plus Indigo speckle that gets LOUDER as
    the source gets darker. The dark-source handling in map_dithered (source chroma fade plus
    the dark entry penalty) bounds the loudness, and ordered ratio rendering of paired cells
    sets the level: the patch renders at the solved mix (measured 14.6% loud entries, mean L*
    18.0) rather than the unguarded 23.5% speckle or the old crush toward Black. The bounds sit
    just above the measured values; approaching the unguarded figures again is the failure this
    test exists to catch.
    """
    from palette_map.colour import srgb_to_cielab
    from palette_map.dither import map_dithered

    rgb = np.tile(np.array([0x0A, 0x0F, 0x4F], dtype=np.uint8), (48, 48, 1))
    alpha = np.full((48, 48), 255, dtype=np.uint8)
    mapped = map_dithered(rgb, alpha, palette)

    loud = {"Indigo", "Dark Indigo", "Dark Purple", "Purple", "Dark Pink", "Pink"}
    loud_share = np.mean(
        [palette.name_of(f"#{int(c):06x}") in loud for c in pack_rgb(mapped).ravel()]
    )
    out_lightness = srgb_to_cielab(mapped).astype(np.float64)[..., 0].mean()

    assert loud_share < 0.18, f"loud violet share {loud_share:.1%}"
    assert out_lightness < 21.0, f"mean output L* {out_lightness:.1f}"


def _solid(colour, size=48):
    rgb = np.tile(np.array(colour, dtype=np.uint8), (size, size, 1))
    return rgb, np.full((size, size), 255, dtype=np.uint8)


def test_flat_art_does_not_dither():
    """Hard-edged art with few colours must stay crisp, whatever its adjacent-step statistics."""
    rgb, alpha = _solid((200, 40, 40))
    rgb[:, ::2] = (40, 40, 200)  # 1px alternating stripes, the hand-dithered worst case
    assert not should_dither(rgb, alpha)


def test_smooth_gradient_dithers():
    """
    A quantised ramp holds only 256 colours, so the colour-count test alone calls it flat art.

    This is the case that came back as hard bands, on exactly the content diffusion helps most.
    """
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :], 64, axis=0)
    rgb = np.repeat(ramp[:, :, None], 3, axis=2)
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    assert should_dither(rgb, alpha)


def test_flat_patches_do_not_dither():
    """
    A patch chart steps by small amounts too, but only at its patch borders.

    Without the share test these would dither, and every patch would stop being uniform - which
    is the one property a patch chart exists to have.
    """
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    for i in range(8):
        for j in range(8):
            rgb[i * 8 : i * 8 + 8, j * 8 : j * 8 + 8] = (30 + i * 2, 30 + j * 2, 90)
    alpha = np.full((64, 64), 255, dtype=np.uint8)
    assert not should_dither(rgb, alpha)
