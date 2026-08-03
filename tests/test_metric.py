"""CIEDE2000 correctness, and the matching built on top of it."""

import numpy as np
import pytest

from palette_map.colour import srgb_to_cielab
from palette_map.metric import (
    LUT_AB_LIMIT,
    LUT_L_MAX,
    LUT_SIZE,
    MOVE_CHROMA_HEADROOM,
    assign_distinct,
    delta_e2000,
    nearest_indices,
)
from palette_map.palette import Palette

# Sharma, Wu & Dalal (2005) test data. These pairs are chosen to break implementations that get
# the hue quadrant, the hue mean or the sign of the R_T rotation term wrong, which is the usual
# way a CIEDE2000 implementation is subtly incorrect while looking plausible.
SHARMA_PAIRS = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -0.9009, -85.5211), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0012), 7.2195),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0010, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
    ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2972, 0.0000), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 1.8634, 0.5757), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2592, 0.3350), 1.0000),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]

GREY_NAMES = {"Black", "Dark Gray", "Gray", "Medium Gray", "Light Gray", "White"}


@pytest.fixture(scope="module")
def palette():
    return Palette.wplace()


@pytest.mark.parametrize("lab_a,lab_b,expected", SHARMA_PAIRS)
def test_delta_e2000_matches_sharma(lab_a, lab_b, expected):
    got = delta_e2000(np.array([lab_a]), np.array([lab_b]))[0, 0]
    assert got == pytest.approx(expected, abs=1e-4)


def test_delta_e2000_matrix_matches_pairwise():
    a = np.array([p[0] for p in SHARMA_PAIRS])
    b = np.array([p[1] for p in SHARMA_PAIRS])
    matrix = delta_e2000(a, b)
    pairwise = [delta_e2000(a[i : i + 1], b[i : i + 1])[0, 0] for i in range(len(a))]
    assert np.allclose(np.diagonal(matrix), pairwise)


def test_delta_e2000_is_zero_for_identical_colours():
    lab = srgb_to_cielab(np.array([[12, 200, 90], [255, 255, 255]], dtype=np.uint8))
    assert np.allclose(np.diagonal(delta_e2000(lab, lab)), 0.0, atol=1e-9)


def test_every_palette_colour_maps_to_itself(palette):
    chosen = nearest_indices(palette.cielab, palette)
    assert np.array_equal(chosen, np.arange(len(palette)))


def test_greys_stay_grey(palette):
    """
    Every neutral input must land on a neutral palette entry, on the metric alone.

    This is a property of the metric, not of the whole flat path - see
    {@link test_flat_path_keeps_almost_all_greys_neutral}, which covers what mapping actually
    does. Euclidean OKLab fails even this: greys at RGB 80, 96, 136, 144 and 232 drift onto
    Dark Brown, Dark Tan, Tan, Stone and Light Cyan.
    """
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    chosen = nearest_indices(srgb_to_cielab(greys), palette)
    landed = {palette.names[int(i)] for i in chosen}
    assert landed <= GREY_NAMES


def test_flat_path_keeps_almost_all_greys_neutral(palette):
    """
    Pin how many greys the flat path tints, since distinctness can undo the chroma restraint.

    A 256-level ramp at equal weight is the worst contention this palette can meet: 256 sources
    against 6 neutral entries, so distinctness pushes the losers onto whatever sits nearest, and
    a few of those are tinted. Dark Slate is one of them at chroma 5.8, and that landing is
    wanted - it is the same move ana's #2f2f2f needs to stay off Dark Gray.

    Separating the near-neutral entries from the genuinely tinted ones (Slate, Dark Tan and Tan,
    chroma 14 to 18) would need a third tuned constant in the matcher, so it is not done. This
    bounds the damage instead: real images do not stack 256 greys at equal weight, and none in
    the sample corpus trips it.
    """
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    chosen = assign_distinct(srgb_to_cielab(greys), palette, np.full(256, 1024))
    tinted = [palette.names[int(i)] for i in chosen if palette.names[int(i)] not in GREY_NAMES]
    assert len(tinted) <= 4, tinted


def test_near_neutrals_do_not_gain_saturation(palette):
    """
    A muted colour must not come back markedly more saturated than it went in.

    CIEDE2000 on its own will trade saturation for a better lightness match: #495c6b (CIELab
    chroma 13) matched Dark Blue at chroma 45. test_greys_stay_grey does not catch this, because
    these sources are near-neutral rather than exactly neutral.
    """
    muted = np.array(
        [[0x49, 0x5C, 0x6B], [0x5D, 0x5D, 0x54], [0x66, 0x76, 0x84], [0x4A, 0x47, 0x49]],
        dtype=np.uint8,
    )
    src_lab = srgb_to_cielab(muted).astype(np.float64)
    chosen = nearest_indices(src_lab, palette)

    src_chroma = np.hypot(src_lab[:, 1], src_lab[:, 2])
    pal_lab = palette.cielab.astype(np.float64)
    got_chroma = np.hypot(pal_lab[chosen, 1], pal_lab[chosen, 2])

    # Allow some headroom, since the palette is coarse and an exact chroma match rarely exists.
    assert np.all(got_chroma <= src_chroma + 12.0), [
        (palette.names[int(j)], float(s), float(g))
        for j, s, g in zip(chosen, src_chroma, got_chroma)
    ]


def test_the_distinctness_move_cannot_add_saturation(palette):
    """
    The test above checks a colour's first choice. The distinctness move happens after it, so
    without a second gate it re-opens the same hole: ashe's `#495c6b` at chroma 11.4 wants Dark
    Slate at 5.8, loses it to a darker grey, and takes Dark Blue at 48.6 instead. CIEDE2000 scores
    that as an improvement (12.3 to 10.8) while a muted grey-blue turns vivid blue on screen.
    """
    contested = np.array([[0x49, 0x5C, 0x6B], [0x2E, 0x2E, 0x32]], dtype=np.uint8)
    src_lab = srgb_to_cielab(contested).astype(np.float64)
    counts = np.array([143, 375], dtype=np.int64)

    chosen = assign_distinct(src_lab, palette, counts)
    assert chosen[0] != chosen[1], "the two tones should still be kept apart"

    pal_lab = palette.cielab.astype(np.float64)
    src_chroma = np.hypot(src_lab[:, 1], src_lab[:, 2])
    got_chroma = np.hypot(pal_lab[chosen, 1], pal_lab[chosen, 2])
    assert np.all(got_chroma <= src_chroma + MOVE_CHROMA_HEADROOM), [
        (palette.names[int(j)], float(s), float(g))
        for j, s, g in zip(chosen, src_chroma, got_chroma)
    ]
    assert palette.names[int(chosen[0])] != "Dark Blue"


def test_lut_agrees_with_direct_matching(palette):
    """
    Away from the violet bias, the table and the metric must not disagree.

    Cells are compared at their exact centres, so any mismatch is a table construction bug rather
    than quantisation. The exception is deliberate: {@link VIOLET_PENALTY} biases the dither
    tables so blue and near-neutral cells avoid violet-ward entries, and the flat path's
    nearest_indices carries no such bias. Those cells are covered by
    {@link test_violet_bias_only_moves_blue_and_neutral_cells} instead.
    """
    from palette_map.colour import oklab_to_cielab
    from palette_map.metric import _violet_bias

    lut = palette.lut
    assert lut.shape == (LUT_SIZE, LUT_SIZE, LUT_SIZE)

    rng = np.random.default_rng(7)
    cells = rng.integers(0, LUT_SIZE, size=(500, 3))
    lightness = np.linspace(0.0, LUT_L_MAX, LUT_SIZE)
    chroma_axis = np.linspace(-LUT_AB_LIMIT, LUT_AB_LIMIT, LUT_SIZE)
    centres = np.stack(
        [
            lightness[cells[:, 0]],
            chroma_axis[cells[:, 1]],
            chroma_axis[cells[:, 2]],
        ],
        axis=1,
    )

    centre_lab = oklab_to_cielab(centres)
    unbiased = _violet_bias(centre_lab, palette).max(axis=1) <= 0.0
    assert unbiased.any(), "sample landed entirely inside the biased region"

    direct = nearest_indices(centre_lab, palette)
    stored = lut[cells[:, 0], cells[:, 1], cells[:, 2]]
    assert np.array_equal(stored[unbiased], direct[unbiased])


def test_violet_bias_only_moves_blue_and_neutral_cells(palette):
    """
    The violet bias must change the table only where it is meant to, and only away from violets.

    Two failure modes it guards: leaking into warm or genuinely violet cells (which would drag
    real purples toward blue), and moving a cell onto a *more* violet entry than the metric chose.
    """
    from palette_map.colour import oklab_to_cielab
    from palette_map.metric import _lut_axes, _match, _violet_bias

    lightness, chroma_axis = _lut_axes()
    grid = np.stack(
        np.meshgrid(lightness, chroma_axis, chroma_axis, indexing="ij"), axis=-1
    ).reshape(-1, 3)
    grid_lab = oklab_to_cielab(grid)
    bias = _violet_bias(grid_lab, palette)
    biased_cell = bias.max(axis=1) > 0.0

    unbiased_choice = _match(grid_lab, palette)
    stored = palette.lut.reshape(-1)

    # Nothing outside the protected region may differ from the plain metric.
    assert np.array_equal(stored[~biased_cell], unbiased_choice[~biased_cell])

    # Where it does move a cell, it must move it to a less violet-ward entry, never a worse one.
    moved = biased_cell & (stored != unbiased_choice)
    assert moved.any(), "the bias is configured but never fires"
    per_entry = bias.max(axis=0)
    assert np.all(per_entry[stored[moved]] <= per_entry[unbiased_choice[moved]])



def test_subset_restricts_and_preserves_order(palette):
    subset = palette.subset(np.array([5, 1, 9]))
    assert len(subset) == 3
    assert subset.names == (palette.names[5], palette.names[1], palette.names[9])
    assert np.array_equal(subset.rgb, palette.rgb[[5, 1, 9]])


def test_subset_matches_only_within_the_subset(palette):
    subset = palette.subset(np.array([57, 62]))  # Black and White only
    mid = srgb_to_cielab(np.array([[200, 30, 30]], dtype=np.uint8))
    assert int(nearest_indices(mid, subset)[0]) in (0, 1)
