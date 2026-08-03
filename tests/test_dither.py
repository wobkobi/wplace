"""Mapping behaviour: tone preservation, alpha handling, determinism."""

import numpy as np
import pytest

from palette_map.colour import srgb_to_oklab
from palette_map.dither import map_dithered, map_flat, map_image, unique_visible
from palette_map.palette import Palette


@pytest.fixture(scope="module")
def palette():
    return Palette.wplace()


def _solid(colour, size=48):
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[:, :] = colour
    return rgb, np.full((size, size), 255, dtype=np.uint8)


@pytest.mark.parametrize(
    "colour", [(128, 64, 32), (200, 200, 210), (30, 90, 140), (170, 60, 160)]
)
def test_dithering_preserves_average_colour(palette, colour):
    """
    Dithering trades per-pixel accuracy for a correct local average, so a flat patch's mean
    should land close to the source even though no single palette colour matches it.
    """
    rgb, alpha = _solid(colour)
    out = map_dithered(rgb, alpha, palette)

    source_mean = srgb_to_oklab(np.array([colour], dtype=np.uint8))[0]
    result_mean = srgb_to_oklab(out.reshape(-1, 3)).mean(axis=0)
    assert np.linalg.norm(result_mean - source_mean) < 4.0


def test_dithering_beats_flat_mapping_on_average_colour(palette):
    """The whole point of diffusion: the mean should be closer than a single nearest match."""
    colour = (128, 64, 32)
    rgb, alpha = _solid(colour)
    source = srgb_to_oklab(np.array([colour], dtype=np.uint8))[0]

    flat_err = np.linalg.norm(
        srgb_to_oklab(map_flat(rgb, alpha, palette).reshape(-1, 3)).mean(axis=0) - source
    )
    dithered_err = np.linalg.norm(
        srgb_to_oklab(map_dithered(rgb, alpha, palette).reshape(-1, 3)).mean(axis=0)
        - source
    )
    assert dithered_err < flat_err


@pytest.mark.parametrize("dither", [True, False])
def test_transparent_pixels_are_untouched(palette, dither):
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    alpha = np.zeros((20, 20), dtype=np.uint8)
    alpha[5:15, 5:15] = 255

    out = map_image(rgb, alpha, palette, dither=dither)
    hidden = alpha == 0
    assert np.array_equal(out[hidden], rgb[hidden])


@pytest.mark.parametrize("dither", [True, False])
def test_output_is_all_palette_colours(palette, dither):
    rng = np.random.default_rng(4)
    rgb = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    alpha = np.full((24, 24), 255, dtype=np.uint8)

    out = map_image(rgb, alpha, palette, dither=dither)
    produced = {tuple(int(v) for v in row) for row in np.unique(out.reshape(-1, 3), axis=0)}
    allowed = {tuple(int(v) for v in row) for row in palette.rgb}
    assert produced <= allowed


@pytest.mark.parametrize("dither", [True, False])
def test_mapping_is_deterministic(palette, dither):
    rng = np.random.default_rng(5)
    rgb = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    alpha = np.full((16, 16), 255, dtype=np.uint8)

    first = map_image(rgb, alpha, palette, dither=dither)
    second = map_image(rgb, alpha, palette, dither=dither)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("dither", [True, False])
def test_output_shape_and_dtype(palette, dither):
    rgb = np.zeros((9, 11, 3), dtype=np.uint8)
    alpha = np.full((9, 11), 255, dtype=np.uint8)

    out = map_image(rgb, alpha, palette, dither=dither)
    assert out.shape == (9, 11, 3)
    assert out.dtype == np.uint8


def test_flat_mapping_sends_exact_palette_colours_to_themselves(palette):
    rgb = palette.rgb.reshape(1, -1, 3).copy()
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    assert np.array_equal(map_flat(rgb, alpha, palette), rgb)


@pytest.mark.parametrize("dither", [True, False])
def test_fully_transparent_image_is_returned_unchanged(palette, dither):
    rgb = np.full((8, 8, 3), 77, dtype=np.uint8)
    alpha = np.zeros((8, 8), dtype=np.uint8)
    assert np.array_equal(map_image(rgb, alpha, palette, dither=dither), rgb)


def test_unique_visible_reconstructs_the_visible_pixels():
    rgb = np.array([[[10, 20, 30], [10, 20, 30]], [[40, 50, 60], [0, 0, 0]]], dtype=np.uint8)
    alpha = np.array([[255, 255], [255, 0]], dtype=np.uint8)

    uniques, counts, inverse = unique_visible(rgb, alpha)
    assert uniques.shape[0] == 2
    assert int(counts.sum()) == 3
    assert np.array_equal(uniques[inverse], rgb[alpha > 0].reshape(-1, 3))
