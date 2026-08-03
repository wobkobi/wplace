"""Colour space conversions against published reference values."""

import numpy as np
import pytest

from palette_map.colour import (
    OKLAB_SCALE,
    oklab_to_cielab,
    oklab_to_oklch,
    oklab_to_srgb,
    srgb_to_cielab,
    srgb_to_oklab,
)

# Ottosson's published OKLab values for the sRGB primaries, before the x100 scaling.
OKLAB_REFERENCE = [
    ((255, 255, 255), (1.0000, 0.0000, 0.0000)),
    ((0, 0, 0), (0.0000, 0.0000, 0.0000)),
    ((255, 0, 0), (0.6280, 0.2249, 0.1258)),
    ((0, 255, 0), (0.8664, -0.2339, 0.1795)),
    ((0, 0, 255), (0.4520, -0.0324, -0.3115)),
]

CIELAB_REFERENCE = [
    ((255, 255, 255), (100.0000, 0.0000, 0.0000)),
    ((0, 0, 0), (0.0000, 0.0000, 0.0000)),
    ((255, 0, 0), (53.2408, 80.0925, 67.2032)),
    ((0, 255, 0), (87.7347, -86.1827, 83.1793)),
    ((0, 0, 255), (32.2970, 79.1875, -107.8602)),
]


@pytest.mark.parametrize("rgb,expected", OKLAB_REFERENCE)
def test_srgb_to_oklab_matches_reference(rgb, expected):
    got = srgb_to_oklab(np.array([rgb], dtype=np.uint8))[0] / OKLAB_SCALE
    assert np.allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("rgb,expected", CIELAB_REFERENCE)
def test_srgb_to_cielab_matches_reference(rgb, expected):
    got = srgb_to_cielab(np.array([rgb], dtype=np.uint8))[0]
    assert np.allclose(got, expected, atol=1e-3)


def test_oklab_round_trip_is_lossless_for_8bit():
    rng = np.random.default_rng(0)
    sample = rng.integers(0, 256, size=(4000, 3), dtype=np.uint8)
    restored = np.round(oklab_to_srgb(srgb_to_oklab(sample)) * 255.0).astype(np.int64)
    assert np.array_equal(restored, sample.astype(np.int64))


def test_oklab_to_cielab_agrees_with_the_direct_route():
    """The LUT builder converts OKLab > CIELab; it must land where sRGB > CIELab would."""
    rng = np.random.default_rng(1)
    sample = rng.integers(0, 256, size=(2000, 3), dtype=np.uint8)
    via_oklab = oklab_to_cielab(srgb_to_oklab(sample))
    direct = srgb_to_cielab(sample)
    assert np.allclose(via_oklab, direct, atol=1e-3)


def test_float_input_is_read_as_unit_range():
    """Scaling keys off dtype, so a dark float image is not mistaken for 8-bit data."""
    as_float = srgb_to_oklab(np.array([[0.5, 0.5, 0.5]], dtype=np.float64))
    as_uint8 = srgb_to_oklab(np.array([[128, 128, 128]], dtype=np.uint8))
    assert np.allclose(as_float, as_uint8, atol=0.3)


def test_greys_have_no_chroma():
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    chroma = oklab_to_oklch(srgb_to_oklab(greys))[:, 1]
    assert float(chroma.max()) < 1e-3


def test_shape_is_preserved():
    image = np.zeros((7, 5, 3), dtype=np.uint8)
    assert srgb_to_oklab(image).shape == (7, 5, 3)
    assert srgb_to_cielab(image).shape == (7, 5, 3)
