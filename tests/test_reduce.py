"""Palette limiting: explicit K, automatic K, and usage weighting."""

import numpy as np
import pytest

from palette_map.palette import Palette
from palette_map.reduce import (
    COVERAGE_TARGET,
    MIN_COLOURS,
    auto_k,
    limit_palette,
    usage_weights,
)


@pytest.fixture(scope="module")
def palette():
    return Palette.wplace()


def _image_of(colours, counts):
    """Build a 1-row image holding each colour repeated `counts` times."""
    pixels = np.concatenate(
        [np.tile(np.array(c, dtype=np.uint8), (n, 1)) for c, n in zip(colours, counts)]
    )
    rgb = pixels.reshape(1, -1, 3)
    return rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)


def test_explicit_k_is_honoured_exactly(palette):
    """An explicit request is obeyed rather than being capped by the automatic K."""
    rgb, alpha = _image_of([(0, 0, 0), (255, 255, 255)], [900, 100])
    for k in (2, 5, 16, 40):
        limited, used = limit_palette(rgb, alpha, palette, k)
        assert used == k
        assert len(limited) == k


def test_k_is_clamped_to_the_palette(palette):
    rgb, alpha = _image_of([(10, 10, 10)], [50])
    _, used_high = limit_palette(rgb, alpha, palette, 10_000)
    _, used_low = limit_palette(rgb, alpha, palette, 0)
    assert used_high == len(palette)
    assert used_low == MIN_COLOURS


def test_auto_k_covers_the_target_share():
    # One colour holds 96% of the pixels, so one colour already clears a 95% target.
    weights = np.array([960.0, 20.0, 10.0, 10.0])
    assert auto_k(weights) == MIN_COLOURS  # floored at two

    # Spread evenly, it takes almost all of them.
    even = np.full(10, 100.0)
    k = auto_k(even)
    assert np.sum(np.sort(even)[::-1][:k]) >= COVERAGE_TARGET * even.sum()


def test_auto_k_handles_an_empty_histogram():
    assert auto_k(np.zeros(63)) == MIN_COLOURS


def test_usage_weights_follow_pixel_counts(palette):
    """Weight is by area, not by how many distinct colours happen to land nearby."""
    rgb, alpha = _image_of([(0, 0, 0), (255, 255, 255)], [800, 200])
    weights = usage_weights(rgb, alpha, palette)

    black = palette.names.index("Black")
    white = palette.names.index("White")
    assert weights[black] == pytest.approx(800.0)
    assert weights[white] == pytest.approx(200.0)
    assert weights.sum() == pytest.approx(1000.0)


def test_limiting_keeps_the_most_used_colours(palette):
    rgb, alpha = _image_of([(0, 0, 0), (255, 255, 255), (237, 28, 36)], [700, 250, 50])
    limited, _ = limit_palette(rgb, alpha, palette, 2)
    assert set(limited.names) == {"Black", "White"}


def test_limiting_an_empty_image_still_returns_a_usable_palette(palette):
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    alpha = np.zeros((4, 4), dtype=np.uint8)
    limited, used = limit_palette(rgb, alpha, palette, None)
    assert used == MIN_COLOURS
    assert len(limited) == MIN_COLOURS


def test_limited_palette_is_a_real_subset(palette):
    rgb, alpha = _image_of([(0, 0, 0), (255, 255, 255), (237, 28, 36)], [500, 300, 200])
    limited, _ = limit_palette(rgb, alpha, palette, 3)
    full = {tuple(int(v) for v in row) for row in palette.rgb}
    assert {tuple(int(v) for v in row) for row in limited.rgb} <= full
