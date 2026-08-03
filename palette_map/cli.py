# palette_map/cli.py
"""
Command line interface.

Output is written as <name>_wplace_new.png rather than <name>_wplace.png so the committed
_wplace.png results from the previous implementation survive as a comparison baseline. Once the
comparison is done, drop the "_new" from OUTPUT_SUFFIX and from SKIP_STEMS.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .colour import U8Image, U8Mask, oklab_to_oklch, srgb_to_cielab, srgb_to_oklab
from .dither import map_image, pack_rgb, unique_visible, unpack_rgb
from .images import (
    IMAGE_SUFFIXES,
    load_rgba,
    resampler_from_name,
    resize_to_height,
    save_png,
)
from .metric import delta_e2000_pairwise
from .palette import Palette
from .reduce import limit_palette

OUTPUT_SUFFIX = "_wplace_new"
SKIP_STEMS = ("_wplace", "_wplace_new")

# Auto-dither: an image with few distinct colours, or one dominated by a handful of them, is
# flat art whose edges dithering would only muddy.
FLAT_UNIQUE_LIMIT = 512
FLAT_TOP_COLOURS = 16
FLAT_TOP_SHARE = 0.80

# A smooth gradient defeats the colour-count test: a linear 0..255 ramp has 256 distinct colours
# by construction, so it reads as flat art and comes back as hard bands, on exactly the content
# error diffusion helps most.
#
# What separates the two is the size of a typical step, not how often the image steps. A gradient
# is quantised, so where neighbouring pixels differ at all they differ by about one level; flat
# art jumps between fills. Measured as the median absolute channel difference over horizontally
# adjacent visible pairs that are not identical:
#
#   gradients and photos   grey ramp 1, sky 1, skin 1, KH3 6, WindowsXP 2, aidan 2
#   flat art               ramp steps 28, patch grid 41, outlines 88, sprites ~101,
#                          hand-dithered Bayer 167, gamut corners 254
#
# The share test guards the other side: patch charts also step by small amounts where their
# patches happen to be near-neighbours, but they do it over a tiny fraction of the image
# (near-duplicates 2.0%, patch chart 1.6%) rather than nearly everywhere (grey ramp 24.9%).
# Both are thresholds against per-image statistics, so what matters is the gap they sit in rather
# than their precision. The share must stay above the Sea-of-Thieves logo at 17.8%, which is flat
# art, and at or below the grey ramp's 24.9%; the step must stay at or above the photos, which
# reach 6, and below the ramp-steps fixture at 28. Both are set to the middle of their gap.
GRADIENT_SHARE = 0.21
GRADIENT_STEP = 17.0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parse the command line.

    Args:
      argv: argument list, or None to read sys.argv
    Returns:
      the parsed namespace
    """
    parser = argparse.ArgumentParser(
        prog="palette_map",
        description="Recolour images to the wplace palette.",
    )
    parser.add_argument("src", type=Path, help="Image file or folder of images")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Where to write (default: alongside input)",
    )
    parser.add_argument(
        "--dither",
        choices=["auto", "on", "off"],
        default="auto",
        help="Error diffusion. auto turns it off for flat art, on for photos.",
    )
    parser.add_argument(
        "--limit",
        nargs="?",
        const=-1,
        type=int,
        default=None,
        help="Restrict to the K most-used colours. Bare --limit picks K automatically.",
    )
    parser.add_argument(
        "--height", type=int, default=None, help="Shrink to at most H pixels tall"
    )
    parser.add_argument(
        "--resample",
        choices=["auto", "nearest", "bilinear", "bicubic", "lanczos"],
        default="auto",
        help="Resize filter. auto uses nearest without dithering, lanczos with.",
    )
    parser.add_argument(
        "--jobs", type=int, default=None, help="Files to process in parallel"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Print the accuracy report"
    )
    return parser.parse_args(argv)


def _adjacent_steps(rgb: U8Image, alpha: U8Mask) -> Tuple[float, float]:
    """
    Describe how an image changes between horizontally adjacent visible pixels.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
    Returns:
      (share of adjacent pairs that differ at all, median difference among those that do)
    """
    visible = alpha > 0
    pairs = visible[:, :-1] & visible[:, 1:]
    if not np.any(pairs):
        return 0.0, 0.0
    step = np.abs(rgb[:, :-1].astype(np.int16) - rgb[:, 1:].astype(np.int16)).max(
        axis=-1
    )[pairs]
    changing = step[step > 0]
    if changing.size == 0:
        return 0.0, 0.0
    return float(changing.size) / float(step.size), float(np.median(changing))


def should_dither(rgb: U8Image, alpha: U8Mask) -> bool:
    """
    Decide whether an image wants error diffusion.

    Photographic content is caught by its colour count. A quantised gradient is not, since it can
    hold as few as 256 distinct colours, so it is caught by its step size instead - see
    {@link GRADIENT_SHARE} and {@link GRADIENT_STEP}.

    Args:
      rgb: uint8 image [H,W,3]
      alpha: uint8 alpha [H,W]
    Returns:
      True for photographic content and smooth gradients, False for flat art
    """
    uniques, counts, _inverse = unique_visible(rgb, alpha)
    distinct = int(uniques.shape[0])
    if distinct == 0:
        return False

    if distinct > FLAT_UNIQUE_LIMIT:
        total = float(counts.sum())
        top = np.sort(counts)[::-1][:FLAT_TOP_COLOURS].sum()
        if not (total > 0 and (top / total) >= FLAT_TOP_SHARE):
            return True

    share, step = _adjacent_steps(rgb, alpha)
    return share >= GRADIENT_SHARE and step <= GRADIENT_STEP


def _weighted_percentile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    """
    Percentile of `values` weighted by `weights`.

    Args:
      values: 1-D array of measurements
      weights: 1-D array of the same length
      quantile: position in 0..1
    Returns:
      the value at that weighted position, or nan if there is nothing to measure
    """
    if values.size == 0:
        return float("nan")
    order = np.argsort(values)
    ordered_values = values[order]
    cumulative = np.cumsum(weights[order])
    total = float(cumulative[-1])
    if total <= 0.0:
        return float(ordered_values[-1])
    position = int(np.searchsorted(cumulative, quantile * total, side="left"))
    return float(ordered_values[min(position, ordered_values.size - 1)])


def accuracy_report(
    source_rgb: U8Image, mapped_rgb: U8Image, alpha: U8Mask
) -> List[Tuple[str, str]]:
    """
    Measure how far the mapped image drifted from its source.

    Reports CIE76 alongside CIEDE2000 because the previous implementation printed a plain
    Euclidean CIELab distance, so the CIE76 column is what compares against the older outputs.

    Args:
      source_rgb: uint8 image [H,W,3] before mapping
      mapped_rgb: uint8 image [H,W,3] after mapping
      alpha: uint8 alpha [H,W]
    Returns:
      list of (label, formatted value) pairs
    """
    visible = alpha > 0
    if not np.any(visible):
        return [("Visible pixels", "0")]

    # Group by (source, mapped) pair so the metric runs once per distinct mapping, not per pixel.
    # Both colours pack into one int64 so this stays on numpy's fast 1-D unique path.
    combined = (
        pack_rgb(source_rgb[visible].reshape(-1, 3)).astype(np.int64) << 24
    ) | pack_rgb(mapped_rgb[visible].reshape(-1, 3)).astype(np.int64)
    distinct, counts = np.unique(combined, return_counts=True)
    weights = counts.astype(np.float64)

    source_colours = unpack_rgb(distinct >> 24)
    mapped_colours = unpack_rgb(distinct & 0xFFFFFF)

    src_lab = srgb_to_cielab(source_colours)
    dst_lab = srgb_to_cielab(mapped_colours)

    de2000 = delta_e2000_pairwise(src_lab, dst_lab)
    cie76 = np.linalg.norm(src_lab - dst_lab, axis=1)

    src_lch = oklab_to_oklch(srgb_to_oklab(source_colours))
    dst_lch = oklab_to_oklch(srgb_to_oklab(mapped_colours))
    hue_gap = np.abs((dst_lch[:, 2] - src_lch[:, 2] + 180.0) % 360.0 - 180.0)
    chromatic = src_lch[:, 1] > 3.0

    rows = [
        ("dE2000 mean", f"{np.average(de2000, weights=weights):.2f}"),
        ("p50", f"{_weighted_percentile(de2000, weights, 0.50):.2f}"),
        ("p90", f"{_weighted_percentile(de2000, weights, 0.90):.2f}"),
        ("p99", f"{_weighted_percentile(de2000, weights, 0.99):.2f}"),
        ("CIE76 mean", f"{np.average(cie76, weights=weights):.2f}"),
    ]
    if np.any(chromatic):
        rows.append(
            (
                "Hue err",
                f"{np.average(hue_gap[chromatic], weights=weights[chromatic]):.1f} deg",
            )
        )
    return rows


def _format_pairs(pairs: List[Tuple[str, str]]) -> str:
    """
    Render label/value pairs as one line.

    Args:
      pairs: list of (label, value)
    Returns:
      the joined string
    """
    return "  ".join(f"{label}: {value}" for label, value in pairs)


def process_image(
    src_path: Path,
    out_path: Path,
    palette: Palette,
    args: argparse.Namespace,
) -> None:
    """
    Map one image and write the result.

    Args:
      src_path: image to read
      out_path: PNG to write
      palette: the full {@link Palette} before any restriction
      args: parsed command line
    """
    started = time.perf_counter()
    print(f"\n=== {src_path.name} ===", flush=True)

    rgb, alpha = load_rgba(src_path)
    original_size = f"{rgb.shape[1]}x{rgb.shape[0]}"

    dither = args.dither == "on" if args.dither != "auto" else should_dither(rgb, alpha)
    resample_name = args.resample
    if resample_name == "auto":
        resample_name = "lanczos" if dither else "nearest"

    resized = False
    if args.height is not None:
        rgb, alpha, resized = resize_to_height(
            rgb, alpha, int(args.height), resampler_from_name(resample_name)
        )

    working = palette
    limit_note = f"full ({len(palette)})"
    if args.limit is not None:
        requested = None if int(args.limit) < 0 else int(args.limit)
        working, used_k = limit_palette(rgb, alpha, palette, requested)
        limit_note = f"top-{used_k}" + (" (auto)" if requested is None else "")

    source_rgb = rgb.copy()
    mapped = map_image(rgb, alpha, working, dither=dither)

    save_png(out_path, mapped, alpha)

    print(
        _format_pairs(
            [
                (
                    "Size",
                    original_size
                    + (f" > {rgb.shape[1]}x{rgb.shape[0]}" if resized else ""),
                ),
                ("Dither", "on" if dither else "off"),
                ("Resample", resample_name if resized else f"{resample_name} (unused)"),
                ("Palette", limit_note),
            ]
        ),
        flush=True,
    )
    print(f"Wrote {out_path.name}", flush=True)

    if args.debug:
        print(_format_pairs(accuracy_report(source_rgb, mapped, alpha)), flush=True)

    visible = alpha > 0
    if np.any(visible):
        packed, counts = np.unique(
            pack_rgb(mapped[visible].reshape(-1, 3)), return_counts=True
        )
        used = unpack_rgb(packed)
        order = np.argsort(-counts)
        total = int(counts.sum())
        print(f"Colours used: {len(used)}", flush=True)
        for i in order[:64]:
            hex_code = f"#{used[i][0]:02x}{used[i][1]:02x}{used[i][2]:02x}"
            share = 100.0 * float(counts[i]) / total
            print(
                f"  {hex_code}  {working.name_of(hex_code):<17} {share:5.2f}%  ({int(counts[i]):,})",
                flush=True,
            )

    print(f"Took {time.perf_counter() - started:.2f}s", flush=True)


def _output_path(src_path: Path, outdir: Optional[Path]) -> Path:
    """
    Work out where a mapped image should be written.

    Args:
      src_path: the input image
      outdir: explicit output folder, or None to write alongside the input
    Returns:
      destination path
    """
    name = f"{src_path.stem}{OUTPUT_SUFFIX}.png"
    return (outdir / name) if outdir else src_path.with_name(name)


def _collect_images(folder: Path) -> List[Path]:
    """
    List the images in a folder, skipping this tool's own output.

    Args:
      folder: directory to scan
    Returns:
      sorted list of image paths
    """
    found = [
        p
        for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_SUFFIXES
        and not p.stem.endswith(SKIP_STEMS)
    ]
    return sorted(found, key=lambda p: p.name.lower())


def _run_captured(
    src_path: Path, palette: Palette, args: argparse.Namespace
) -> Tuple[str, bool]:
    """
    Run one image with its output buffered, so parallel jobs do not interleave their lines.

    A failure is reported with its traceback and does not stop the batch, but it is never
    silently replaced with a lower-quality result.

    Args:
      src_path: image to process
      palette: the full {@link Palette}
      args: parsed command line
    Returns:
      tuple of (captured output, whether it succeeded)
    """
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer), redirect_stderr(buffer):
            process_image(src_path, _output_path(src_path, args.outdir), palette, args)
        return buffer.getvalue(), True
    except Exception:
        return (
            f"\n=== {src_path.name} ===\nFAILED\n{traceback.format_exc()}",
            False,
        )


def main(argv: Optional[List[str]] = None) -> int:
    """
    Entry point.

    Args:
      argv: argument list, or None to read sys.argv
    Returns:
      process exit code; 1 if any image failed
    """
    args = parse_args(argv)
    if not args.src.exists():
        print(f"error: not found: {args.src}", file=sys.stderr, flush=True)
        return 2

    palette = Palette.wplace()

    if args.src.is_file():
        process_image(args.src, _output_path(args.src, args.outdir), palette, args)
        return 0

    files = _collect_images(args.src)
    if not files:
        print(f"No images in {args.src}", flush=True)
        return 0

    jobs = args.jobs if args.jobs is not None else min(4, os.cpu_count() or 1)
    jobs = max(1, min(jobs, len(files)))
    print(f"{len(files)} images, {jobs} in parallel", flush=True)

    started = time.perf_counter()
    failures = 0
    # Threads rather than processes, though the dither loop is pure Python and holds the GIL for
    # its whole run. Measured on a batch of four: dithered work gains nothing from threads (1.01x,
    # not a loss) while flat work gains 2.91x, since map_flat is numpy and releases the GIL. Most
    # batches here are flat, and processes would add spawn and re-import cost to every one of them
    # to speed up only the dithered case.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for output, ok in pool.map(lambda p: _run_captured(p, palette, args), files):
            print(output, end="", flush=True)
            failures += 0 if ok else 1

    elapsed = time.perf_counter() - started
    print(f"\nDone: {len(files) - failures}/{len(files)} in {elapsed:.1f}s", flush=True)
    return 1 if failures else 0


__all__ = ["main", "parse_args", "process_image", "should_dither", "accuracy_report"]
