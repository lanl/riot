# ========================================================================================
# (C) (or copyright) 2026-2026. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Nuclear Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Nuclear Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made with the assistance of generative AI.

"""Resampling of AMR blocks onto the pixels of one image."""

from collections import OrderedDict
import math

import numpy as np

MAX_RASTER_PIXELS = 8192
# Pixel maps kept for reuse: a few megabytes each at screen size. Larger maps (figures
# saved at a high resolution) are used once and dropped.
_MAP_CACHE_SIZE = 8
_MAP_CACHE_PIXELS = 4_000_000

_maps: OrderedDict = OrderedDict()


def _pixel_centers(low, high, spacing, origin, cap):
    """Pixels covering ``[low, high]``: one per finest cell, but at most ``cap``."""
    count = math.ceil((high - low) / spacing - 1.0e-6)
    if count <= cap:
        first = math.floor((low - origin) / spacing + 1.0e-6)
        last = math.ceil((high - origin) / spacing - 1.0e-6)
        low, high = origin + first * spacing, origin + last * spacing
        count = max(last - first, 1)
    else:
        count = cap
    return low, high, low + (np.arange(count) + 0.5) * ((high - low) / count)


def _finest_spacing(edges, visible, axis) -> float:
    """A pixel size with which every boundary between values falls between pixels.

    That is the size of the smallest interval. Among equal intervals, or with the half
    intervals at the ends of a block of face or node values, it is computed from the
    block's extent, which is less sensitive to round-off than a difference.
    """
    finest = np.inf
    for block in {
        (edges[i][axis][0], edges[i][axis][-1], len(edges[i][axis])): edges[i][axis]
        for i in visible
    }.values():
        extent, smallest = block[-1] - block[0], np.diff(block).min()
        parts = extent / smallest
        if abs(parts - round(parts)) < 1.0e-3 * parts:
            smallest = extent / round(parts)
        finest = min(finest, smallest)
    return finest


def _cells_under(block_edges, centers, spans):
    """For each block, the pixel range it covers and the cell under each pixel.

    Blocks of an AMR mesh share few distinct extents along one axis, so the search is
    done once per extent (``spans`` caches them).
    """
    key = (block_edges[0], block_edges[-1], len(block_edges))
    found = spans.get(key)
    if found is None:
        first, last = np.searchsorted(centers, (block_edges[0], block_edges[-1]))
        cells = np.searchsorted(block_edges, centers[first:last], side="right") - 1
        found = (first, last, np.minimum(np.maximum(cells, 0), len(block_edges) - 2))
        spans[key] = found
    return found


def _build_map(edges, x_limits, y_limits, max_shape):
    """Index of the cell shown by every pixel (-1 for none), with the image extent."""
    lows = np.array([(x[0], y[0]) for x, y in edges], dtype=float)
    highs = np.array([(x[-1], y[-1]) for x, y in edges], dtype=float)
    cells = np.array([(len(x) - 1, len(y) - 1) for x, y in edges])
    view_low = np.array([min(x_limits), min(y_limits)], dtype=float)
    view_high = np.array([max(x_limits), max(y_limits)], dtype=float)
    visible = np.flatnonzero(((highs > view_low) & (lows < view_high)).all(axis=1))
    if not visible.size:
        return None
    low = np.maximum(view_low, lows[visible].min(axis=0))
    high = np.minimum(view_high, highs[visible].max(axis=0))
    if (high <= low).any():
        return None
    spacing = [_finest_spacing(edges, visible, axis) for axis in (0, 1)]
    origin = lows.min(axis=0)
    x_low, x_high, x_centers = _pixel_centers(
        low[0], high[0], spacing[0], origin[0], max_shape[0]
    )
    y_low, y_high, y_centers = _pixel_centers(
        low[1], high[1], spacing[1], origin[1], max_shape[1]
    )
    offsets = np.concatenate(([0], np.cumsum(cells[:, 0] * cells[:, 1])))
    pixels = np.full((y_centers.size, x_centers.size), -1, dtype=np.intp)
    x_spans, y_spans = {}, {}
    for index in visible:
        x_edges, y_edges = edges[index]
        i0, i1, columns = _cells_under(x_edges, x_centers, x_spans)
        j0, j1, rows = _cells_under(y_edges, y_centers, y_spans)
        if i0 < i1 and j0 < j1:
            pixels[j0:j1, i0:i1] = (
                offsets[index] + rows[:, None] * cells[index, 0] + columns
            )
    return pixels, (x_low, x_high, y_low, y_high)


def rasterize_blocks(blocks, edges, x_limits, y_limits, max_shape):
    """Sample ``(ny, nx)`` blocks onto one image covering the visible part of them.

    ``edges`` holds each block's ``(x_edges, y_edges)`` and ``max_shape`` the largest
    useful ``(columns, rows)``. Returns ``(image, extent)``, with NaN where there is no
    block, or ``None`` when nothing is visible. Finding the cell under each pixel is
    the expensive part and depends only on the mesh and the view, so it is remembered:
    other panels, variables and dumps on the same mesh only look their values up.
    """
    if not blocks:
        return None
    key = (
        tuple(float(value) for value in (*x_limits, *y_limits)),
        tuple(max_shape),
        tuple((len(x), len(y)) for x, y in edges),
        np.concatenate([axis for pair in edges for axis in pair]).tobytes(),
    )
    if key in _maps:
        _maps.move_to_end(key)
        found = _maps[key]
    else:
        found = _build_map(edges, x_limits, y_limits, max_shape)
        if found is None or found[0].size <= _MAP_CACHE_PIXELS:
            _maps[key] = found
            while len(_maps) > _MAP_CACHE_SIZE:
                _maps.popitem(last=False)
    if found is None:
        return None
    pixels, extent = found
    # Pixels outside every block have index -1: the NaN appended to the values.
    values = np.concatenate([np.ravel(block) for block in blocks] + [[np.nan]])
    return values.take(pixels), extent
