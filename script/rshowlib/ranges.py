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

"""Pure selection, range, and layout helpers."""

from collections.abc import Iterable, Sequence
import math

import numpy as np

from .errors import InvalidRangeError, InvalidSelectionError
from .models import (
    AxisLimits,
    FieldSelection,
    PanelLayout,
    PlotDimension,
    SuggestedRanges,
)


def coordinate_edges(centers: np.ndarray) -> np.ndarray:
    centers = np.asarray(centers, dtype=float).squeeze()
    if centers.ndim != 1 or centers.size == 0:
        raise InvalidRangeError("Coordinates must be a nonempty 1-D array")
    if centers.size == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5])
    mids = 0.5 * (centers[:-1] + centers[1:])
    return np.concatenate(
        (
            [centers[0] - (mids[0] - centers[0])],
            mids,
            [centers[-1] + (centers[-1] - mids[-1])],
        )
    )


def block_edges(centers: np.ndarray) -> np.ndarray:
    """:func:`coordinate_edges` of every block (row) of ``centers`` at once."""
    centers = np.asarray(centers, dtype=float)
    centers = centers.reshape(centers.shape[0], -1)
    if centers.size == 0:
        raise InvalidRangeError("Coordinates must be a nonempty 1-D array")
    if centers.shape[1] == 1:
        return np.hstack((centers - 0.5, centers + 0.5))
    mids = 0.5 * (centers[:, :-1] + centers[:, 1:])
    return np.hstack(
        (2.0 * centers[:, :1] - mids[:, :1], mids, 2.0 * centers[:, -1:] - mids[:, -1:])
    )


def edge_bounds(edges: np.ndarray) -> tuple[float, float, float]:
    """``(low, high, smallest cell size)`` of an axis from its blocks' cell faces."""
    low, high = float(np.nanmin(edges)), float(np.nanmax(edges))
    widths = np.abs(np.diff(edges, axis=-1)).ravel()
    widths = widths[np.isfinite(widths) & (widths > 0)]
    return low, high, float(widths.min()) if widths.size else max(high - low, 1.0)


def locate_cells(edges: np.ndarray, position: float) -> tuple[tuple[int, int], ...]:
    """``(block, cell)`` of every block whose cells along one axis hold ``position``.

    A position on the shared edge of two blocks belongs to the upper one only, so no
    part of the mesh is selected twice.
    """
    inside = (edges[:, 0] <= position) & (position < edges[:, -1])
    if not inside.any():
        inside = (edges[:, 0] <= position) & (position <= edges[:, -1])
    last = edges.shape[1] - 2
    return tuple(
        (
            int(block),
            min(
                max(int(np.searchsorted(edges[block], position, "right")) - 1, 0), last
            ),
        )
        for block in np.flatnonzero(inside)
    )


def parse_indices(text: str, expected_count: int) -> tuple[int, ...]:
    try:
        values = tuple(int(value.strip()) for value in text.split(",") if value.strip())
    except ValueError as exc:
        raise InvalidSelectionError("Selector indices must be integers") from exc
    if not values and expected_count:
        values = (0,) * expected_count
    if len(values) != expected_count:
        raise InvalidSelectionError(
            f"This field needs {expected_count} selector index/indices before its spatial axes; "
            f"enter {expected_count} comma-separated values."
        )
    return values


def format_indices(indices: Sequence[int]) -> str:
    return ",".join(str(index) for index in indices)


# A field whose spread is below this fraction of its magnitude is constant up to
# round-off: its "variation" is noise, and the number formatting machinery cannot
# produce sensible tick labels for it.
NOISE_LEVEL = 1.0e-10


def widen_degenerate_range(
    low: float, high: float, positive: bool = False
) -> tuple[float, float]:
    """Give a (numerically) constant range a visible width around its center."""
    if high - low > NOISE_LEVEL * max(abs(low), abs(high)):
        return low, high
    center = 0.5 * (low + high)
    if positive:
        return center / 1.1, center * 1.1
    delta = max(abs(center) * 1.0e-6, 1.0e-6)
    return center - delta, center + delta


def finite_range(
    blocks: Iterable[np.ndarray], positive: bool = False, floor: float = 0.0
) -> tuple[float, float]:
    arrays = [np.asarray(block).ravel() for block in blocks]
    if not arrays:
        raise InvalidRangeError("No field blocks are available")
    values = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
    threshold = max(float(floor), 0.0)
    if values.size:
        # NaN and infinities propagate to the extrema, so ordinary data needs no masks.
        low, high = float(values.min()), float(values.max())
        if math.isfinite(low) and math.isfinite(high):
            if not positive or low > threshold:
                return widen_degenerate_range(low, high, positive)
        else:
            values = values[np.isfinite(values)]
    if positive:
        values = values[values > threshold]
    if values.size == 0:
        qualifier = "positive " if positive else "finite "
        raise InvalidRangeError(f"The selected field contains no {qualifier}values")
    return widen_degenerate_range(float(values.min()), float(values.max()), positive)


def line_y_limits(
    blocks: Iterable[np.ndarray], positive: bool, floor: float
) -> tuple[float, float]:
    low, high = finite_range(blocks, positive, floor)
    if positive:
        padding = (high / low) ** 0.03
        return low / padding, high * padding
    padding = 0.03 * (high - low)
    return low - padding, high + padding


def validate_limits(
    low: float, high: float, logarithmic: bool = False
) -> tuple[float, float]:
    if not math.isfinite(low) or not math.isfinite(high):
        raise InvalidRangeError("Plot limits must be finite")
    if low >= high:
        raise InvalidRangeError("The minimum plot limit must be less than the maximum")
    if logarithmic and low <= 0:
        raise InvalidRangeError("Logarithmic scaling requires a positive minimum")
    return low, high


PREFERRED_FREE_ASPECT = 1.5


def best_panel_grid(
    panel_count: int,
    window_aspect: float,
    panel_aspect: float | None = None,
    margins: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0),
    allow_column_counts=None,
) -> tuple[int, int]:
    """Choose the ``(rows, columns)`` grid that makes the plots as large as possible.

    ``window_aspect`` is the width/height of the figure and ``panel_aspect`` the
    width/height a panel needs to keep its data undistorted (an equal-aspect image),
    or ``None`` for panels such as line plots that can fill any shape. ``margins`` is
    ``(usable_width_fraction, usable_height_fraction, wspace, hspace)`` of the grid.
    Each candidate is scored by the area of the plot that fits in its cell; for
    free-shape panels the cell area is the same for every full grid, so the score
    also rewards cells close to a comfortable 3:2 shape. Ties go to the grid with
    fewer unused cells, then to more columns.
    """
    width_fraction, height_fraction, wspace, hspace = margins
    window_aspect = max(float(window_aspect), 1.0e-3)
    best_key, best = None, (1, panel_count)
    for rows in range(1, panel_count + 1):
        columns = math.ceil(panel_count / rows)
        if allow_column_counts is not None and not allow_column_counts(columns):
            continue
        if rows * columns - panel_count >= columns:
            continue  # a completely empty row means a better grid exists
        cell_width = window_aspect * width_fraction / (columns + (columns - 1) * wspace)
        cell_height = height_fraction / (rows + (rows - 1) * hspace)
        cell_aspect = cell_width / cell_height
        if panel_aspect is None:
            shape = min(
                cell_aspect / PREFERRED_FREE_ASPECT, PREFERRED_FREE_ASPECT / cell_aspect
            )
            score = cell_width * cell_height * shape
        else:
            panel_aspect = max(float(panel_aspect), 1.0e-6)
            if cell_aspect > panel_aspect:
                plot_height = cell_height
                plot_width = plot_height * panel_aspect
            else:
                plot_width = cell_width
                plot_height = plot_width / panel_aspect
            score = plot_width * plot_height
        key = (round(score, 12), -(rows * columns - panel_count), columns)
        if best_key is None or key > best_key:
            best_key, best = key, (rows, columns)
    return best


def panel_grid(
    panel_count: int,
    layout: PanelLayout,
    aspect: float,
    panel_aspect: float | None = None,
    margins: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0),
    allow_column_counts=None,
) -> tuple[int, int]:
    if panel_count < 1:
        raise InvalidRangeError("At least one panel is required")
    if layout is PanelLayout.HORIZONTAL:
        return 1, panel_count
    if layout is PanelLayout.VERTICAL:
        return panel_count, 1
    return best_panel_grid(
        panel_count, aspect, panel_aspect, margins, allow_column_counts
    )


def suggest_ranges(
    dataset,
    selection: FieldSelection,
    logarithmic: bool,
    floor: float,
    additional_datasets=(),
) -> SuggestedRanges:
    datasets = (dataset, *tuple(additional_datasets))
    blocks = tuple(
        block
        for selected_dataset in datasets
        for block in selected_dataset.select_blocks(selection)
    )
    low, high = finite_range(blocks, logarithmic, floor)
    if dataset.info.dimension is PlotDimension.ONE_D:
        edges = [item.value_edges(selection, 0) for item in datasets]
        x_min = min(float(item[:, 0].min()) for item in edges)
        x_max = max(float(item[:, -1].max()) for item in edges)
        y_min, y_max = line_y_limits(blocks, logarithmic, floor)
    else:
        plane_edges = [
            edge_pair
            for selected_dataset in datasets
            for edge_pair in selected_dataset.plane_edges(selection)
        ]
        x_min = min(float(x_edges[0]) for x_edges, _ in plane_edges)
        x_max = max(float(x_edges[-1]) for x_edges, _ in plane_edges)
        y_min = min(float(y_edges[0]) for _, y_edges in plane_edges)
        y_max = max(float(y_edges[-1]) for _, y_edges in plane_edges)
    return SuggestedRanges(AxisLimits(x_min, x_max, y_min, y_max, low, high))
