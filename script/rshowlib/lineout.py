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

"""2-D lineouts and boundary reflections, independent of any GUI toolkit."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .errors import InvalidSelectionError
from .models import (
    LineoutDirection,
    LineoutSpec,
    PlotDimension,
    Reflection,
)
from .ranges import edge_bounds

AXIS_NAMES = ("x", "y")


def lineout_axes(direction: LineoutDirection) -> tuple[int, int]:
    """Return ``(along, across)`` coordinate-axis indices for ``direction``."""
    return (0, 1) if direction is LineoutDirection.X else (1, 0)


def lineout_bounds(dataset, direction: LineoutDirection) -> tuple[float, float, float]:
    """Extent and smallest cell size of the axis a lineout is positioned on."""
    _along, across = lineout_axes(direction)
    return edge_bounds(dataset.coordinate_edges(across))


def mirror_values(values, boundary: float):
    """Reflect ascending coordinates across ``boundary``, keeping them ascending."""
    return 2.0 * boundary - np.asarray(values)[::-1]


def _transforms(low_flag: bool, high_flag: bool):
    options = [None]
    if low_flag:
        options.append("low")
    if high_flag:
        options.append("high")
    return options


def reflect_blocks(blocks, edges, reflection: Reflection):
    """Append mirrored copies of 2-D blocks.

    ``blocks`` are ``(ny, nx)`` arrays and ``edges`` the matching
    ``(x_edges, y_edges)`` pairs. The originals come first, followed by one mirrored
    copy for every non-trivial combination of the requested x and y reflections, so
    reflecting across a corner also fills the diagonal quadrant.
    """
    blocks, edges = tuple(blocks), tuple(edges)
    if not reflection.any or not edges:
        return blocks, edges
    bounds = {
        0: (
            min(float(pair[0][0]) for pair in edges),
            max(float(pair[0][-1]) for pair in edges),
        ),
        1: (
            min(float(pair[1][0]) for pair in edges),
            max(float(pair[1][-1]) for pair in edges),
        ),
    }
    out_blocks, out_edges = list(blocks), list(edges)
    for x_mode in _transforms(reflection.x_min, reflection.x_max):
        for y_mode in _transforms(reflection.y_min, reflection.y_max):
            if x_mode is None and y_mode is None:
                continue
            for data, (x_edges, y_edges) in zip(blocks, edges):
                new_x, new_y, new_data = x_edges, y_edges, data
                if x_mode is not None:
                    boundary = bounds[0][0 if x_mode == "low" else 1]
                    new_x = mirror_values(x_edges, boundary)
                    new_data = new_data[:, ::-1]
                if y_mode is not None:
                    boundary = bounds[1][0 if y_mode == "low" else 1]
                    new_y = mirror_values(y_edges, boundary)
                    new_data = new_data[::-1, :]
                out_blocks.append(new_data)
                out_edges.append((new_x, new_y))
    return tuple(out_blocks), tuple(out_edges)


def reflected_extent(limits, reflection: Reflection):
    """Widen ``(x_min, x_max, y_min, y_max)`` limits to include reflected copies."""
    x_min, x_max, y_min, y_max = limits
    width, height = x_max - x_min, y_max - y_min
    if reflection.x_min:
        x_min -= width
    if reflection.x_max:
        x_max += width
    if reflection.y_min:
        y_min -= height
    if reflection.y_max:
        y_max += height
    return x_min, x_max, y_min, y_max


class LineoutView:
    """Present a 2-D dump as a 1-D dataset along one coordinate axis.

    The view exposes the small interface the line renderer and range helpers use
    (``info``, ``path``, ``x_coordinates``, ``select_blocks``), so every 1-D feature
    (comparison, log scale, fast rendering, limits, export) works unchanged. When
    the lineout direction coincides with a reflected boundary, mirrored copies of
    the line are appended so the plot continues across the boundary.
    """

    def __init__(
        self, dataset, spec: LineoutSpec, reflection: Reflection | None = None
    ):
        if dataset.info.dimension is not PlotDimension.TWO_D:
            raise InvalidSelectionError("Lineouts require a two-dimensional dump")
        self._dataset = dataset
        self.reflection = reflection or Reflection()
        direction = spec.direction
        low, high, _ = lineout_bounds(dataset, direction)
        position = 0.5 * (low + high) if spec.position is None else float(spec.position)
        self.spec = LineoutSpec(direction, min(max(position, low), high))
        self._along, self._across = lineout_axes(direction)
        self.info = replace(dataset.info, dimension=PlotDimension.ONE_D)
        self._cells = self._locate_cells()
        self._rows = self._build_rows()
        self.x_coordinates = np.stack([x_values for _index, x_values, _ in self._rows])

    @property
    def path(self):
        return self._dataset.path

    @property
    def axis_label(self) -> str:
        return AXIS_NAMES[self._along]

    @property
    def title_suffix(self) -> str:
        return "{} = {:.6g}".format(AXIS_NAMES[self._across], self.spec.position)

    def variable_info(self, name):
        return self._dataset.variable_info(name)

    def coordinate_edges(self, _axis: int = 0) -> np.ndarray:
        """Cell faces along the line, one row per plotted piece."""
        return self._edges

    def _locate_cells(self):
        position = self.spec.position
        edges = self._dataset.coordinate_edges(self._across)
        inside = (edges[:, 0] <= position) & (position < edges[:, -1])
        if not inside.any():
            inside = (edges[:, 0] <= position) & (position <= edges[:, -1])
        cells = []
        for block in np.flatnonzero(inside):
            cell = int(np.searchsorted(edges[block], position, side="right")) - 1
            cells.append((int(block), min(max(cell, 0), edges.shape[1] - 2)))
        if not cells:
            raise InvalidSelectionError(
                "The {} = {:.6g} lineout does not cut the mesh".format(
                    AXIS_NAMES[self._across], position
                )
            )
        return tuple(cells)

    def _build_rows(self):
        """Return ``(source_row, x_values, reversed)`` for every plotted line."""
        coordinates = self._dataset.coordinates(self._along)
        flags = (
            (self.reflection.x_min, self.reflection.x_max)
            if self._along == 0
            else (self.reflection.y_min, self.reflection.y_max)
        )
        faces = self._dataset.coordinate_edges(self._along)
        rows = [
            (index, np.asarray(coordinates[block], dtype=float), False)
            for index, (block, _cell) in enumerate(self._cells)
        ]
        edges = [faces[block] for block, _cell in self._cells]
        originals = list(zip(rows, edges))
        for flag, boundary in zip(flags, edge_bounds(faces)):
            if flag:
                for (index, x_values, _), block_faces in originals:
                    rows.append((index, mirror_values(x_values, boundary), True))
                    edges.append(mirror_values(block_faces, boundary))
        self._edges = np.stack(edges)
        return tuple(rows)

    def select_blocks(self, selection):
        fields = self._dataset.select_blocks(selection)
        lines = []
        for block, cell in self._cells:
            data = fields[block]
            lines.append(
                np.asarray(data[cell, :] if self._along == 0 else data[:, cell])
            )
        return tuple(
            lines[index][::-1] if mirrored else lines[index]
            for index, _x, mirrored in self._rows
        )

    def close(self) -> None:  # the wrapped dataset is owned by its session
        pass
