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

"""PHDF discovery and field selection without GUI dependencies."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .errors import (
    DumpOpenError,
    InvalidSelectionError,
    NoPlottableVariablesError,
    PhdfDependencyError,
    UnknownVariableError,
)
from .models import (
    DumpInfo,
    FieldSelection,
    PlotDimension,
    SlicePlane,
    SliceSpec,
    VariableInfo,
)
from .ranges import coordinate_edges

SLICE_AXES = {
    SlicePlane.XY: (0, 1, 2),
    SlicePlane.XZ: (0, 2, 1),
    SlicePlane.YZ: (1, 2, 0),
}
AXIS_NAMES = ("x", "y", "z")
BLOCK_CACHE_SIZE = 8


@dataclass(frozen=True)
class SliceBlockData:
    values: np.ndarray
    horizontal_edges: np.ndarray
    vertical_edges: np.ndarray
    horizontal_axis: int
    vertical_axis: int
    normal_axis: int
    position: float


class PhdfReader(Protocol):
    Variables: Sequence[object]
    NumBlocks: int
    x: object
    y: object
    Time: object
    fid: object

    def Get(self, name: str, flatten: bool = False) -> object: ...


PhdfReaderFactory = Callable[[Path], PhdfReader]


def phdf_series_key(path: Path) -> str | None:
    """Return the Parthenon output-series stem for a recognized PHDF frame."""
    path = Path(path)
    if path.suffix.lower() != ".phdf":
        return None
    series, separator, frame = path.stem.rpartition(".")
    if not separator or not series or not frame:
        return None
    if not (frame.isdigit() or frame in {"final", "now"}):
        return None
    return series


_SERIES_CACHE: dict[tuple[Path, str], tuple[int, tuple[Path, ...]]] = {}
_SERIES_CACHE_LIMIT = 32


def neighboring_dumps(path: Path) -> tuple[Path, ...]:
    """Discover sorted PHDF frames belonging to the same output series.

    Listing a directory is the expensive part, and playback asks for it once per
    frame (and many times per frame through ``DumpDataset.info``). The result is
    therefore cached per (directory, series) and revalidated with a single
    ``stat`` of the directory, whose modification time changes whenever a frame
    is added or removed, so live output series are still picked up.
    """
    resolved = Path(path).expanduser().resolve()
    key = phdf_series_key(resolved)
    if key is None:
        return (resolved,)
    directory = resolved.parent
    try:
        stamp = directory.stat().st_mtime_ns
    except OSError:
        stamp = -1
    cached = _SERIES_CACHE.get((directory, key))
    if cached is not None and cached[0] == stamp and resolved in cached[1]:
        return cached[1]
    # ``directory`` is already resolved, so its entries need no per-file resolve().
    candidates = {resolved}
    candidates.update(
        candidate
        for candidate in directory.glob("*.phdf")
        if phdf_series_key(candidate) == key
    )
    result = tuple(sorted(candidates))
    if len(_SERIES_CACHE) >= _SERIES_CACHE_LIMIT:
        _SERIES_CACHE.pop(next(iter(_SERIES_CACHE)))
    _SERIES_CACHE[(directory, key)] = (stamp, result)
    return result


def dump_time(path: Path) -> float | None:
    try:
        import h5py

        with h5py.File(path, "r") as handle:
            return float(handle["Info"].attrs["Time"])
    except Exception:
        return None


def default_reader_factory(path: Path) -> PhdfReader:
    try:
        try:
            import phdf
        except ImportError:
            from parthenon_tools import phdf
    except ImportError as exc:
        raise PhdfDependencyError(
            "Could not import the PHDF reader. Add Parthenon's scripts/python/packages "
            "to PYTHONPATH, or install parthenon_tools."
        ) from exc
    return phdf.phdf(str(path))


def plottable_variables(reader: PhdfReader) -> tuple[str, ...]:
    variables = []
    for raw_name in reader.Variables:
        name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)
        try:
            node = reader.fid[name]
            shape = getattr(node, "shape", None)
            if (
                shape is None
                or len(shape) < 3
                or int(shape[0]) != int(reader.NumBlocks)
            ):
                continue
            # Face-, edge- and node-centered fields do not match the cell-centered
            # mesh the plots are built on, so they are not offered.
            location = getattr(node, "attrs", {}).get("TopologicalLocation", "Cell")
            if isinstance(location, bytes):
                location = location.decode()
            if str(location) != "Cell":
                continue
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        variables.append(name)
    return tuple(sorted(variables))


class DumpDataset:
    def __init__(
        self, path: Path, reader_factory: PhdfReaderFactory = default_reader_factory
    ):
        self.path = Path(path).expanduser().resolve()
        self._reader = None
        try:
            self._reader = reader_factory(self.path)
            names = plottable_variables(self._reader)
            if not names:
                raise NoPlottableVariablesError(
                    f"No plottable fields found in {self.path.name}"
                )
            self._dimension = self._infer_dimension()
            self._variables = tuple(self._make_variable_info(name) for name in names)
            self._block_cache = {}
            self._edge_cache = {}
        except (PhdfDependencyError, NoPlottableVariablesError):
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise DumpOpenError(f"Could not open PHDF dump {self.path}: {exc}") from exc

    def _infer_dimension(self) -> PlotDimension:
        y = np.asarray(self._reader.y)
        if y.ndim < 2 or y.shape[-1] == 1:
            return PlotDimension.ONE_D
        z = np.asarray(getattr(self._reader, "z", np.empty((0, 1))))
        if z.ndim >= 2 and z.shape[-1] > 1:
            return PlotDimension.THREE_D
        return PlotDimension.TWO_D

    def _make_variable_info(self, name: str) -> VariableInfo:
        try:
            # The HDF5 dataset shape is available without reading any data. Reading
            # every field just to learn its shape made opening a dump (and so each
            # animation frame) scale with the whole file size.
            shape = tuple(int(value) for value in self._reader.fid[name].shape)
        except (AttributeError, KeyError, TypeError):
            shape = tuple(
                int(value)
                for value in np.asarray(self._reader.Get(name, flatten=False)).shape
            )
        selectable_count = len(shape) - 1 - self._dimension.value
        return VariableInfo(name, shape, shape[1 : 1 + max(selectable_count, 0)])

    @property
    def info(self) -> DumpInfo:
        neighbors = neighboring_dumps(self.path)
        cached = getattr(self, "_info", None)
        if cached is not None and cached.neighboring_dumps == neighbors:
            return cached
        time = getattr(self._reader, "Time", None)
        try:
            time = None if time is None else float(time)
        except (TypeError, ValueError):
            time = None
        self._info = DumpInfo(
            self.path,
            neighbors,
            self._variables,
            self._dimension,
            time,
        )
        return self._info

    @property
    def x_coordinates(self) -> np.ndarray:
        return np.asarray(self._reader.x)

    @property
    def y_coordinates(self) -> np.ndarray:
        return np.asarray(self._reader.y)

    @property
    def z_coordinates(self) -> np.ndarray:
        return np.asarray(self._reader.z)

    def coordinates(self, axis: int) -> np.ndarray:
        if axis not in (0, 1, 2):
            raise InvalidSelectionError(
                f"Coordinate axis must be 0, 1, or 2; got {axis}"
            )
        try:
            return np.asarray(getattr(self._reader, AXIS_NAMES[axis]))
        except AttributeError as exc:
            raise InvalidSelectionError(
                f"The dump does not provide {AXIS_NAMES[axis]} coordinates"
            ) from exc

    def coordinate_edges(self, axis: int) -> np.ndarray:
        if axis not in self._edge_cache:
            coordinates = self.coordinates(axis)
            self._edge_cache[axis] = np.stack(
                [coordinate_edges(block) for block in coordinates]
            )
        return self._edge_cache[axis]

    @staticmethod
    def plane_axes(slice_spec: SliceSpec | None) -> tuple[int, int, int]:
        spec = slice_spec or SliceSpec()
        horizontal, vertical, normal = SLICE_AXES[spec.plane]
        if spec.swap_axes:
            horizontal, vertical = vertical, horizontal
        return horizontal, vertical, normal

    def slice_bounds(self, plane: SlicePlane) -> tuple[float, float, float]:
        normal = SLICE_AXES[plane][2]
        edges = self.coordinate_edges(normal)
        low = float(np.nanmin(edges))
        high = float(np.nanmax(edges))
        differences = np.abs(np.diff(edges, axis=-1)).ravel()
        differences = differences[np.isfinite(differences) & (differences > 0)]
        step = float(differences.min()) if differences.size else max(high - low, 1.0)
        return low, high, step

    def variable_info(self, name: str) -> VariableInfo:
        try:
            return next(info for info in self._variables if info.name == name)
        except StopIteration as exc:
            raise UnknownVariableError(
                f"Variable '{name}' is absent from {self.path.name}"
            ) from exc

    def select_blocks(self, selection: FieldSelection) -> tuple[np.ndarray, ...]:
        info = self.variable_info(selection.variable)
        if len(selection.indices) != len(info.selectable_shape):
            raise InvalidSelectionError(
                f"{selection.variable} needs {len(info.selectable_shape)} selector index/indices; "
                f"received {len(selection.indices)}"
            )
        for axis, (index, size) in enumerate(
            zip(selection.indices, info.selectable_shape)
        ):
            if index < 0 or index >= size:
                raise InvalidSelectionError(
                    f"Selector {axis} for {selection.variable} is {index}; valid range is 0..{size - 1}"
                )
        if selection in self._block_cache:
            return self._block_cache[selection]
        try:
            field = self._field_source(selection.variable)
            if self._dimension is PlotDimension.THREE_D:
                spec = self._resolved_slice(selection.slice_spec)
                normal = SLICE_AXES[spec.plane][2]
                blocks = []
                for block, cell in self._slice_selection(spec):
                    plane = [slice(None)] * 3
                    plane[2 - normal] = cell
                    array = np.asarray(
                        field[(block,) + selection.indices + tuple(plane)]
                    )
                    if spec.swap_axes:
                        array = array.T
                    blocks.append(array)
                blocks = tuple(blocks)
            else:
                field = np.asarray(field)
                spatial = (slice(None),) * self._dimension.value
                blocks = tuple(
                    np.asarray(field[(block,) + selection.indices + spatial])
                    for block in range(field.shape[0])
                )
        except InvalidSelectionError:
            raise
        except Exception as exc:
            raise InvalidSelectionError(
                f"Could not select {selection.variable}: {exc}"
            ) from exc
        expected_dimension = min(self._dimension.value, 2)
        if not blocks or any(block.ndim != expected_dimension for block in blocks):
            raise InvalidSelectionError(
                f"Selected data for {selection.variable} is not {expected_dimension}-D"
            )
        if len(self._block_cache) >= BLOCK_CACHE_SIZE:
            self._block_cache.pop(next(iter(self._block_cache)))
        self._block_cache[selection] = blocks
        return blocks

    def plane_edges(
        self, selection: FieldSelection
    ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        if self._dimension is PlotDimension.ONE_D:
            raise InvalidSelectionError(
                "One-dimensional fields do not have plane edges"
            )
        if self._dimension is PlotDimension.THREE_D:
            spec = self._resolved_slice(selection.slice_spec)
            horizontal, vertical, _ = self.plane_axes(spec)
            horizontal_edges = self.coordinate_edges(horizontal)
            vertical_edges = self.coordinate_edges(vertical)
            return tuple(
                (horizontal_edges[block], vertical_edges[block])
                for block, _ in self._slice_selection(spec)
            )
        return tuple(zip(self.coordinate_edges(0), self.coordinate_edges(1)))

    def slice_data(self, selection: FieldSelection) -> tuple[SliceBlockData, ...]:
        if self._dimension is not PlotDimension.THREE_D:
            raise InvalidSelectionError(
                "3-D slice data requires a three-dimensional dump"
            )
        spec = self._resolved_slice(selection.slice_spec)
        horizontal, vertical, normal = self.plane_axes(spec)
        blocks = self.select_blocks(selection)
        edges = self.plane_edges(selection)
        return tuple(
            SliceBlockData(
                values,
                horizontal_edges,
                vertical_edges,
                horizontal,
                vertical,
                normal,
                float(spec.position),
            )
            for values, (horizontal_edges, vertical_edges) in zip(blocks, edges)
        )

    def axis_labels(self, selection: FieldSelection) -> tuple[str, str]:
        if self._dimension is PlotDimension.ONE_D:
            return "x", selection.variable
        horizontal, vertical, _ = self.plane_axes(selection.slice_spec)
        return AXIS_NAMES[horizontal], AXIS_NAMES[vertical]

    def _resolved_slice(self, slice_spec: SliceSpec | None) -> SliceSpec:
        spec = slice_spec or SliceSpec()
        if spec.position is not None:
            return spec
        low, high, _ = self.slice_bounds(spec.plane)
        return SliceSpec(spec.plane, 0.5 * (low + high), spec.swap_axes)

    def _slice_selection(self, slice_spec: SliceSpec) -> tuple[tuple[int, int], ...]:
        normal = SLICE_AXES[slice_spec.plane][2]
        position = float(slice_spec.position)
        edges = self.coordinate_edges(normal)
        inside = (edges[:, 0] <= position) & (position < edges[:, -1])
        if not inside.any():
            inside = (edges[:, 0] <= position) & (position <= edges[:, -1])
        selection = []
        for block in np.flatnonzero(inside):
            cell = int(np.searchsorted(edges[block], position, side="right")) - 1
            selection.append((int(block), min(max(cell, 0), edges.shape[1] - 2)))
        if not selection:
            raise InvalidSelectionError(
                f"The {AXIS_NAMES[normal]} = {position:.6g} slice does not cut the mesh"
            )
        return tuple(selection)

    def _field_source(self, variable: str):
        if self._dimension is PlotDimension.THREE_D and not getattr(
            self._reader, "IncludesGhost", 0
        ):
            node = self._reader.fid[variable]
            topology = getattr(node, "attrs", {}).get("TopologicalLocation", "Cell")
            if isinstance(topology, bytes):
                topology = topology.decode()
            if str(topology) == "Cell" and len(node.shape) >= 4:
                return node
        field = self._reader.Get(variable, flatten=False)
        if field is None:
            raise InvalidSelectionError(f"Could not read '{variable}'")
        return field

    def close(self) -> None:
        reader, self._reader = self._reader, None
        if reader is not None and hasattr(reader, "fid"):
            try:
                reader.fid.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
