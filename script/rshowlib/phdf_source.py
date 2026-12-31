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

"""PHDF discovery and field selection without GUI dependencies."""

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import time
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
from .chunks import read_cells
from .ranges import block_edges, edge_bounds, locate_cells

SLICE_AXES = {
    SlicePlane.XY: (0, 1, 2),
    SlicePlane.XZ: (0, 2, 1),
    SlicePlane.YZ: (1, 2, 0),
}
AXIS_NAMES = ("x", "y", "z")
# The axes along which each element of a field is offset from the cell centers onto the
# cell faces. Face and edge fields store one element per direction.
STAGGERED_AXES = {
    "Cell": ((),),
    "Face": ((0,), (1,), (2,)),
    "Edge": ((1, 2), (0, 2), (0, 1)),
    "Node": ((0, 1, 2),),
}
# Selected fields kept per open dump, so redrawing never goes back to disk.
BLOCK_CACHE_BYTES = 512 * 1024 * 1024
# How long a dump's list of neighboring dumps is trusted before the directory is
# checked again. Every redraw asks for it many times, and each check is a round trip
# to the file server on a network filesystem.
NEIGHBOR_REFRESH_SECONDS = 1.0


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


def _frame_order(path: Path):
    """Sort key putting numbered frames in numeric order, then ``final`` and ``now``.

    Frame numbers are zero-padded to five digits, so past 99999 plain name order
    would interleave them.
    """
    frame = path.stem.rpartition(".")[2]
    return (0, int(frame), path.name) if frame.isdigit() else (1, 0, path.name)


def neighboring_dumps(path: Path) -> tuple[Path, ...]:
    """Discover the ordered PHDF frames belonging to the same output series.

    Listing a directory is the expensive part, and playback asks for it once per
    frame (and many times per frame through ``DumpDataset.info``). The result is
    therefore cached per (directory, series) and revalidated with a single
    ``stat`` of the directory, whose modification time changes whenever a frame
    is added or removed, so live output series are still picked up.
    """
    return _series_of(Path(path).expanduser().resolve())


def _series_of(resolved: Path) -> tuple[Path, ...]:
    """:func:`neighboring_dumps` for a path that is already resolved."""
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
    result = tuple(sorted(candidates, key=_frame_order))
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


def field_location(node) -> str:
    """Where the values of a stored field live: ``Cell``, ``Face``, ``Edge``, ..."""
    location = getattr(node, "attrs", {}).get("TopologicalLocation", "Cell")
    return location.decode() if isinstance(location, bytes) else str(location)


def plottable_variables(reader: PhdfReader) -> tuple[str, ...]:
    """Names of the fields that live on the mesh."""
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
            elements = len(STAGGERED_AXES.get(field_location(node), ()))
            if not elements or (elements > 1 and shape[1] != elements):
                continue  # not tied to the mesh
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
            self._by_name = {info.name: info for info in self._variables}
            self._block_cache = OrderedDict()
            self._block_cache_bytes = 0
            self._edge_cache = {}
            self._bounds_cache = {}
            self._info = None
            self._info_checked = 0.0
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
        return VariableInfo(
            name,
            shape,
            shape[1 : 1 + max(selectable_count, 0)],
            field_location(self._reader.fid[name]),
        )

    @property
    def info(self) -> DumpInfo:
        now = time.monotonic()
        if (
            self._info is not None
            and now - self._info_checked < NEIGHBOR_REFRESH_SECONDS
        ):
            return self._info
        self._info_checked = now
        neighbors = _series_of(self.path)
        if self._info is None or self._info.neighboring_dumps != neighbors:
            self._info = DumpInfo(
                self.path, neighbors, self._variables, self._dimension, self._time()
            )
        return self._info

    def _time(self) -> float | None:
        try:
            return float(self._reader.Time)
        except (AttributeError, TypeError, ValueError):
            return None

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
        """Cell faces of every block along ``axis``, shape ``(blocks, cells + 1)``.

        The faces stored in the dump are used when the reader provides them. Only
        they are right on curvilinear meshes, where the cell coordinates are volume
        centroids and the midpoints between them are not the faces.
        """
        if axis not in self._edge_cache:
            centers = self.coordinates(axis)
            faces = getattr(self._reader, AXIS_NAMES[axis] + "f", None)
            if faces is not None:
                faces = np.asarray(faces, dtype=float)
                if faces.shape != (centers.shape[0], centers.shape[-1] + 1):
                    faces = None
            self._edge_cache[axis] = block_edges(centers) if faces is None else faces
        return self._edge_cache[axis]

    def _layout(self, selection: FieldSelection, axis: int) -> tuple[bool, bool]:
        """``(staggered, fine)``: how the selected values are arranged along ``axis``.

        Staggered values sit on the cell faces. Fine fields have cells half the size of
        the mesh's.
        """
        if axis >= self._dimension.value:
            return False, False
        info = self.variable_info(selection.variable)
        elements = STAGGERED_AXES[info.location]
        staggered = axis in elements[selection.indices[0] if len(elements) > 1 else 0]
        stored, cells = info.shape[-1 - axis], self.coordinates(axis).shape[-1]
        # Every element is stored with the size of the largest one, except that fields
        # aligned with cells in memory lack the last face of the ghost zones.
        extra = 0 if info.location == "Cell" else 1
        for fine, count in ((False, cells), (True, 2 * (cells - self._ghosts()))):
            if count <= stored <= count + extra:
                return staggered, fine
        raise InvalidSelectionError(
            f"{info.name} has {stored} values along {AXIS_NAMES[axis]}, which does not "
            f"match blocks of {cells} cells"
        )

    def _ghosts(self) -> int:
        """Ghost cells stored on either side of a block."""
        if not getattr(self._reader, "IncludesGhost", 0):
            return 0
        return int(self._reader.NGhost)

    def _cell_faces(self, axis: int, fine: bool) -> np.ndarray:
        """:meth:`coordinate_edges`, also for the cells of fine fields."""
        faces = self.coordinate_edges(axis)
        if not fine:
            return faces
        if (axis, "fine") not in self._edge_cache:
            halved = np.empty((faces.shape[0], 2 * faces.shape[1] - 1))
            halved[:, ::2] = faces
            halved[:, 1::2] = 0.5 * (faces[:, :-1] + faces[:, 1:])
            # There are as many ghost cells as on the mesh, but they are half as wide.
            ghosts = self._ghosts()
            self._edge_cache[axis, "fine"] = halved[
                :, ghosts : halved.shape[1] - ghosts
            ]
        return self._edge_cache[axis, "fine"]

    def value_points(self, selection: FieldSelection, axis: int) -> np.ndarray:
        """Where every block's selected values are along ``axis``."""
        staggered, fine = self._layout(selection, axis)
        if not staggered and not fine:
            return self.coordinates(axis)
        faces = self._cell_faces(axis, fine)
        if not staggered:
            return 0.5 * (faces[:, :-1] + faces[:, 1:])
        return faces[:, : self.value_edges(selection, axis).shape[1] - 1]

    def value_edges(self, selection: FieldSelection, axis: int) -> np.ndarray:
        """Bounds of the interval along ``axis`` that each selected value stands for.

        For cell-centered values these are the cell faces. A value on a face stands for
        the space up to the middle of the cells beside it, within its own block, so
        that blocks cover the mesh without gaps or overlaps.
        """
        staggered, fine = self._layout(selection, axis)
        faces = self._cell_faces(axis, fine)
        if not staggered:
            return faces
        stored = self.variable_info(selection.variable).shape[-1 - axis]
        key = (axis, fine, stored)
        if key not in self._edge_cache:
            middles = 0.5 * (faces[:, :-1] + faces[:, 1:])
            edges = np.hstack((faces[:, :1], middles, faces[:, -1:]))
            self._edge_cache[key] = edges[:, : stored + 1]
        return self._edge_cache[key]

    def _trimmed(self, selection: FieldSelection, axes) -> tuple[slice, ...]:
        """The part of the stored array along ``axes`` that holds selected values.

        What is stored beyond the size of a face or edge element is meaningless.
        """
        return tuple(
            slice(self.value_edges(selection, axis).shape[1] - 1) for axis in axes
        )

    @staticmethod
    def plane_axes(slice_spec: SliceSpec | None) -> tuple[int, int, int]:
        spec = slice_spec or SliceSpec()
        horizontal, vertical, normal = SLICE_AXES[spec.plane]
        if spec.swap_axes:
            horizontal, vertical = vertical, horizontal
        return horizontal, vertical, normal

    def slice_bounds(self, plane: SlicePlane) -> tuple[float, float, float]:
        axis = SLICE_AXES[plane][2]
        if axis not in self._bounds_cache:
            self._bounds_cache[axis] = edge_bounds(self.coordinate_edges(axis))
        return self._bounds_cache[axis]

    def variable_info(self, name: str) -> VariableInfo:
        try:
            return self._by_name[name]
        except KeyError as exc:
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
            self._block_cache.move_to_end(selection)
            return self._block_cache[selection]
        try:
            field = self._field_source(selection.variable)
            if self._dimension is PlotDimension.THREE_D:
                spec = self._resolved_slice(selection.slice_spec)
                normal = SLICE_AXES[spec.plane][2]
                axes = [axis for axis in (2, 1, 0) if axis != normal]
                cuts = []
                for block, cell in self._slice_selection(selection, spec):
                    plane = [slice(None)] * 3
                    plane[2 - normal] = cell
                    cuts.append((block, tuple(plane)))
            else:
                axes = range(self._dimension.value - 1, -1, -1)
                spatial = (slice(None),) * self._dimension.value
                cuts = [(block, spatial) for block in range(info.shape[0])]
            trimmed = self._trimmed(selection, axes)
            blocks = tuple(
                block[trimmed] for block in read_cells(field, cuts, selection.indices)
            )
            if self._dimension is PlotDimension.THREE_D and spec.swap_axes:
                blocks = tuple(block.T for block in blocks)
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
        self._block_cache[selection] = blocks
        self._block_cache_bytes += sum(block.nbytes for block in blocks)
        while (
            self._block_cache_bytes > BLOCK_CACHE_BYTES and len(self._block_cache) > 1
        ):
            _selection, dropped = self._block_cache.popitem(last=False)
            self._block_cache_bytes -= sum(block.nbytes for block in dropped)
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
            horizontal_edges = self.value_edges(selection, horizontal)
            vertical_edges = self.value_edges(selection, vertical)
            return tuple(
                (horizontal_edges[block], vertical_edges[block])
                for block, _ in self._slice_selection(selection, spec)
            )
        return tuple(
            zip(self.value_edges(selection, 0), self.value_edges(selection, 1))
        )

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

    def _slice_selection(
        self, selection: FieldSelection, slice_spec: SliceSpec
    ) -> tuple[tuple[int, int], ...]:
        """The blocks cut by a slice, with the layer of values nearest to it in each."""
        normal = SLICE_AXES[slice_spec.plane][2]
        position = float(slice_spec.position)
        found = locate_cells(self.value_edges(selection, normal), position)
        if not found:
            raise InvalidSelectionError(
                f"The {AXIS_NAMES[normal]} = {position:.6g} slice does not cut the mesh"
            )
        return found

    def _field_source(self, variable: str):
        """The stored field when it can be indexed directly, else its full array."""
        node = self._reader.fid[variable]
        # Reading the file directly loads only the selected component. It also gives
        # face, edge and node values as they are, where ``Get`` averages them to cells.
        if hasattr(node, "__getitem__") and (
            getattr(self._reader, "OutputFormatVersion", 3) >= 3
        ):
            return node
        field = self._reader.Get(variable, flatten=False)
        if field is None:
            raise InvalidSelectionError(f"Could not read '{variable}'")
        return np.asarray(field)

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
