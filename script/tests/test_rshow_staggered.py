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

"""Fields on cell faces, edges and nodes, stored the way Parthenon stores them."""

from itertools import product
from pathlib import Path
import unittest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from rshowlib import (
    DumpDataset,
    FieldSelection,
    LineoutDirection,
    LineoutSpec,
    LineoutView,
    PanelSettings,
    PanelSpec,
    PlotRequest,
    PlotStyle,
    Reflection,
    RenderMode,
    RshowRenderer,
    RshowViewer,
    SceneSlice,
    SlicePlane,
    SliceSpec,
    suggest_ranges,
)
from rshowlib.errors import InvalidSelectionError
from rshowlib.phdf_source import SLICE_AXES
from rshowlib.raster import rasterize_blocks
from test_rshow_viewer import ArrayNode, FileHandle

CELLS = 4
# Axes along which each element is offset onto the faces (Parthenon's F1..., E1..., NN).
ELEMENTS = {
    "Cell": [()],
    "Face": [(0,), (1,), (2,)],
    "Edge": [(1, 2), (0, 2), (0, 1)],
    "Node": [(0, 1, 2)],
}


def value(element, x, y, z):
    """The field as a function of position; linear, so averages are exact too."""
    return 1000.0 * element + 100.0 * z + 10.0 * y + x


class Reader:
    """Two blocks along x covering [0, 2] x [0, 1] x [0, 1], maybe with ghost zones."""

    NumBlocks = 2
    Time = 0.0
    NGhost = 2

    def __init__(self, dimension, ghosts=False):
        self.IncludesGhost = int(ghosts)
        self.fid = FileHandle()
        self._dimension = dimension
        for axis, name in enumerate("xyz"):
            faces = self.faces(axis, 1)
            setattr(self, name + "f", faces)
            setattr(self, name, 0.5 * (faces[:, :-1] + faces[:, 1:]))
        for location in ELEMENTS:
            self.store(location.lower(), location, 1)
            self.store("fine_" + location.lower(), location, 2)
        self.store("bnd_flux", "Face", 1)
        if ghosts:  # memory aligned with cells: the last face is not stored
            self.store("aligned", "Node", 1, aligned=True)
        self.fid["particles"] = ArrayNode(np.zeros((2, 3, 5)))
        self.fid["particles"].attrs = {"TopologicalLocation": "None"}
        self.Variables = list(self.fid)

    def faces(self, axis, refinement):
        start = np.array([[0.0], [1.0]]) if axis == 0 else np.zeros((2, 1))
        if axis >= self._dimension:
            return start + np.array([0.0, 1.0])
        cells, ghosts = CELLS * refinement, 2 * self.IncludesGhost
        return start + np.arange(-ghosts, cells + ghosts + 1) / cells

    def store(self, name, location, refinement, aligned=False):
        elements = ELEMENTS[location]
        active = range(self._dimension)
        padded = [1, 1, 1]
        for axis in active:
            offset = any(axis in element for element in elements) and not aligned
            padded[axis] = self.faces(axis, refinement).shape[1] - 1 + offset
        values = np.full((2, len(elements), 2, *padded[::-1]), np.nan)
        for index, element in enumerate(elements):
            points = []
            for axis in range(3):
                faces = self.faces(axis, refinement)
                where = 0.5 * (faces[:, :-1] + faces[:, 1:])
                if axis in active and axis in element:
                    where = faces[:, : padded[axis]]
                points.append(where)
            for block in range(2):
                x, y, z = (where[block] for where in points)
                data = value(index, x, y[:, None], z[:, None, None])
                nz, ny, nx = data.shape
                values[block, index, 0, :nz, :ny, :nx] = data
                values[block, index, 1, :nz, :ny, :nx] = -data
        if len(elements) == 1:
            values = values[:, 0]
        self.fid[name] = ArrayNode(values)
        self.fid[name].attrs = {"TopologicalLocation": location}


class StaggeredFieldTests(unittest.TestCase):
    def dataset(self, dimension, ghosts=False):
        dataset = DumpDataset(
            Path("run.out0.00000.phdf"), lambda _path: Reader(dimension, ghosts)
        )
        self.addCleanup(dataset.close)
        return dataset

    @staticmethod
    def selections(dataset, slice_spec=None):
        """Every element of every field, with its index and location."""
        for info in dataset.info.variables:
            directed = info.location in ("Face", "Edge")
            inactive = (0,) * (3 - dataset.info.dimension.value)
            for element in range(3 if directed else 1):
                indices = ((element,) if directed else ()) + (0,) + inactive
                yield info, element, FieldSelection(info.name, indices, slice_spec)

    def test_every_field_on_the_mesh_is_offered_with_its_location(self):
        found = {v.name: v.location for v in self.dataset(2).info.variables}
        self.assertEqual(found["face"], "Face")
        self.assertEqual(found["edge"], "Edge")
        self.assertEqual(found["node"], "Node")
        self.assertEqual(found["cell"], "Cell")
        self.assertNotIn("particles", found)

    def test_values_are_where_parthenon_put_them_in_two_dimensions(self):
        for ghosts in (False, True):
            dataset = self.dataset(2, ghosts)
            for info, element, selection in self.selections(dataset):
                with self.subTest(info.name, element=element, ghosts=ghosts):
                    xs = dataset.value_points(selection, 0)
                    ys = dataset.value_points(selection, 1)
                    blocks = dataset.select_blocks(selection)
                    for data, x, y in zip(blocks, xs, ys, strict=True):
                        expected = value(element, x, y[:, None], 0.5)
                        np.testing.assert_allclose(data, expected, atol=1e-12)

    def test_values_are_where_parthenon_put_them_on_slices(self):
        dataset = self.dataset(3)
        for plane, position, swap in product(SlicePlane, (0.3, 0.5), (False, True)):
            spec = SliceSpec(plane, position, swap)
            horizontal, vertical, normal = dataset.plane_axes(spec)
            for info, element, selection in self.selections(dataset, spec):
                with self.subTest(info.name, element=element, spec=spec):
                    edges = dataset.value_edges(selection, normal)
                    points = [
                        dataset.value_points(selection, axis) for axis in range(3)
                    ]
                    found = dataset.slice_data(selection)
                    cut = dataset._slice_selection(selection, spec)
                    for data, (block, layer) in zip(found, cut, strict=True):
                        where = [None] * 3
                        where[horizontal] = points[horizontal][block]
                        where[vertical] = points[vertical][block][:, None]
                        where[normal] = points[normal][block][layer]
                        np.testing.assert_allclose(
                            data.values, value(element, *where), atol=1e-12
                        )
                        # the nearest layer of values was chosen
                        self.assertLessEqual(edges[block][layer], position)
                        self.assertGreaterEqual(edges[block][layer + 1], position)

    def test_blocks_cover_the_domain_once(self):
        dataset = self.dataset(2)
        for info, _element, selection in self.selections(dataset):
            with self.subTest(info.name):
                limits = suggest_ranges(dataset, selection, False, 0.0).limits
                self.assertEqual((limits.x_min, limits.x_max), (0.0, 2.0))
                self.assertEqual((limits.y_min, limits.y_max), (0.0, 1.0))
                left, right = dataset.plane_edges(selection)
                self.assertEqual(left[0][-1], right[0][0])

    def test_lines_and_lineouts(self):
        dataset = self.dataset(1)
        for info, element, selection in self.selections(dataset):
            with self.subTest(info.name, element=element):
                xs = dataset.value_points(selection, 0)
                for data, x in zip(dataset.select_blocks(selection), xs, strict=True):
                    np.testing.assert_allclose(data, value(element, x, 0.5, 0.5))
        dataset = self.dataset(2)
        mirrored = Reflection(x_min=True, y_min=True)
        for direction, position in product(LineoutDirection, (0.3, 0.5)):
            view = LineoutView(dataset, LineoutSpec(direction, position), mirrored)
            for info, element, selection in self.selections(dataset):
                with self.subTest(info.name, element=element, direction=direction):
                    lines = view.select_blocks(selection)
                    points = view.value_points(selection)
                    edges = view.value_edges(selection)
                    self.assertEqual(edges.min(), -edges.max())
                    along_x = direction is LineoutDirection.X
                    for data, where in zip(lines, points, strict=True):
                        x, y = (abs(where), None) if along_x else (None, abs(where))
                        held = data - value(
                            element, *((x, 0) if along_x else (0, y)), 0.5
                        )
                        # what is left is the constant contribution of the held axis
                        np.testing.assert_allclose(held, held[0], atol=1e-10)
                        across = held[0] / (10.0 if along_x else 1.0)
                        self.assertLessEqual(abs(across - position), 0.1251)

    def test_fast_rendering_shows_every_value_at_its_place(self):
        dataset = self.dataset(2)
        for info, _element, selection in self.selections(dataset):
            with self.subTest(info.name):
                blocks = dataset.select_blocks(selection)
                edges = dataset.plane_edges(selection)
                image, (x0, x1, y0, y1) = rasterize_blocks(
                    blocks, edges, (0.0, 2.0), (0.0, 1.0), (900, 900)
                )
                rows, columns = image.shape
                # Compare the true value just inside every pixel's corners.
                for corner in (0.01, 0.99):
                    xs = x0 + (np.arange(columns) + corner) * (x1 - x0) / columns
                    ys = y0 + (np.arange(rows) + corner) * (y1 - y0) / rows
                    for data, (xe, ye) in zip(blocks, edges):
                        i = np.flatnonzero((xs > xe[0]) & (xs < xe[-1]))
                        j = np.flatnonzero((ys > ye[0]) & (ys < ye[-1]))
                        expected = data[
                            np.ix_(
                                np.searchsorted(ye, ys[j]) - 1,
                                np.searchsorted(xe, xs[i]) - 1,
                            )
                        ]
                        np.testing.assert_array_equal(image[np.ix_(j, i)], expected)

    def test_every_field_renders_in_every_mode(self):
        def render(dataset, selection, **options):
            figure = Figure(figsize=(6, 4))
            FigureCanvasAgg(figure)
            style = PlotStyle(fast_render=options.pop("fast", True))
            settings = options.pop("settings", PanelSettings(show_block_outlines=True))
            request = PlotRequest(
                selection,
                style=style,
                panels=(PanelSpec(selection, settings),),
                **options,
            )
            result = RshowRenderer().render(figure, dataset, request, (600, 400))
            figure.canvas.draw()
            self.assertEqual(result.panel_count, 1)

        for _info, _element, selection in self.selections(self.dataset(1)):
            render(self.dataset(1), selection)
        flat = self.dataset(2)
        for _info, _element, selection in self.selections(flat):
            render(flat, selection)
            render(flat, selection, fast=False)
            render(flat, selection, settings=PanelSettings(as_lineout=True))
        volume, spec = self.dataset(3), SliceSpec(SlicePlane.XZ, 0.4)
        scene = tuple(SceneSlice(SliceSpec(plane, 0.4)) for plane in SLICE_AXES)
        for _info, _element, selection in self.selections(volume, spec):
            render(volume, selection)
            render(
                volume,
                selection,
                render_mode=RenderMode.SCENE_3D,
                scene_slices=scene,
            )

    def test_a_size_that_fits_no_layout_is_explained(self):
        dataset = self.dataset(2)
        shape = (2, 1, 1, CELLS + 3, CELLS + 3)
        node = dataset._reader.fid["cell"] = ArrayNode(np.zeros(shape))
        node.attrs = {"TopologicalLocation": "Cell"}
        dataset._by_name["cell"] = dataset._make_variable_info("cell")
        with self.assertRaisesRegex(InvalidSelectionError, "does not match blocks"):
            dataset.select_blocks(FieldSelection("cell", (0, 0)))

    def test_a_cell_centered_field_is_shown_first(self):
        viewer = RshowViewer(lambda _path: Reader(2), lambda _path: 0.0)
        self.addCleanup(viewer.close)
        self.assertEqual(self.dataset(2).info.variables[0].name, "bnd_flux")
        viewer.open(Path("run.out0.00000.phdf"))
        self.assertEqual(viewer.primary_selection.variable, "cell")


if __name__ == "__main__":
    unittest.main()
