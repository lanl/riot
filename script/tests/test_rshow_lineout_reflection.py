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

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from rshowlib import (
    AxisLimits,
    FieldSelection,
    LineoutDirection,
    LineoutSpec,
    LineoutView,
    PanelSettings,
    PanelSpec,
    PlotDimension,
    Reflection,
    RshowViewer,
    reflect_blocks,
    reflected_extent,
)
from rshowlib.errors import InvalidSelectionError
from rshowlib.models import DumpInfo, VariableInfo


class Fake2D:
    """Two side-by-side 2x2-cell blocks covering x in [0, 4], y in [0, 2]."""

    path = Path("fake.out1.00000.phdf")

    def __init__(self):
        self.info = DumpInfo(
            self.path,
            (self.path,),
            (VariableInfo("f", (2, 2, 2), ()),),
            PlotDimension.TWO_D,
            0.5,
        )
        self._x = np.array([[0.5, 1.5], [2.5, 3.5]])
        self._y = np.array([[0.5, 1.5], [0.5, 1.5]])

    def coordinates(self, axis):
        return self._x if axis == 0 else self._y

    def coordinate_edges(self, axis):
        if axis == 0:
            return np.array([[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]])
        return np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])

    def value_points(self, _selection, axis):
        return self.coordinates(axis)

    def value_edges(self, _selection, axis):
        return self.coordinate_edges(axis)

    def variable_info(self, name):
        return self.info.variables[0]

    def select_blocks(self, selection):
        # value = 10 * x + y at cell centers, arrays are (ny, nx)
        return tuple(10.0 * self._x[b][None, :] + self._y[b][:, None] for b in range(2))

    def plane_edges(self, selection):
        return tuple(zip(self.coordinate_edges(0), self.coordinate_edges(1)))


SELECTION = FieldSelection("f")


class LineoutViewTests(unittest.TestCase):
    def test_lineout_along_x_collects_the_row_through_each_block(self):
        view = LineoutView(Fake2D(), LineoutSpec(LineoutDirection.X, 0.7))
        lines = view.select_blocks(SELECTION)
        np.testing.assert_allclose(
            view.value_points(SELECTION), [[0.5, 1.5], [2.5, 3.5]]
        )
        np.testing.assert_allclose(lines[0], [5.5, 15.5])  # y = 0.5
        np.testing.assert_allclose(lines[1], [25.5, 35.5])
        self.assertIs(view.info.dimension, PlotDimension.ONE_D)
        self.assertEqual(view.axis_label, "x")
        self.assertIn("y = 0.7", view.title_suffix)

    def test_lineout_along_y_selects_the_block_containing_the_position(self):
        view = LineoutView(Fake2D(), LineoutSpec(LineoutDirection.Y, 2.5))
        (line,) = view.select_blocks(SELECTION)
        np.testing.assert_allclose(view.value_points(SELECTION), [[0.5, 1.5]])
        np.testing.assert_allclose(line, [25.5, 26.5])
        self.assertEqual(view.axis_label, "y")

    def test_default_position_is_the_domain_center_and_is_clamped(self):
        center = LineoutView(Fake2D(), LineoutSpec(LineoutDirection.X))
        self.assertEqual(center.spec.position, 1.0)
        clamped = LineoutView(Fake2D(), LineoutSpec(LineoutDirection.X, 99.0))
        self.assertEqual(clamped.spec.position, 2.0)
        clamped.select_blocks(SELECTION)  # the domain edge still cuts the mesh

    def test_boundary_position_picks_one_cell_without_duplicates(self):
        # x = 2 is the shared edge of the two blocks: only the right block owns it
        view = LineoutView(Fake2D(), LineoutSpec(LineoutDirection.Y, 2.0))
        self.assertEqual(len(view.select_blocks(SELECTION)), 1)
        np.testing.assert_allclose(view.value_points(SELECTION), [[0.5, 1.5]])

    def test_lineouts_require_a_two_dimensional_dump(self):
        one_d = SimpleNamespace(info=SimpleNamespace(dimension=PlotDimension.ONE_D))
        with self.assertRaises(InvalidSelectionError):
            LineoutView(one_d, LineoutSpec())

    def test_reflection_mirrors_the_line_across_the_boundary(self):
        view = LineoutView(
            Fake2D(),
            LineoutSpec(LineoutDirection.X, 0.7),
            Reflection(x_min=True),
        )
        lines = view.select_blocks(SELECTION)
        self.assertEqual(len(lines), 4)
        np.testing.assert_allclose(view.value_points(SELECTION)[2], [-1.5, -0.5])
        np.testing.assert_allclose(lines[2], lines[0][::-1])
        # a y-reflection does not affect a lineout along x
        unchanged = LineoutView(
            Fake2D(), LineoutSpec(LineoutDirection.X, 0.7), Reflection(y_min=True)
        )
        self.assertEqual(len(unchanged.select_blocks(SELECTION)), 2)


class ReflectBlocksTests(unittest.TestCase):
    def setUp(self):
        self.blocks = (np.array([[1.0, 2.0], [3.0, 4.0]]),)
        self.edges = ((np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])),)

    def test_no_reflection_returns_the_inputs(self):
        blocks, edges = reflect_blocks(self.blocks, self.edges, Reflection())
        self.assertEqual(len(blocks), 1)

    def test_x_min_reflection_mirrors_data_and_coordinates(self):
        blocks, edges = reflect_blocks(self.blocks, self.edges, Reflection(x_min=True))
        self.assertEqual(len(blocks), 2)
        np.testing.assert_allclose(edges[1][0], [-2.0, -1.0, 0.0])
        np.testing.assert_allclose(edges[1][1], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(blocks[1], [[2.0, 1.0], [4.0, 3.0]])

    def test_corner_reflection_fills_the_diagonal_quadrant(self):
        blocks, edges = reflect_blocks(
            self.blocks, self.edges, Reflection(x_min=True, y_min=True)
        )
        self.assertEqual(len(blocks), 4)
        np.testing.assert_allclose(edges[3][0], [-2.0, -1.0, 0.0])
        np.testing.assert_allclose(edges[3][1], [-2.0, -1.0, 0.0])
        np.testing.assert_allclose(blocks[3], [[4.0, 3.0], [2.0, 1.0]])

    def test_max_boundary_and_extent(self):
        _blocks, edges = reflect_blocks(self.blocks, self.edges, Reflection(y_max=True))
        np.testing.assert_allclose(edges[1][1], [2.0, 3.0, 4.0])
        self.assertEqual(
            reflected_extent((0.0, 2.0, 0.0, 2.0), Reflection(x_min=True, y_max=True)),
            (-2.0, 2.0, 0.0, 4.0),
        )


class ViewerLineoutTests(unittest.TestCase):
    def make_viewer(self):
        viewer = RshowViewer(lambda _path: None)
        viewer.session._dataset = Fake2D()
        viewer.session._dataset.close = lambda: None
        viewer._primary = SELECTION
        return viewer

    def use(self, viewer, **settings):
        viewer.set_panels([PanelSpec(SELECTION, PanelSettings(**settings))])

    def test_state_clamps_to_the_domain(self):
        viewer = self.make_viewer()
        state = viewer.lineout_state_for(LineoutSpec())
        self.assertEqual((state.minimum, state.maximum, state.step), (0.0, 2.0, 1.0))
        self.assertEqual(state.spec.position, 1.0)
        along_y = LineoutSpec(LineoutDirection.Y, 99.0)
        self.assertEqual(viewer.lineout_state_for(along_y).spec.position, 4.0)

    def test_suggested_ranges_describe_the_line_or_the_reflected_image(self):
        viewer = self.make_viewer()
        mirrored = Reflection(x_min=True)
        self.use(viewer, reflection=mirrored)
        limits = viewer.suggested_ranges().limits
        self.assertEqual((limits.x_min, limits.x_max), (-4.0, 4.0))
        self.use(
            viewer,
            reflection=mirrored,
            as_lineout=True,
            lineout=LineoutSpec(position=0.7),
        )
        limits = viewer.suggested_ranges().limits
        self.assertEqual((limits.x_min, limits.x_max), (-4.0, 4.0))
        self.assertLess(limits.y_min, 5.5)  # y limits are the plotted values now
        self.assertGreater(limits.y_max, 35.5)

    def test_lineouts_exist_only_for_two_dimensional_dumps(self):
        viewer = self.make_viewer()
        viewer.session._dataset.info = DumpInfo(
            Fake2D.path, (), (VariableInfo("f", (2, 2), ()),), PlotDimension.ONE_D, 0.0
        )
        self.assertIsNone(viewer.lineout_state_for(LineoutSpec()))

    def test_locking_the_scale_holds_the_y_range_of_lines_and_typed_limits(self):
        viewer = self.make_viewer()
        self.use(viewer, as_lineout=True)
        viewer.set_value_scale_locked(True)
        first = viewer.suggested_ranges().limits

        class Brighter(Fake2D):
            def select_blocks(self, selection):
                return tuple(10.0 * b for b in super().select_blocks(selection))

        viewer.session._dataset = Brighter()
        viewer.session._dataset.close = lambda: None
        limits = viewer.suggested_ranges().limits
        self.assertEqual((limits.y_min, limits.y_max), (first.y_min, first.y_max))
        # limits typed while locked become the locked ones; blank ones stay
        self.use(viewer, as_lineout=True, limits=AxisLimits(y_max=77.0))
        viewer.lock_range(0)
        limits = viewer.suggested_ranges().limits
        self.assertEqual((limits.y_min, limits.y_max), (first.y_min, 77.0))


if __name__ == "__main__":
    unittest.main()
