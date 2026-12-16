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

"""Opening different kinds of dumps in one session must leave a consistent viewer."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from rshowlib import PlotDimension, RshowViewer
from rshowlib.errors import InvalidSelectionError, UnknownVariableError
from rshowlib.phdf_source import plottable_variables


class Node:
    def __init__(self, shape, location="Cell"):
        self.shape = shape
        self.attrs = {"TopologicalLocation": location}


class FileHandle(dict):
    def close(self):
        pass


class FakeReader:
    """A tiny 1-D or 2-D dump; the dimension and variables follow the file name."""

    NumBlocks = 1
    Time = 0.0

    def __init__(self, path):
        stem = Path(path).name
        self.two_d = stem.startswith("two")
        names = ["rho", "extra"] if "extra" in stem else ["rho"]
        self.x = np.array([[0.5, 1.5]])
        self.y = np.array([[0.5, 1.5]]) if self.two_d else np.array([[0.0]])
        self.Variables = names
        shape = (1, 1, 2, 2) if self.two_d else (1, 1, 2)
        self.fid = FileHandle({name: Node(shape) for name in names})
        if "node" in stem:
            self.Variables = names + ["nodal"]
            self.fid["nodal"] = Node((1, 1, 3, 3) if self.two_d else (1, 1, 3), "Node")

    def Get(self, name, flatten=False):
        return np.ones(self.fid[name].shape)


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()

    def dump(self, name):
        path = self.root / name
        path.touch()
        return path

    def viewer(self):
        viewer = RshowViewer(FakeReader, time_reader=lambda _path: 0.0)
        self.addCleanup(viewer.close)
        return viewer

    def test_comparison_is_dropped_when_a_different_dimension_is_opened(self):
        viewer = self.viewer()
        viewer.open(self.dump("one.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.open_comparison(self.dump("one.out2.00000.phdf"))
        self.assertTrue(viewer.comparison_active)
        info = viewer.open(self.dump("two.out1.00000.phdf"))  # must not raise
        self.assertIs(info.dimension, PlotDimension.TWO_D)
        self.assertFalse(viewer.comparison_active)
        self.assertIsNone(viewer.comparison_info)
        (notice,) = viewer.consume_notices()
        self.assertIn("Run B was closed", notice)
        self.assertEqual(viewer.consume_notices(), [])

    def test_comparison_is_kept_when_it_still_matches(self):
        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.open_comparison(self.dump("two.out2.00000.phdf"))
        viewer.open(self.dump("two.out1.00001.phdf"))
        self.assertTrue(viewer.comparison_active)
        self.assertEqual(viewer.consume_notices(), [])

    def test_run_b_must_contain_the_plotted_variables(self):
        viewer = self.viewer()
        viewer.open(self.dump("two_extra.out1.00000.phdf"))
        viewer.select_primary("extra", (0,))
        with self.assertRaises(Exception) as caught:
            viewer.open_comparison(self.dump("two.out2.00000.phdf"))
        self.assertIn("extra", str(caught.exception))
        self.assertIsNone(viewer.comparison_info)  # run B was not half-installed
        viewer.select_primary("rho", (0,))
        viewer.open_comparison(self.dump("two.out2.00000.phdf"))
        with self.assertRaises((InvalidSelectionError, UnknownVariableError)):
            viewer.select_primary("extra", (0,))
        self.assertEqual(viewer.primary_selection.variable, "rho")

    def test_every_dimension_sequence_leaves_a_consistent_viewer(self):
        viewer = self.viewer()
        names = [
            "one.out1.00000.phdf",
            "two.out1.00000.phdf",
            "one.out1.00000.phdf",
            "two_extra.out1.00000.phdf",
            "one.out1.00000.phdf",
        ]
        for name in names:
            info = viewer.open(self.dump(name))
            self.assertEqual(viewer.dump_info.path, info.path)
            self.assertIsNotNone(viewer.primary_selection)
            self.assertEqual(
                viewer.lineout_state is not None, info.dimension is PlotDimension.TWO_D
            )
            self.assertIsNone(viewer.slice_state)
            request = viewer.plot_request()
            self.assertEqual(request.render_mode.value, "slice_2d")

    def test_lineout_mode_does_not_survive_a_non_2d_dump(self):
        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.set_render_mode("lineout_1d")
        self.assertTrue(viewer.lineout_active)
        viewer.open(self.dump("one.out1.00000.phdf"))
        self.assertFalse(viewer.lineout_active)
        self.assertEqual(viewer.plot_request().render_mode.value, "slice_2d")
        self.assertIsNone(viewer.plot_request().lineout)

    def test_one_dimensional_comparison_overlays_run_b_on_the_same_axis(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import FieldSelection, RshowRenderer

        viewer = self.viewer()
        viewer.open(self.dump("one_extra.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.set_additional_panels([FieldSelection("extra", (0,))])
        viewer.open_comparison(self.dump("one_extra.out2.00000.phdf"))
        figure = Figure(figsize=(8, 5))
        FigureCanvasAgg(figure)
        result = viewer.render(RshowRenderer(), figure, (800, 500))
        self.assertEqual(result.panel_count, 2)  # one per variable, not per run
        self.assertEqual(len(figure.axes), 2)
        for axis in figure.axes:
            self.assertEqual(len(axis.lines), 2)  # run A and run B
        self.assertEqual(len(figure.axes[0].get_legend().get_texts()), 2)
        self.assertIsNone(figure.axes[1].get_legend())

    def test_two_dimensional_comparison_still_uses_a_panel_per_run(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import RshowRenderer

        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.open_comparison(self.dump("two.out2.00000.phdf"))
        figure = Figure(figsize=(8, 5))
        FigureCanvasAgg(figure)
        result = viewer.render(RshowRenderer(), figure, (800, 500))
        self.assertEqual(result.panel_count, 2)

    def test_lineout_comparison_is_overlaid_like_one_dimensional_data(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import RshowRenderer

        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.open_comparison(self.dump("two.out2.00000.phdf"))
        viewer.set_render_mode("lineout_1d")
        figure = Figure(figsize=(8, 5))
        FigureCanvasAgg(figure)
        result = viewer.render(RshowRenderer(), figure, (800, 500))
        self.assertEqual(result.panel_count, 1)
        self.assertEqual(len(figure.axes[0].lines), 2)

    def test_non_cell_centered_fields_are_not_plottable(self):
        reader = FakeReader(self.root / "two_node.out1.00000.phdf")
        self.assertEqual(plottable_variables(reader), ("rho",))
        reader = FakeReader(self.root / "one_node.out1.00000.phdf")
        self.assertEqual(plottable_variables(reader), ("rho",))


if __name__ == "__main__":
    unittest.main()
