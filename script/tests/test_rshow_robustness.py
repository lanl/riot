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

from rshowlib import LineoutSpec, PanelSettings, PlotDimension, RshowViewer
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
        viewer.add_dataset(self.dump("one.out2.00000.phdf"))
        self.assertEqual(len(viewer.datasets), 2)
        info = viewer.open(self.dump("two.out1.00000.phdf"))  # must not raise
        self.assertIs(info.dimension, PlotDimension.TWO_D)
        self.assertEqual(len(viewer.datasets), 1)
        (notice,) = viewer.consume_notices()
        self.assertIn("one.out2 was closed", notice)
        self.assertEqual(viewer.consume_notices(), [])

    def test_comparison_is_kept_when_it_still_matches(self):
        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.add_dataset(self.dump("two.out2.00000.phdf"))
        viewer.open(self.dump("two.out1.00001.phdf"))
        self.assertEqual(len(viewer.datasets), 2)
        self.assertEqual(viewer.consume_notices(), [])

    def test_run_b_must_contain_the_plotted_variables(self):
        viewer = self.viewer()
        viewer.open(self.dump("two_extra.out1.00000.phdf"))
        viewer.select_primary("extra", (0,))
        with self.assertRaises(Exception) as caught:
            viewer.add_dataset(self.dump("two.out2.00000.phdf"))
        self.assertIn("extra", str(caught.exception))
        self.assertEqual(
            len(viewer.datasets), 1
        )  # the new dataset was not half-installed
        viewer.select_primary("rho", (0,))
        viewer.add_dataset(self.dump("two.out2.00000.phdf"))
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
                viewer.lineout_state_for(LineoutSpec()) is not None,
                info.dimension is PlotDimension.TWO_D,
            )
            self.assertIsNone(viewer.slice_state)
            request = viewer.plot_request()
            self.assertEqual(request.render_mode.value, "slice_2d")

    def test_lineout_setting_is_harmless_for_other_dimensions(self):
        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.set_panel_settings(0, PanelSettings(as_lineout=True))
        two_d = viewer.suggested_ranges().limits
        viewer.open(self.dump("one.out1.00000.phdf"))
        self.assertEqual(viewer.plot_request().panels[0].settings.as_lineout, True)
        one_d = viewer.suggested_ranges().limits  # an ordinary line plot
        self.assertEqual((one_d.x_min, one_d.x_max), (two_d.x_min, two_d.x_max))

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
        viewer.add_dataset(self.dump("one_extra.out2.00000.phdf"))
        figure = Figure(figsize=(8, 5))
        FigureCanvasAgg(figure)
        result = viewer.render(RshowRenderer(), figure, (800, 500))
        self.assertEqual(result.panel_count, 2)  # one per variable, not per run
        self.assertEqual(len(figure.axes), 2)
        for axis in figure.axes:
            self.assertEqual(len(axis.lines), 2)  # run A and run B
        self.assertEqual(len(figure.axes[0].get_legend().get_texts()), 2)
        self.assertIsNone(figure.axes[1].get_legend())

    def test_comparison_panels_follow_the_panel_layout_selection(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import FieldSelection, PanelLayout, PlotStyle, RshowRenderer

        viewer = self.viewer()
        viewer.open(self.dump("two_extra.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.add_dataset(self.dump("two_extra.out2.00000.phdf"))
        viewer.set_additional_panels([FieldSelection("extra", (0,))])

        def geometry(layout, panels, size=(10, 5)):
            viewer.set_additional_panels(
                [FieldSelection("extra", (0,))] if panels == 2 else []
            )
            viewer.configure(style=PlotStyle(panel_layout=layout))
            figure = Figure(figsize=size)
            FigureCanvasAgg(figure)
            result = viewer.render(
                RshowRenderer(), figure, (size[0] * 100, size[1] * 100)
            )
            titles = [axis.get_title() for axis in figure.axes]
            grid = figure.axes[0].get_subplotspec().get_gridspec().get_geometry()
            return result.panel_count, grid, titles

        # one A/B pair: side by side by default, in a row, or stacked
        self.assertEqual(geometry(PanelLayout.AUTO, 1)[:2], (2, (1, 2)))
        self.assertEqual(geometry(PanelLayout.AUTO, 1, (4, 8))[:2], (2, (2, 1)))
        self.assertEqual(geometry(PanelLayout.HORIZONTAL, 1)[:2], (2, (1, 2)))
        self.assertEqual(geometry(PanelLayout.VERTICAL, 1)[:2], (2, (2, 1)))
        # two variables: a pair per row by default, otherwise one row or one column
        self.assertEqual(geometry(PanelLayout.AUTO, 2)[:2], (4, (2, 2)))
        self.assertEqual(geometry(PanelLayout.HORIZONTAL, 2)[:2], (4, (1, 4)))
        count, grid, titles = geometry(PanelLayout.VERTICAL, 2)
        self.assertEqual((count, grid), (4, (4, 1)))
        self.assertTrue(all(title.startswith("two_extra.out") for title in titles))
        # in the paired layout only the top row carries the run headers
        _count, _grid, titles = geometry(PanelLayout.AUTO, 2)
        self.assertEqual([bool(title) for title in titles], [True, True, False, False])

    def test_text_of_different_panels_never_overlaps_and_panels_keep_their_size(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import FieldSelection, PanelLayout, PlotStyle, RshowRenderer
        from rshowlib.layout import owner_texts

        long_name = "a_rather_long_simulation_name_that_makes_titles_wide"
        viewer = self.viewer()
        viewer.open(self.dump(f"two_extra.{long_name}.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.add_dataset(self.dump(f"two_extra.{long_name}.00001.phdf"))
        viewer.set_additional_panels([FieldSelection("extra", (0,))])

        def render(fit):
            viewer.configure(
                style=PlotStyle(panel_layout=PanelLayout.HORIZONTAL, font_scale=1.5)
            )
            renderer = RshowRenderer()
            if not fit:
                renderer._layout._fit_text = lambda *args, **kwargs: None
            figure = Figure(figsize=(5, 2.6))
            FigureCanvasAgg(figure)
            viewer.render(renderer, figure, (500, 260))
            return figure

        def overlaps(figure):
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            boxes = []
            for index, axis in enumerate(figure.axes):
                for texts in owner_texts(axis).values():
                    for text in texts:
                        extent = text.get_window_extent(renderer)
                        if extent.width > 0:
                            boxes.append((index, extent))
            found = 0
            for owner, extent in boxes:
                # text must stay on the canvas and off every other panel's plot
                if (
                    extent.x0 < -1
                    or extent.y0 < -1
                    or extent.x1 > figure.bbox.width + 1
                    or extent.y1 > figure.bbox.height + 1
                ):
                    found += 1
                for other, axis in enumerate(figure.axes):
                    area = axis.get_window_extent(renderer)
                    if other != owner and (
                        min(extent.x1, area.x1) - max(extent.x0, area.x0) > 1
                        and min(extent.y1, area.y1) - max(extent.y0, area.y0) > 1
                    ):
                        found += 1
            for i, (owner_a, a) in enumerate(boxes):
                for owner_b, b in boxes[i + 1 :]:
                    if owner_a != owner_b and (
                        min(a.x1, b.x1) - max(a.x0, b.x0) > 1
                        and min(a.y1, b.y1) - max(a.y0, b.y0) > 1
                    ):
                        found += 1
            return found

        before, after = render(False), render(True)
        self.assertGreater(overlaps(before), 0)  # the scenario really overlaps
        self.assertEqual(overlaps(after), 0)
        self.assertEqual(
            [axis.get_position().bounds for axis in before.axes],
            [axis.get_position().bounds for axis in after.axes],
        )
        self.assertLess(
            min(axis.title.get_fontsize() for axis in after.axes if axis.get_title()),
            min(axis.title.get_fontsize() for axis in before.axes if axis.get_title()),
        )

    def test_auto_layout_picks_the_grid_with_the_largest_plots(self):
        from rshowlib import PanelLayout
        from rshowlib.ranges import best_panel_grid, panel_grid

        margins = (0.8, 0.78, 0.38, 0.38)
        # tall, narrow domains sit side by side; wide domains stack
        self.assertEqual(best_panel_grid(2, 1.6, 0.3, margins), (1, 2))
        self.assertEqual(best_panel_grid(2, 1.6, 3.0, margins), (2, 1))
        self.assertEqual(best_panel_grid(4, 1.6, 8.0, margins), (4, 1))
        self.assertEqual(best_panel_grid(4, 1.6, 0.1, margins), (1, 4))
        self.assertEqual(best_panel_grid(4, 1.0, 1.0, margins), (2, 2))
        # free-shape panels (lines) follow the window
        self.assertEqual(best_panel_grid(2, 1.6, None, margins), (1, 2))
        self.assertEqual(best_panel_grid(2, 0.6, None, margins), (2, 1))
        # a single panel and the explicit layouts are unaffected
        self.assertEqual(best_panel_grid(1, 1.6, 3.0, margins), (1, 1))
        self.assertEqual(panel_grid(3, PanelLayout.HORIZONTAL, 1.0, 3.0), (1, 3))
        self.assertEqual(panel_grid(3, PanelLayout.VERTICAL, 1.0, 0.2), (3, 1))
        # no completely empty rows or columns are ever produced
        for count in range(1, 13):
            for aspect in (0.2, 1.0, 5.0):
                rows, columns = best_panel_grid(count, 1.5, aspect, margins)
                self.assertGreaterEqual(rows * columns, count)
                self.assertLess(rows * columns - count, columns)

    def test_automatic_layout_uses_the_domain_shape_of_the_data(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import PlotStyle, RshowRenderer

        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.add_dataset(self.dump("two.out2.00000.phdf"))

        def grid(aspect_edges):
            dataset = viewer.dataset
            dataset.plane_edges = lambda selection: (aspect_edges,)
            figure = Figure(figsize=(12, 7))
            FigureCanvasAgg(figure)
            viewer.configure(style=PlotStyle())
            viewer.render(RshowRenderer(), figure, (1200, 700))
            return figure.axes[0].get_subplotspec().get_gridspec().get_geometry()

        import numpy as np

        wide = (np.linspace(0.0, 8.0, 3), np.linspace(0.0, 1.0, 3))
        tall = (np.linspace(0.0, 1.0, 3), np.linspace(0.0, 8.0, 3))
        self.assertEqual(grid(wide), (2, 1))
        self.assertEqual(grid(tall), (1, 2))

    def test_plot_titles_are_minimal_and_the_description_is_returned_separately(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import PlotStyle, RshowRenderer

        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))

        def render(figure_title):
            viewer.configure(style=PlotStyle(show_figure_title=figure_title))
            figure = Figure(figsize=(8, 5))
            FigureCanvasAgg(figure)
            result = viewer.render(RshowRenderer(), figure, (800, 500))
            return figure, result

        figure, result = render(False)
        self.assertIsNone(figure._suptitle)
        self.assertEqual([axis.get_title() for axis in figure.axes], [""])
        self.assertIn("two.out1.00000.phdf", result.title)  # shown by the front end
        figure, result = render(True)
        self.assertIn("two.out1.00000.phdf", figure._suptitle.get_text())

        viewer.add_dataset(self.dump("two.out2.00000.phdf"))
        figure, result = render(False)
        self.assertEqual(
            [axis.get_title() for axis in figure.axes], ["two.out1", "two.out2"]
        )
        self.assertIn("two.out1: two.out1.00000.phdf", result.title)
        self.assertIn("two.out2: two.out2.00000.phdf", result.title)

    def test_free_band_above_the_panels_is_used_when_there_is_no_figure_title(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import PlotStyle, RshowRenderer

        viewer = self.viewer()
        viewer.open(self.dump("one.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        tops = {}
        for flag in (False, True):
            viewer.configure(style=PlotStyle(show_figure_title=flag))
            figure = Figure(figsize=(8, 5))
            FigureCanvasAgg(figure)
            viewer.render(RshowRenderer(), figure, (800, 500))
            tops[flag] = figure.axes[0].get_position().y1
        self.assertGreater(tops[False], tops[True])

    def test_two_dimensional_comparison_still_uses_a_panel_per_run(self):
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from rshowlib import RshowRenderer

        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        viewer.add_dataset(self.dump("two.out2.00000.phdf"))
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
        viewer.add_dataset(self.dump("two.out2.00000.phdf"))
        viewer.set_panel_settings(0, PanelSettings(as_lineout=True))
        figure = Figure(figsize=(8, 5))
        FigureCanvasAgg(figure)
        result = viewer.render(RshowRenderer(), figure, (800, 500))
        self.assertEqual(result.panel_count, 1)
        self.assertEqual(len(figure.axes[0].lines), 2)

    def test_comparison_error_is_one_short_message_not_a_list_of_every_dump(self):
        viewer = self.viewer()
        viewer.open(self.dump("two.out1.00000.phdf"))
        viewer.select_primary("rho", (0,))
        for index in range(60):
            self.dump(f"one.out2.{index:05d}.phdf")
        with self.assertRaises(Exception) as caught:
            viewer.add_dataset(self.root / "one.out2.00000.phdf")
        message = str(caught.exception)
        self.assertIn("different dimensionality", message)
        self.assertIn("tried 60 dumps", message)
        self.assertLess(len(message), 200)

    def test_brief_collapses_whitespace_and_truncates(self):
        from rshowlib.errors import brief

        self.assertEqual(brief("a\n  b"), "a b")
        long = brief("word " * 1000, 50)
        self.assertEqual(len(long), 50)
        self.assertTrue(long.endswith("…"))
        self.assertEqual(brief("short", 50), "short")

    def test_non_cell_centered_fields_are_not_plottable(self):
        reader = FakeReader(self.root / "two_node.out1.00000.phdf")
        self.assertEqual(plottable_variables(reader), ("rho",))
        reader = FakeReader(self.root / "one_node.out1.00000.phdf")
        self.assertEqual(plottable_variables(reader), ("rho",))


if __name__ == "__main__":
    unittest.main()
