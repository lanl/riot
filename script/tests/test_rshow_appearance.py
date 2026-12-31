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

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from rshowlib import (
    DEFAULT_LINE_COLORS,
    DumpInfo,
    FieldSelection,
    GridStyle,
    InvalidStyleError,
    PanelLayout,
    PanelMargins,
    PlotAppearance,
    PlotColors,
    PlotDimension,
    PlotLayoutStyle,
    PlotLightingStyle,
    PlotRequest,
    PlotStrokes,
    PlotStyle,
    PlotTypography,
    RenderError,
    RshowRenderer,
    export_movie,
    publication_appearance,
)
from rshowlib.context import resolve_context


class FakeDataset:
    path = Path("fake.phdf")
    points = np.array([[0.5, 1.5]])

    def __init__(self, dimension=PlotDimension.TWO_D):
        self.info = DumpInfo(self.path, (), (), dimension, 1.0)

    def value_points(self, _selection, _axis):
        return self.points

    def value_edges(self, _selection, _axis):
        return np.array([[0.0, 1.0, 2.0]])

    def plane_edges(self, selection):
        return tuple(zip(*(self.value_edges(selection, axis) for axis in (0, 1))))

    def axis_labels(self, _selection):
        return "x", "y"

    def select_blocks(self, _selection):
        if self.info.dimension is PlotDimension.ONE_D:
            return (np.array([1.0, 2.0]),)
        return (np.array([[1.0, 2.0], [3.0, 4.0]]),)

    def close(self):
        pass


def make_figure():
    figure = Figure(figsize=(6, 4))
    FigureCanvasAgg(figure)
    return figure


def distinctive_appearance():
    return PlotAppearance(
        colors=PlotColors(
            figure_background="#101010",
            axes_background="#202020",
            text="orange",
            title="yellow",
            axis_label="cyan",
            tick="magenta",
            spine="lime",
            grid="red",
            block_outline="blue",
            colorbar_outline="white",
            line_palette=("#abcdef", "#fedcba"),
            colormap_bad="black",
            colormap_under="navy",
            colormap_over="maroon",
        ),
        typography=PlotTypography(
            font_family=("DejaVu Sans",),
            title_size=20,
            axis_label_size=17,
            tick_label_size=11,
            colorbar_label_size=15,
            colorbar_tick_size=9,
            title_weight="bold",
            axis_label_weight="bold",
        ),
        strokes=PlotStrokes(2, 3, 4, 5, 2, 1, 8, 4),
        grid=GridStyle(True, "both", "major", "--", 1.5, 0.4),
        layout=PlotLayoutStyle(
            PanelMargins(0.2, 0.9, 0.15, 0.8, 0.3, 0.2),
            PanelMargins(0.15, 0.85, 0.1, 0.82, 0.25, 0.12),
            0.94,
            0.06,
            0.05,
        ),
        rasterize_mesh=False,
    )


class AppearanceTests(unittest.TestCase):
    def test_publication_appearance_is_declarative_and_backend_neutral(self):
        rc_params = __import__("matplotlib").rcParams
        keys = (
            "font.family",
            "font.serif",
            "xtick.direction",
            "xtick.top",
            "ytick.right",
            "axes.formatter.limits",
        )
        before = {key: repr(rc_params[key]) for key in keys}
        appearance = publication_appearance()
        self.assertEqual(
            appearance.typography.font_family,
            ("STIXGeneral", "Times New Roman", "DejaVu Serif"),
        )
        self.assertEqual(appearance.ticks.direction, "in")
        self.assertTrue(appearance.ticks.show_top)
        self.assertTrue(appearance.ticks.show_right)
        self.assertTrue(appearance.ticks.show_minor)
        self.assertTrue(appearance.numbers.use_math_text)
        self.assertEqual(appearance.numbers.scientific_limits, (-3, 4))
        self.assertEqual({key: repr(rc_params[key]) for key in keys}, before)

    def test_renderer_applies_publication_ticks_and_number_format(self):
        figure = make_figure()
        request = PlotRequest(
            FieldSelection("rho"),
            style=PlotStyle(
                auto_scale_style=False,
                appearance=publication_appearance(),
            ),
        )
        RshowRenderer().render(figure, FakeDataset(PlotDimension.ONE_D), request)
        axis = figure.axes[0]
        self.assertTrue(axis.xaxis.get_major_ticks()[0].tick2line.get_visible())
        self.assertTrue(axis.yaxis.get_major_ticks()[0].tick2line.get_visible())
        self.assertGreater(len(axis.xaxis.get_minor_ticks()), 0)
        self.assertTrue(axis.xaxis.get_major_formatter().get_useMathText())
        self.assertEqual(axis.xaxis.get_major_formatter()._powerlimits, (-3, 4))

    def test_existing_plot_style_positional_arguments_remain_compatible(self):
        style = PlotStyle(
            "viridis", False, 1.0e-30, False, True, True, 14.0, PanelLayout.AUTO
        )
        self.assertEqual(style.appearance, PlotAppearance())

    def test_three_dimensional_layout_defaults_are_frontend_neutral(self):
        layout = PlotLayoutStyle()
        self.assertGreater(layout.three_dimensional.right, 0.8)
        self.assertGreaterEqual(layout.three_dimensional_zoom, 1.0)
        self.assertTrue(layout.three_dimensional_auto_zoom)
        self.assertGreater(layout.three_dimensional_max_zoom, 1.0)
        self.assertGreater(layout.three_dimensional_colorbar_padding, 0.1)
        self.assertGreaterEqual(layout.three_dimensional_max_ticks, 2)

    def test_three_dimensional_auto_zoom_uses_canvas_aspect(self):
        request = PlotRequest(FieldSelection("rho"))
        square = resolve_context(request.style, (700, 700))
        wide = resolve_context(request.style, (1400, 700))
        self.assertEqual(square.three_dimensional_zoom, 1.0)
        self.assertEqual(wide.three_dimensional_zoom, 1.25)

        fixed = replace(
            PlotAppearance(),
            layout=replace(PlotLayoutStyle(), three_dimensional_auto_zoom=False),
        )
        request = replace(request, style=PlotStyle(appearance=fixed))
        self.assertEqual(
            resolve_context(request.style, (1400, 700)).three_dimensional_zoom,
            1.0,
        )

    def test_default_one_dimensional_artist_properties(self):
        figure = make_figure()
        request = PlotRequest(
            FieldSelection("rho"), style=PlotStyle(show_block_outlines=True)
        )
        RshowRenderer().render(figure, FakeDataset(PlotDimension.ONE_D), request)
        axis = figure.axes[0]
        self.assertEqual(axis.lines[0].get_color(), DEFAULT_LINE_COLORS[0])
        self.assertAlmostEqual(axis.lines[0].get_linewidth(), 1.54)
        (outlines,) = axis.collections
        self.assertTrue(np.allclose(outlines.get_color()[0], to_rgba("black")))
        self.assertAlmostEqual(outlines.get_linewidth()[0], 0.495)
        self.assertTrue(np.allclose(figure.get_facecolor(), to_rgba("white")))
        self.assertTrue(np.allclose(axis.get_facecolor(), to_rgba("white")))
        self.assertAlmostEqual(axis.spines["left"].get_linewidth(), 1.1)
        # The margins are a starting point; tight layout then fits the panel to its
        # labels, so the axes must fill most of the figure.
        position = axis.get_position()
        self.assertGreater(position.x0, 0.0)
        self.assertLess(position.x0, 0.25)
        self.assertGreater(position.x1, 0.9)

    def test_distinctive_appearance_and_artifacts(self):
        appearances = []
        renderer = RshowRenderer(
            lambda artifacts, request: appearances.append((artifacts, request))
        )
        request = PlotRequest(
            FieldSelection("rho"),
            style=PlotStyle(
                show_block_outlines=True,
                auto_scale_style=False,
                show_figure_title=True,
                appearance=distinctive_appearance(),
            ),
        )
        for dimension in (PlotDimension.ONE_D, PlotDimension.TWO_D):
            with self.subTest(dimension=dimension):
                figure = make_figure()
                renderer.render(figure, FakeDataset(dimension), request)
                figure.canvas.draw()
                artifacts, received_request = appearances[-1]
                axis = artifacts.data_axes[0]
                self.assertIs(received_request, request)
                self.assertIs(artifacts.figure, figure)
                self.assertEqual(artifacts.dimension, dimension)
                self.assertTrue(np.allclose(figure.get_facecolor(), to_rgba("#101010")))
                self.assertTrue(np.allclose(axis.get_facecolor(), to_rgba("#202020")))
                self.assertEqual(artifacts.title_artist.get_color(), "yellow")
                self.assertEqual(artifacts.title_artist.get_position()[1], 0.94)
                self.assertEqual(axis.xaxis.label.get_color(), "cyan")
                self.assertEqual(axis.spines["left"].get_edgecolor(), to_rgba("lime"))
                self.assertAlmostEqual(axis.spines["left"].get_linewidth(), 4)
                self.assertTrue(
                    any(line.get_visible() for line in axis.get_xgridlines())
                )
                if dimension is PlotDimension.ONE_D:
                    self.assertEqual(artifacts.colorbars, ())
                    self.assertEqual(axis.lines[0].get_color(), "#abcdef")
                    self.assertAlmostEqual(axis.lines[0].get_linewidth(), 2)
                else:
                    self.assertEqual(len(artifacts.colorbars), 1)
                    mesh = axis.collections[0]
                    self.assertFalse(mesh.get_rasterized())
                    self.assertTrue(np.allclose(mesh.cmap.get_bad(), to_rgba("black")))
                    self.assertTrue(np.allclose(mesh.cmap.get_under(), to_rgba("navy")))
                    self.assertTrue(
                        np.allclose(mesh.cmap.get_over(), to_rgba("maroon"))
                    )
                    colorbar = artifacts.colorbars[0]
                    self.assertEqual(colorbar.outline.get_edgecolor(), to_rgba("white"))
                    self.assertAlmostEqual(colorbar.outline.get_linewidth(), 5)

    def test_customizer_mutation_and_error_wrapping(self):
        figure = make_figure()

        def customize(artifacts, _request):
            artifacts.data_axes[0].set_title("custom")

        RshowRenderer(customize).render(
            figure,
            FakeDataset(PlotDimension.ONE_D),
            PlotRequest(FieldSelection("rho")),
        )
        self.assertEqual(figure.axes[0].get_title(), "custom")

        cause = RuntimeError("customizer broke")

        def fail(*_args):
            raise cause

        with self.assertRaises(RenderError) as caught:
            RshowRenderer(fail).render(
                make_figure(),
                FakeDataset(PlotDimension.ONE_D),
                PlotRequest(FieldSelection("rho")),
            )
        self.assertIs(caught.exception.__cause__, cause)

        calls = []
        invalid_dataset = FakeDataset(PlotDimension.ONE_D)
        invalid_dataset.points = np.array([[0.5, 1.5, 2.5]])
        with self.assertRaises(RenderError):
            RshowRenderer(lambda *_args: calls.append(True)).render(
                make_figure(), invalid_dataset, PlotRequest(FieldSelection("rho"))
            )
        self.assertEqual(calls, [])

    def test_multi_panel_artifacts_include_every_axis_and_colorbar(self):
        captured = []
        request = PlotRequest(
            FieldSelection("rho"),
            additional_panels=(FieldSelection("pressure"),),
            style=PlotStyle(appearance=distinctive_appearance()),
        )
        RshowRenderer(lambda artifacts, _request: captured.append(artifacts)).render(
            make_figure(), FakeDataset(PlotDimension.TWO_D), request
        )
        self.assertEqual(len(captured[0].data_axes), 2)
        self.assertEqual(len(captured[0].colorbars), 2)

    def test_invalid_appearance_does_not_clear_existing_figure(self):
        figure = make_figure()
        axis = figure.add_subplot(111)
        axis.set_title("keep me")
        invalid_appearances = (
            replace(
                PlotAppearance(), colors=replace(PlotColors(), title="not-a-color")
            ),
            replace(PlotAppearance(), colors=replace(PlotColors(), line_palette=())),
            replace(PlotAppearance(), grid=replace(GridStyle(), alpha=2)),
            replace(
                PlotAppearance(),
                ticks=replace(PlotAppearance().ticks, direction="sideways"),
            ),
            replace(
                PlotAppearance(),
                numbers=replace(PlotAppearance().numbers, scientific_limits=(4, -3)),
            ),
            replace(
                PlotAppearance(),
                layout=replace(
                    PlotLayoutStyle(),
                    one_dimensional=PanelMargins(0.8, 0.2, 0.1, 0.9, 0.1, 0.1),
                ),
            ),
            replace(
                PlotAppearance(),
                layout=replace(PlotLayoutStyle(), colorbar_size=0),
            ),
            replace(
                PlotAppearance(),
                layout=replace(
                    PlotLayoutStyle(),
                    three_dimensional_zoom=1.2,
                    three_dimensional_max_zoom=1.1,
                ),
            ),
            replace(
                PlotAppearance(),
                lighting=PlotLightingStyle(direction=(0.0, 0.0, 0.0)),
            ),
            replace(
                PlotAppearance(),
                lighting=PlotLightingStyle(ambient=0.8, diffuse=0.4),
            ),
        )
        for appearance in invalid_appearances:
            with self.subTest(appearance=appearance):
                request = PlotRequest(
                    FieldSelection("rho"), style=PlotStyle(appearance=appearance)
                )
                with self.assertRaises(InvalidStyleError):
                    RshowRenderer().render(
                        figure, FakeDataset(PlotDimension.ONE_D), request
                    )
                self.assertEqual(len(figure.axes), 1)
                self.assertEqual(figure.axes[0].get_title(), "keep me")

    def test_movie_frames_use_configured_renderer(self):
        figure = make_figure()
        request = PlotRequest(
            FieldSelection("rho"),
            style=PlotStyle(
                auto_scale_style=False, appearance=distinctive_appearance()
            ),
        )
        customized_frames = []
        renderer = RshowRenderer(
            lambda artifacts, _request: customized_frames.append(artifacts)
        )
        grabbed_colors = []

        drawn_on = []

        class Writer:
            def saving(self, frame_figure, *_args, **_kwargs):
                drawn_on.append(frame_figure)
                return nullcontext()

            def grab_frame(self):
                frame_figure = drawn_on[0]
                grabbed_colors.append(
                    (frame_figure.get_facecolor(), frame_figure.axes[0].get_facecolor())
                )

        with (
            patch(
                "rshowlib.exporting.animation.writers.is_available", return_value=True
            ),
            patch("rshowlib.exporting.animation.PillowWriter", return_value=Writer()),
            patch(
                "rshowlib.exporting.DumpDataset",
                side_effect=lambda *_args: FakeDataset(),
            ),
        ):
            export_movie(
                (Path("one.phdf"), Path("two.phdf")),
                Path("movie.gif"),
                5,
                figure,
                request,
                renderer,
            )
        # one measuring render of the first dump (to size the frames), then the frames
        self.assertEqual(len(customized_frames), 3)
        self.assertEqual(len(grabbed_colors), 2)
        # the window's own figure is never touched by an export
        self.assertIsNot(drawn_on[0], figure)
        self.assertEqual(figure.axes, [])
        self.assertEqual(
            tuple(figure.get_size_inches()), tuple(make_figure().get_size_inches())
        )
        for figure_color, axes_color in grabbed_colors:
            self.assertTrue(np.allclose(figure_color, to_rgba("#101010")))
            self.assertTrue(np.allclose(axes_color, to_rgba("#202020")))


if __name__ == "__main__":
    unittest.main()
