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

"""A figure that is only refilled must look exactly like one drawn from scratch."""

from dataclasses import replace
from pathlib import Path
import unittest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from rshowlib import (
    AxisLimits,
    CameraState,
    DumpDataset,
    FieldSelection,
    LineoutSpec,
    PanelSettings,
    PanelSpec,
    PlotDimension,
    PlotRequest,
    PlotStyle,
    Reflection,
    RenderError,
    RenderMode,
    RshowRenderer,
    SceneSlice,
    SlicePlane,
    SliceSpec,
    publication_appearance,
)
from test_rshow_3d_comparison import ThreeDimensionalReader
from test_rshow_lineout_reflection import Fake2D

SIZE = (900, 600)


class Frame(Fake2D):
    """A frame whose values (and so its tick labels and ranges) depend on ``scale``."""

    def __init__(self, scale=1.0, shift=0.0):
        super().__init__()
        self.path = Path("frame.out1.{:05d}.phdf".format(int(scale)))
        self.info = replace(self.info, path=self.path, time=scale)
        self._scale, self._shift = scale, shift

    def select_blocks(self, selection):
        return tuple(
            self._scale * (1.0 + block) + self._shift
            for block in super().select_blocks(selection)
        )


class Line:
    path = Path("line.out1.00000.phdf")

    def __init__(self, scale=1.0):
        self.info = replace(Fake2D().info, dimension=PlotDimension.ONE_D, time=scale)
        self._scale = scale

    def value_points(self, _selection, _axis):
        return np.array([[0.5, 1.5], [2.5, 3.5]])

    def value_edges(self, _selection, _axis):
        return np.array([[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]])

    def select_blocks(self, _selection):
        return self._scale * np.array([1.0, 3.0]), self._scale * np.array([2.0, 9.0])


def make_figure():
    figure = Figure(figsize=(9, 6), dpi=100)
    FigureCanvasAgg(figure)
    return figure


def pixels(figure):
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba()).copy()


F = FieldSelection("f")


class FrameReuseTests(unittest.TestCase):
    def check(self, frames, customizer=None, same_axes=True):
        """Render ``(datasets, request)`` frames on one figure and on fresh ones."""
        reused, renderer = make_figure(), RshowRenderer(customizer)
        first_axes = None
        for number, (datasets, request) in enumerate(frames):
            renderer.reset_layout(reused)  # borders deliberately depend on history
            renderer.render(
                reused, datasets[0], request, SIZE, extra_datasets=datasets[1:]
            )
            fresh = make_figure()
            RshowRenderer(customizer).render(
                fresh, datasets[0], request, SIZE, extra_datasets=datasets[1:]
            )
            np.testing.assert_array_equal(
                pixels(reused), pixels(fresh), err_msg="frame {}".format(number)
            )
            if first_axes is None:
                first_axes = tuple(reused.axes)
            self.assertEqual(tuple(reused.axes) == first_axes, same_axes or number == 0)

    def request(self, *settings, **style):
        panels = tuple(PanelSpec(F, item) for item in settings or (PanelSettings(),))
        return PlotRequest(F, style=PlotStyle(**style), panels=panels)

    def test_images_in_both_rendering_modes(self):
        for fast in (True, False):
            with self.subTest(fast=fast):
                request = self.request(
                    PanelSettings(show_block_outlines=True),
                    PanelSettings(logarithmic=True, show_tick_labels=False),
                    PanelSettings(reflection=Reflection(x_min=True), show_ticks=False),
                    fast_render=fast,
                    show_figure_title=True,
                    appearance=publication_appearance(),
                )
                self.check(
                    [((Frame(scale),), request) for scale in (1.0, 2.0e5, 3.0e-7, 1.0)]
                )

    def test_two_datasets_share_the_updated_scale(self):
        request = self.request(PanelSettings(), fast_render=True)
        self.check(
            [((Frame(a), Frame(b)), request) for a, b in ((1.0, 9.0), (7.0, 2.0))]
        )

    def test_lines_and_lineouts(self):
        request = self.request(
            PanelSettings(show_block_outlines=True), PanelSettings(logarithmic=True)
        )
        self.check([((Line(a), Line(3.0)), request) for a in (1.0, 4.0e4, 2.0)])
        frames = []
        for position in (0.3, 1.7):
            cut = PanelSettings(as_lineout=True, lineout=LineoutSpec(position=position))
            frames.append(((Frame(2.0),), self.request(cut, PanelSettings())))
        self.check(frames)

    def test_limits_are_applied_and_released_in_place(self):
        limits = (AxisLimits(), AxisLimits(0.5, 3.0, 0.2, 1.0, 2.0, 5.0), AxisLimits())
        self.check(
            [
                ((Frame(),), self.request(PanelSettings(limits=item), fast_render=True))
                for item in limits
            ]
        )

    def test_a_view_moved_with_the_toolbar_is_reset_by_the_next_frame(self):
        request = self.request(fast_render=True)
        renderer, figure = RshowRenderer(), make_figure()
        renderer.render(figure, Frame(), request, SIZE)
        expected = pixels(figure)
        figure.axes[0].set_xlim(1.0, 1.5)
        self.assertTrue(renderer.refresh_rasters(figure))
        self.assertFalse(renderer.refresh_rasters(figure))  # nothing left to do
        self.assertGreater(np.abs(expected - pixels(figure)).max(), 0)
        renderer.render(figure, Frame(), request, SIZE)
        np.testing.assert_array_equal(pixels(figure), expected)

    def test_three_dimensional_slices_and_scenes(self):
        frames, scenes = [], []
        for offset, position in ((0.0, 0.5), (50.0, 1.5), (3.0, 3.5)):
            dataset = DumpDataset(
                Path("run.out0.00000.phdf"),
                lambda _path, offset=offset: ThreeDimensionalReader(offset),
            )
            self.addCleanup(dataset.close)
            spec = SliceSpec(SlicePlane.XY, position)
            request = PlotRequest(
                replace(FieldSelection("rho"), slice_spec=spec),
                style=PlotStyle(fast_render=True, show_block_outlines=True),
            )
            frames.append(((dataset,), request))
            scenes.append(
                (
                    (dataset,),
                    replace(
                        request,
                        render_mode=RenderMode.SCENE_3D,
                        scene_slices=(
                            SceneSlice(spec),
                            SceneSlice(SliceSpec(SlicePlane.YZ, 0.5), 0.5),
                        ),
                        camera=CameraState(azimuth=-60.0 + 10.0 * position),
                    ),
                )
            )
        self.check(frames)
        self.check(scenes)

    def test_structural_changes_rebuild_the_figure(self):
        base = PanelSettings()
        renderer, figure = RshowRenderer(), make_figure()
        previous = None
        for settings, style in (
            ([base], {}),
            ([base, base], {}),
            ([base, replace(base, hidden=True)], {}),
            ([replace(base, colormap="gray")], {}),
            ([replace(base, colormap="gray")], {"base_font_size": 20.0}),
            ([replace(base, as_lineout=True)], {}),
        ):
            request = self.request(*settings, fast_render=True, **style)
            renderer.render(figure, Frame(), request, SIZE)
            self.assertNotEqual(tuple(figure.axes), previous)
            previous = tuple(figure.axes)
            fresh = make_figure()
            RshowRenderer().render(fresh, Frame(), request, SIZE)
            np.testing.assert_array_equal(pixels(figure), pixels(fresh))

    def test_a_failed_or_cleared_figure_is_drawn_from_scratch(self):
        renderer, figure = RshowRenderer(), make_figure()
        request = self.request(fast_render=True)
        renderer.render(figure, Frame(), request, SIZE)
        expected = pixels(figure)

        class Broken(Frame):
            def select_blocks(self, selection):
                return tuple(block[:1] for block in super().select_blocks(selection))

        with self.assertRaises(RenderError):
            renderer.render(figure, Broken(), request, SIZE)
        renderer.render(figure, Frame(), request, SIZE)
        np.testing.assert_array_equal(pixels(figure), expected)
        figure.clear()
        renderer.render(figure, Frame(), request, SIZE)
        np.testing.assert_array_equal(pixels(figure), expected)

    def test_text_shrunk_for_one_frame_recovers_unless_it_is_held(self):
        def tick_size(figure):
            return figure.axes[0].yaxis.get_major_ticks()[0].label1.get_fontsize()

        settings = [PanelSettings(equal_aspect=False)] * 4
        request = self.request(*settings, fast_render=True, font_scale=2.4)
        for held in (False, True):
            renderer, figure = RshowRenderer(), make_figure()
            renderer.hold_text_scales(held)
            sizes = []
            for scale in (1.0, -1.23456e-3, 1.0):
                renderer.reset_layout(figure) if not held else None
                renderer.render(figure, Frame(scale), request, SIZE)
                sizes.append(tick_size(figure))
            if held:
                self.assertEqual(sizes, sorted(sizes, reverse=True))
            else:
                self.assertEqual(sizes[0], sizes[2])

    def test_borders_of_one_figure_never_leak_into_another(self):
        renderer = RshowRenderer()
        request = self.request(fast_render=True)
        for _ in range(20):  # short-lived figures may reuse each other's address
            figure = make_figure()
            renderer.render(figure, Frame(), request, SIZE)
            del figure
        self.assertEqual(renderer.manual_layouts, {})


if __name__ == "__main__":
    unittest.main()
