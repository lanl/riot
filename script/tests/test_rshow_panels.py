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

import unittest
import numpy as np
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rshowlib import (
    AxisLimits,
    FieldSelection,
    LineoutDirection,
    LineoutSpec,
    PanelSettings,
    PanelSpec,
    PlotRequest,
    PlotStyle,
    Reflection,
    RshowRenderer,
    RshowViewer,
)
from test_rshow_lineout_reflection import Fake2D

F = FieldSelection("f")


def render(panels, comparison=None, renderer=None, **request_fields):
    figure = Figure(figsize=(8, 6))
    FigureCanvasAgg(figure)
    request = PlotRequest(
        panels[0].selection,
        tuple(panel.selection for panel in panels[1:]),
        panels=tuple(panels),
        **request_fields,
    )
    result = (renderer or RshowRenderer()).render(
        figure, Fake2D(), request, (800, 600), comparison_dataset=comparison
    )
    return figure, result


class PerPanelRenderTests(unittest.TestCase):
    def test_hidden_panels_are_not_drawn(self):
        figure, result = render(
            [PanelSpec(F), PanelSpec(F, PanelSettings(hidden=True))]
        )
        self.assertEqual(result.panel_count, 1)
        self.assertEqual(len(figure.axes), 1)

    def test_hiding_every_panel_draws_a_placeholder(self):
        figure, result = render([PanelSpec(F, PanelSettings(hidden=True))])
        self.assertEqual(result.panel_count, 0)
        self.assertEqual(len(figure.axes), 0)
        self.assertEqual(len(figure.texts), 1)

    def test_panels_mix_images_and_lineouts(self):
        lineout = PanelSettings(
            as_lineout=True, lineout=LineoutSpec(LineoutDirection.X, 0.7)
        )
        figure, result = render([PanelSpec(F), PanelSpec(F, lineout)])
        self.assertEqual(result.panel_count, 2)
        image, line = figure.axes
        self.assertEqual(len(image.collections), 2)
        self.assertEqual(len(line.lines), 3)  # two blocks and the join between them
        self.assertIn("y = 0.7", result.title)

    def test_settings_are_applied_per_panel(self):
        panels = [
            PanelSpec(F, PanelSettings(colormap="plasma", logarithmic=True)),
            PanelSpec(
                F,
                PanelSettings(
                    colormap="gray", limits=AxisLimits(value_min=1, value_max=5)
                ),
            ),
        ]
        figure, _ = render(panels)
        meshes = [axis.collections[0] for axis in figure.axes if axis.collections]
        self.assertEqual(meshes[0].get_cmap().name, "plasma")
        self.assertEqual(meshes[1].get_cmap().name, "gray")
        self.assertEqual(type(meshes[0].norm).__name__, "LogNorm")
        self.assertEqual((meshes[1].norm.vmin, meshes[1].norm.vmax), (1, 5))

    def test_reflection_applies_only_to_its_panel(self):
        panels = [
            PanelSpec(F, PanelSettings(reflection=Reflection(x_min=True))),
            PanelSpec(F),
        ]
        figure, _ = render(panels)
        images = [axis for axis in figure.axes if axis.collections]
        self.assertLess(min(images[0].dataLim.x0, images[0].get_xlim()[0]), 0.0)
        self.assertGreaterEqual(images[1].get_xlim()[0], 0.0)

    def test_axes_link_only_panels_with_identical_limits(self):
        same = [PanelSpec(F), PanelSpec(F)]
        figure, _ = render(same)
        first, second = [axis for axis in figure.axes if axis.collections]
        self.assertIn(second, first.get_shared_x_axes().get_siblings(first))
        different = [
            PanelSpec(F),
            PanelSpec(F, PanelSettings(limits=AxisLimits(x_min=1.0, x_max=2.0))),
        ]
        figure, _ = render(different)
        first, second = [axis for axis in figure.axes if axis.collections]
        self.assertNotIn(second, first.get_shared_x_axes().get_siblings(first))
        self.assertEqual(second.get_xlim(), (1.0, 2.0))

    def test_custom_y_label_belongs_to_its_panel(self):
        figure, _ = render(
            [PanelSpec(F, PanelSettings(y_label="height")), PanelSpec(F)]
        )
        labels = [axis.get_ylabel() for axis in figure.axes if axis.collections]
        self.assertEqual(labels[0], "height")
        self.assertNotEqual(labels[1], "height")

    def test_comparison_pairs_images_and_overlays_lineouts(self):
        lineout = PanelSettings(as_lineout=True)
        figure, result = render(
            [PanelSpec(F), PanelSpec(F, lineout)], comparison=Fake2D()
        )
        self.assertEqual(result.panel_count, 3)  # A, B images + one overlaid line axis


class ViewerPanelTests(unittest.TestCase):
    def make_viewer(self):
        viewer = RshowViewer(lambda _path: None)
        viewer.session._dataset = Fake2D()
        viewer.session._dataset.close = lambda: None
        viewer._primary = F
        return viewer

    def test_panels_round_trip_with_their_settings(self):
        viewer = self.make_viewer()
        panels = [
            PanelSpec(F, PanelSettings(colormap="plasma")),
            PanelSpec(F, PanelSettings(hidden=True, logarithmic=True)),
        ]
        viewer.set_panels(panels)
        request = viewer.plot_request()
        self.assertEqual(
            [panel.settings for panel in request.panels], [p.settings for p in panels]
        )
        self.assertEqual(request.additional_panels, (F,))
        self.assertEqual(request.primary, F)

    def test_new_additional_panels_copy_the_primary_settings(self):
        viewer = self.make_viewer()
        viewer.set_panels([PanelSpec(F, PanelSettings(colormap="plasma", hidden=True))])
        viewer.set_additional_panels([F])
        first, second = viewer.panels
        self.assertEqual(second.settings, replace(first.settings, hidden=False))

    def test_lineouts_and_reflection_are_per_panel(self):
        viewer = self.make_viewer()
        line = PanelSettings(
            as_lineout=True, lineout=LineoutSpec(LineoutDirection.X, 99.0)
        )
        viewer.set_panels([PanelSpec(F), PanelSpec(F, line)])
        request = viewer.plot_request()
        self.assertFalse(request.panels[0].settings.as_lineout)
        self.assertEqual(request.panels[1].settings.lineout.position, 2.0)  # clamped
        viewer.set_panel_settings(
            0, replace(request.panels[0].settings, reflection=Reflection(x_min=True))
        )
        self.assertFalse(viewer.panels[1].settings.reflection.any)

    def test_ranges_follow_the_panel_that_asks(self):
        viewer = self.make_viewer()
        viewer.set_panels(
            [
                PanelSpec(F, PanelSettings(reflection=Reflection(x_min=True))),
                PanelSpec(F),
            ]
        )
        reflected = viewer.suggested_ranges(panel=0).limits
        plain = viewer.suggested_ranges(panel=1).limits
        self.assertEqual((reflected.x_min, reflected.x_max), (-4.0, 4.0))
        self.assertEqual((plain.x_min, plain.x_max), (0.0, 4.0))

    def test_global_helpers_still_apply_to_every_panel(self):
        viewer = self.make_viewer()
        viewer.set_panels([PanelSpec(F), PanelSpec(F)])
        viewer.set_reflection(x_min=True)
        self.assertTrue(all(panel.settings.reflection.x_min for panel in viewer.panels))
        viewer.set_style(PlotStyle(log_floor=1e-3))  # leaves panels alone
        self.assertTrue(all(panel.settings.reflection.x_min for panel in viewer.panels))


if __name__ == "__main__":
    unittest.main()


class NumberFormatTests(unittest.TestCase):
    def test_range_at_roundoff_level_is_widened(self):
        from rshowlib.ranges import widen_degenerate_range

        low, high = widen_degenerate_range(1.0e9, 1.0e9 + 5.0e-6)
        self.assertGreater(high - low, 1.0e-6 * 1.0e9 * 0.5)
        self.assertEqual(widen_degenerate_range(1.0, 2.0), (1.0, 2.0))
        low, high = widen_degenerate_range(3.0, 3.0, positive=True)
        self.assertLess(low, 3.0)
        self.assertGreater(high, 3.0)

    def test_formatter_never_prints_runaway_digits(self):
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
        from rshowlib.numberformat import BoundedScalarFormatter

        for span in (5.0e-6, 1.0e-5, 1.0e-3, 1.0):
            figure, axis = plt.subplots()
            mappable = plt.cm.ScalarMappable(
                norm=mcolors.Normalize(1.0e9, 1.0e9 + span), cmap="inferno"
            )
            colorbar = figure.colorbar(mappable, ax=axis)
            colorbar.formatter = BoundedScalarFormatter()
            colorbar.update_ticks()
            figure.canvas.draw()
            for label in colorbar.ax.get_yticklabels():
                self.assertLessEqual(len(label.get_text()), 12, label.get_text())
            plt.close(figure)

    def test_noise_only_field_renders_with_short_colorbar_labels(self):
        class Noisy(Fake2D):
            def select_blocks(self, selection):
                rng = np.random.default_rng(1)
                return tuple(
                    1.0e9 + 1.0e-6 * rng.random(block.shape)
                    for block in super().select_blocks(selection)
                )

        figure = Figure(figsize=(8, 6))
        FigureCanvasAgg(figure)
        request = PlotRequest(F, panels=(PanelSpec(F),))
        RshowRenderer().render(figure, Noisy(), request, (800, 600))
        for axis in figure.axes:
            for child in axis.child_axes:
                for label in child.get_yticklabels():
                    self.assertLessEqual(len(label.get_text()), 12, label.get_text())


class HeldTextTests(unittest.TestCase):
    def test_held_scales_never_relax_between_frames(self):
        renderer = RshowRenderer()
        renderer.hold_text_scales(True)
        renderer._held_scales[("s",)] = {(0, "tick"): 0.5}
        held = renderer._held_scales[("s",)]
        for tag, factor in {(0, "tick"): 0.9, (1, "tick"): 0.7}.items():
            held[tag] = min(held.get(tag, 1.0), factor)
        self.assertEqual(held, {(0, "tick"): 0.5, (1, "tick"): 0.7})
        renderer.hold_text_scales(False)
        self.assertEqual(renderer._held_scales, {})

    def test_holding_keeps_font_sizes_constant_across_frames(self):
        renderer = RshowRenderer()
        renderer.hold_text_scales(True)
        sizes = set()
        for _ in range(3):
            figure, _result = render([PanelSpec(F), PanelSpec(F)], renderer=renderer)
            sizes.add(figure.axes[0].get_yticklabels()[0].get_fontsize())
        self.assertEqual(len(sizes), 1)


class TickTextTests(unittest.TestCase):
    def test_labels_of_ticks_outside_the_view_are_not_measured(self):
        figure = Figure(figsize=(4, 3))
        FigureCanvasAgg(figure)
        axis = figure.add_subplot()
        axis.set_yscale("log")
        axis.set_ylim(1.0, 1.05)  # a narrow log view: most 10^n ticks are outside
        figure.canvas.draw()
        drawn = RshowRenderer._drawn_tick_labels(axis.yaxis)
        self.assertTrue(drawn)
        low, high = axis.get_ylim()
        for label in drawn:
            if label.get_text():
                self.assertLessEqual(low * 0.999, label.get_position()[1])
                self.assertLessEqual(label.get_position()[1], high * 1.001)


if __name__ == "__main__":
    unittest.main()
