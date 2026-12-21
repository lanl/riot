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


class ManualBorderTests(unittest.TestCase):
    def frame(self, renderer, figure, panels=None):
        request = PlotRequest(F, panels=tuple(panels or (PanelSpec(F),)))
        renderer.render(figure, Fake2D(), request, (800, 600))
        return figure.subplotpars.left

    def make_figure(self):
        figure = Figure(figsize=(8, 6))
        FigureCanvasAgg(figure)
        return figure

    def test_borders_set_by_the_user_survive_later_frames_and_resets_of_layout(self):
        renderer = RshowRenderer()
        figure = self.make_figure()
        self.frame(renderer, figure)
        figure.subplots_adjust(left=0.31, right=0.8, bottom=0.2, top=0.7)  # the dialog
        for _ in range(3):  # later dumps in the series
            self.assertAlmostEqual(self.frame(renderer, figure), 0.31)
        position = figure.axes[0].get_position()
        self.assertGreater(position.x0, 0.3)
        renderer.reset_layout(figure)  # a "fresh" replot must not discard them
        self.assertAlmostEqual(self.frame(renderer, figure), 0.31)

    def test_borders_apply_to_a_new_series_and_can_be_saved_and_restored(self):
        renderer = RshowRenderer()
        figure = self.make_figure()
        self.frame(renderer, figure)
        figure.subplots_adjust(left=0.25)
        self.frame(renderer, figure)
        saved = renderer.manual_layouts
        restored = RshowRenderer()
        restored.set_manual_layouts(saved)
        self.assertAlmostEqual(self.frame(restored, self.make_figure()), 0.25)

    def test_auto_borders_returns_to_automatic_fitting(self):
        renderer = RshowRenderer()
        figure = self.make_figure()
        automatic = self.frame(renderer, figure)
        figure.subplots_adjust(left=0.4)
        self.assertAlmostEqual(self.frame(renderer, figure), 0.4)
        renderer.reset_manual_layout()
        self.assertAlmostEqual(self.frame(renderer, figure), automatic, places=3)

    def test_untouched_figure_is_not_mistaken_for_a_manual_change(self):
        renderer = RshowRenderer()
        figure = self.make_figure()
        for _ in range(3):
            self.frame(renderer, figure)
        self.assertEqual(renderer.manual_layouts, {})


class ApplyToAllLimitTests(unittest.TestCase):
    def test_only_limits_that_mean_the_same_thing_are_shared(self):
        from rshowlib.applyall import shareable_limits

        image = PanelSettings()
        other_image = PanelSettings()
        along_x = PanelSettings(
            as_lineout=True, lineout=LineoutSpec(LineoutDirection.X)
        )
        along_y = PanelSettings(
            as_lineout=True, lineout=LineoutSpec(LineoutDirection.Y)
        )
        self.assertEqual(
            shareable_limits(image, other_image), ("x_min", "x_max", "y_min", "y_max")
        )
        self.assertEqual(shareable_limits(along_x, along_x), ("x_min", "x_max"))
        self.assertEqual(shareable_limits(along_x, along_y), ())
        self.assertEqual(shareable_limits(image, along_x), ())
        # one-dimensional dumps: every panel is a line along x; y is a variable's value
        self.assertEqual(
            shareable_limits(image, other_image, one_dimensional=True),
            ("x_min", "x_max"),
        )


class ApplyToAllChangeTests(unittest.TestCase):
    def propagate(self, old, new, target, one_dimensional=False):
        from rshowlib.applyall import propagate_changes

        return propagate_changes(old, new, target, one_dimensional)

    def test_only_the_changed_setting_is_carried_over(self):
        old = PanelSettings(
            as_lineout=True, lineout=LineoutSpec(LineoutDirection.X, 0.2)
        )
        new = replace(old, lineout=LineoutSpec(LineoutDirection.X, 0.7))
        target = PanelSettings()  # an image panel
        result = self.propagate(old, new, target)
        # moving a lineout does not turn the other panels into lineouts
        self.assertFalse(result.as_lineout)

    def test_lineout_position_follows_only_panels_along_the_same_axis(self):
        old = PanelSettings(
            as_lineout=True, lineout=LineoutSpec(LineoutDirection.X, 0.2)
        )
        new = replace(old, lineout=LineoutSpec(LineoutDirection.X, 0.7))
        same = PanelSettings(
            as_lineout=True, lineout=LineoutSpec(LineoutDirection.X, 0.4)
        )
        other = PanelSettings(
            as_lineout=True, lineout=LineoutSpec(LineoutDirection.Y, 0.4)
        )
        self.assertEqual(self.propagate(old, new, same).lineout.position, 0.7)
        self.assertEqual(self.propagate(old, new, other).lineout.position, 0.4)

    def test_one_reflection_flag_leaves_the_others_alone(self):
        old = PanelSettings()
        new = replace(old, reflection=Reflection(x_min=True))
        target = PanelSettings(reflection=Reflection(y_max=True))
        result = self.propagate(old, new, target)
        self.assertEqual(result.reflection, Reflection(x_min=True, y_max=True))

    def test_one_limit_does_not_overwrite_the_other_end(self):
        old = PanelSettings(limits=AxisLimits(x_min=0.0, x_max=4.0))
        new = replace(old, limits=AxisLimits(x_min=1.0, x_max=4.0))
        target = PanelSettings(limits=AxisLimits(x_min=0.0, x_max=9.0))
        result = self.propagate(old, new, target)
        self.assertEqual((result.limits.x_min, result.limits.x_max), (1.0, 9.0))

    def test_nothing_changes_when_nothing_was_changed(self):
        settings = PanelSettings(colormap="plasma")
        target = PanelSettings(colormap="gray")
        self.assertEqual(self.propagate(settings, settings, target), target)


class BareBorderTests(unittest.TestCase):
    OFF = dict(
        show_colorbar=False,
        show_axis_labels=False,
        show_tick_labels=False,
        show_ticks=False,
    )

    def frame(self, renderer, figure, **settings):
        request = PlotRequest(
            F,
            panels=(PanelSpec(F, PanelSettings(equal_aspect=False, **settings)),),
        )
        renderer.render(figure, Fake2D(), request, (800, 600))
        return figure.axes[0].get_position()

    def figure(self):
        figure = Figure(figsize=(8, 6))
        FigureCanvasAgg(figure)
        return figure

    def test_without_decorations_the_plot_has_no_border(self):
        figure = self.figure()
        position = self.frame(RshowRenderer(), figure, **self.OFF)
        parameters = figure.subplotpars  # what Configure subplots shows
        self.assertEqual(
            (parameters.left, parameters.bottom, parameters.right, parameters.top),
            (0.0, 0.0, 1.0, 1.0),
        )
        self.assertLess(position.x0, 0.005)
        self.assertLess(position.y0, 0.005)
        self.assertGreater(position.x1, 0.995)
        self.assertGreater(position.y1, 0.995)

    def test_borders_grow_back_when_decorations_return(self):
        renderer = RshowRenderer()
        figure = self.figure()
        bare = self.frame(renderer, figure, **self.OFF)
        full = self.frame(renderer, figure)
        self.assertGreater(full.x0, bare.x0 + 0.03)
        self.assertGreater(full.y0, bare.y0 + 0.03)
        self.assertLess(full.x1, bare.x1 - 0.03)

    def test_a_single_decoration_is_enough_to_leave_room(self):
        position = self.frame(
            RshowRenderer(),
            self.figure(),
            **{**self.OFF, "show_tick_labels": True},
        )
        self.assertGreater(position.x0, 0.02)

    def test_user_adjustment_follows_decorations_on_and_off(self):
        renderer = RshowRenderer()
        figure = self.figure()
        self.frame(renderer, figure)
        automatic = figure.subplotpars.left
        figure.subplots_adjust(left=automatic + 0.1)  # the user widens the left border
        full = self.frame(renderer, figure)
        self.assertAlmostEqual(full.x0, automatic + 0.1, places=3)
        bare = self.frame(renderer, figure, **self.OFF)
        self.assertAlmostEqual(bare.x0, 0.1, delta=0.01)  # automatic 0, plus 0.1


class DecorationTests(unittest.TestCase):
    def test_colorbar_can_be_left_out(self):
        figure, _ = render(
            [PanelSpec(F, PanelSettings(show_colorbar=False)), PanelSpec(F)]
        )
        first, second = figure.axes
        self.assertEqual(len(first.child_axes), 0)
        self.assertEqual(len(second.child_axes), 1)

    def test_axis_labels_tick_labels_and_ticks_can_be_switched_off(self):
        settings = PanelSettings(
            show_axis_labels=False, show_tick_labels=False, show_ticks=False
        )
        figure, _ = render([PanelSpec(F, settings)])
        axis = figure.axes[0]
        figure.canvas.draw()
        self.assertEqual((axis.get_xlabel(), axis.get_ylabel()), ("", ""))
        self.assertFalse(
            any(
                label.get_visible() and label.get_text()
                for label in axis.get_xticklabels() + axis.get_yticklabels()
            )
        )
        self.assertEqual(axis.xaxis.get_major_ticks()[0].tick1line.get_markersize(), 0)
        colorbar_axis = axis.child_axes[0]
        self.assertFalse(
            any(
                label.get_visible() and label.get_text()
                for label in colorbar_axis.get_yticklabels()
            )
        )

    def test_defaults_show_everything(self):
        figure, _ = render([PanelSpec(F)])
        axis = figure.axes[0]
        self.assertEqual(axis.get_xlabel(), "x")
        self.assertEqual(len(axis.child_axes), 1)


class CustomNameTests(unittest.TestCase):
    def test_latex_style_names_are_typeset_as_math(self):
        from rshowlib.texfonts import custom_text

        self.assertEqual(custom_text(r"\alpha_0"), r"$\alpha_0$")
        self.assertEqual(custom_text("T_e [K]"), "$T_e$ [K]")
        self.assertEqual(custom_text(r"$\rho$ [g/cc]"), r"$\rho$ [g/cc]")
        self.assertEqual(custom_text("plain name"), "plain name")
        self.assertEqual(
            custom_text(r"\alpha_0 [cm$^{-3}$]"), r"$\alpha_0$ [cm$^{-3}$]"
        )
        self.assertEqual(custom_text("5$"), "5$")  # unbalanced: untouched

    def test_names_replace_variable_names_on_colorbars_and_lines(self):
        line = PanelSettings(as_lineout=True, name=r"\alpha_0")
        figure, _ = render(
            [PanelSpec(F, PanelSettings(name="T_e [K]")), PanelSpec(F, line)]
        )
        image, plot = figure.axes
        self.assertEqual(image.child_axes[0].get_ylabel(), "$T_e$ [K]")
        self.assertEqual(plot.get_ylabel(), r"$\alpha_0$")
        # the math must actually parse and draw
        figure.canvas.draw()

    def test_blank_name_keeps_the_variable_name(self):
        figure, _ = render([PanelSpec(F)])
        self.assertEqual(figure.axes[0].child_axes[0].get_ylabel(), "f")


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
