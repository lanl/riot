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

from dataclasses import dataclass
import unittest

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure

from rshowlib.rendering import RshowRenderer


@dataclass(frozen=True)
class Context:
    font_size: float = 12.0
    colormap: object = None


class LayoutSignatureTests(unittest.TestCase):
    def figure(self, xlim=(0.0, 1.0), ylim=(0.0, 1.0), aspect="auto"):
        figure = Figure(figsize=(4, 3))
        axis = figure.add_subplot()
        axis.set_xlim(*xlim)
        axis.set_ylim(*ylim)
        axis.set_aspect(aspect)
        return figure, axis

    def signature(self, figure, axis, **context):
        return RshowRenderer._layout_signature(figure, [axis], [], Context(**context))

    def test_signature_ignores_colormap_object_identity(self):
        figure, axis = self.figure()
        first = self.signature(figure, axis, colormap=object())
        second = self.signature(figure, axis, colormap=object())
        self.assertIsNotNone(first)
        self.assertEqual(first, second)

    def test_signature_changes_with_tick_label_text_and_fonts(self):
        figure, axis = self.figure()
        baseline = self.signature(figure, axis)
        axis.set_xlim(0.0, 1000.0)  # wider tick labels
        self.assertNotEqual(self.signature(figure, axis), baseline)
        figure, axis = self.figure()
        self.assertNotEqual(self.signature(figure, axis, font_size=14.0), baseline)

    def test_limits_matter_only_when_aspect_depends_on_them(self):
        figure, axis = self.figure(xlim=(0.0, 1.0), aspect="auto")
        auto_a = self.signature(figure, axis)
        axis.set_xlim(0.0, 0.999)  # same tick strings, different limits
        self.assertEqual(self.signature(figure, axis), auto_a)
        figure, axis = self.figure(xlim=(0.0, 1.0), aspect="equal")
        equal_a = self.signature(figure, axis)
        axis.set_xlim(0.0, 0.999)
        self.assertNotEqual(self.signature(figure, axis), equal_a)

    def test_identical_figures_share_a_signature_and_labels_are_included(self):
        first, first_axis = self.figure()
        second, second_axis = self.figure()
        self.assertEqual(
            self.signature(first, first_axis), self.signature(second, second_axis)
        )
        second_axis.set_ylabel("temperature")
        self.assertNotEqual(
            self.signature(first, first_axis), self.signature(second, second_axis)
        )


class FontScaleTests(unittest.TestCase):
    def context(self, scale, publication=False):
        from rshowlib import (
            FieldSelection,
            PlotRequest,
            PlotStyle,
            publication_appearance,
        )

        style = PlotStyle(
            font_scale=scale,
            appearance=(
                publication_appearance() if publication else PlotStyle().appearance
            ),
        )
        return RshowRenderer()._context(
            PlotRequest(FieldSelection("f"), style=style), (800, 600)
        )

    def test_font_scale_defaults_to_one_and_scales_every_text_size(self):
        for publication in (False, True):
            base = self.context(1.0, publication)
            for scale in (0.5, 2.0):
                scaled = self.context(scale, publication)
                for name in (
                    "font_size",
                    "title_size",
                    "axis_label_size",
                    "tick_label_size",
                    "colorbar_label_size",
                    "colorbar_tick_size",
                ):
                    expected = getattr(base, name) * scale
                    if (
                        not publication
                        and name.endswith("tick_label_size")
                        or (not publication and name == "colorbar_tick_size")
                    ):
                        # derived sizes subtract one point from the font size
                        expected = max(base.font_size * scale - 1.0, 1.0)
                    self.assertAlmostEqual(getattr(scaled, name), expected, msg=name)

    def test_font_scale_must_be_positive(self):
        from rshowlib.errors import InvalidStyleError

        with self.assertRaises(InvalidStyleError):
            self.context(0.0)


if __name__ == "__main__":
    unittest.main()
