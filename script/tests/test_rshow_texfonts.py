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
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib as mpl

from rshowlib import PlotAppearance, appearance, texfonts


class TexFontsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(texfonts.apply_text_rendering, "standard")
        texfonts._latex_status = None
        self.addCleanup(setattr, texfonts, "_latex_status", None)

    def test_computer_modern_sets_and_standard_restores_matplotlib_settings(self):
        before = {key: mpl.rcParams[key] for key in texfonts._MANAGED_KEYS}
        texfonts.apply_text_rendering("computer_modern")
        self.assertEqual(mpl.rcParams["mathtext.fontset"], "cm")
        self.assertFalse(mpl.rcParams["text.usetex"])
        self.assertFalse(mpl.rcParams["axes.unicode_minus"])
        texfonts.apply_text_rendering("standard")
        self.assertEqual({key: mpl.rcParams[key] for key in before}, before)

    def test_unknown_modes_normalize_to_standard(self):
        self.assertEqual(texfonts.normalize_text_rendering("nonsense"), "standard")
        texfonts.apply_text_rendering("nonsense")
        self.assertFalse(mpl.rcParams["text.usetex"])

    def test_latex_is_offered_only_when_tex_is_installed(self):
        with patch("shutil.which", return_value=None):
            keys = [key for key, _ in texfonts.available_text_rendering()]
            self.assertEqual(keys, ["standard", "computer_modern"])
            usable, reason = texfonts.check_latex(refresh=True)
            self.assertFalse(usable)
            self.assertIn("latex", reason)
        with patch("shutil.which", return_value="/usr/bin/tex"):
            keys = [key for key, _ in texfonts.available_text_rendering()]
            self.assertIn("latex", keys)

    def test_unusable_latex_falls_back_to_computer_modern_with_a_warning(self):
        with patch("shutil.which", return_value=None):
            texfonts.check_latex(refresh=True)
            mode, warning = texfonts.activate_text_rendering("latex")
        self.assertEqual(mode, "computer_modern")
        self.assertIn("unavailable", warning)
        self.assertEqual(mpl.rcParams["mathtext.fontset"], "cm")
        self.assertFalse(mpl.rcParams["text.usetex"])
        self.assertEqual(texfonts.activate_text_rendering("standard"), ("standard", ""))

    def test_labels_are_escaped_only_when_usetex_is_active(self):
        self.assertEqual(texfonts.typeset_text("c_rho"), "c_rho")
        with mpl.rc_context({"text.usetex": True}):
            self.assertEqual(texfonts.typeset_text("c_rho 5%"), r"c\_rho 5\%")
        self.assertEqual(texfonts.tex_escape("a&b#c{d}"), r"a\&b\#c\{d\}")

    def test_style_appearance_overrides_fonts_and_number_format(self):
        base = PlotAppearance()
        self.assertIs(texfonts.style_appearance(base, "standard"), base)
        styled = texfonts.style_appearance(base, "computer_modern")
        self.assertEqual(styled.typography.font_family, ("cmr10",))
        self.assertEqual(styled.typography.title_weight, "normal")
        self.assertTrue(styled.numbers.use_math_text)
        self.assertEqual(
            texfonts.style_appearance(base, "latex").typography.font_family, ("serif",)
        )

    def test_theme_appearances_pass_through_text_rendering(self):
        import rshowlib

        for theme in ("dark", "classic"):
            plain = appearance.build_plot_appearance(rshowlib, theme)
            tex = appearance.build_plot_appearance(rshowlib, theme, "computer_modern")
            self.assertNotEqual(plain.typography.font_family, ("cmr10",))
            self.assertEqual(tex.typography.font_family, ("cmr10",))
        unsupported = SimpleNamespace(RSHOW_CAPABILITIES=set())
        self.assertIsNone(
            appearance.build_plot_appearance(unsupported, "dark", "computer_modern")
        )


class ComputerModernRenderTests(unittest.TestCase):
    def test_a_figure_renders_with_computer_modern_without_warnings(self):
        import warnings

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        texfonts.apply_text_rendering("computer_modern")
        self.addCleanup(texfonts.apply_text_rendering, "standard")
        figure = Figure()
        FigureCanvasAgg(figure)
        axis = figure.add_subplot()
        axis.set_xscale("log")
        axis.plot([1e-3, 1.0], [-1.0, 1.0])
        axis.set_ylabel(r"$P$ [dyn cm$^{-2}$]", fontfamily=["cmr10"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            figure.canvas.draw()


if __name__ == "__main__":
    unittest.main()
