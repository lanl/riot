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

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rshowlib import appearance
from rshowlib.preferences import Preferences, preferences_directory


class PreferencesTest(unittest.TestCase):
    def test_round_trip_preserves_types(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sub" / "preferences.json"
            preferences = Preferences(path)
            preferences.setValue("visualization/fps", 7.5)
            preferences.setValue("visualization/loop", False)
            self.assertTrue(preferences.sync())
            reloaded = Preferences(path)
            self.assertEqual(reloaded.value("visualization/fps"), 7.5)
            self.assertIs(reloaded.value("visualization/loop"), False)
            self.assertEqual(reloaded.value("missing", "fallback"), "fallback")
            self.assertEqual([p.name for p in path.parent.iterdir()], [path.name])

    def test_corrupt_or_unwritable_files_are_tolerated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preferences.json"
            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(Preferences(path).value("a", 1), 1)
            path.write_text(json.dumps([1, 2]), encoding="utf-8")
            self.assertEqual(Preferences(path).value("a", 1), 1)
            blocker = Path(directory) / "file"
            blocker.write_text("x", encoding="utf-8")
            self.assertFalse(Preferences(blocker / "preferences.json").sync())

    def test_directory_defaults_to_home_dot_rshow_and_honors_override(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RSHOW_HOME", None)
            self.assertEqual(preferences_directory(), Path.home() / ".rshow")
            os.environ["RSHOW_HOME"] = "/tmp/elsewhere"
            self.assertEqual(preferences_directory(), Path("/tmp/elsewhere"))


class AppearanceHelperTest(unittest.TestCase):
    def test_colormap_name_reverses_without_double_reversing(self) -> None:
        self.assertEqual(appearance.colormap_name("viridis", False), "viridis")
        self.assertEqual(appearance.colormap_name("viridis", True), "viridis_r")
        self.assertEqual(appearance.colormap_name("viridis_r", True), "viridis")

    def test_theme_ids_are_normalized(self) -> None:
        self.assertEqual(appearance.normalize_theme("riotui-dark"), "dark")
        self.assertEqual(appearance.normalize_theme("classic"), "classic")
        self.assertEqual(appearance.normalize_theme("bogus"), appearance.DEFAULT_THEME)

    def test_invalid_stored_colormap_falls_back_to_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            preferences = Preferences(Path(directory) / "p.json")
            preferences.setValue("visualization/colormap", "not_a_map")
            preferences.setValue(
                "visualization/colormapDefaultVersion",
                appearance.COLORMAP_DEFAULT_VERSION,
            )
            self.assertEqual(
                appearance.restore_colormap_setting(preferences, "visualization"),
                appearance.DEFAULT_COLORMAP,
            )
            preferences.setValue("visualization/colormap", "viridis")
            self.assertEqual(
                appearance.restore_colormap_setting(preferences, "visualization"),
                "viridis",
            )

    def test_customizer_sets_labels_and_hides_grid_only_for_dark_images(self) -> None:
        from unittest.mock import Mock

        rshow = SimpleNamespace(PlotDimension=SimpleNamespace(TWO_D="2d", THREE_D="3d"))
        axes = [Mock(), Mock()]
        artifacts = SimpleNamespace(data_axes=axes, dimension="2d")
        appearance.customize_render(rshow, artifacts, "dark", ["A", ""])
        axes[0].set_ylabel.assert_called_once_with("A")
        axes[1].set_ylabel.assert_not_called()
        axes[0].grid.assert_called_once()
        axes[1].grid.reset_mock()
        appearance.customize_render(rshow, artifacts, "classic", [])
        self.assertEqual(axes[1].grid.call_count, 0)


class TkFrontendTest(unittest.TestCase):
    def test_tk_exposes_the_features_shared_with_qt(self) -> None:
        try:
            import tkinter

            from rshowlib import tk_app

            with tempfile.TemporaryDirectory() as directory:
                with patch.dict(os.environ, {"RSHOW_HOME": directory}):
                    app = tk_app.PhdfPlotGui()
                    app.withdraw()
        except (ImportError, tkinter.TclError) as exc:
            self.skipTest("Tk is unavailable: {}".format(exc))
        try:
            for name in (
                "theme_combo",
                "cmap_combo",
                "comparison_mode_combo",
                "scene_opacity_spin",
                "scene_reset_button",
                "lineout_frame",
                "reflect_frame",
            ):
                self.assertTrue(hasattr(app, name), name)
            before = app.winfo_reqwidth()
            app.status_var.set("error " * 5000)
            app.update_idletasks()
            self.assertEqual(app.winfo_reqwidth(), before)
            app.theme_var.set("Classic Light")
            app.cmap_reverse.set(True)
            app.y_labels_var.set("T")
            app.close()
            saved = json.loads((Path(directory) / "preferences.json").read_text())
            self.assertEqual(saved["visualization/theme"], "classic")
            self.assertIs(saved["visualization/reverseColormap"], True)
            self.assertEqual(saved["visualization/yAxisLabels"], "T")
        finally:
            try:
                app.destroy()
            except tkinter.TclError:
                pass


if __name__ == "__main__":
    unittest.main()
