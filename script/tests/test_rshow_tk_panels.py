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

import os
import tempfile
import unittest
from unittest.mock import patch

from test_rshow_lineout_reflection import Fake2D, SELECTION


class TkPanelsTest(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter

            from rshowlib import tk_app

            self.directory = tempfile.TemporaryDirectory()
            with patch.dict(os.environ, {"RSHOW_HOME": self.directory.name}):
                self.app = tk_app.PhdfPlotGui()
            self.app.withdraw()
        except (ImportError, tkinter.TclError) as exc:
            self.skipTest("Tk is unavailable: {}".format(exc))
        viewer = self.app.viewer
        viewer.session._dataset = Fake2D()
        viewer.session._dataset.close = lambda: None
        viewer._primary = SELECTION
        self.app.variable_combo["values"] = ["f"]
        self.app._display_open_dump(viewer.session._dataset.info)

    def tearDown(self):
        self.app.destroy()
        self.directory.cleanup()

    def add_panel(self):
        self.app._panels.append(
            self.app._panels[0].__class__(SELECTION, self.app._panels[0].settings)
        )
        self.app._refresh_panel_list()

    def test_settings_follow_the_selected_panel(self):
        app = self.app
        initial = app.cmap_var.get()
        self.add_panel()
        app.cmap_var.set("plasma")
        app.log_var.set(True)
        app.plot()
        app._select_panel(1)
        self.assertEqual(app.cmap_var.get(), initial)
        self.assertFalse(app.log_var.get())
        app.cmap_var.set("gray")
        app.plot()
        request = app.viewer.plot_request()
        self.assertEqual(
            [panel.settings.colormap for panel in request.panels], ["plasma", "gray"]
        )
        self.assertEqual(
            [panel.settings.logarithmic for panel in request.panels], [True, False]
        )

    def test_apply_to_all_copies_only_the_changed_setting(self):
        app = self.app
        initial = app.cmap_var.get()
        self.add_panel()
        app.apply_all_var.set(True)
        app.mesh_var.set(True)
        app.plot()
        app.cmap_var.set("gray")
        app.apply_all_var.set(False)
        app.plot()
        settings = [panel.settings for panel in app._panels]
        self.assertTrue(all(item.show_block_outlines for item in settings))
        self.assertEqual(settings[1].colormap, initial)

    def test_hide_and_lineout_are_per_panel(self):
        app = self.app
        self.add_panel()
        app._hidden_vars[1].set(True)
        app._hidden_toggled(1)
        self.assertTrue(app.viewer.plot_request().panels[1].settings.hidden)
        self.assertEqual(len(app.figure.axes), 1)
        app._select_panel(1)
        app.lineout_mode_var.set(True)
        app._lineout_mode_toggled()
        panels = app.viewer.plot_request().panels
        self.assertFalse(panels[0].settings.as_lineout)
        self.assertTrue(panels[1].settings.as_lineout)

    def test_remove_keeps_at_least_one_panel(self):
        app = self.app
        app.remove_line_panel()
        self.assertEqual(len(app._panels), 1)
        self.add_panel()
        app.remove_line_panel()
        self.assertEqual(len(app._panels), 1)


if __name__ == "__main__":
    unittest.main()
