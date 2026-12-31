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
from pathlib import Path
from unittest.mock import patch

from test_rshow_lineout_reflection import Fake2D, SELECTION


def toggle(frame, text, row):
    """Click the check box labeled ``text`` in a row of a list."""
    boxes = [child for child in frame.winfo_children() if child.cget("text") == text]
    boxes[row].invoke()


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
        viewer = self.app._viewer
        viewer.session._dataset = Fake2D()
        viewer.session._dataset.close = lambda: None
        viewer._primary = SELECTION
        self.app._refresh_after_open()

    def tearDown(self):
        self.app.destroy()
        self.directory.cleanup()

    def add_panel(self):
        self.app._panels.append(
            self.app._panels[0].__class__(SELECTION, self.app._panels[0].settings)
        )
        self.app._refresh_panels()

    def test_settings_follow_the_selected_panel(self):
        app = self.app
        initial = app.cmap_var.get()
        self.add_panel()
        app.cmap_var.set("plasma")
        app.log_var.set(True)
        app._panel_edited()
        app._select_panel(1)
        self.assertEqual(app.cmap_var.get(), initial)
        self.assertFalse(app.log_var.get())
        app.cmap_var.set("gray")
        app._panel_edited()
        request = app._viewer.plot_request()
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
        app._panel_edited()
        app.cmap_var.set("gray")
        app.apply_all_var.set(False)
        app._panel_edited()
        settings = [panel.settings for panel in app._panels]
        self.assertTrue(all(item.show_block_outlines for item in settings))
        self.assertEqual(settings[1].colormap, initial)

    def test_hide_and_lineout_are_per_panel(self):
        app = self.app
        self.add_panel()
        toggle(app.panel_rows_frame, "Hide", 1)
        self.assertTrue(app._viewer.plot_request().panels[1].settings.hidden)
        self.assertEqual(len(app.figure.axes), 1)
        app._select_panel(1)
        app.lineout_mode_var.set(True)
        app._panel_edited()
        panels = app._viewer.plot_request().panels
        self.assertFalse(panels[0].settings.as_lineout)
        self.assertTrue(panels[1].settings.as_lineout)

    def test_display_names_belong_to_variables(self):
        app = self.app
        self.assertEqual(app.name_var.get(), "f")
        self.add_panel()
        app.name_var.set(r"\alpha_0")
        app._name_edited()
        self.assertEqual([p.settings.name for p in app._panels], [r"\alpha_0"] * 2)
        app.name_var.set("")
        app._name_edited()
        self.assertEqual(app.name_var.get(), "f")
        self.assertEqual([p.settings.name for p in app._panels], ["", ""])

    def test_display_options_reach_the_request(self):
        app = self.app
        self.add_panel()
        app.show_vars["show_colorbar"].set(False)
        app._panel_edited()
        panels = app._viewer.plot_request().panels
        self.assertFalse(panels[0].settings.show_colorbar)
        self.assertTrue(panels[1].settings.show_colorbar)
        app.show_vars["show_ticks"].set(False)
        app.apply_all_var.set(True)
        app._panel_edited()
        self.assertFalse(any(p.settings.show_ticks for p in app._panels[:1]))

    def test_remove_keeps_at_least_one_panel(self):
        app = self.app
        app._remove_panel()
        self.assertEqual(len(app._panels), 1)
        self.add_panel()
        app._remove_panel()
        self.assertEqual(len(app._panels), 1)


class TkDatasetsTest(unittest.TestCase):
    """Several open dump series, driven through the real window."""

    def setUp(self):
        try:
            import tkinter

            from rshowlib import tk_app
            from rshowlib import RshowViewer
            from test_rshow_viewer import FakeReader

            self.directory = tempfile.TemporaryDirectory()
            self.root = Path(self.directory.name).resolve()
            with patch.dict(os.environ, {"RSHOW_HOME": self.directory.name}):
                self.app = tk_app.PhdfPlotGui()
            self.app.withdraw()
        except (ImportError, tkinter.TclError) as exc:
            self.skipTest("Tk is unavailable: {}".format(exc))
        self.times = {}

        def reader(path):
            return FakeReader(self.times[path], self.times[path], ("rho",), 1)

        self.app._viewer.close()
        self.app._viewer = RshowViewer(reader, lambda path: self.times[path])

    def tearDown(self):
        self.app.destroy()
        self.directory.cleanup()

    def series(self, directory, stem, times):
        folder = self.root / directory
        folder.mkdir(exist_ok=True)
        paths = []
        for index, time in enumerate(times):
            path = folder / f"{stem}.{index:05d}.phdf"
            path.touch()
            self.times[path] = time
            paths.append(path)
        return paths

    def labels(self):
        return [entry.label for entry in self.app._viewer.datasets]

    def test_a_dataset_can_be_renamed(self):
        first = self.series("one", "run.out0", (0.0, 1.0))
        second = self.series("two", "run.out0", (0.0, 1.0))
        self.app.add_dataset(first[0])
        self.app.add_dataset(second[0])
        with patch("rshowlib.tk_app.simpledialog.askstring", return_value="baseline"):
            self.app._ask_dataset_name(1)
        self.assertEqual(self.labels(), ["one/run.out0", "baseline"])
        with patch("rshowlib.tk_app.simpledialog.askstring", return_value=""):
            self.app._ask_dataset_name(1)
        self.assertEqual(self.labels(), ["one/run.out0", "two/run.out0"])
        with patch("rshowlib.tk_app.simpledialog.askstring", return_value=None):
            self.app._ask_dataset_name(0)  # cancelled
        self.assertEqual(self.labels()[0], "one/run.out0")

    def test_rows_use_the_shortest_unambiguous_names(self):
        first = self.series("runA", "t.out1", (0.0, 1.0, 2.0))
        second = self.series("runB", "t.out1", (0.0, 1.0, 2.0))
        other = self.series("runA", "u.out2", (0.0, 1.0, 2.0))
        app = self.app
        app._open_dump(first[0])
        self.assertEqual(self.labels(), ["t.out1"])
        app.add_dataset(second[0])
        self.assertEqual(self.labels(), ["runA/t.out1", "runB/t.out1"])
        app.add_dataset(other[0])
        self.assertEqual(self.labels(), ["runA/t.out1", "runB/t.out1", "u.out2"])
        texts = [
            child.cget("text")
            for child in app.dataset_rows_frame.winfo_children()
            if child.winfo_class() == "TRadiobutton"
        ]
        self.assertEqual(texts, self.labels())
        self.assertEqual(len(app.figure.axes), 1)  # one overlaid line panel

    def test_hide_and_link_toggles_reach_the_viewer(self):
        first = self.series("a", "t.out1", (0.0, 1.0))
        second = self.series("b", "t.out1", (0.0, 1.0))
        app = self.app
        app._open_dump(first[0])
        app.add_dataset(second[0])
        toggle(app.dataset_rows_frame, "Hide", 1)
        self.assertTrue(app._viewer.datasets[1].hidden)
        self.assertEqual(len(app._viewer.visible_datasets()), 1)
        toggle(app.dataset_rows_frame, "Hide", 0)  # everything hidden must not crash
        self.assertEqual(app._viewer.visible_datasets(), ())
        toggle(app.dataset_rows_frame, "Link", 1)
        self.assertFalse(app._viewer.datasets[1].linked)

    def test_stepping_the_active_dataset_moves_linked_ones_only(self):
        first = self.series("a", "t.out1", (0.0, 1.0, 2.0))
        second = self.series("b", "t.out1", (0.0, 1.0, 2.0))
        third = self.series("c", "t.out1", (0.0, 1.0, 2.0))
        app = self.app
        app._open_dump(first[0])
        app.add_dataset(second[0])
        app.add_dataset(third[0])
        toggle(app.dataset_rows_frame, "Link", 2)
        app._select_dataset(0)
        app._step_dump(1)
        paths = [entry.path for entry in app._viewer.datasets]
        self.assertEqual(paths, [first[1], second[1], third[0]])
        # make the unlinked series the active one: it moves alone
        app._select_dataset(2)
        self.assertEqual(list(app.dump_combo["values"]), [p.name for p in third])
        app._step_dump(1)
        paths = [entry.path for entry in app._viewer.datasets]
        self.assertEqual(paths, [first[1], second[1], third[1]])
        # choosing a dump in the combo acts on the active dataset too
        app.dump_combo.current(2)
        app.dump_combo.event_generate("<<ComboboxSelected>>")
        self.assertEqual(app._viewer.datasets[2].path, third[2])
        self.assertEqual(app._viewer.datasets[0].path, first[1])

    def test_close_promotes_and_closing_everything_is_safe(self):
        first = self.series("a", "t.out1", (0.0, 1.0))
        second = self.series("b", "t.out1", (0.0, 1.0))
        app = self.app
        app._open_dump(first[0])
        app.add_dataset(second[0])
        app._select_dataset(0)
        app._close_dataset()
        self.assertEqual([e.path for e in app._viewer.datasets], [second[0]])
        self.assertEqual(app.current_path, second[0])
        app._close_dataset()
        self.assertEqual(app._viewer.datasets, ())
        self.assertIsNone(app.current_path)
        self.assertEqual(len(app.figure.axes), 0)
        app._close_dataset()  # nothing left: still fine

    def test_match_mode_follows_time_or_index(self):
        first = self.series("a", "t.out1", (0.0, 10.0, 20.0))
        second = self.series("b", "t.out1", (0.0, 18.0))
        app = self.app
        app.add_dataset(first[1])
        app.add_dataset(second[0])
        self.assertEqual(app._viewer.datasets[1].path, second[1])  # nearest in time
        app.match_mode_var.set("Match by output index")
        app._match_mode_changed()
        app._open_dump(first[0])
        self.assertEqual(app._viewer.datasets[1].path, second[0])
        self.assertEqual(app._viewer.match_mode.value, "index")


if __name__ == "__main__":
    unittest.main()
