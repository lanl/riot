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

"""Tests for the PySide6 rshow front end (rshowlib.qt_app)."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HAVE_QT = (
    importlib.util.find_spec("PySide6") is not None
    and importlib.util.find_spec("matplotlib") is not None
)
if HAVE_QT:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@unittest.skipUnless(HAVE_QT, "PySide6/matplotlib not installed")
class WidgetTest(unittest.TestCase):
    def test_slice_position_editor_accepts_scientific_notation_on_enter_and_tab(
        self,
    ) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QLineEdit, QVBoxLayout, QWidget

        from rshowlib.qt_app import ScientificDoubleSpinBox

        application = QApplication.instance() or QApplication([])
        window = QWidget()
        layout = QVBoxLayout(window)
        editor = ScientificDoubleSpinBox()
        editor.setDecimals(100)
        editor.setRange(-0.5, 0.5)
        next_editor = QLineEdit()
        layout.addWidget(editor)
        layout.addWidget(next_editor)
        committed = []
        editor.editingFinished.connect(lambda: committed.append(editor.value()))
        window.show()
        editor.setFocus()
        application.processEvents()

        editor.lineEdit().selectAll()
        QTest.keyClicks(editor.lineEdit(), "1.25e-12")
        QTest.keyClick(editor.lineEdit(), Qt.Key.Key_Return)
        application.processEvents()
        self.assertAlmostEqual(editor.value(), 1.25e-12)
        self.assertAlmostEqual(committed[-1], 1.25e-12)

        editor.setFocus()
        editor.lineEdit().selectAll()
        QTest.keyClicks(editor.lineEdit(), "-2.5e-1")
        QTest.keyClick(editor.lineEdit(), Qt.Key.Key_Tab)
        application.processEvents()
        self.assertEqual(editor.value(), -0.25)
        self.assertEqual(committed[-1], -0.25)
        self.assertIs(application.focusWidget(), next_editor)
        window.close()


@unittest.skipUnless(HAVE_QT, "PySide6/matplotlib not installed")
class DatasetControlsTest(unittest.TestCase):
    """Drive the real widget over two fake dump series in different directories."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        import rshowlib
        from rshowlib.qt_app import ResultsViewerWidget
        from test_rshow_viewer import FakeReader

        self.errors = []
        for name in ("critical", "warning"):
            patcher = patch(
                "rshowlib.qt_app.QMessageBox." + name,
                lambda _parent, title, text: self.errors.append((title, text)),
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name).resolve()
        self.series = {}
        self.times = {}
        for name, times in (("first", (0.0, 1.0, 2.0)), ("second", (0.0, 1.0, 2.0))):
            (root / name).mkdir()
            paths = []
            for index, time in enumerate(times):
                path = root / name / "run.out0.{:05d}.phdf".format(index)
                path.touch()
                self.times[path] = time
                paths.append(path)
            self.series[name] = paths

        class Settings:
            values = {}

            def value(self, key, default=None):
                return self.values.get(key, default)

            def setValue(self, key, value):
                self.values[key] = value

            def sync(self):
                pass

        self.settings = Settings()
        self.widget = ResultsViewerWidget(rshow=rshowlib, settings=self.settings)
        self.viewer = rshowlib.RshowViewer(
            lambda path: FakeReader(self.times[path], 0.0, ("rho",), 1),
            lambda path: self.times[path],
        )
        self.widget._viewer = self.viewer
        self.widget._open_dump(self.series["first"][0])
        self.widget.add_dataset(self.series["second"][0])
        self.assertEqual(self.errors, [])

    def tearDown(self):
        self.viewer.close()
        self.widget.deleteLater()
        self.directory.cleanup()

    def test_list_shows_every_dataset_with_the_shortest_unambiguous_name(self):
        widget = self.widget
        self.assertEqual(widget.datasets.topLevelItemCount(), 2)
        labels = [entry.label for entry in self.viewer.datasets]
        self.assertEqual(labels, ["first/run.out0", "second/run.out0"])
        self.assertIn("first/run.out0", widget.datasets.topLevelItem(0).text(2))
        self.assertEqual(widget._active, 1)  # the newly opened dataset is active
        self.assertEqual(widget.dump_combo.count(), 3)

    def test_a_dataset_can_be_renamed_in_the_list_and_the_plot_follows(self):
        widget = self.widget
        item = widget.datasets.topLevelItem(1)
        default = self.viewer.datasets[1].default_label
        item.setText(2, "baseline run")
        self.assertEqual(self.viewer.datasets[1].label, "baseline run")
        self.assertEqual(widget.datasets.topLevelItem(1).text(2), "baseline run")
        # one-dimensional data: the datasets overlay and the legend names them
        legend = widget.figure.axes[0].get_legend()
        self.assertIn("baseline run", [t.get_text() for t in legend.get_texts()])
        widget.datasets.topLevelItem(1).setText(2, "")  # blank restores the default
        self.assertEqual(self.viewer.datasets[1].label, default)
        self.assertEqual(self.errors, [])

    def test_the_dataset_and_panel_lists_grow_and_shrink_with_their_rows(self):
        widget = self.widget
        two = widget.datasets.height()
        widget.add_dataset(self.series["first"][1])
        self.assertGreater(widget.datasets.height(), two)
        widget._active = 2
        widget._close_dataset()
        self.assertEqual(widget.datasets.height(), two)
        one_panel = widget.panels.height()
        for _ in range(3):
            widget._panels.append(widget._panels[0])
        widget._refresh_panels()
        self.assertGreater(widget.panels.height(), one_panel)
        for _ in range(30):
            widget._panels.append(widget._panels[0])
        widget._refresh_panels()
        capped = widget.panels.height()
        widget._panels.append(widget._panels[0])
        widget._refresh_panels()
        self.assertEqual(widget.panels.height(), capped)  # long lists scroll
        del widget._panels[1:]
        widget._refresh_panels()
        self.assertEqual(widget.panels.height(), one_panel)

    def test_empty_list_accessibility_warnings_are_silenced_unless_the_user_asks(self):
        from PySide6.QtCore import QLoggingCategory

        from rshowlib.qt_app import quiet_accessibility_warnings

        def enabled():
            return QLoggingCategory("qt.accessibility.table").isWarningEnabled()

        with patch.dict(os.environ, {"QT_LOGGING_RULES": ""}):
            quiet_accessibility_warnings()
            self.assertFalse(enabled())
        QLoggingCategory.setFilterRules("qt.accessibility.table.warning=true")
        with patch.dict(
            os.environ, {"QT_LOGGING_RULES": "qt.accessibility.table.warning=true"}
        ):
            quiet_accessibility_warnings()  # the user's own rules win
            self.assertTrue(enabled())

    def test_open_dialog_starts_in_the_last_series_even_after_it_was_closed_or_deleted(
        self,
    ):
        import shutil

        widget = self.widget
        directory = self.series["second"][0].parent
        while widget._viewer.datasets:  # closed without ever asking for the dialog
            widget._active = 0
            widget._close_dataset()
        self.assertEqual(widget._dialog_directory(), directory)
        shutil.rmtree(directory)
        self.assertEqual(widget._dialog_directory(), directory.parent)
        directory.mkdir()  # the run regenerates its output
        self.assertEqual(widget._dialog_directory(), directory)

    def test_lists_start_with_room_for_a_single_row(self):
        import rshowlib
        from rshowlib.qt_app import ResultsViewerWidget

        fresh = ResultsViewerWidget(rshow=rshowlib, settings=self.settings)
        self.addCleanup(fresh.deleteLater)
        for tree in (fresh.datasets, fresh.panels):
            row = tree.fontMetrics().height() + 6
            self.assertLessEqual(
                tree.height(), tree.header().sizeHint().height() + 2 * row
            )

    def test_hide_and_link_toggles_reach_the_viewer(self):
        from PySide6.QtCore import Qt

        widget = self.widget
        widget.datasets.topLevelItem(1).setCheckState(0, Qt.CheckState.Checked)
        self.assertEqual([e.hidden for e in self.viewer.datasets], [False, True])
        self.assertEqual(len(widget.figure.axes), 1)
        widget.datasets.topLevelItem(1).setCheckState(1, Qt.CheckState.Unchecked)
        self.assertEqual([e.linked for e in self.viewer.datasets], [True, False])
        self.assertEqual(self.errors, [])

    def test_stepping_the_active_dataset_moves_linked_ones_only(self):
        from PySide6.QtCore import Qt

        widget = self.widget
        first, second = self.series["first"], self.series["second"]
        widget._step_dump(1)  # active is the second dataset; linked, so both move
        self.assertEqual([e.path for e in self.viewer.datasets], [first[1], second[1]])
        widget.datasets.topLevelItem(1).setCheckState(1, Qt.CheckState.Unchecked)
        widget._step_dump(1)  # only the second moves now
        self.assertEqual([e.path for e in self.viewer.datasets], [first[1], second[2]])
        widget.datasets.setCurrentItem(widget.datasets.topLevelItem(0))
        self.assertEqual(widget._active, 0)
        widget._step_dump(1)  # the first is linked to nothing else
        self.assertEqual([e.path for e in self.viewer.datasets], [first[2], second[2]])
        self.assertEqual(self.errors, [])

    def test_closing_removes_a_dataset_and_the_last_one_clears_the_plot(self):
        widget = self.widget
        widget._close_dataset()
        self.assertEqual(len(self.viewer.datasets), 1)
        self.assertEqual(widget.datasets.topLevelItemCount(), 1)
        widget._close_dataset()
        self.assertEqual(self.viewer.datasets, ())
        self.assertEqual(widget.datasets.topLevelItemCount(), 0)
        self.assertEqual(widget.figure.axes, [])
        self.assertEqual(self.errors, [])

    def test_match_mode_follows_the_selector(self):
        widget = self.widget
        widget.match_mode.setCurrentIndex(widget.match_mode.findData("index"))
        self.assertEqual(self.viewer.match_mode.value, "index")
        widget.match_mode.setCurrentIndex(widget.match_mode.findData("time"))
        self.assertEqual(self.viewer.match_mode.value, "time")

    def test_file_handles_are_released_and_datasets_restored_around_a_run(self):
        widget = self.widget
        from PySide6.QtCore import Qt

        widget.datasets.topLevelItem(1).setCheckState(0, Qt.CheckState.Checked)
        self.assertTrue(widget.suspend_file_access())
        self.assertIsNone(self.viewer.dataset)
        self.assertTrue(widget.file_access_suspended)
        widget.resume_file_access()
        self.assertEqual(len(self.viewer.datasets), 2)
        self.assertEqual([e.hidden for e in self.viewer.datasets], [False, True])
        self.assertFalse(widget.file_access_suspended)
        self.assertEqual(self.errors, [])

    def test_replaced_result_stays_closed_after_a_run(self):
        widget = self.widget
        widget.suspend_file_access()
        self.series["first"][0].write_bytes(b"a new result")
        widget.resume_file_access()
        self.assertIsNone(self.viewer.dataset)
        self.assertIn("replaced", widget.status_label.text())

    def test_playback_advances_every_linked_dataset(self):
        widget = self.widget
        widget._advance_frame()
        first, second = self.series["first"], self.series["second"]
        self.assertEqual([e.path for e in self.viewer.datasets], [first[1], second[1]])


@unittest.skipUnless(HAVE_QT, "PySide6/matplotlib not installed")
class PanelControlsTest(unittest.TestCase):
    """Drive the real widget over a fake one-dimensional series."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        import rshowlib
        from rshowlib.qt_app import ResultsViewerWidget
        from test_rshow_viewer import FakeReader

        self.errors = []
        for name in ("critical", "warning"):
            patcher = patch(
                "rshowlib.qt_app.QMessageBox." + name,
                lambda _parent, title, text: self.errors.append((title, text)),
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name).resolve() / "run.out0.00000.phdf"
        self.path.touch()
        store = {}

        class Settings:
            def value(self, key, default=None):
                return store.get(key, default)

            def setValue(self, key, value):
                store[key] = value

            def sync(self):
                pass

        self.widget = ResultsViewerWidget(rshow=rshowlib, settings=Settings())
        viewer = rshowlib.RshowViewer(
            lambda path: FakeReader(0.0, 0.0, ("rho", "velocity"), 1),
            lambda path: 0.0,
        )
        self.widget._viewer = viewer
        self.widget._open_dump(self.path)
        self.assertEqual(self.errors, [])

    def velocity_indices(self):
        shape = self.widget._session.dataset.variable_info("velocity").selectable_shape
        return tuple(0 for _ in shape)

    def tearDown(self):
        self.widget._viewer.close()
        self.widget.deleteLater()
        self.directory.cleanup()

    def test_default_panel_is_listed_and_hide_removes_its_plot(self):
        from PySide6.QtCore import Qt

        widget = self.widget
        self.assertEqual(widget.panels.topLevelItemCount(), 1)
        self.assertEqual(len(widget.figure.axes), 1)
        widget.panels.topLevelItem(0).setCheckState(0, Qt.CheckState.Checked)
        self.assertTrue(widget._panels[0].settings.hidden)
        self.assertEqual(len(widget.figure.axes), 0)

    def test_controls_follow_the_selected_panel(self):
        widget = self.widget
        widget._panels.append(
            widget._rshow.PanelSpec(
                widget._rshow.FieldSelection("velocity", self.velocity_indices()),
                widget._panels[0].settings,
            )
        )
        widget._refresh_panels()
        widget.log_scale.setChecked(True)  # edits panel 0 only
        self.assertEqual(
            [panel.settings.logarithmic for panel in widget._panels], [True, False]
        )
        widget.panels.setCurrentItem(widget.panels.topLevelItem(1))
        self.assertEqual(widget.variable.currentText(), "velocity")
        self.assertFalse(widget.log_scale.isChecked())
        widget.colormap.setCurrentText("plasma")
        self.assertEqual(
            [panel.settings.colormap for panel in widget._panels],
            [widget._panels[0].settings.colormap, "plasma"],
        )
        self.assertEqual(self.errors, [])

    def test_apply_to_all_copies_only_the_changed_setting(self):
        widget = self.widget
        widget._panels.append(
            widget._rshow.PanelSpec(
                widget._rshow.FieldSelection("velocity", self.velocity_indices()),
                widget._panels[0].settings,
            )
        )
        widget._refresh_panels()
        widget.block_outlines.setChecked(True)
        widget.apply_all.setChecked(True)
        widget.log_scale.setChecked(True)
        self.assertEqual(
            [
                (panel.settings.logarithmic, panel.settings.show_block_outlines)
                for panel in widget._panels
            ],
            [(True, True), (True, False)],
        )

    def test_display_names_belong_to_variables_and_are_remembered(self):
        widget = self.widget
        self.assertEqual(widget.panel_name.text(), "rho")
        widget.panel_name.setText(r"\rho_0")
        widget._name_edited()
        widget._panels.append(
            widget._rshow.PanelSpec(
                widget._panels[0].selection, widget._panels[0].settings
            )
        )
        widget._names.set("velocity", "v")
        widget._panels = widget._names.apply(widget._panels)
        self.assertEqual(
            [p.settings.name for p in widget._panels], [r"\rho_0", r"\rho_0"]
        )
        # switching the panel to another variable and back keeps both names
        widget.variable.setCurrentText("velocity")
        self.assertEqual(widget.panel_name.text(), "v")
        widget.variable.setCurrentText("rho")
        self.assertEqual(widget.panel_name.text(), r"\rho_0")
        # clearing the box returns to the variable name
        widget.panel_name.setText("")
        widget._name_edited()
        self.assertEqual(widget.panel_name.text(), "rho")
        self.assertEqual(widget._panels[0].settings.name, "")
        self.assertEqual(self.errors, [])

    def test_display_options_are_per_panel_and_copyable(self):
        widget = self.widget
        widget._panels.append(
            widget._rshow.PanelSpec(
                widget._rshow.FieldSelection("velocity", self.velocity_indices()),
                widget._panels[0].settings,
            )
        )
        widget._refresh_panels()
        widget.show_boxes["show_ticks"].setChecked(False)
        self.assertEqual(
            [panel.settings.show_ticks for panel in widget._panels], [False, True]
        )
        widget.apply_all.setChecked(True)
        widget.show_boxes["show_axis_labels"].setChecked(False)
        self.assertEqual(
            [panel.settings.show_axis_labels for panel in widget._panels],
            [False, False],
        )
        self.assertEqual(self.errors, [])

    def test_toolbar_save_icon_uses_the_options_dialog(self):
        widget = self.widget
        with patch("rshowlib.qt_app.SaveFigureDialog") as dialog:
            dialog.return_value.exec.return_value = 0  # cancelled
            widget.navigation.save_figure()
        dialog.assert_called_once()

    def test_reload_button_sits_with_the_dataset_buttons_and_reloads_the_selection(
        self,
    ):
        widget = self.widget
        buttons = [
            b.text() for b in widget.findChildren(type(widget.close_dataset_button))
        ]
        self.assertIn("Reload", buttons)
        self.assertIs(
            [
                b
                for b in widget.findChildren(type(widget.close_dataset_button))
                if b.text() == "Reload"
            ][0].parentWidget(),
            widget.close_dataset_button.parentWidget(),
        )
        before = widget._viewer.session_for(0).dataset
        widget._reload_dump()
        self.assertIsNot(widget._viewer.session_for(0).dataset, before)

    def test_apply_to_all_never_copies_color_ranges_or_line_value_limits(self):
        widget = self.widget
        widget._panels.append(
            widget._rshow.PanelSpec(
                widget._rshow.FieldSelection("velocity", self.velocity_indices()),
                widget._panels[0].settings,
            )
        )
        widget._refresh_panels()
        widget.apply_all.setChecked(True)
        for name, value in (("value_min", "7"), ("x_min", "0.25"), ("y_min", "3")):
            widget.limit_editors[name].setText(value)
            widget.limit_editors[name].editingFinished.emit()
        limits = [panel.settings.limits for panel in widget._panels]
        self.assertEqual(limits[0].value_min, 7.0)
        self.assertNotEqual(limits[1].value_min, 7.0)  # a different variable
        self.assertEqual(limits[1].x_min, 0.25)  # the same coordinate
        self.assertNotEqual(limits[1].y_min, 3.0)  # a line's y is its own value

    def test_a_panel_can_be_removed_but_not_the_last_one(self):
        widget = self.widget
        widget._remove_panel()
        self.assertEqual(len(widget._panels), 1)


if __name__ == "__main__":
    unittest.main()
