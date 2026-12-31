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

"""The same scenarios driven through the real Qt and Tk windows."""

from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rshowlib import AxisLimits, FieldSelection, RenderMode, RshowViewer
from rshowlib.frontend import CONTROLS, PREFERENCES, Progress
from rshowlib.preferences import Preferences
from test_rshow_viewer import ArrayNode, FileHandle


class Reader:
    """A two-block dump whose dimension, domain and values follow its file."""

    NumBlocks = 2
    Variables = ("rho", "velocity")

    def __init__(self, path, times, values):
        stem = Path(path).name.split(".")[0]
        self.Time = times[path]
        dimension = {"line": 1, "image": 2, "wide": 2, "volume": 3}[stem]
        width = 10.0 if stem == "wide" else 1.0
        self.x = width * np.array([[0.5, 1.5], [2.5, 3.5]])
        self.y = np.array([[0.5, 1.5]] * 2) if dimension > 1 else np.zeros((2, 1))
        self.z = np.array([[0.5, 1.5]] * 2) if dimension > 2 else np.zeros((2, 1))
        shape = (2,) * (dimension + 1)
        rho = values[path](np.arange(2.0 ** (dimension + 1)).reshape(shape))
        velocity = np.stack((rho, -rho), axis=1)
        self.fid = FileHandle(rho=ArrayNode(rho), velocity=ArrayNode(velocity))


class _Scenarios:
    """Scenarios for one front end; subclasses provide :meth:`make_app`."""

    def make_app(self):
        raise NotImplementedError

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        environment = patch.dict(os.environ, {"RSHOW_HOME": str(self.root / "home")})
        environment.start()
        self.addCleanup(environment.stop)
        self.times, self.values = {}, {}
        self.app = self.start()

    def start(self):
        app = self.make_app()
        self.addCleanup(app.shutdown)
        app._viewer = RshowViewer(
            lambda path: Reader(path, self.times, self.values),
            lambda path: self.times[path],
        )
        self.messages = []
        app._message_box = lambda title, text, critical: self.messages.append(text)
        return app

    def series(self, stem, count=3, value=lambda frame: lambda v: v + 10.0 * frame):
        paths = []
        for frame in range(count):
            path = self.root / "{}.out1.{:05d}.phdf".format(stem, frame)
            path.write_bytes(b"dump")
            self.times[path], self.values[path] = float(frame), value(frame)
            paths.append(path)
        return paths

    def edit(self, **controls):
        """Change controls of the selected panel as the user would."""
        for name, value in controls.items():
            self.app._set(name, value)
        return self.app._panel_edited()

    @staticmethod
    def reporting_to(progress):
        @contextmanager
        def report(_title):
            yield progress

        return report

    def limits(self, panel=0):
        return self.app._panels[panel].settings.limits

    def assertNoErrors(self):
        self.assertEqual(self.messages, [])

    # -- starting and opening ----------------------------------------------------------

    def test_every_shared_control_exists_and_holds_what_is_set(self):
        self.assertEqual(set(self.app.controls), set(CONTROLS))
        for name in ("logarithmic", "show_ticks", "loop", "scene_mode"):
            for value in (True, False):
                self.app._set(name, value)
                self.assertEqual(bool(self.app._get(name)), value)
        self.app._set("layout", "vertical")
        self.assertEqual(self.app._get("layout"), "vertical")

    def test_a_first_dump_is_drawn_with_all_its_decorations(self):
        paths = self.series("image")
        self.app.add_dataset(paths[0])
        self.assertNoErrors()
        settings = self.app._panels[0].settings
        self.assertTrue(settings.show_colorbar and settings.show_ticks)
        (axis,) = self.app.figure.axes
        self.assertEqual((axis.get_xlabel(), len(axis.child_axes)), ("x", 1))
        self.assertEqual(self.app._get("status"), "1 panel")
        self.assertIn(paths[0].name, self.app._get("info"))
        self.assertEqual(self.app._get("limit_x_max"), "4")
        self.assertEqual(self.app._get("lineout_position"), 1.0)  # the middle
        self.assertEqual(self.app.current_path, paths[0])

    def test_stepping_updates_the_plot_without_rebuilding_figure_or_lists(self):
        paths = self.series("image")
        self.app.add_dataset(paths[0])
        axes = tuple(self.app.figure.axes)
        with (
            patch.object(self.app, "_list_panels") as panels,
            patch.object(self.app, "_list_datasets") as datasets,
            patch.object(self.app, "_list_dumps") as dumps,
        ):
            self.app._step_dump(1)
        for rebuilt in (panels, datasets, dumps):
            rebuilt.assert_not_called()
        self.assertEqual(tuple(self.app.figure.axes), axes)
        self.assertEqual(self.app.current_path, paths[1])
        self.assertEqual(self.limits().value_min, 10.0)
        self.app._step_dump(5)  # clamps to the last dump
        self.assertEqual(self.app.current_path, paths[2])
        self.assertNoErrors()

    def test_a_dump_that_cannot_be_read_is_reported_and_changes_nothing(self):
        paths = self.series("image")
        self.app.add_dataset(paths[0])
        del self.values[paths[1]]
        self.app._step_dump(1)
        self.assertEqual(len(self.messages), 1)
        self.assertEqual(self.app.current_path, paths[0])

    def test_closing_the_first_dataset_shows_all_of_the_next_one(self):
        self.app.add_dataset(self.series("image")[0])
        self.app.add_dataset(self.series("wide")[0])
        self.app._select_dataset(0)
        self.app._step_dump(1)
        self.app._close_dataset()
        self.assertEqual((self.limits().x_min, self.limits().x_max), (0.0, 40.0))
        self.app._close_dataset()
        self.assertEqual(self.app.figure.axes, [])
        self.app._close_dataset()  # nothing left: harmless
        self.assertNoErrors()

    def test_reopening_after_closing_everything_keeps_automatic_borders(self):
        path = self.series("image")[0]
        self.app.add_dataset(path)
        self.app._close_dataset()
        self.app.add_dataset(path)
        self.assertEqual(self.app._renderer.manual_layouts, {})

    def test_a_notice_is_still_visible_after_drawing(self):
        self.app.add_dataset(self.series("image")[0])
        self.app.add_dataset(self.series("wide")[0])
        self.app._select_dataset(0)
        self.app._open_dump(self.series("line")[0])
        self.assertIn("was closed", self.app._get("status"))

    # -- panels ---------------------------------------------------------------------------

    def test_leaving_an_unchanged_field_keeps_typed_limits(self):
        self.app.add_dataset(self.series("image")[0])
        self.assertTrue(self.edit(limit_x_max="2.5"))
        self.assertFalse(self.app._panel_edited())
        self.assertEqual(self.limits().x_max, 2.5)
        self.assertEqual(self.app.figure.axes[0].get_xlim(), (0.0, 2.5))

    def test_limits_keep_their_full_precision(self):
        # The span is lost when the limits are rounded to the digits shown.
        def narrow(_frame):
            return lambda values: 1.0 + 1.0e-9 * values

        self.app.add_dataset(self.series("line", value=narrow)[0])
        self.edit(show_block_outlines=True)
        self.assertNoErrors()
        low, high = self.app.figure.axes[0].get_ylim()
        self.assertLess(high - low, 1.0e-8)

    def test_an_invalid_entry_is_explained(self):
        self.app.add_dataset(self.series("image")[0])
        self.edit(limit_y_min="abc")
        self.assertEqual(self.messages, ["y min must be a number"])

    def test_changing_the_variable_resets_indices_and_ranges(self):
        self.app.add_dataset(self.series("image")[0])
        self.app._set("variable", "velocity")
        self.app._variable_changed()
        self.assertEqual(self.app._get("indices"), "0")
        self.edit(indices="1")
        self.assertEqual(
            self.app._panels[0].selection, FieldSelection("velocity", (1,))
        )
        self.assertEqual(self.limits().value_min, -7.0)
        self.edit(indices="5")  # out of range
        self.assertEqual(len(self.messages), 1)

    def test_face_centered_fields_explain_their_direction_index(self):
        from test_rshow_staggered import Reader as StaggeredReader

        app = self.app
        app._viewer.reader_factory = lambda _path: StaggeredReader(2)
        app._viewer.session._reader_factory = app._viewer.reader_factory
        app.add_dataset(self.series("image")[0])
        self.assertEqual(app._get("variable"), "cell")
        self.assertNotIn("first index", app._get("shape"))
        app._set("variable", "face")
        app._variable_changed()
        self.assertIn("face-centered", app._get("shape"))
        self.assertIn("first index: face normal", app._get("shape"))
        self.assertEqual(app._get("indices"), "0,0,0")
        self.assertEqual(self.limits().value_max, 60.75)  # x=2, y=0.875, z=0.5
        self.edit(indices="1,0,0")
        self.assertGreater(self.limits().value_min, 1000.0)
        self.edit(as_lineout=True)
        self.assertNoErrors()

    def test_panels_are_added_copied_to_and_removed(self):
        app = self.app
        app.add_dataset(self.series("image")[0])
        self.edit(logarithmic=False, colormap="plasma", y_label="height")
        offered = []

        def ask(names, first):
            offered.append(first)
            return FieldSelection("velocity", (0,))

        app._ask_panel = ask
        app._add_panel()
        self.assertEqual(offered, ["velocity"])
        second = app._panels[1].settings
        self.assertEqual((second.colormap, second.y_label), ("plasma", ""))
        self.edit(colormap="gray", limit_x_max="2")
        app._copy_settings_to_all()
        first = app._panels[0].settings
        self.assertEqual(
            (first.colormap, first.y_label, first.limits.x_max), ("gray", "height", 2.0)
        )
        app._ask_panel = lambda *_args: None  # cancelled
        app._add_panel()
        self.assertEqual(len(app._panels), 2)
        app._select_panel(0)
        self.assertEqual(app._get("variable"), "rho")
        app._remove_panel()
        self.assertEqual([p.selection.variable for p in app._panels], ["velocity"])
        self.assertNoErrors()

    def test_copying_lines_leaves_the_other_variables_y_range_alone(self):
        app = self.app
        app.add_dataset(self.series("line")[0])
        app._ask_panel = lambda *_args: FieldSelection("velocity", (1,))
        app._add_panel()
        before = self.limits(0)
        app._copy_settings_to_all()
        self.assertEqual(self.limits(0), before)

    def test_apply_to_all_reaches_every_panel_with_what_changed(self):
        app = self.app
        app.add_dataset(self.series("image")[0])
        app._ask_panel = lambda *_args: FieldSelection("velocity", (0,))
        app._add_panel()
        app._set("apply_all", True)
        self.edit(show_ticks=False, reflect_x_min=True)
        for panel in app._panels:
            self.assertFalse(panel.settings.show_ticks)
            self.assertEqual(panel.settings.limits.x_min, -4.0)
        self.assertNoErrors()

    def test_lineout_controls(self):
        app = self.app
        app.add_dataset(self.series("image")[0])
        self.edit(as_lineout=True)
        self.assertEqual(self.limits().y_max, 7.0 + 0.03 * 5.0)  # 2, 3, 6, 7
        app._step_lineout(-1)
        self.assertEqual(app._get("lineout_position"), 0.0)
        self.edit(limit_x_max="3")
        self.edit(lineout_position=1.7)  # sliding keeps the view
        self.assertEqual(self.limits().x_max, 3.0)
        self.edit(lineout_direction="y")  # another axis: middle of it, new view
        self.assertEqual(app._get("lineout_position"), 2.0)
        self.assertEqual(self.limits().x_max, 2.0)
        self.edit(as_lineout=False)
        self.assertEqual(self.limits().x_max, 4.0)
        self.assertNoErrors()

    # -- value scale ------------------------------------------------------------------------

    def test_locked_scale_follows_typed_limits(self):
        app = self.app
        app.add_dataset(self.series("image")[0])
        app._set("lock_scale", True)
        app._lock_scale_changed()
        app._step_dump(1)
        self.assertEqual((self.limits().value_min, self.limits().value_max), (0.0, 7.0))
        self.edit(limit_value_max="50")
        app._step_dump(1)
        self.assertEqual(
            (self.limits().value_min, self.limits().value_max), (0.0, 50.0)
        )
        (panel,) = app._viewer.plot_request().panels
        self.assertEqual(panel.locked_range, (0.0, 50.0))

    def test_series_ranges_are_found_and_can_be_cancelled(self):
        app = self.app
        app.add_dataset(self.series("image")[0])
        progress = Progress()
        app._progress = self.reporting_to(progress)
        progress.cancelled = True
        app._find_series_ranges()
        self.assertFalse(app._get("lock_scale"))
        self.assertIn("cancelled", app._get("status"))
        progress.cancelled = False
        app._find_series_ranges()
        self.assertTrue(app._get("lock_scale"))
        self.assertEqual(self.limits().value_max, 27.0)
        self.assertIn("3 dumps", app._get("series_ranges"))

    # -- three-dimensional slices ----------------------------------------------------------

    def test_slices_and_scene(self):
        app = self.app
        app.add_dataset(self.series("volume")[0])
        viewer = app._viewer
        self.assertEqual(app._get("slice_position"), 1.0)
        app._step_slice(-1)
        self.assertEqual(viewer.slice_state.spec.position, 0.0)
        self.edit(limit_x_max="2")
        app._set("slice_position", 0.4)
        app._slice_edited()
        self.assertEqual(self.limits().x_max, 2.0)  # the view is kept
        self.assertEqual(viewer.scene_slices[0].spec.position, 0.4)
        app._scene_slice_add()
        self.assertEqual(app._selected_scene_slice(), 1)
        app._set("slice_plane", "yz")
        app._slice_edited()
        planes = [item.spec.plane.value for item in viewer.scene_slices]
        self.assertEqual(planes, ["xy", "yz"])  # only the selected one changed
        self.assertEqual(self.limits().x_max, 2.0)  # y of the yz plane
        app._set("scene_opacity", 0.5)
        app._scene_slice_update()
        self.assertEqual([s.opacity for s in viewer.scene_slices], [1.0, 0.5])
        app._select_scene_row(0)
        app._scene_slice_selected()
        self.assertEqual(app._get("slice_plane"), "xy")
        self.assertEqual(float(app._get("scene_opacity")), 1.0)
        app._set("scene_mode", True)
        app._scene_mode_changed()
        self.assertEqual(app.figure.axes[0].name, "3d")
        app._scene_slice_remove()
        self.assertEqual(len(viewer.scene_slices), 1)
        app._open_dump(self.series("image")[0])
        self.assertIs(viewer.render_mode, RenderMode.SLICE_2D)
        self.assertNoErrors()

    def test_the_scene_camera_follows_the_mouse_and_is_reset(self):
        app = self.app
        app.add_dataset(self.series("volume")[0])
        app._view_changed()  # as the toolbar's Home button does; not a scene
        app._set("scene_mode", True)
        app._scene_mode_changed()
        axis = app.figure.axes[0]
        axis.view_init(12.0, 34.0)
        app._view_changed(SimpleNamespace(inaxes=axis))
        self.assertEqual(app._viewer.camera.azimuth, 34.0)
        span = np.ptp(axis.get_xlim3d())
        self.assertTrue(app._zoom_scene(axis, 2.0))
        self.assertLess(np.ptp(app._viewer.camera.x_limits), span)
        app._step_dump(1)
        self.assertEqual(app.figure.axes[0].azim, 34.0)
        app._reset_scene_camera()
        self.assertEqual(app.figure.axes[0].azim, -60.0)

    def test_toolbar_rectangle_zoom_in_a_scene_saves_the_camera(self):
        app = self.app
        app.add_dataset(self.series("volume")[0])
        app._set("scene_mode", True)
        app._scene_mode_changed()
        app.figure.canvas.draw()
        toolbar = app.figure.canvas.toolbar
        axis = app.figure.axes[0]
        left, bottom, width, height = axis.bbox.bounds
        before = app._viewer.camera
        toolbar._zoom_info = SimpleNamespace(
            axes=(axis,), start_xy=(left + 0.2 * width, bottom + 0.2 * height), button=1
        )
        toolbar._cleanup_post_zoom = lambda: None
        toolbar.release_zoom(
            SimpleNamespace(
                x=left + 0.8 * width,
                y=bottom + 0.8 * height,
                key=None,
                inaxes=axis,
            )
        )
        self.assertNotEqual(app._viewer.camera, before)

    # -- playback ------------------------------------------------------------------------------

    def play(self):
        """Start playback with the timer replaced; returns the pending callbacks."""
        pending = []
        self.app._schedule = lambda name, delay, call: pending.append((name, call))
        self.app._unschedule = lambda name: None
        self.app._toggle_playback()
        return pending

    def test_playback_runs_to_the_end_or_loops(self):
        paths = self.series("image")
        self.app.add_dataset(paths[0])
        self.app._set("loop", False)
        pending = self.play()
        shown = []
        while pending:
            pending.pop()[1]()
            shown.append(self.app.current_path)
        self.assertEqual(shown, [paths[1], paths[2], paths[2]])
        self.assertFalse(self.app._playing)
        self.app._set("loop", True)
        (_name, frame), *_ = self.play()
        frame()
        self.assertEqual(self.app.current_path, paths[0])
        self.app._toggle_playback()
        self.assertFalse(self.app._playing)
        self.assertNoErrors()

    def test_an_unreadable_frame_stops_playback(self):
        paths = self.series("image")
        self.app.add_dataset(paths[0])
        del self.values[paths[1]]
        pending = self.play()
        pending.pop()[1]()
        self.assertFalse(self.app._playing)
        self.assertIn("Playback stopped", self.app._get("status"))
        self.assertEqual((len(self.messages), pending), (1, []))

    def test_a_single_dump_cannot_be_played_or_exported(self):
        self.app.add_dataset(self.series("image", 1)[0])
        self.app._toggle_playback()
        self.app._export_movie(self.root / "movie.gif")
        self.assertEqual(len(self.messages), 2)
        self.assertFalse(self.app._playing)

    def test_scheduled_calls_replace_pending_ones_and_can_be_cancelled(self):
        import time

        calls = []
        self.app._schedule("slice", 60000, lambda: calls.append("never"))
        self.app._schedule("slice", 1, lambda: calls.append("soon"))
        self.app._schedule("lineout", 1, lambda: calls.append("cancelled"))
        self.app._unschedule("lineout")
        deadline = time.monotonic() + 5.0
        while not calls and time.monotonic() < deadline:
            self.process_events()
        self.assertEqual(calls, ["soon"])

    # -- saving --------------------------------------------------------------------------------

    def test_save_figure_uses_the_chosen_options(self):
        paths = self.series("image")
        self.app.add_dataset(paths[0])
        asked = []

        def ask_path(title, directory, name, formats):
            asked.append((directory, name))
            return str(self.root / "plot")  # without an extension

        self.app._ask_save_path = ask_path
        self.app._ask_save_options = lambda _defaults: None  # cancelled
        self.app._save_figure()
        self.assertEqual(asked, [])
        options = {"format": "jpg", "dpi": 200.0, "quality": 60, "transparent": False}
        self.app._ask_save_options = lambda _defaults: options
        shown = self.app.figure.axes[0].images[0].get_array().shape
        self.app._save_figure()
        self.assertEqual(asked, [(self.root, "image.out1.00000_rho.jpg")])
        self.assertTrue((self.root / "plot.jpg").is_file())
        self.assertEqual(self.app.figure.axes[0].images[0].get_array().shape, shown)
        self.app._save_settings()
        self.assertEqual(self.start()._save_options, options)
        self.assertNoErrors()

    def test_movie_export_and_cancelling_it(self):
        self.app.add_dataset(self.series("image")[0])
        progress = Progress()
        self.app._progress = self.reporting_to(progress)
        target = self.root / "movie.gif"
        target.write_bytes(b"an earlier movie")
        progress.cancelled = True
        self.app._export_movie(target)
        self.assertEqual(target.read_bytes(), b"an earlier movie")
        self.assertEqual(self.app._get("status"), "Movie export cancelled")
        progress.cancelled = False
        self.app._export_movie(target)
        self.assertGreater(target.stat().st_size, 1000)
        self.assertEqual(list(self.root.glob(".*partial*")), [])
        self.assertNoErrors()

    # -- preferences ----------------------------------------------------------------------------

    def test_preferences_are_restored_and_damaged_ones_ignored(self):
        self.app._set("layout", "vertical")
        self.app._set("reverse_colormap", True)
        self.app._set("font_scale", 150)
        self.app._save_settings()
        app = self.start()
        self.assertEqual(app._get("layout"), "vertical")
        self.assertTrue(app._get("reverse_colormap"))
        self.assertEqual(float(app._get("font_scale")), 150.0)
        store = Preferences()
        for key in PREFERENCES:
            store.setValue("visualization/" + key, "nonsense")
        store.setValue("visualization/saveFigureOptions", "[broken")
        store.sync()
        app = self.start()  # must not raise
        for control, default, _convert in PREFERENCES.values():
            value = app._get(control)
            self.assertEqual(type(default)(value), default, control)

    def test_an_unfinished_entry_is_not_saved(self):
        self.app.controls["log_floor"].set("")
        self.app._save_settings()
        saved = json.loads((self.root / "home" / "preferences.json").read_text())
        self.assertEqual(saved["visualization/logFloor"], 1.0e-30)

    # -- hosts --------------------------------------------------------------------------------------

    def test_panel_specs_can_be_read_and_replaced(self):
        self.app.add_dataset(self.series("image")[0])
        (panel,) = self.app.panel_specs
        velocity = replace(panel, selection=FieldSelection("velocity", (1,)))
        self.app.set_panel_specs([panel, velocity])
        self.assertEqual(
            [spec.selection.variable for spec in self.app.panel_specs],
            ["rho", "velocity"],
        )
        self.assertEqual(self.limits(1).value_max, 0.0)
        limited = replace(
            velocity, settings=replace(panel.settings, limits=AxisLimits(x_max=2.0))
        )
        self.app.set_panel_specs([limited], fit=False)
        self.assertEqual(self.app._get("limit_x_max"), "2")
        self.assertEqual(self.app.figure.axes[0].get_xlim(), (0.0, 2.0))
        self.assertNoErrors()


class QtFrontendTest(_Scenarios, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            raise unittest.SkipTest("PySide6 is not installed") from None
        cls.application = QApplication.instance() or QApplication([])

    def make_app(self):
        from rshowlib.qt_app import ResultsViewerWidget

        widget = ResultsViewerWidget()
        self.addCleanup(widget.deleteLater)
        return widget

    def process_events(self):
        self.application.processEvents()


class TkFrontendTest(_Scenarios, unittest.TestCase):
    def make_app(self):
        try:
            import tkinter

            from rshowlib.tk_app import PhdfPlotGui

            app = PhdfPlotGui()
        except (ImportError, tkinter.TclError) as exc:
            self.skipTest("Tk is unavailable: {}".format(exc))
        app.withdraw()
        self.addCleanup(app.destroy)
        return app

    def process_events(self):
        self.app.update()


if __name__ == "__main__":
    unittest.main()
