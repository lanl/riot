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
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HAVE_QT = (
    importlib.util.find_spec("PySide6") is not None
    and importlib.util.find_spec("matplotlib") is not None
)
if HAVE_QT:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@unittest.skipUnless(HAVE_QT, "PySide6/matplotlib not installed")
class ColormapTest(unittest.TestCase):
    def test_exposes_every_registered_matplotlib_colormap(self) -> None:
        from matplotlib import colormaps

        from rshowlib.qt_app import DEFAULT_COLORMAP, available_colormaps

        choices = available_colormaps()

        self.assertEqual(set(choices), set(colormaps))
        self.assertEqual(len(choices), len(set(choices)))
        self.assertEqual(DEFAULT_COLORMAP, "inferno")
        self.assertEqual(choices[0], DEFAULT_COLORMAP)

    def test_colormap_migration_persists_for_subsequent_viewers(self) -> None:
        from rshowlib.qt_app import restore_colormap_setting

        class Settings:
            def __init__(self) -> None:
                self.values = {
                    "visualization/colormap": "plasma",
                    "visualization/colormapDefaultVersion": 3,
                }

            def value(self, key, default=None):
                return self.values.get(key, default)

            def setValue(self, key, value) -> None:
                self.values[key] = value

        settings = Settings()

        first = restore_colormap_setting(settings, "visualization")
        second = restore_colormap_setting(settings, "visualization")

        self.assertEqual(first, "inferno")
        self.assertEqual(second, "inferno")
        self.assertEqual(settings.values["visualization/colormap"], "inferno")


@unittest.skipUnless(HAVE_QT, "PySide6/matplotlib not installed")
class ResultsViewerTest(unittest.TestCase):

    def test_plot_appearance_uses_rshow_style_api(self) -> None:
        from rshowlib.qt_app import build_plot_appearance

        publication = SimpleNamespace(
            ticks="ticks", numbers="numbers", lighting="lighting"
        )
        rshow = SimpleNamespace(
            RSHOW_CAPABILITIES={"plot_appearance_v1"},
            publication_appearance=Mock(return_value=publication),
            PlotColors=Mock(return_value="colors"),
            PlotTypography=Mock(return_value="typography"),
            PlotStrokes=Mock(return_value="strokes"),
            GridStyle=Mock(return_value="grid"),
            PanelMargins=Mock(side_effect=lambda *values: values),
            PlotLayoutStyle=Mock(return_value="layout"),
            PlotAppearance=Mock(return_value="appearance"),
        )

        appearance = build_plot_appearance(rshow, "dark")

        self.assertEqual(appearance, "appearance")
        color_values = rshow.PlotColors.call_args.kwargs
        self.assertEqual(color_values["figure_background"], "#091321")
        self.assertEqual(
            color_values["axes_background"], color_values["figure_background"]
        )
        self.assertEqual(color_values["line_palette"][0], "#47d7b3")
        self.assertTrue(rshow.GridStyle.call_args.kwargs["visible"])
        one_dimensional, two_dimensional = [
            call.args for call in rshow.PanelMargins.call_args_list
        ]
        self.assertEqual(one_dimensional[2], 0.14)
        self.assertEqual(two_dimensional[2], 0.12)
        rshow.PlotAppearance.assert_called_once_with(
            colors="colors",
            typography="typography",
            strokes="strokes",
            grid="grid",
            layout="layout",
            rasterize_mesh=True,
            ticks="ticks",
            numbers="numbers",
            lighting="lighting",
        )

    def test_light_theme_uses_rshow_publication_appearance(self) -> None:
        from rshowlib.qt_app import build_plot_appearance

        publication = object()
        factory = Mock(return_value=publication)
        rshow = SimpleNamespace(
            RSHOW_CAPABILITIES={"plot_appearance_v1"},
            publication_appearance=factory,
        )

        self.assertIs(build_plot_appearance(rshow, "classic"), publication)
        factory.assert_called_once_with()

    def test_figure_export_uses_publication_dpi_with_legacy_fallback(self) -> None:
        from rshowlib.qt_app import (
            PUBLICATION_SAVE_DPI,
            save_publication_figure,
        )

        figure = object()
        destination = Path("figure.png")
        renderer = SimpleNamespace(refresh_rasters=Mock())
        modern_save = Mock()

        def save_with_dpi(figure_arg, destination_arg, dpi=None):
            modern_save(figure_arg, destination_arg, dpi=dpi)

        save_publication_figure(
            SimpleNamespace(save_figure=save_with_dpi),
            renderer,
            figure,
            destination,
        )

        renderer.refresh_rasters.assert_called_once_with(
            figure, dpi=PUBLICATION_SAVE_DPI
        )
        modern_save.assert_called_once_with(
            figure, destination, dpi=PUBLICATION_SAVE_DPI
        )

        legacy_save = Mock()

        def save_without_dpi(figure_arg, destination_arg):
            legacy_save(figure_arg, destination_arg)

        save_publication_figure(
            SimpleNamespace(save_figure=save_without_dpi),
            SimpleNamespace(),
            figure,
            destination,
        )
        legacy_save.assert_called_once_with(figure, destination)

    def test_plot_appearance_falls_back_for_older_rshow(self) -> None:
        from rshowlib.qt_app import (
            build_plot_appearance,
            supports_viewer_orchestration,
        )

        self.assertIsNone(
            build_plot_appearance(SimpleNamespace(RSHOW_CAPABILITIES=set()), "dark")
        )
        self.assertFalse(
            supports_viewer_orchestration(
                SimpleNamespace(RSHOW_CAPABILITIES={"viewer_orchestration_v1"})
            )
        )
        self.assertTrue(
            supports_viewer_orchestration(
                SimpleNamespace(
                    RSHOW_CAPABILITIES={"viewer_orchestration_v1"},
                    RshowViewer=object,
                )
            )
        )

    def test_plot_request_uses_shared_viewer_orchestration(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        def control(value):
            widget = Mock()
            widget.currentData.return_value = value
            widget.currentText.return_value = value
            widget.text.return_value = str(value)
            widget.isChecked.return_value = bool(value)
            widget.value.return_value = value
            return widget

        request = object()
        controller = Mock()
        controller.slice_state = None
        controller.plot_request.return_value = request
        rshow = SimpleNamespace(
            RSHOW_CAPABILITIES={"viewer_orchestration_v1", "fast_amr_rendering_v1"},
            PanelLayout=SimpleNamespace(
                AUTO="auto", HORIZONTAL="horizontal", VERTICAL="vertical"
            ),
            AxisLimits=Mock(return_value="limits"),
            PlotStyle=lambda **values: SimpleNamespace(**values),
        )
        primary = SimpleNamespace(variable="rho", indices=())
        panels = [
            SimpleNamespace(
                selection=primary,
                settings=SimpleNamespace(
                    colormap="viridis",
                    logarithmic=False,
                    show_block_outlines=False,
                    equal_aspect=True,
                    limits="limits",
                ),
            )
        ]
        viewer = SimpleNamespace(
            _rshow=rshow,
            _viewer=controller,
            _panels=panels,
            _store_controls=Mock(),
            layout_mode=control("auto"),
            colormap=control("viridis"),
            reverse_colormap=control(False),
            font_scale=control(100.0),
            _activate_text_rendering=lambda: "standard",
            log_scale=control(False),
            log_floor=control("1e-30"),
            block_outlines=control(False),
            equal_aspect=control(True),
            auto_style=control(True),
            font_size=control(14.0),
            fast_render=control(True),
            lock_value_scale=control(True),
            theme=control("classic"),
            limit_editors={
                name: control("")
                for name in (
                    "x_min",
                    "x_max",
                    "y_min",
                    "y_max",
                    "value_min",
                    "value_max",
                )
            },
        )

        self.assertIs(ResultsViewerWidget._plot_request(viewer), request)
        controller.set_panels.assert_called_once_with(tuple(panels))
        self.assertTrue(controller.set_style.call_args.args[0].fast_render)
        controller.set_value_scale_locked.assert_called_once_with(True)

    def test_fresh_render_resets_rshow_layout_memory(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        viewer = SimpleNamespace(_renderer=Mock(), figure=object(), _render=Mock())

        ResultsViewerWidget._render_fresh(viewer)

        viewer._renderer.reset_layout.assert_called_once_with(viewer.figure)
        viewer._render.assert_called_once_with()

    def test_log_scale_uses_shared_spatial_limit_preservation(self) -> None:
        from rshowlib import PanelSettings, PanelSpec
        from rshowlib.qt_app import ResultsViewerWidget

        controller = Mock()
        spec = PanelSpec(SimpleNamespace(variable="rho", indices=()), PanelSettings())
        viewer = SimpleNamespace(
            _session=SimpleNamespace(dataset=object()),
            _viewer=controller,
            _updating=False,
            _panels=[spec],
            _current_panel=0,
            _store_controls=Mock(),
            _targets=lambda _group: [0],
            _carry_changes=Mock(),
            _auto_ranges=Mock(),
            _show_error=Mock(),
        )

        ResultsViewerWidget._log_changed(viewer, True)

        controller.clear_locked_ranges.assert_called_once_with()
        viewer._auto_ranges.assert_called_once_with(
            preserve_spatial_limits=True, panels=[0]
        )

    def test_auto_ranges_ask_the_viewer_for_each_panel(self) -> None:
        from rshowlib import AxisLimits, PanelSettings, PanelSpec
        from rshowlib.qt_app import ResultsViewerWidget

        selections = [SimpleNamespace(variable=name, indices=()) for name in "ab"]
        ranges = SimpleNamespace(limits=AxisLimits(1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        controller = Mock()
        controller.panels = [SimpleNamespace(selection=item) for item in selections]
        controller.suggested_ranges.return_value = ranges
        viewer = SimpleNamespace(
            _session=SimpleNamespace(dataset=object()),
            _viewer=controller,
            _panels=[PanelSpec(item, PanelSettings()) for item in selections],
            _plot_request=Mock(),
            _load_panel_controls=Mock(),
            _render_fresh=Mock(),
            _show_error=Mock(),
        )

        ResultsViewerWidget._auto_ranges(
            viewer, preserve_spatial_limits=True, panels=[1]
        )

        controller.suggested_ranges.assert_called_once_with(
            selections[1], preserve_spatial_limits=True, panel=1
        )
        self.assertEqual(viewer._panels[1].settings.limits, ranges.limits)
        self.assertEqual(viewer._panels[0].settings.limits, AxisLimits())
        viewer._render_fresh.assert_called_once_with()

    def test_scene_mode_delegates_to_shared_viewer(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        scene_mode = object()
        slice_mode = object()
        controller = Mock()
        controller.slice_state = object()
        viewer = SimpleNamespace(
            _viewer=controller,
            _rshow=SimpleNamespace(
                RenderMode=SimpleNamespace(SCENE_3D=scene_mode, SLICE_2D=slice_mode)
            ),
            _sync_scene_controls=Mock(),
            _auto_ranges=Mock(),
            _show_error=Mock(),
        )

        ResultsViewerWidget._scene_mode_changed(viewer, True)

        controller.set_render_mode.assert_called_once_with(scene_mode)
        viewer._sync_scene_controls.assert_called_once_with()
        viewer._auto_ranges.assert_called_once_with()

    def test_slice_plane_change_updates_and_renders_immediately(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        state = object()
        controller = Mock(slice_state=object())
        controller.set_slice.return_value = state
        viewer = SimpleNamespace(
            _updating=False,
            _viewer=controller,
            slice_plane=SimpleNamespace(currentData=lambda: "xz"),
            slice_swap_axes=SimpleNamespace(isChecked=lambda: False),
            _update_selected_scene_slice=Mock(),
            _sync_slice_controls=Mock(),
            _auto_ranges=Mock(),
            _show_error=Mock(),
        )

        ResultsViewerWidget._slice_plane_changed(viewer, 1)

        controller.set_slice.assert_called_once_with(
            "xz", swap_axes=False, reset_position=True
        )
        viewer._update_selected_scene_slice.assert_called_once_with(state)
        viewer._sync_slice_controls.assert_called_once_with()
        viewer._auto_ranges.assert_called_once_with()

    def test_typed_slice_position_is_committed_and_rendered(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        state = object()
        controller = Mock(slice_state=object())
        controller.set_slice.return_value = state
        position = Mock()
        position.value.return_value = 0.375
        viewer = SimpleNamespace(
            _updating=False,
            _viewer=controller,
            slice_plane=SimpleNamespace(currentData=lambda: "yz"),
            slice_position=position,
            slice_swap_axes=SimpleNamespace(isChecked=lambda: True),
            _update_selected_scene_slice=Mock(),
            _sync_slice_controls=Mock(),
            _auto_ranges=Mock(),
            _show_error=Mock(),
        )

        ResultsViewerWidget._slice_changed(viewer)

        position.interpretText.assert_called_once_with()
        controller.set_slice.assert_called_once_with("yz", 0.375, True)
        viewer._update_selected_scene_slice.assert_called_once_with(state)
        viewer._sync_slice_controls.assert_called_once_with()
        viewer._auto_ranges.assert_called_once_with()

    def test_slice_slider_updates_position_and_debounces_render(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        controller = Mock(slice_state=object())
        viewer = SimpleNamespace(
            _updating=False,
            _viewer=controller,
            _slice_slider_minimum=-2.0,
            _slice_slider_maximum=6.0,
            slice_position=Mock(),
            slice_timer=Mock(),
        )

        ResultsViewerWidget._slice_slider_moved(viewer, 2500)

        viewer.slice_position.setValue.assert_called_once_with(0.0)
        viewer.slice_timer.start.assert_called_once_with()

    def test_selecting_stored_slice_activates_and_renders_it_in_2d(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        slice_mode = object()
        item = SimpleNamespace(opacity=0.4)
        controller = Mock(
            scene_slices=(item,),
            render_mode=slice_mode,
        )
        viewer = SimpleNamespace(
            _viewer=controller,
            _rshow=SimpleNamespace(RenderMode=SimpleNamespace(SLICE_2D=slice_mode)),
            scene_opacity=Mock(),
            _sync_slice_controls=Mock(),
            _auto_ranges=Mock(),
            _show_error=Mock(),
        )

        ResultsViewerWidget._scene_slice_selected(viewer, 0)

        controller.activate_scene_slice.assert_called_once_with(0)
        viewer.scene_opacity.setValue.assert_called_once_with(0.4)
        viewer._sync_slice_controls.assert_called_once_with()
        viewer._auto_ranges.assert_called_once_with()
        viewer._show_error.assert_not_called()

    def test_slice_editor_updates_selected_stored_slice_in_2d_mode(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        scene_mode = object()
        slice_mode = object()
        spec = object()
        controller = Mock(render_mode=slice_mode, scene_slices=(object(),))
        viewer = SimpleNamespace(
            _viewer=controller,
            _rshow=SimpleNamespace(
                RSHOW_CAPABILITIES={"three_dimensional_scene_v1"},
                RenderMode=SimpleNamespace(
                    SCENE_3D=scene_mode,
                    SLICE_2D=slice_mode,
                ),
            ),
            scene_slices=SimpleNamespace(currentRow=lambda: 0),
            scene_opacity=SimpleNamespace(value=lambda: 0.6),
        )

        ResultsViewerWidget._update_selected_scene_slice(
            viewer, SimpleNamespace(spec=spec)
        )

        controller.update_scene_slice.assert_called_once_with(0, spec, 0.6)

    def test_stored_slices_keep_their_plane_and_position_when_switching(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        class Plane:
            def __init__(self, value: str) -> None:
                self.value = value

        class Controller:
            def __init__(self) -> None:
                self.render_mode = slice_mode
                self.scene_slices = (
                    SimpleNamespace(
                        spec=SimpleNamespace(
                            plane=Plane("xy"), position=0.25, swap_axes=False
                        ),
                        opacity=1.0,
                    ),
                    SimpleNamespace(
                        spec=SimpleNamespace(
                            plane=Plane("yz"), position=0.75, swap_axes=True
                        ),
                        opacity=0.5,
                    ),
                )
                self.slice_state = None

            def update_scene_slice(self, index, spec, opacity):
                items = list(self.scene_slices)
                items[index] = SimpleNamespace(spec=spec, opacity=opacity)
                self.scene_slices = tuple(items)

            def activate_scene_slice(self, index):
                self.slice_state = SimpleNamespace(spec=self.scene_slices[index].spec)
                return self.slice_state

        class SceneList:
            def __init__(self) -> None:
                self.row = 0
                self.items = []

            def currentRow(self):
                return self.row

            def blockSignals(self, _blocked):
                return False

            def clear(self):
                self.items.clear()

            def addItem(self, text):
                self.items.append(text)

            def count(self):
                return len(self.items)

            def setCurrentRow(self, row):
                self.row = row

        slice_mode = object()
        scene_mode = object()
        controller = Controller()
        scene_list = SceneList()
        viewer = SimpleNamespace(
            _viewer=controller,
            _rshow=SimpleNamespace(
                RSHOW_CAPABILITIES={"three_dimensional_scene_v1"},
                RenderMode=SimpleNamespace(
                    SCENE_3D=scene_mode,
                    SLICE_2D=slice_mode,
                ),
            ),
            scene_slices=scene_list,
            scene_opacity=Mock(value=lambda: 0.8),
            _sync_slice_controls=Mock(),
            _auto_ranges=Mock(),
            _show_error=Mock(),
        )
        updated = SimpleNamespace(
            spec=SimpleNamespace(plane=Plane("xz"), position=0.4, swap_axes=False)
        )

        ResultsViewerWidget._update_selected_scene_slice(viewer, updated)
        ResultsViewerWidget._refresh_scene_slices(viewer)
        scene_list.row = 1
        ResultsViewerWidget._scene_slice_selected(viewer, 1)
        second_spec = controller.slice_state.spec
        scene_list.row = 0
        ResultsViewerWidget._scene_slice_selected(viewer, 0)
        first_spec = controller.slice_state.spec

        self.assertEqual(scene_list.items[0], "xz  y=0.4  opacity=0.8")
        self.assertEqual(scene_list.items[1], "yz  x=0.75  opacity=0.5")
        self.assertEqual((second_spec.plane.value, second_spec.position), ("yz", 0.75))
        self.assertEqual((first_spec.plane.value, first_spec.position), ("xz", 0.4))
        viewer._show_error.assert_not_called()

    def test_mouse_rotation_is_saved_as_shared_camera_state(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        scene_mode = object()
        camera = object()
        axis = Mock()
        axis.name = "3d"
        axis.elev = 15.0
        axis.azim = 25.0
        axis.roll = 5.0
        axis.get_xlim3d.return_value = (1.0, 2.0)
        axis.get_ylim3d.return_value = (3.0, 4.0)
        axis.get_zlim3d.return_value = (5.0, 6.0)
        controller = Mock(render_mode=scene_mode)
        rshow = SimpleNamespace(
            RSHOW_CAPABILITIES={"three_dimensional_scene_v1"},
            RenderMode=SimpleNamespace(SCENE_3D=scene_mode),
            CameraState=Mock(return_value=camera),
        )
        viewer = SimpleNamespace(
            _viewer=controller,
            _rshow=rshow,
            figure=SimpleNamespace(axes=[axis]),
            fast_render=Mock(),
            _renderer=Mock(),
            canvas=Mock(),
        )

        ResultsViewerWidget._view_changed(viewer, SimpleNamespace(inaxes=axis))

        rshow.CameraState.assert_called_once_with(
            15.0,
            25.0,
            5.0,
            (1.0, 2.0),
            (3.0, 4.0),
            (5.0, 6.0),
        )
        controller.set_camera.assert_called_once_with(camera)

    def test_scene_scroll_uses_shared_zoom_and_saves_camera(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        scene_mode = object()
        axis = object()
        renderer = Mock()
        renderer.zoom_3d_axis.return_value = True
        viewer = SimpleNamespace(
            _viewer=Mock(render_mode=scene_mode),
            _rshow=SimpleNamespace(
                RSHOW_CAPABILITIES={"three_dimensional_scene_v1"},
                RenderMode=SimpleNamespace(SCENE_3D=scene_mode),
            ),
            _renderer=renderer,
            _view_changed=Mock(),
            navigation=Mock(),
            canvas=Mock(),
        )
        event = SimpleNamespace(inaxes=axis, step=1.5)

        ResultsViewerWidget._view_scrolled(viewer, event)

        renderer.zoom_3d_axis.assert_called_once_with(axis, 1.5)
        viewer._view_changed.assert_called_once_with(event)
        viewer.navigation.push_current.assert_called_once_with()
        viewer.canvas.draw_idle.assert_called_once_with()

    def test_scene_trackpad_scroll_normalizes_pixel_delta(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        scene_mode = object()
        renderer = Mock()
        renderer.zoom_3d_axis.return_value = True
        pixel_delta = SimpleNamespace(isNull=lambda: False)
        viewer = SimpleNamespace(
            _viewer=Mock(render_mode=scene_mode),
            _rshow=SimpleNamespace(
                RSHOW_CAPABILITIES={"three_dimensional_scene_v1"},
                RenderMode=SimpleNamespace(SCENE_3D=scene_mode),
            ),
            _renderer=renderer,
            _view_changed=Mock(),
            navigation=Mock(),
            canvas=Mock(),
        )
        event = SimpleNamespace(
            inaxes=object(),
            step=30.0,
            guiEvent=SimpleNamespace(pixelDelta=lambda: pixel_delta),
        )

        ResultsViewerWidget._view_scrolled(viewer, event)

        self.assertEqual(renderer.zoom_3d_axis.call_args.args[1], 3.0)

    def test_dark_theme_customizer_hides_grid_for_image_plots(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        two_dimensional = object()
        axis = Mock()
        viewer = SimpleNamespace(
            theme=Mock(),
            _rshow=SimpleNamespace(
                PlotDimension=SimpleNamespace(TWO_D=two_dimensional)
            ),
        )
        viewer.theme.currentData.return_value = "dark"
        artifacts = SimpleNamespace(
            data_axes=(axis,),
            dimension=two_dimensional,
        )

        ResultsViewerWidget._customize_render(viewer, artifacts, None)

        axis.set_axisbelow.assert_called_once_with(True)
        axis.grid.assert_called_once_with(False, axis="both", which="both")

    def test_visualization_error_stops_playback_before_showing_dialog(self) -> None:
        from rshowlib.qt_app import ResultsViewerWidget

        play_timer = Mock()
        play_timer.isActive.return_value = True
        viewer = SimpleNamespace(
            _showing_error=False,
            play_timer=play_timer,
            play_button=Mock(),
            resize_timer=Mock(),
            status_label=Mock(),
        )
        viewer._pause_playback = MethodType(ResultsViewerWidget._pause_playback, viewer)

        with patch("rshowlib.qt_app.QMessageBox.warning") as warning:
            ResultsViewerWidget._show_error(
                viewer, "Plot results", ValueError("bad frame")
            )

        play_timer.stop.assert_called_once_with()
        viewer.resize_timer.stop.assert_called_once_with()
        viewer.play_button.setText.assert_called_once_with("Play")
        viewer.status_label.setText.assert_called_once_with(
            "Playback stopped · bad frame"
        )
        warning.assert_called_once_with(viewer, "Plot results", "bad frame")

    def test_navigation_home_back_forward_call_view_changed_without_an_event(self):
        from rshowlib.qt_app import ResultsViewerWidget

        viewer = SimpleNamespace(
            _viewer=None,
            fast_render=Mock(isChecked=Mock(return_value=False)),
            _renderer=Mock(),
            figure=Mock(axes=[]),
            canvas=Mock(),
        )
        # The toolbar's Home/Back/Forward buttons invoke the callback with no arguments.
        ResultsViewerWidget._view_changed(viewer)
        viewer.canvas.draw_idle.assert_not_called()

    def test_a_very_long_status_message_does_not_widen_the_window(self):
        from PySide6.QtWidgets import (
            QApplication,
            QLabel,
            QSizePolicy,
            QVBoxLayout,
            QWidget,
        )

        QApplication.instance() or QApplication([])
        # The viewer's status label uses an Ignored horizontal size policy; check
        # that this keeps long text from raising the container's minimum width.
        label = QLabel()
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        label.setMinimumWidth(0)
        host = QWidget()
        QVBoxLayout(host).addWidget(label)
        narrow = host.minimumSizeHint().width()
        label.setText("error " * 5000)
        self.assertEqual(host.minimumSizeHint().width(), narrow)

    def test_three_dimensional_rectangle_zoom_uses_rshow_helper(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from types import SimpleNamespace

        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from PySide6.QtWidgets import QApplication, QWidget

        from rshowlib.qt_app import RshowNavigationToolbar

        QApplication.instance() or QApplication([])
        parent = QWidget()
        canvas = FigureCanvasQTAgg(Figure())
        renderer = MagicMock()
        changed = MagicMock()
        toolbar = RshowNavigationToolbar(canvas, parent, renderer, changed)
        axis = SimpleNamespace(name="3d")
        toolbar._zoom_info = SimpleNamespace(
            axes=(axis,), start_xy=(10.0, 20.0), button=1
        )
        toolbar._cleanup_post_zoom = MagicMock()
        toolbar.push_current = MagicMock()
        event = SimpleNamespace(x=80.0, y=90.0, key=None)

        toolbar.release_zoom(event)

        renderer.zoom_3d_axis_to_rectangle.assert_called_once_with(
            axis, (10.0, 20.0, 80.0, 90.0), "in", None
        )
        toolbar._cleanup_post_zoom.assert_called_once_with()
        toolbar.push_current.assert_called_once_with()
        changed.assert_called_once_with(event)
        toolbar.close()
        parent.close()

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


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()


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
        self.widget._session = self.viewer.session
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

    def test_open_dialog_starts_in_the_last_series_even_after_it_was_closed_or_deleted(self):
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
        self.widget._session = viewer.session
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
