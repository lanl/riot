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

"""PySide6 front end for the rshow PHDF viewer.

``ResultsViewerWidget`` is an embeddable ``QWidget``; applications such as RiotUI
use it directly (optionally subclassing it) instead of re-implementing the viewer.
``main`` runs it as a standalone window. Importing this module requires PySide6 and
matplotlib; the rest of ``rshowlib`` does not.
"""

from __future__ import annotations

import importlib
import inspect
import math
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QSettings, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

DARK_PLOT_BACKGROUND = "#091321"
DARK_AXES_BACKGROUND = DARK_PLOT_BACKGROUND
LEGACY_THEME_IDS = {"riotui-dark": "dark"}
DEFAULT_COLORMAP = "gist_earth"
COLORMAP_DEFAULT_VERSION = 4
PUBLICATION_SAVE_DPI = 600.0
SCIENTIFIC_NUMBER_PATTERN = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d*)?$"
)
SLICE_SLIDER_STEPS = 10000


def available_colormaps() -> tuple[str, ...]:
    from matplotlib import colormaps

    preferred = (DEFAULT_COLORMAP, "viridis", "plasma", "inferno", "magma", "cividis")
    registered = set(colormaps)
    leading = tuple(name for name in preferred if name in registered)
    remaining = tuple(sorted(registered - set(leading), key=str.casefold))
    return leading + remaining


def restore_colormap_setting(settings: QSettings, prefix: str) -> str:
    colormap_key = "{}/colormap".format(prefix)
    version_key = "{}/colormapDefaultVersion".format(prefix)
    colormap = str(settings.value(colormap_key, DEFAULT_COLORMAP))
    version = int(settings.value(version_key, 1))
    if version < COLORMAP_DEFAULT_VERSION:
        colormap = DEFAULT_COLORMAP
        settings.setValue(colormap_key, colormap)
    settings.setValue(version_key, COLORMAP_DEFAULT_VERSION)
    return colormap


def _optional_float(editor: QLineEdit) -> Optional[float]:
    text = editor.text().strip()
    return None if not text else float(text)


def supports_plot_appearance(rshow: ModuleType) -> bool:
    capabilities = getattr(rshow, "RSHOW_CAPABILITIES", ())
    return "plot_appearance_v1" in capabilities


def supports_render_customizer(rshow: ModuleType) -> bool:
    capabilities = getattr(rshow, "RSHOW_CAPABILITIES", ())
    return "render_customizer_v1" in capabilities


def supports_viewer_orchestration(rshow: ModuleType) -> bool:
    capabilities = getattr(rshow, "RSHOW_CAPABILITIES", ())
    return "viewer_orchestration_v1" in capabilities and hasattr(rshow, "RshowViewer")


def supports_capability(rshow: ModuleType, capability: str) -> bool:
    return capability in getattr(rshow, "RSHOW_CAPABILITIES", ())


def build_plot_appearance(rshow: ModuleType, theme: str) -> Optional[Any]:
    if not supports_plot_appearance(rshow):
        return None
    publication_factory = getattr(rshow, "publication_appearance", None)
    publication = publication_factory() if callable(publication_factory) else None
    if theme != "dark":
        return publication
    colors = rshow.PlotColors(
        figure_background=DARK_PLOT_BACKGROUND,
        axes_background=DARK_AXES_BACKGROUND,
        text="#d8e5f3",
        title="#f4f8fc",
        axis_label="#c2d1e0",
        tick="#91a6bd",
        spine="#3a526e",
        grid="#38516d",
        block_outline="#8aa2ba",
        colorbar_outline="#49637f",
        line_palette=(
            "#47d7b3",
            "#68b5ff",
            "#ffad66",
            "#d895ff",
            "#f4d35e",
            "#ff7085",
            "#65d9e8",
            "#b7c7d8",
        ),
        colormap_bad=DARK_AXES_BACKGROUND,
        colormap_under="#17263a",
        colormap_over="#f4d35e",
    )
    typography = rshow.PlotTypography(
        font_family=("DejaVu Sans",),
        title_weight="bold",
        axis_label_weight="normal",
    )
    strokes = rshow.PlotStrokes(
        data_line_width=1.8,
        block_outline_width=0.65,
        spine_width=0.8,
        colorbar_outline_width=0.8,
        major_tick_width=0.8,
        minor_tick_width=0.6,
        major_tick_length=4.5,
        minor_tick_length=2.5,
    )
    grid = rshow.GridStyle(
        visible=True,
        axis="both",
        which="major",
        line_style="--",
        line_width=0.65,
        alpha=0.38,
    )
    layout = rshow.PlotLayoutStyle(
        one_dimensional=rshow.PanelMargins(0.105, 0.965, 0.14, 0.90, 0.30, 0.19),
        two_dimensional=rshow.PanelMargins(0.08, 0.875, 0.12, 0.90, 0.38, 0.18),
        title_y=0.975,
        colorbar_size=0.035,
        colorbar_padding=0.025,
    )
    appearance_values = {
        "colors": colors,
        "typography": typography,
        "strokes": strokes,
        "grid": grid,
        "layout": layout,
        "rasterize_mesh": True,
    }
    if publication is not None:
        for name in ("ticks", "numbers", "lighting"):
            value = getattr(publication, name, None)
            if value is not None:
                appearance_values[name] = value
    return rshow.PlotAppearance(**appearance_values)


def save_publication_figure(
    rshow: ModuleType, renderer: Any, figure: Any, destination: Path
) -> None:
    refresh = getattr(renderer, "refresh_rasters", None)
    if callable(refresh):
        refresh(figure, dpi=PUBLICATION_SAVE_DPI)
    try:
        parameters = inspect.signature(rshow.save_figure).parameters.values()
        accepts_dpi = any(
            parameter.name == "dpi" or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
    except (TypeError, ValueError):
        accepts_dpi = False
    options = {"dpi": PUBLICATION_SAVE_DPI} if accepts_dpi else {}
    rshow.save_figure(figure, destination, **options)


class ScientificDoubleSpinBox(QDoubleSpinBox):
    def validate(self, text: str, position: int):
        stripped = text.strip()
        if stripped in {"", "+", "-", ".", "+.", "-."}:
            return QValidator.State.Intermediate, text, position
        if not SCIENTIFIC_NUMBER_PATTERN.fullmatch(stripped):
            return QValidator.State.Invalid, text, position
        if stripped.lower().endswith(("e", "e+", "e-")):
            return QValidator.State.Intermediate, text, position
        value = float(stripped)
        state = (
            QValidator.State.Acceptable
            if math.isfinite(value) and self.minimum() <= value <= self.maximum()
            else QValidator.State.Intermediate
        )
        return state, text, position

    def valueFromText(self, text: str) -> float:
        return float(text.strip())

    def textFromValue(self, value: float) -> str:
        return "{:.15g}".format(value)


class RshowNavigationToolbar(NavigationToolbar2QT):
    def __init__(self, canvas: Any, parent: QWidget, renderer: Any, view_changed: Any):
        self._renderer = renderer
        self._view_changed = view_changed
        super().__init__(canvas, parent)

    def home(self, *args: Any) -> None:
        super().home(*args)
        self._view_changed()

    def back(self, *args: Any) -> None:
        super().back(*args)
        self._view_changed()

    def forward(self, *args: Any) -> None:
        super().forward(*args)
        self._view_changed()

    def release_zoom(self, event: Any) -> None:
        info = self._zoom_info
        rectangle_zoom = getattr(self._renderer, "zoom_3d_axis_to_rectangle", None)
        if (
            info is None
            or not callable(rectangle_zoom)
            or not any(getattr(axis, "name", None) == "3d" for axis in info.axes)
        ):
            super().release_zoom(event)
            self._view_changed(event)
            return
        start_x, start_y = info.start_xy
        if abs(event.x - start_x) < 5 or abs(event.y - start_y) < 5:
            self._cleanup_post_zoom()
            return
        direction = "in" if info.button == 1 else "out"
        for axis in info.axes:
            if getattr(axis, "name", None) == "3d":
                rectangle_zoom(
                    axis,
                    (start_x, start_y, event.x, event.y),
                    direction,
                    event.key,
                )
            else:
                axis._set_view_from_bbox(
                    (start_x, start_y, event.x, event.y), direction, event.key
                )
        self._cleanup_post_zoom()
        self.push_current()
        self._view_changed(event)


class PanelDialog(QDialog):
    def __init__(
        self,
        rshow: ModuleType,
        dataset: Any,
        parent: QWidget,
        selection: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self._rshow = rshow
        self._dataset = dataset
        self.setWindowTitle("Edit panel" if selection is not None else "Add panel")
        layout = QFormLayout(self)
        self.variable = QComboBox()
        for variable in dataset.info.variables:
            self.variable.addItem(variable.name)
        layout.addRow("Variable", self.variable)
        self.indices = QLineEdit()
        layout.addRow("Selector indices", self.indices)
        self.shape = QLabel()
        self.shape.setWordWrap(True)
        layout.addRow("Field shape", self.shape)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        buttons.accepted.connect(self._accept_selection)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.variable.currentTextChanged.connect(self._variable_changed)
        if selection is not None:
            self.variable.setCurrentText(selection.variable)
            self.indices.setText(rshow.format_indices(selection.indices))
            self._variable_changed(selection.variable, reset=False)
        else:
            self._variable_changed(self.variable.currentText())

    def _variable_changed(self, name: str, reset: bool = True) -> None:
        if not name:
            return
        info = self._dataset.variable_info(name)
        self.shape.setText(
            "{} · selectable axes {}".format(
                info.shape, info.selectable_shape or "none"
            )
        )
        if reset:
            self.indices.setText(",".join("0" for _ in info.selectable_shape))

    def selection(self) -> Any:
        info = self._dataset.variable_info(self.variable.currentText())
        return self._rshow.FieldSelection(
            info.name,
            self._rshow.parse_indices(self.indices.text(), len(info.selectable_shape)),
        )

    def _accept_selection(self) -> None:
        try:
            self.selection()
        except Exception as exc:
            QMessageBox.warning(self, "Panel selection", str(exc))
            return
        self.accept()


class ResultsViewerWidget(QWidget):
    SETTINGS_PREFIX = "visualization"
    dump_changed = Signal(str)

    def __init__(
        self,
        initial_dump: Optional[Path] = None,
        rshow: Optional[ModuleType] = None,
        parent: Optional[QWidget] = None,
        settings: Optional[QSettings] = None,
    ) -> None:
        super().__init__(parent)
        rshow = rshow if rshow is not None else importlib.import_module(__package__)
        self._rshow = rshow
        self._settings = settings or QSettings()
        self._viewer = (
            rshow.RshowViewer() if supports_viewer_orchestration(rshow) else None
        )
        self._session = (
            self._viewer.session if self._viewer is not None else rshow.RshowSession()
        )
        if supports_render_customizer(rshow):
            self._renderer = rshow.RshowRenderer(customizer=self._customize_render)
        else:
            self._renderer = rshow.RshowRenderer()
        self._additional_panels: List[Any] = []
        self._updating = False
        self._showing_error = False
        self._suspended_path: Optional[Path] = None
        self._suspended_signature: Optional[tuple[int, int]] = None

        self.figure = Figure(figsize=(8, 7), dpi=100, constrained_layout=False)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("button_release_event", self._view_changed)
        self.canvas.mpl_connect("scroll_event", self._view_scrolled)
        self.navigation = RshowNavigationToolbar(
            self.canvas, self, self._renderer, self._view_changed
        )
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_next)
        self.resize_timer = QTimer(self)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.timeout.connect(self._render_if_open)
        self.slice_timer = QTimer(self)
        self.slice_timer.setSingleShot(True)
        self.slice_timer.setInterval(80)
        self.slice_timer.timeout.connect(self._slice_changed)
        self._slice_slider_minimum = 0.0
        self._slice_slider_maximum = 1.0
        self._create_workspace()
        self._restore_settings()
        if initial_dump is not None:
            self._open_dump(Path(initial_dump))
        else:
            self.status_label.setText("Choose a PHDF dump to begin")

    @property
    def current_path(self) -> Optional[Path]:
        info = self._session.dump_info
        return self._suspended_path if info is None else info.path

    @property
    def file_access_suspended(self) -> bool:
        return self._suspended_path is not None

    def suspend_file_access(self) -> bool:
        path = self.current_path
        if path is None:
            return False
        self._pause_playback()
        self._session.close()
        viewer = getattr(self, "_viewer", None)
        if viewer is not None:
            viewer.clear_comparison()
            self._sync_comparison_label()
        self._suspended_path = path
        self._suspended_signature = self._file_signature(path)
        self.status_label.setText("Waiting for the local run to finish…")
        return True

    def resume_file_access(self) -> None:
        path = self._suspended_path
        if path is None:
            return
        if self._file_signature(path) == self._suspended_signature:
            self._open_dump(path)
        else:
            self.status_label.setText(
                "Source result was replaced by the run · open it again to load the new dataset"
            )

    def open_result(self, path: Path) -> None:
        self._open_dump(path)

    @staticmethod
    def _file_signature(path: Path) -> Optional[tuple[int, int]]:
        try:
            stat = path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _create_workspace(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setMinimumWidth(310)
        controls_scroll.setMaximumWidth(390)
        controls = QWidget()
        controls_scroll.setWidget(controls)
        controls_layout = QVBoxLayout(controls)

        file_row = QHBoxLayout()
        open_button = QPushButton("Open dump…")
        open_button.clicked.connect(self._choose_dump)
        file_row.addWidget(open_button)
        reload_button = QPushButton("Reload")
        reload_button.clicked.connect(self._reload_dump)
        file_row.addWidget(reload_button)
        controls_layout.addLayout(file_row)

        self.dump_combo = QComboBox()
        self.dump_combo.currentIndexChanged.connect(self._dump_selected)
        controls_layout.addWidget(self._labeled("Dump", self.dump_combo))
        navigation_row = QHBoxLayout()
        previous = QPushButton("Previous")
        previous.clicked.connect(lambda: self._step_dump(-1))
        navigation_row.addWidget(previous)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self._toggle_playback)
        navigation_row.addWidget(self.play_button)
        next_button = QPushButton("Next")
        next_button.clicked.connect(lambda: self._step_dump(1))
        navigation_row.addWidget(next_button)
        controls_layout.addLayout(navigation_row)
        playback_row = QHBoxLayout()
        self.fps = QDoubleSpinBox()
        self.fps.setRange(0.1, 120.0)
        self.fps.setDecimals(1)
        self.fps.setValue(5.0)
        self.fps.valueChanged.connect(self._update_playback_interval)
        playback_row.addWidget(QLabel("FPS"))
        playback_row.addWidget(self.fps)
        self.loop = QCheckBox("Loop")
        self.loop.setChecked(True)
        playback_row.addWidget(self.loop)
        controls_layout.addLayout(playback_row)

        comparison_group = QGroupBox("Comparison run")
        comparison_layout = QVBoxLayout(comparison_group)
        comparison_buttons = QHBoxLayout()
        comparison_open = QPushButton("Open run B…")
        comparison_open.clicked.connect(self._choose_comparison)
        comparison_buttons.addWidget(comparison_open)
        comparison_clear = QPushButton("Clear")
        comparison_clear.clicked.connect(self._clear_comparison)
        comparison_buttons.addWidget(comparison_clear)
        comparison_layout.addLayout(comparison_buttons)
        self.comparison_label = QLabel("Run B: none")
        self.comparison_label.setWordWrap(True)
        self.comparison_label.setObjectName("secondary")
        comparison_layout.addWidget(self.comparison_label)
        self.comparison_mode = QComboBox()
        self.comparison_mode.addItem("Match by simulation time", "time")
        self.comparison_mode.addItem("Match by output index", "index")
        self.comparison_mode.currentIndexChanged.connect(self._comparison_mode_changed)
        comparison_layout.addWidget(self.comparison_mode)
        comparison_group.setVisible(
            self._viewer is not None
            and supports_capability(self._rshow, "comparison_v1")
        )
        controls_layout.addWidget(comparison_group)

        self.variable = QComboBox()
        self.variable.currentTextChanged.connect(self._variable_changed)
        controls_layout.addWidget(self._labeled("Variable", self.variable))
        self.indices = QLineEdit()
        self.indices.editingFinished.connect(self._auto_ranges)
        controls_layout.addWidget(self._labeled("Selector indices", self.indices))
        self.shape = QLabel("No field loaded")
        self.shape.setWordWrap(True)
        self.shape.setObjectName("secondary")
        controls_layout.addWidget(self.shape)

        self.slice_group = QGroupBox("3-D slice")
        slice_layout = QFormLayout(self.slice_group)
        self.slice_plane = QComboBox()
        self.slice_plane.addItem("XY", "xy")
        self.slice_plane.addItem("XZ", "xz")
        self.slice_plane.addItem("YZ", "yz")
        self.slice_plane.currentIndexChanged.connect(self._slice_plane_changed)
        slice_layout.addRow("Plane", self.slice_plane)
        self.slice_axis_label = QLabel("Position")
        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_slider.setRange(0, SLICE_SLIDER_STEPS)
        self.slice_slider.valueChanged.connect(self._slice_slider_moved)
        slice_layout.addRow(self.slice_axis_label, self.slice_slider)
        slice_position_row = QHBoxLayout()
        slice_previous = QPushButton("− cell")
        slice_previous.clicked.connect(lambda: self._step_slice(-1))
        slice_position_row.addWidget(slice_previous)
        self.slice_position = ScientificDoubleSpinBox()
        self.slice_position.setDecimals(100)
        self.slice_position.setRange(-1.0e100, 1.0e100)
        self.slice_position.editingFinished.connect(self._slice_changed)
        slice_position_row.addWidget(self.slice_position, 1)
        slice_next = QPushButton("+ cell")
        slice_next.clicked.connect(lambda: self._step_slice(1))
        slice_position_row.addWidget(slice_next)
        slice_layout.addRow("Position", slice_position_row)
        self.slice_swap_axes = QCheckBox("Swap displayed axes")
        self.slice_swap_axes.toggled.connect(self._slice_changed)
        slice_layout.addRow(self.slice_swap_axes)
        self.scene_mode = QCheckBox("Render slices in interactive 3-D")
        self.scene_mode.toggled.connect(self._scene_mode_changed)
        self.scene_mode.setVisible(
            self._viewer is not None
            and supports_capability(self._rshow, "three_dimensional_scene_v1")
        )
        slice_layout.addRow(self.scene_mode)
        self.scene_slices = QListWidget()
        self.scene_slices.setMaximumHeight(90)
        self.scene_slices.currentRowChanged.connect(self._scene_slice_selected)
        slice_layout.addRow("Scene slices", self.scene_slices)
        self.scene_opacity = QDoubleSpinBox()
        self.scene_opacity.setRange(0.0, 1.0)
        self.scene_opacity.setSingleStep(0.1)
        self.scene_opacity.setDecimals(2)
        self.scene_opacity.setValue(1.0)
        slice_layout.addRow("Opacity", self.scene_opacity)
        scene_buttons = QHBoxLayout()
        self.scene_add = QPushButton("Add")
        self.scene_add.clicked.connect(self._scene_slice_add)
        scene_buttons.addWidget(self.scene_add)
        self.scene_update = QPushButton("Update")
        self.scene_update.clicked.connect(self._scene_slice_update)
        scene_buttons.addWidget(self.scene_update)
        self.scene_remove = QPushButton("Remove")
        self.scene_remove.clicked.connect(self._scene_slice_remove)
        scene_buttons.addWidget(self.scene_remove)
        slice_layout.addRow(scene_buttons)
        self.scene_reset_camera = QPushButton("Reset 3-D view")
        self.scene_reset_camera.clicked.connect(self._reset_scene_camera)
        slice_layout.addRow(self.scene_reset_camera)
        self.slice_group.setVisible(False)
        controls_layout.addWidget(self.slice_group)

        panels_label = QLabel("Additional panels")
        panels_label.setObjectName("heading")
        controls_layout.addWidget(panels_label)
        self.panels = QListWidget()
        self.panels.setMaximumHeight(110)
        self.panels.itemDoubleClicked.connect(lambda _item: self._edit_panel())
        controls_layout.addWidget(self.panels)
        panel_buttons = QHBoxLayout()
        add_panel = QPushButton("Add…")
        add_panel.clicked.connect(self._add_panel)
        panel_buttons.addWidget(add_panel)
        edit_panel = QPushButton("Edit…")
        edit_panel.clicked.connect(self._edit_panel)
        panel_buttons.addWidget(edit_panel)
        remove_panel = QPushButton("Remove")
        remove_panel.clicked.connect(self._remove_panel)
        panel_buttons.addWidget(remove_panel)
        controls_layout.addLayout(panel_buttons)

        style_label = QLabel("Plot style")
        style_label.setObjectName("heading")
        controls_layout.addWidget(style_label)
        style_form = QFormLayout()
        self.theme = QComboBox()
        if supports_plot_appearance(self._rshow):
            self.theme.addItem("Dark", "dark")
        self.theme.addItem("Classic Light", "classic")
        self.theme.currentIndexChanged.connect(self._theme_changed)
        style_form.addRow("Theme", self.theme)
        self.colormap = QComboBox()
        self.colormap.addItems(available_colormaps())
        self.colormap.currentTextChanged.connect(lambda _value: self._render())
        style_form.addRow("Colormap", self.colormap)
        self.layout_mode = QComboBox()
        self.layout_mode.addItem("Auto", "auto")
        self.layout_mode.addItem("Left–right", "horizontal")
        self.layout_mode.addItem("Top–bottom", "vertical")
        self.layout_mode.currentIndexChanged.connect(lambda _index: self._render())
        style_form.addRow("Panel layout", self.layout_mode)
        self.y_axis_labels = QLineEdit()
        self.y_axis_labels.setPlaceholderText("Automatic · separate panels with |")
        self.y_axis_labels.setEnabled(supports_render_customizer(self._rshow))
        self.y_axis_labels.editingFinished.connect(self._render)
        style_form.addRow("Y-axis labels", self.y_axis_labels)
        self.font_size = QDoubleSpinBox()
        self.font_size.setRange(6.0, 36.0)
        self.font_size.setValue(14.0)
        self.font_size.valueChanged.connect(lambda _value: self._render())
        style_form.addRow("Base font size", self.font_size)
        self.log_floor = QLineEdit("1e-30")
        self.log_floor.editingFinished.connect(self._log_floor_changed)
        style_form.addRow("Log floor", self.log_floor)
        controls_layout.addLayout(style_form)
        self.log_scale = QCheckBox("Log scale")
        self.log_scale.toggled.connect(self._log_changed)
        controls_layout.addWidget(self.log_scale)
        self.block_outlines = QCheckBox("Block outlines")
        self.block_outlines.toggled.connect(lambda _enabled: self._render())
        controls_layout.addWidget(self.block_outlines)
        self.equal_aspect = QCheckBox("Equal aspect")
        self.equal_aspect.setChecked(True)
        self.equal_aspect.toggled.connect(lambda _enabled: self._render())
        controls_layout.addWidget(self.equal_aspect)
        self.auto_style = QCheckBox("Auto-scale plot styling")
        self.auto_style.setChecked(True)
        self.auto_style.toggled.connect(lambda _enabled: self._render())
        controls_layout.addWidget(self.auto_style)
        self.fast_render = QCheckBox("Fast AMR rendering")
        self.fast_render.setChecked(True)
        self.fast_render.setVisible(
            supports_capability(self._rshow, "fast_amr_rendering_v1")
        )
        self.fast_render.toggled.connect(lambda _enabled: self._render())
        controls_layout.addWidget(self.fast_render)
        self.lock_value_scale = QCheckBox("Lock value scale across dumps")
        self.lock_value_scale.setVisible(self._viewer is not None)
        self.lock_value_scale.toggled.connect(self._lock_value_scale_changed)
        controls_layout.addWidget(self.lock_value_scale)

        limits_label = QLabel("Plot limits")
        limits_label.setObjectName("heading")
        controls_layout.addWidget(limits_label)
        limits_grid = QGridLayout()
        self.limit_editors: Dict[str, QLineEdit] = {}
        for row, (low_name, high_name, low_label, high_label) in enumerate(
            (
                ("x_min", "x_max", "x min", "x max"),
                ("y_min", "y_max", "y min", "y max"),
                ("value_min", "value_max", "Color min", "Color max"),
            )
        ):
            low_editor = QLineEdit()
            high_editor = QLineEdit()
            self.limit_editors[low_name] = low_editor
            self.limit_editors[high_name] = high_editor
            low_editor.editingFinished.connect(self._render_fresh)
            high_editor.editingFinished.connect(self._render_fresh)
            limits_grid.addWidget(QLabel(low_label), row, 0)
            limits_grid.addWidget(low_editor, row, 1)
            limits_grid.addWidget(QLabel(high_label), row, 2)
            limits_grid.addWidget(high_editor, row, 3)
        controls_layout.addLayout(limits_grid)
        plot_buttons = QHBoxLayout()
        auto_ranges = QPushButton("Auto ranges")
        auto_ranges.clicked.connect(self._auto_ranges)
        plot_buttons.addWidget(auto_ranges)
        plot = QPushButton("Plot")
        plot.clicked.connect(self._render_fresh)
        plot_buttons.addWidget(plot)
        controls_layout.addLayout(plot_buttons)
        export_buttons = QHBoxLayout()
        save = QPushButton("Save figure…")
        save.clicked.connect(self._save_figure)
        export_buttons.addWidget(save)
        movie = QPushButton("Export movie…")
        movie.clicked.connect(self._export_movie)
        export_buttons.addWidget(movie)
        controls_layout.addLayout(export_buttons)
        controls_layout.addStretch()

        figure_panel = QFrame()
        figure_panel.setObjectName("plotSurface")
        figure_layout = QVBoxLayout(figure_panel)
        figure_layout.setContentsMargins(0, 0, 0, 0)
        figure_layout.addWidget(self.canvas, 1)
        self.navigation.setObjectName("plotToolbar")
        figure_layout.addWidget(self.navigation)
        splitter.addWidget(controls_scroll)
        splitter.addWidget(figure_panel)
        splitter.setSizes([340, 910])
        splitter.setCollapsible(1, False)
        self.status_label = QLabel()
        self.status_label.setObjectName("secondary")
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.addWidget(splitter, 1)
        root_layout.addWidget(self.status_label)

    @staticmethod
    def _labeled(label: str, widget: QWidget) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(label))
        layout.addWidget(widget)
        return container

    def _setting(self, name: str) -> str:
        return "{}/{}".format(self.SETTINGS_PREFIX, name)

    def _restore_settings(self) -> None:
        self.fps.setValue(float(self._settings.value(self._setting("fps"), 5.0)))
        self.loop.setChecked(
            str(self._settings.value(self._setting("loop"), "true")).lower() == "true"
        )
        self.colormap.setCurrentText(
            restore_colormap_setting(self._settings, self.SETTINGS_PREFIX)
        )
        default_theme = "dark" if supports_plot_appearance(self._rshow) else "classic"
        theme = str(self._settings.value(self._setting("theme"), default_theme))
        theme = LEGACY_THEME_IDS.get(theme, theme)
        theme_index = self.theme.findData(theme)
        self.theme.setCurrentIndex(max(theme_index, 0))
        self._apply_canvas_theme()
        layout = str(self._settings.value(self._setting("layout"), "auto"))
        index = self.layout_mode.findData(layout)
        if index >= 0:
            self.layout_mode.setCurrentIndex(index)
        self.font_size.setValue(
            float(self._settings.value(self._setting("fontSize"), 14.0))
        )
        self.log_floor.setText(
            str(self._settings.value(self._setting("logFloor"), "1e-30"))
        )
        self.block_outlines.setChecked(
            str(self._settings.value(self._setting("blockOutlines"), "false")).lower()
            == "true"
        )
        self.equal_aspect.setChecked(
            str(self._settings.value(self._setting("equalAspect"), "true")).lower()
            == "true"
        )
        self.auto_style.setChecked(
            str(self._settings.value(self._setting("autoStyle"), "true")).lower()
            == "true"
        )
        self.fast_render.setChecked(
            str(self._settings.value(self._setting("fastRender"), "true")).lower()
            == "true"
        )
        self.lock_value_scale.setChecked(
            str(self._settings.value(self._setting("lockValueScale"), "false")).lower()
            == "true"
        )
        comparison_mode = str(
            self._settings.value(self._setting("comparisonMode"), "time")
        )
        comparison_index = self.comparison_mode.findData(comparison_mode)
        self.comparison_mode.setCurrentIndex(max(comparison_index, 0))

    def _save_settings(self) -> None:
        values = {
            "fps": self.fps.value(),
            "loop": self.loop.isChecked(),
            "colormap": self.colormap.currentText(),
            "theme": self.theme.currentData(),
            "layout": self.layout_mode.currentData(),
            "fontSize": self.font_size.value(),
            "logFloor": self.log_floor.text().strip(),
            "blockOutlines": self.block_outlines.isChecked(),
            "equalAspect": self.equal_aspect.isChecked(),
            "autoStyle": self.auto_style.isChecked(),
            "fastRender": self.fast_render.isChecked(),
            "lockValueScale": self.lock_value_scale.isChecked(),
            "comparisonMode": self.comparison_mode.currentData(),
        }
        for key, value in values.items():
            self._settings.setValue(self._setting(key), value)
        self._settings.sync()

    @Slot(int)
    def _theme_changed(self, _index: int) -> None:
        self._apply_canvas_theme()
        self._render()

    def _apply_canvas_theme(self) -> None:
        dark = self.theme.currentData() == "dark"
        background = DARK_PLOT_BACKGROUND if dark else "white"
        self.figure.set_facecolor(background)
        self.canvas.setStyleSheet("background-color: {};".format(background))

    def _customize_render(self, artifacts: Any, _request: Any) -> None:
        for axis in artifacts.data_axes:
            axis.set_axisbelow(True)
        labels = ResultsViewerWidget._custom_y_axis_labels(self)
        for axis, label in zip(artifacts.data_axes, labels):
            if label:
                axis.set_ylabel(label)
        plotted_images = {
            self._rshow.PlotDimension.TWO_D,
            getattr(self._rshow.PlotDimension, "THREE_D", None),
        }
        if self.theme.currentData() == "dark" and artifacts.dimension in plotted_images:
            for axis in artifacts.data_axes:
                axis.grid(False, axis="both", which="both")

    def _custom_y_axis_labels(self) -> List[str]:
        editor = getattr(self, "y_axis_labels", None)
        if editor is None:
            return []
        text = editor.text().strip()
        return [] if not text else [label.strip() for label in text.split("|")]

    @Slot()
    def _choose_dump(self) -> None:
        current = (
            self._session.dump_info.path.parent
            if self._session.dump_info
            else Path.cwd()
        )
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open PHDF dump", str(current), "PHDF dumps (*.phdf);;All files (*)"
        )
        if filename:
            self._open_dump(Path(filename))

    def _open_dump(self, path: Path, pause_playback: bool = True) -> None:
        if pause_playback:
            self._pause_playback()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            previous_variable = self.variable.currentText()
            previous_indices = self.indices.text()
            if self._viewer is not None and self._session.dataset is not None:
                self._plot_request()
            info = (
                self._viewer.open(path)
                if self._viewer is not None
                else self._session.open(path)
            )
            self._suspended_path = None
            self._suspended_signature = None
            self._updating = True
            self.dump_combo.clear()
            for dump_path in info.neighboring_dumps:
                self.dump_combo.addItem(dump_path.name, str(dump_path))
            dump_index = self.dump_combo.findData(str(info.path))
            self.dump_combo.setCurrentIndex(max(dump_index, 0))
            self.variable.clear()
            self.variable.addItems([variable.name for variable in info.variables])
            primary = (
                self._viewer.primary_selection if self._viewer is not None else None
            )
            selected_variable = (
                primary.variable if primary is not None else previous_variable
            )
            if selected_variable and self.variable.findText(selected_variable) >= 0:
                self.variable.setCurrentText(selected_variable)
            if self._viewer is not None:
                self._additional_panels = [
                    self._rshow.FieldSelection(panel.variable, panel.indices)
                    for panel in self._viewer.additional_panels
                ]
            else:
                self._additional_panels = [
                    panel
                    for panel in self._additional_panels
                    if any(
                        variable.name == panel.variable for variable in info.variables
                    )
                ]
            self._refresh_panels()
            self._updating = False
            preferred_indices = (
                self._rshow.format_indices(primary.indices)
                if primary is not None
                else previous_indices
            )
            self._variable_changed(
                self.variable.currentText(), preferred_indices=preferred_indices
            )
            self._sync_slice_controls()
            self._sync_comparison_label()
            preserve_spatial_limits = bool(
                self._viewer is not None
                and hasattr(self._rshow, "ResultTransition")
                and self._viewer.last_result_transition
                is self._rshow.ResultTransition.SAME_SERIES
            )
            self._auto_ranges(
                render=False, preserve_spatial_limits=preserve_spatial_limits
            )
            self._render()
            self.dump_changed.emit(str(info.path))
        except Exception as exc:
            self._updating = False
            self._show_error("Open results", exc, critical=True)
        finally:
            QApplication.restoreOverrideCursor()

    @Slot()
    def _reload_dump(self) -> None:
        path = self.current_path
        if path is not None:
            self._open_dump(path)

    @Slot(int)
    def _dump_selected(self, index: int) -> None:
        if self._updating or index < 0:
            return
        path = self.dump_combo.itemData(index)
        if path:
            self._open_dump(Path(str(path)))

    def _step_dump(self, amount: int) -> None:
        if self.dump_combo.count() == 0:
            return
        target = max(
            0, min(self.dump_combo.count() - 1, self.dump_combo.currentIndex() + amount)
        )
        if target == self.dump_combo.currentIndex():
            return
        self._open_dump(Path(str(self.dump_combo.itemData(target))))

    def _variable_changed(
        self, name: str, preferred_indices: Optional[str] = None
    ) -> None:
        if self._updating or not name or self._session.dataset is None:
            return
        info = self._session.dataset.variable_info(name)
        self.shape.setText(
            "Shape {} · {}-D plot · selectable axes {}".format(
                info.shape,
                self._session.dump_info.dimension.value,
                info.selectable_shape or "none",
            )
        )
        if preferred_indices is not None:
            try:
                self._rshow.parse_indices(preferred_indices, len(info.selectable_shape))
            except Exception:
                preferred_indices = None
        self.indices.setText(
            preferred_indices
            if preferred_indices is not None
            else ",".join("0" for _ in info.selectable_shape)
        )
        if preferred_indices is None:
            self._auto_ranges()

    def _primary_selection(self) -> Any:
        info = self._session.dataset.variable_info(self.variable.currentText())
        return self._rshow.FieldSelection(
            info.name,
            self._rshow.parse_indices(self.indices.text(), len(info.selectable_shape)),
        )

    @Slot()
    def _choose_comparison(self) -> None:
        if self._viewer is None:
            return
        current = (
            self._session.dump_info.path.parent
            if self._session.dump_info
            else Path.cwd()
        )
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open comparison PHDF dump",
            str(current),
            "PHDF dumps (*.phdf);;All files (*)",
        )
        if filename:
            self.open_comparison(Path(filename))

    def open_comparison(self, path: Path) -> None:
        if self._viewer is None:
            return
        try:
            self._set_comparison_mode()
            self._viewer.open_comparison(Path(path))
            self._sync_comparison_label()
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Open comparison run", exc, critical=True)

    @Slot()
    def _clear_comparison(self) -> None:
        if self._viewer is None:
            return
        self._viewer.clear_comparison()
        self._sync_comparison_label()
        self._auto_ranges()

    @Slot(int)
    def _comparison_mode_changed(self, _index: int) -> None:
        if self._updating or self._viewer is None:
            return
        try:
            self._set_comparison_mode()
            self._sync_comparison_label()
            if self._session.dataset is not None:
                self._auto_ranges()
        except Exception as exc:
            self._show_error("Update comparison", exc)

    def _set_comparison_mode(self) -> None:
        if self._viewer is not None:
            self._viewer.set_comparison_mode(str(self.comparison_mode.currentData()))

    def _sync_comparison_label(self) -> None:
        if not hasattr(self, "comparison_label"):
            return
        info = None if self._viewer is None else self._viewer.comparison_info
        self.comparison_label.setText(
            "Run B: none" if info is None else "Run B: {}".format(info.path.name)
        )

    def _sync_slice_controls(self) -> None:
        state = None if self._viewer is None else self._viewer.slice_state
        self.slice_group.setVisible(
            state is not None
            and supports_capability(self._rshow, "three_dimensional_slices_v1")
        )
        if state is None:
            self.slice_axis_label.setText("Position")
            if self._viewer is not None and supports_capability(
                self._rshow, "three_dimensional_scene_v1"
            ):
                self._viewer.set_render_mode(self._rshow.RenderMode.SLICE_2D)
                self._sync_scene_controls()
            return
        widgets = (
            self.slice_plane,
            self.slice_slider,
            self.slice_position,
            self.slice_swap_axes,
        )
        blocked = [widget.blockSignals(True) for widget in widgets]
        try:
            self.slice_plane.setCurrentIndex(
                self.slice_plane.findData(state.spec.plane.value)
            )
            self._slice_slider_minimum = state.minimum
            self._slice_slider_maximum = state.maximum
            self.slice_slider.setValue(self._slice_slider_value(state.spec.position))
            self.slice_position.setRange(state.minimum, state.maximum)
            self.slice_position.setSingleStep(state.step)
            self.slice_position.setValue(state.spec.position)
            self.slice_swap_axes.setChecked(state.spec.swap_axes)
            normal = {"xy": "z", "xz": "y", "yz": "x"}[state.spec.plane.value]
            self.slice_axis_label.setText("{} =".format(normal))
        finally:
            for widget, previous in zip(widgets, blocked):
                widget.blockSignals(previous)
        self._sync_scene_controls()

    def _sync_scene_controls(self) -> None:
        capable = bool(
            self._viewer is not None
            and self._viewer.slice_state is not None
            and supports_capability(self._rshow, "three_dimensional_scene_v1")
        )
        scene_enabled = bool(
            capable and self._viewer.render_mode is self._rshow.RenderMode.SCENE_3D
        )
        blocked = self.scene_mode.blockSignals(True)
        try:
            self.scene_mode.setChecked(scene_enabled)
        finally:
            self.scene_mode.blockSignals(blocked)
        self.scene_mode.setEnabled(capable)
        self._refresh_scene_slices()
        for widget in (
            self.scene_slices,
            self.scene_opacity,
            self.scene_add,
            self.scene_update,
            self.scene_remove,
        ):
            widget.setEnabled(capable)
        self.scene_reset_camera.setEnabled(scene_enabled)

    def _refresh_scene_slices(self, selected: Optional[int] = None) -> None:
        if self._viewer is None:
            return
        current = self.scene_slices.currentRow() if selected is None else selected
        blocked = self.scene_slices.blockSignals(True)
        try:
            self.scene_slices.clear()
            for item in self._viewer.scene_slices:
                normal = {"xy": "z", "xz": "y", "yz": "x"}[item.spec.plane.value]
                self.scene_slices.addItem(
                    "{}  {}={:.8g}  opacity={:.2g}".format(
                        item.spec.plane.value,
                        normal,
                        item.spec.position,
                        item.opacity,
                    )
                )
            if self.scene_slices.count():
                self.scene_slices.setCurrentRow(
                    max(0, min(current, self.scene_slices.count() - 1))
                )
        finally:
            self.scene_slices.blockSignals(blocked)

    @Slot(bool)
    def _scene_mode_changed(self, enabled: bool) -> None:
        if self._viewer is None or self._viewer.slice_state is None:
            return
        try:
            self._viewer.set_render_mode(
                self._rshow.RenderMode.SCENE_3D
                if enabled
                else self._rshow.RenderMode.SLICE_2D
            )
            self._sync_scene_controls()
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Update 3-D scene", exc)

    @Slot()
    def _scene_slice_add(self) -> None:
        if self._viewer is None:
            return
        try:
            state = self._viewer.set_slice(
                str(self.slice_plane.currentData()),
                self.slice_position.value(),
                self.slice_swap_axes.isChecked(),
            )
            self._viewer.add_scene_slice(state.spec, self.scene_opacity.value())
            self._refresh_scene_slices(len(self._viewer.scene_slices) - 1)
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Add 3-D slice", exc)

    @Slot()
    def _scene_slice_update(self) -> None:
        if self._viewer is None or self.scene_slices.currentRow() < 0:
            return
        try:
            state = self._viewer.set_slice(
                str(self.slice_plane.currentData()),
                self.slice_position.value(),
                self.slice_swap_axes.isChecked(),
            )
            row = self.scene_slices.currentRow()
            self._viewer.update_scene_slice(row, state.spec, self.scene_opacity.value())
            self._refresh_scene_slices(row)
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Update 3-D slice", exc)

    @Slot()
    def _scene_slice_remove(self) -> None:
        if self._viewer is None or self.scene_slices.currentRow() < 0:
            return
        try:
            row = self.scene_slices.currentRow()
            self._viewer.remove_scene_slice(row)
            self._refresh_scene_slices(max(0, row - 1))
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Remove 3-D slice", exc)

    @Slot(int)
    def _scene_slice_selected(self, row: int) -> None:
        if self._viewer is None or row < 0 or row >= len(self._viewer.scene_slices):
            return
        try:
            item = self._viewer.scene_slices[row]
            activate = getattr(self._viewer, "activate_scene_slice", None)
            if activate is None:
                self._viewer.set_slice(
                    item.spec.plane, item.spec.position, item.spec.swap_axes
                )
            else:
                activate(row)
            blocked = self.scene_opacity.blockSignals(True)
            try:
                self.scene_opacity.setValue(item.opacity)
            finally:
                self.scene_opacity.blockSignals(blocked)
            self._sync_slice_controls()
            if self._viewer.render_mode is self._rshow.RenderMode.SLICE_2D:
                self._auto_ranges()
        except Exception as exc:
            self._show_error("Select 3-D slice", exc)

    @Slot()
    def _reset_scene_camera(self) -> None:
        if self._viewer is None:
            return
        self._viewer.reset_camera()
        self._render_fresh()

    def _update_selected_scene_slice(self, state: Any) -> None:
        if self._viewer is None or not supports_capability(
            self._rshow, "three_dimensional_scene_v1"
        ):
            return
        row = self.scene_slices.currentRow()
        if row < 0 or row >= len(self._viewer.scene_slices):
            return
        self._viewer.update_scene_slice(row, state.spec, self.scene_opacity.value())

    @Slot(int)
    def _slice_plane_changed(self, _index: int) -> None:
        if self._updating or self._viewer is None or self._viewer.slice_state is None:
            return
        timer = getattr(self, "slice_timer", None)
        if timer is not None:
            timer.stop()
        try:
            state = self._viewer.set_slice(
                str(self.slice_plane.currentData()),
                swap_axes=self.slice_swap_axes.isChecked(),
                reset_position=True,
            )
            self._update_selected_scene_slice(state)
            self._sync_slice_controls()
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Update slice", exc)

    def _slice_slider_value(self, position: float) -> int:
        extent = self._slice_slider_maximum - self._slice_slider_minimum
        if extent <= 0.0:
            return 0
        fraction = (position - self._slice_slider_minimum) / extent
        return round(max(0.0, min(1.0, fraction)) * SLICE_SLIDER_STEPS)

    @Slot(int)
    def _slice_slider_moved(self, value: int) -> None:
        if self._updating or self._viewer is None or self._viewer.slice_state is None:
            return
        fraction = value / SLICE_SLIDER_STEPS
        position = self._slice_slider_minimum + fraction * (
            self._slice_slider_maximum - self._slice_slider_minimum
        )
        self.slice_position.setValue(position)
        self.slice_timer.start()

    @Slot()
    def _slice_changed(self) -> None:
        if self._updating or self._viewer is None or self._viewer.slice_state is None:
            return
        timer = getattr(self, "slice_timer", None)
        if timer is not None:
            timer.stop()
        try:
            self.slice_position.interpretText()
            state = self._viewer.set_slice(
                str(self.slice_plane.currentData()),
                self.slice_position.value(),
                self.slice_swap_axes.isChecked(),
            )
            self._update_selected_scene_slice(state)
            self._sync_slice_controls()
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Update slice", exc)

    def _step_slice(self, cells: int) -> None:
        if self._viewer is None:
            return
        timer = getattr(self, "slice_timer", None)
        if timer is not None:
            timer.stop()
        try:
            state = self._viewer.step_slice(cells)
            self._update_selected_scene_slice(state)
            self._sync_slice_controls()
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Update slice", exc)

    def _add_panel(self) -> None:
        if self._session.dataset is None:
            return
        dialog = PanelDialog(self._rshow, self._session.dataset, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._additional_panels.append(dialog.selection())
            self._refresh_panels()
            self._render()

    def _edit_panel(self) -> None:
        row = self.panels.currentRow()
        if row < 0 or self._session.dataset is None:
            return
        dialog = PanelDialog(
            self._rshow, self._session.dataset, self, self._additional_panels[row]
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._additional_panels[row] = dialog.selection()
            self._refresh_panels()
            self._render()

    def _remove_panel(self) -> None:
        row = self.panels.currentRow()
        if row >= 0:
            del self._additional_panels[row]
            self._refresh_panels()
            self._render()

    def _refresh_panels(self) -> None:
        self.panels.clear()
        for selection in self._additional_panels:
            suffix = (
                " [{}]".format(self._rshow.format_indices(selection.indices))
                if selection.indices
                else ""
            )
            self.panels.addItem(selection.variable + suffix)

    def _plot_request(self) -> Any:
        layout = {
            "auto": self._rshow.PanelLayout.AUTO,
            "horizontal": self._rshow.PanelLayout.HORIZONTAL,
            "vertical": self._rshow.PanelLayout.VERTICAL,
        }[str(self.layout_mode.currentData())]
        limits = self._rshow.AxisLimits(
            _optional_float(self.limit_editors["x_min"]),
            _optional_float(self.limit_editors["x_max"]),
            _optional_float(self.limit_editors["y_min"]),
            _optional_float(self.limit_editors["y_max"]),
            _optional_float(self.limit_editors["value_min"]),
            _optional_float(self.limit_editors["value_max"]),
        )
        style_values = dict(
            colormap=self.colormap.currentText(),
            logarithmic=self.log_scale.isChecked(),
            log_floor=float(self.log_floor.text()),
            show_block_outlines=self.block_outlines.isChecked(),
            equal_aspect=self.equal_aspect.isChecked(),
            auto_scale_style=self.auto_style.isChecked(),
            base_font_size=self.font_size.value(),
            panel_layout=layout,
        )
        if supports_capability(self._rshow, "fast_amr_rendering_v1"):
            style_values["fast_render"] = self.fast_render.isChecked()
        appearance = build_plot_appearance(self._rshow, str(self.theme.currentData()))
        if appearance is not None:
            style_values["appearance"] = appearance
        style = self._rshow.PlotStyle(**style_values)
        primary = self._primary_selection()
        if self._viewer is None:
            return self._rshow.PlotRequest(
                primary, tuple(self._additional_panels), limits, style
            )
        self._viewer.configure(
            primary=primary,
            additional_panels=tuple(self._additional_panels),
            limits=limits,
            style=style,
        )
        if self._viewer.slice_state is not None:
            self._viewer.set_slice(
                str(self.slice_plane.currentData()),
                self.slice_position.value(),
                self.slice_swap_axes.isChecked(),
            )
            if supports_capability(self._rshow, "three_dimensional_scene_v1"):
                self._viewer.set_render_mode(
                    self._rshow.RenderMode.SCENE_3D
                    if self.scene_mode.isChecked()
                    else self._rshow.RenderMode.SLICE_2D
                )
        self._viewer.set_value_scale_locked(self.lock_value_scale.isChecked())
        return self._viewer.plot_request()

    def _apply_ranges(
        self, ranges: Any, names: Optional[tuple[str, ...]] = None
    ) -> None:
        limits = ranges.limits
        for name in names or tuple(self.limit_editors):
            value = getattr(limits, name)
            self.limit_editors[name].setText(
                "" if value is None else "{:.8g}".format(value)
            )

    def _suggested_ranges(
        self, primary: Any, preserve_spatial_limits: bool = False
    ) -> Any:
        return (
            self._viewer.suggested_ranges(
                primary, preserve_spatial_limits=preserve_spatial_limits
            )
            if self._viewer is not None
            else self._rshow.suggest_ranges(
                self._session.dataset,
                primary,
                self.log_scale.isChecked(),
                float(self.log_floor.text()),
            )
        )

    def _auto_ranges(
        self, render: bool = True, preserve_spatial_limits: bool = False
    ) -> None:
        if self._session.dataset is None:
            return
        try:
            request = self._plot_request()
            ranges = self._suggested_ranges(
                request.primary, preserve_spatial_limits=preserve_spatial_limits
            )
            names = None
            if preserve_spatial_limits and self._viewer is None:
                names = (
                    ("y_min", "y_max", "value_min", "value_max")
                    if self._session.dump_info.dimension
                    is self._rshow.PlotDimension.ONE_D
                    else ("value_min", "value_max")
                )
            self._apply_ranges(ranges, names)
            if render:
                self._render_fresh()
        except Exception as exc:
            self._show_error("Automatic plot ranges", exc)

    @Slot(bool)
    def _log_changed(self, enabled: bool) -> None:
        if self._session.dataset is None:
            return
        try:
            if self._viewer is not None:
                self._viewer.clear_locked_ranges()
            self._auto_ranges(preserve_spatial_limits=True)
        except Exception as exc:
            self._show_error("Update logarithmic scale", exc)

    @Slot()
    def _log_floor_changed(self) -> None:
        self._log_changed(self.log_scale.isChecked())

    @Slot(bool)
    def _lock_value_scale_changed(self, enabled: bool) -> None:
        if self._viewer is None:
            return
        self._viewer.set_value_scale_locked(enabled)
        if self._session.dataset is not None:
            self._auto_ranges()

    @Slot()
    def _render(self) -> None:
        if self._session.dataset is None:
            return
        try:
            request = self._plot_request()
            result = (
                self._viewer.render(
                    self._renderer,
                    self.figure,
                    (self.canvas.width(), self.canvas.height()),
                )
                if self._viewer is not None
                else self._renderer.render(
                    self.figure,
                    self._session.dataset,
                    request,
                    (self.canvas.width(), self.canvas.height()),
                )
            )
            self.navigation.update()
            self.navigation.push_current()
            self.canvas.draw_idle()
            self.status_label.setText(
                "{} · {} panel{}".format(
                    result.title,
                    result.panel_count,
                    "s" if result.panel_count != 1 else "",
                )
            )
        except Exception as exc:
            self._show_error("Plot results", exc)

    @Slot()
    def _render_fresh(self) -> None:
        reset_layout = getattr(self._renderer, "reset_layout", None)
        if callable(reset_layout):
            reset_layout(self.figure)
        self._render()

    def _render_if_open(self) -> None:
        if self.auto_style.isChecked() and self._session.dataset is not None:
            self._render()

    def _view_changed(self, event: Any) -> None:
        if (
            self._viewer is not None
            and supports_capability(self._rshow, "three_dimensional_scene_v1")
            and self._viewer.render_mode is self._rshow.RenderMode.SCENE_3D
        ):
            axis = getattr(event, "inaxes", None)
            if axis is None and self.figure.axes:
                axis = self.figure.axes[0]
            if axis is not None and getattr(axis, "name", None) == "3d":
                self._viewer.set_camera(
                    self._rshow.CameraState(
                        float(axis.elev),
                        float(axis.azim),
                        float(getattr(axis, "roll", 0.0)),
                        tuple(float(value) for value in axis.get_xlim3d()),
                        tuple(float(value) for value in axis.get_ylim3d()),
                        tuple(float(value) for value in axis.get_zlim3d()),
                    )
                )
                return
        if self.fast_render.isChecked() and hasattr(self._renderer, "refresh_rasters"):
            self._renderer.refresh_rasters(self.figure)
            self.canvas.draw_idle()

    def _view_scrolled(self, event: Any) -> None:
        zoom = getattr(self._renderer, "zoom_3d_axis", None)
        steps = float(event.step)
        gui_event = getattr(event, "guiEvent", None)
        if gui_event is not None:
            pixel_delta = gui_event.pixelDelta()
            if not pixel_delta.isNull():
                steps /= 10.0
        if (
            self._viewer is not None
            and supports_capability(self._rshow, "three_dimensional_scene_v1")
            and self._viewer.render_mode is self._rshow.RenderMode.SCENE_3D
            and callable(zoom)
            and zoom(getattr(event, "inaxes", None), steps)
        ):
            self._view_changed(event)
            self.navigation.push_current()
            self.canvas.draw_idle()
            return
        self._view_changed(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "resize_timer"):
            self.resize_timer.start(150)

    def _update_playback_interval(self) -> None:
        self.play_timer.setInterval(max(1, round(1000.0 / self.fps.value())))

    def _toggle_playback(self) -> None:
        if self.play_timer.isActive():
            self._pause_playback()
            return
        if self.dump_combo.count() < 2:
            QMessageBox.information(
                self, "Playback", "Open a directory with at least two PHDF dumps."
            )
            return
        self._update_playback_interval()
        self.play_timer.start()
        self.play_button.setText("Pause")

    def _pause_playback(self) -> None:
        if hasattr(self, "play_timer"):
            self.play_timer.stop()
        if hasattr(self, "play_button"):
            self.play_button.setText("Play")

    def pause_playback(self) -> None:
        self._pause_playback()

    def _show_error(self, title: str, error: Exception, critical: bool = False) -> None:
        was_playing = hasattr(self, "play_timer") and self.play_timer.isActive()
        self._pause_playback()
        if hasattr(self, "resize_timer"):
            self.resize_timer.stop()
        if hasattr(self, "status_label"):
            prefix = "Playback stopped" if was_playing else "Error"
            self.status_label.setText("{} · {}".format(prefix, error))
        if self._showing_error:
            return
        self._showing_error = True
        try:
            show_dialog = QMessageBox.critical if critical else QMessageBox.warning
            show_dialog(self, title, str(error))
        finally:
            self._showing_error = False

    def _play_next(self) -> None:
        if self._viewer is not None:
            next_path = self._viewer.next_path(loop=self.loop.isChecked())
            if next_path is None:
                self._pause_playback()
                return
            self._open_dump(next_path, pause_playback=False)
            return
        next_index = self.dump_combo.currentIndex() + 1
        if next_index >= self.dump_combo.count():
            if not self.loop.isChecked():
                self._pause_playback()
                return
            next_index = 0
        self._open_dump(
            Path(str(self.dump_combo.itemData(next_index))), pause_playback=False
        )

    def _save_figure(self) -> None:
        if self._session.dump_info is None:
            return
        default = "{}_{}.pdf".format(
            self._session.dump_info.path.stem,
            self.variable.currentText().replace(".", "_"),
        )
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save figure",
            str(self._session.dump_info.path.parent / default),
            "PDF (*.pdf);;SVG (*.svg);;PNG (*.png)",
        )
        if filename:
            try:
                save_publication_figure(
                    self._rshow, self._renderer, self.figure, Path(filename)
                )
            except Exception as exc:
                self._show_error("Save figure", exc, critical=True)

    def _export_movie(self) -> None:
        if self._session.dump_info is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export movie",
            str(
                self._session.dump_info.path.parent
                / "{}.mp4".format(self.variable.currentText().replace(".", "_"))
            ),
            "MP4 movie (*.mp4);;Animated GIF (*.gif)",
        )
        if not filename:
            return
        paths = self._session.dump_info.neighboring_dumps
        progress = QProgressDialog("Exporting movie…", "Cancel", 0, len(paths), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        def update(number: int, count: int, path: Path) -> None:
            progress.setMaximum(count)
            progress.setValue(number)
            progress.setLabelText(
                "Exporting {} of {}: {}".format(number, count, path.name)
            )
            QApplication.processEvents()

        try:
            comparison_paths = (
                self._viewer.comparison_paths_for(paths)
                if self._viewer is not None
                else None
            )
            export_options = {
                "on_progress": update,
                "is_cancelled": progress.wasCanceled,
            }
            if self._viewer is not None:
                export_options["comparison_paths"] = comparison_paths
            self._rshow.export_movie(
                paths,
                Path(filename),
                self.fps.value(),
                self.figure,
                self._plot_request(),
                self._renderer,
                **export_options,
            )
        except Exception as exc:
            self._show_error("Export movie", exc, critical=True)
        finally:
            progress.close()
            self._render()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)

    def shutdown(self) -> None:
        self._pause_playback()
        self._save_settings()
        if self._viewer is not None:
            self._viewer.close()
        else:
            self._session.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    from PySide6.QtWidgets import QMainWindow

    parser = argparse.ArgumentParser(description="Interactive PHDF plot viewer (Qt)")
    parser.add_argument("phdf", nargs="?")
    parser.add_argument("comparison_phdf", nargs="?")
    args = parser.parse_args(argv)
    application = QApplication.instance() or QApplication(sys.argv[:1])
    application.setApplicationName("rshow")
    application.setOrganizationName("riot")
    window = QMainWindow()
    window.setWindowTitle("PHDF Plot Viewer")
    viewer = ResultsViewerWidget(Path(args.phdf) if args.phdf else None, parent=window)
    window.setCentralWidget(viewer)
    window.resize(1300, 920)
    if args.comparison_phdf:
        viewer.open_comparison(Path(args.comparison_phdf))
    window.show()
    result = application.exec()
    viewer.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
