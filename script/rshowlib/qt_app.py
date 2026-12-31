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
import json
import inspect
import math
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from .errors import brief
from .appearance import (
    DEFAULT_COLORMAP,  # noqa: F401  (re-exported)
    THEMES,
    available_colormaps,
    build_plot_appearance,
    colormap_name,
    customize_render,
    is_valid_colormap,
    normalize_theme,
    restore_colormap_setting,
    supports_plot_appearance,
    supports_render_customizer,
    theme_background,
)
from .applyall import propagate_changes, shareable_limits
from .datasets import existing_directory
from .names import DisplayNames
from .preferences import Preferences
from .texfonts import (
    DEFAULT_TEXT_RENDERING,
    TEXT_RENDERING_MODES,
    activate_text_rendering,
    available_text_rendering,
    normalize_text_rendering,
)
from PySide6.QtCore import QLoggingCategory, Qt, QTimer, Signal, Slot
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
    QHeaderView,
    QListWidget,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSlider,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

PUBLICATION_SAVE_DPI = 300.0
SCIENTIFIC_NUMBER_PATTERN = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d*)?$"
)
SLICE_SLIDER_STEPS = 10000


def _optional_float(editor: QLineEdit) -> Optional[float]:
    text = editor.text().strip()
    return None if not text else float(text)


def supports_viewer_orchestration(rshow: ModuleType) -> bool:
    capabilities = getattr(rshow, "RSHOW_CAPABILITIES", ())
    return "viewer_orchestration_v1" in capabilities and hasattr(rshow, "RshowViewer")


def supports_capability(rshow: ModuleType, capability: str) -> bool:
    return capability in getattr(rshow, "RSHOW_CAPABILITIES", ())


def save_publication_figure(
    rshow: ModuleType,
    renderer: Any,
    figure: Any,
    destination: Path,
    dpi: Optional[float] = None,
    quality: Optional[int] = None,
    transparent: bool = False,
) -> None:
    dpi = PUBLICATION_SAVE_DPI if dpi is None else dpi
    refresh = getattr(renderer, "refresh_rasters", None)
    if callable(refresh):
        refresh(figure, dpi=dpi)
    try:
        parameters = inspect.signature(rshow.save_figure).parameters
        takes_any = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
    except (TypeError, ValueError):
        parameters, takes_any = {}, False
    wanted = {"dpi": dpi, "quality": quality, "transparent": transparent}
    # Older rshow modules accept fewer options; pass only what they understand.
    options = {
        name: value
        for name, value in wanted.items()
        if (name in parameters or takes_any)
        and (value is not None and (name != "transparent" or value))
    }
    rshow.save_figure(figure, destination, **options)


class SaveFigureDialog(QDialog):
    """Choose the file format and quality options for saving a figure."""

    def __init__(self, parent: QWidget, defaults: Optional[Dict[str, Any]] = None):
        super().__init__(parent)
        from .exporting import (
            DEFAULT_FIGURE_DPI,
            DEFAULT_FIGURE_FORMAT,
            DEFAULT_JPEG_QUALITY,
            FIGURE_FORMATS,
            MOVIE_FORMATS,
            RASTER_FORMATS,
        )

        self._raster_formats = RASTER_FORMATS
        self._movie_formats = {name for name, _ in MOVIE_FORMATS}
        defaults = defaults or {}
        self.setWindowTitle("Save figure")
        layout = QFormLayout(self)
        self.format = QComboBox()
        for extension, label in (*FIGURE_FORMATS, *MOVIE_FORMATS):
            self.format.addItem("{} (.{})".format(label, extension), extension)
        wanted = self.format.findData(defaults.get("format", DEFAULT_FIGURE_FORMAT))
        self.format.setCurrentIndex(max(wanted, 0))
        layout.addRow("Format", self.format)
        self.dpi = QDoubleSpinBox()
        self.dpi.setRange(30.0, 2400.0)
        self.dpi.setDecimals(0)
        self.dpi.setSingleStep(50.0)
        self.dpi.setSuffix(" dpi")
        self.dpi.setValue(float(defaults.get("dpi", DEFAULT_FIGURE_DPI)))
        self.dpi.setToolTip(
            "Resolution. Vector formats (PDF, SVG) use it only for raster content "
            "embedded in the figure."
        )
        layout.addRow("Resolution", self.dpi)
        self.quality = QSpinBox()
        self.quality.setRange(1, 100)
        self.quality.setValue(int(defaults.get("quality", DEFAULT_JPEG_QUALITY)))
        self.quality_label = QLabel("JPEG quality")
        layout.addRow(self.quality_label, self.quality)
        self.transparent = QCheckBox("Transparent background")
        self.transparent.setChecked(bool(defaults.get("transparent", False)))
        layout.addRow(self.transparent)
        movie_note = QLabel("A movie renders every dump of the series at screen size.")
        movie_note.setObjectName("secondary")
        movie_note.setWordWrap(True)
        self.movie_note = movie_note
        layout.addRow(movie_note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.format.currentIndexChanged.connect(self._format_changed)
        self._format_changed()

    def _format_changed(self, _index: int = 0) -> None:
        extension = str(self.format.currentData())
        movie = extension in self._movie_formats
        self.dpi.setEnabled(not movie)
        jpeg = extension == "jpg"
        self.quality.setVisible(jpeg)
        self.quality_label.setVisible(jpeg)
        self.transparent.setVisible(extension in {"png", "pdf", "svg", "tiff"})
        self.movie_note.setVisible(movie)

    def options(self) -> Dict[str, Any]:
        return {
            "format": str(self.format.currentData()),
            "dpi": float(self.dpi.value()),
            "quality": int(self.quality.value()),
            "transparent": self.transparent.isChecked(),
        }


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


def quiet_accessibility_warnings() -> None:
    """Silence Qt's "Cell requested for row 0 is out of bounds" accessibility notes.

    Assistive-technology clients (on macOS even when none is in use) ask every
    list for its first cell. Qt answers correctly for an empty list but logs a
    warning each time, which floods the terminal while the Datasets and Panels
    lists have no rows yet. Only that one category is switched off, and nothing
    is changed when the user set their own ``QT_LOGGING_RULES``.
    """
    if not os.environ.get("QT_LOGGING_RULES"):
        QLoggingCategory.setFilterRules("qt.accessibility.table.warning=false")


class RshowNavigationToolbar(NavigationToolbar2QT):
    def __init__(
        self,
        canvas: Any,
        parent: QWidget,
        renderer: Any,
        view_changed: Any,
        auto_borders: Any = None,
        save_figure: Any = None,
    ):
        self._renderer = renderer
        self._view_changed = view_changed
        self._save_callback = save_figure
        super().__init__(canvas, parent)
        if auto_borders is not None:
            action = self.addAction("Auto borders")
            action.setToolTip(
                "Forget borders set with Configure subplots and fit them automatically"
            )
            action.triggered.connect(lambda _checked=False: auto_borders())

    def save_figure(self, *args: Any) -> None:
        # The toolbar's save icon uses the same format and quality options as the
        # **Save figure** button.
        if self._save_callback is not None:
            self._save_callback()
        else:
            super().save_figure(*args)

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
        preferred_variable: Optional[str] = None,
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
            # Default a new panel to the first variable other than the primary one.
            names = [variable.name for variable in dataset.info.variables]
            other = next((name for name in names if name != preferred_variable), None)
            if other is not None:
                self.variable.setCurrentText(other)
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
        settings: Optional[Any] = None,
        extra_dumps: Sequence[Path] = (),
    ) -> None:
        super().__init__(parent)
        quiet_accessibility_warnings()
        rshow = rshow if rshow is not None else importlib.import_module(__package__)
        self._rshow = rshow
        self._settings = settings if settings is not None else Preferences()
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
        self._panels: List[Any] = []
        self._last_directory: Optional[Path] = None
        self._active = 0
        self._suspended_datasets: List[Any] = []
        self._suspended_active = 0
        self._suspended_signatures: Dict[Path, Any] = {}
        self._save_defaults: Dict[str, Any] = {}
        self._names = DisplayNames()
        self._current_panel = 0
        self._lineout_capable = False
        self._lineout_step = 1.0
        self._updating = False
        self._showing_error = False
        self._playing = False
        self._suspended_path: Optional[Path] = None
        self._suspended_signature: Optional[tuple[int, int]] = None

        self.figure = Figure(figsize=(8, 7), dpi=100, constrained_layout=False)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("button_release_event", self._view_changed)
        self.canvas.mpl_connect("scroll_event", self._view_scrolled)
        self.navigation = RshowNavigationToolbar(
            self.canvas,
            self,
            self._renderer,
            self._view_changed,
            self._auto_borders,
            self._save_figure,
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
        self.lineout_timer = QTimer(self)
        self.lineout_timer.setSingleShot(True)
        self.lineout_timer.setInterval(80)
        self.lineout_timer.timeout.connect(self._lineout_changed)
        self._lineout_slider_minimum = 0.0
        self._lineout_slider_maximum = 1.0
        self._slice_slider_minimum = 0.0
        self._slice_slider_maximum = 1.0
        self._create_workspace()
        self._restore_settings()
        if initial_dump is not None:
            self._open_dump(Path(initial_dump))
            for extra in extra_dumps:
                self.add_dataset(Path(extra))
        else:
            self.status_label.setText("Choose a PHDF dump to begin")

    @property
    def current_path(self) -> Optional[Path]:
        entries = self._entries()
        if entries:
            return entries[min(self._active, len(entries) - 1)].path
        info = self._session.dump_info
        return self._suspended_path if info is None else info.path

    @property
    def file_access_suspended(self) -> bool:
        return self._suspended_path is not None

    def _entries(self) -> tuple:
        viewer = getattr(self, "_viewer", None)
        return () if viewer is None else tuple(viewer.datasets)

    def suspend_file_access(self) -> bool:
        entries = self._entries()
        path = self.current_path
        if path is None:
            return False
        self._pause_playback()
        self._suspended_datasets = [
            (entry.path, entry.hidden, entry.linked) for entry in entries
        ]
        self._suspended_active = self._active
        self._suspended_names = {
            entry.path: entry.label
            for entry in entries
            if entry.label != entry.default_label
        }
        self._suspended_primary = entries[0].path if entries else path
        viewer = getattr(self, "_viewer", None)
        if viewer is not None:
            while viewer.datasets:
                viewer.close_dataset(0)
            self._refresh_datasets()
        else:
            self._session.close()
        self._suspended_path = path
        self._suspended_signature = self._file_signature(path)
        self._suspended_signatures = {
            item[0]: self._file_signature(item[0]) for item in self._suspended_datasets
        }
        self.status_label.setText("Waiting for the local run to finish…")
        return True

    def resume_file_access(self) -> None:
        path = self._suspended_path
        if path is None:
            return
        remembered = list(self._suspended_datasets)
        if not remembered:
            if self._file_signature(path) == self._suspended_signature:
                self._open_dump(path)
            else:
                self.status_label.setText(
                    "Source result was replaced by the run · open it again to load the new dataset"
                )
            return
        signatures = getattr(self, "_suspended_signatures", {})
        unchanged = [
            item
            for item in remembered
            if self._file_signature(item[0]) == signatures.get(item[0])
        ]
        if not unchanged or unchanged[0][0] != remembered[0][0]:
            self.status_label.setText(
                "Source result was replaced by the run · open it again to load the new dataset"
            )
            return
        self._open_dump(unchanged[0][0])
        for extra_path, _hidden, _linked in unchanged[1:]:
            self.add_dataset(extra_path)
        if self._viewer is not None:
            for index, (_path, hidden, linked) in enumerate(unchanged):
                if index < len(self._viewer.datasets):
                    self._viewer.set_dataset_hidden(index, hidden)
                    self._viewer.set_dataset_linked(index, linked)
                    chosen = getattr(self, "_suspended_names", {}).get(_path)
                    if chosen:
                        self._viewer.set_dataset_name(index, chosen)
            self._active = min(self._suspended_active, len(unchanged) - 1)
            self._suspended_datasets = []
            self._refresh_datasets()
            self._render()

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
        controls = QWidget()
        controls_scroll.setWidget(controls)
        controls_layout = QVBoxLayout(controls)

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

        datasets_group = QGroupBox("Datasets")
        datasets_layout = QVBoxLayout(datasets_group)
        self.datasets = QTreeWidget()
        self.datasets.setColumnCount(3)
        self.datasets.setHeaderLabels(["Hide", "Link", "Dataset"])
        self.datasets.setRootIsDecorated(False)
        self.datasets.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.datasets.header().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.datasets.header().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.datasets.currentItemChanged.connect(self._dataset_row_changed)
        self.datasets.itemChanged.connect(self._dataset_item_changed)
        self._fit_tree_height(self.datasets)  # room for one row until rows arrive
        datasets_layout.addWidget(self.datasets)
        dataset_buttons = QHBoxLayout()
        open_dataset = QPushButton("Open…")
        open_dataset.clicked.connect(self._choose_dump)
        dataset_buttons.addWidget(open_dataset)
        self.close_dataset_button = QPushButton("Close")
        self.close_dataset_button.clicked.connect(self._close_dataset)
        dataset_buttons.addWidget(self.close_dataset_button)
        reload_button = QPushButton("Reload")
        reload_button.setToolTip("Read the selected dataset's current dump again")
        reload_button.clicked.connect(self._reload_dump)
        dataset_buttons.addWidget(reload_button)
        datasets_layout.addLayout(dataset_buttons)
        self.match_mode = QComboBox()
        self.match_mode.addItem("Match by simulation time", "time")
        self.match_mode.addItem("Match by output index", "index")
        self.match_mode.setToolTip(
            "How linked datasets are matched when one of them steps."
        )
        self.match_mode.currentIndexChanged.connect(self._match_mode_changed)
        datasets_layout.addWidget(self.match_mode)
        datasets_group.setVisible(
            self._viewer is not None and supports_capability(self._rshow, "datasets_v1")
        )
        controls_layout.addWidget(datasets_group)

        panels_group = QGroupBox("Panels")
        panels_layout = QVBoxLayout(panels_group)
        self.panels = QTreeWidget()
        self.panels.setColumnCount(2)
        self.panels.setHeaderLabels(["Hide", "Panel"])
        self.panels.setRootIsDecorated(False)
        self.panels.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.panels.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.panels.currentItemChanged.connect(self._panel_row_changed)
        self.panels.itemChanged.connect(self._panel_item_changed)
        self._fit_tree_height(self.panels)
        panels_layout.addWidget(self.panels)
        panel_buttons = QHBoxLayout()
        add_panel = QPushButton("Add…")
        add_panel.clicked.connect(self._add_panel)
        panel_buttons.addWidget(add_panel)
        self.remove_panel_button = QPushButton("Remove")
        self.remove_panel_button.clicked.connect(self._remove_panel)
        panel_buttons.addWidget(self.remove_panel_button)
        panels_layout.addLayout(panel_buttons)
        controls_layout.addWidget(panels_group)

        panel_group = QGroupBox("Selected panel")
        panel_layout = QVBoxLayout(panel_group)
        apply_row = QHBoxLayout()
        self.apply_all = QCheckBox("Apply changes to all panels")
        self.apply_all.setToolTip(
            "When checked, changing a setting below sets it on every panel, not only "
            "the selected one."
        )
        apply_row.addWidget(self.apply_all)
        copy_all = QPushButton("Copy to all")
        copy_all.setToolTip(
            "Copy the selected panel's settings (not its variable, hidden state, "
            "label or color range) to every other panel."
        )
        copy_all.clicked.connect(self._copy_settings_to_all)
        apply_row.addWidget(copy_all)
        panel_layout.addLayout(apply_row)
        self.variable = QComboBox()
        self.variable.currentTextChanged.connect(self._variable_changed)
        panel_layout.addWidget(self._labeled("Variable", self.variable))
        self.panel_name = QLineEdit()
        self.panel_name.setToolTip(
            "Name shown for this variable on colorbars and line plots, in every panel and "
            "for the rest of the session. LaTeX-style math works: "
            "\\alpha_0 or T_e [K] are typeset automatically, or put math between $ signs."
        )
        self.panel_name.editingFinished.connect(self._name_edited)
        panel_layout.addWidget(self._labeled("Display name", self.panel_name))
        self.indices = QLineEdit()
        self.indices.editingFinished.connect(self._indices_edited)
        panel_layout.addWidget(self._labeled("Selector indices", self.indices))
        self.shape = QLabel("No field loaded")
        self.shape.setWordWrap(True)
        self.shape.setObjectName("secondary")
        panel_layout.addWidget(self.shape)
        indices_hint = QLabel("Example: component,z = 4,0")
        indices_hint.setObjectName("secondary")
        panel_layout.addWidget(indices_hint)

        self.lineout_group = QGroupBox("2-D lineout")
        lineout_layout = QFormLayout(self.lineout_group)
        self.lineout_mode = QCheckBox("Plot 1-D lineout instead of image")
        self.lineout_mode.toggled.connect(self._lineout_mode_changed)
        lineout_layout.addRow(self.lineout_mode)
        self.lineout_direction = QComboBox()
        self.lineout_direction.addItem("Along x", "x")
        self.lineout_direction.addItem("Along y", "y")
        self.lineout_direction.currentIndexChanged.connect(
            self._lineout_direction_changed
        )
        lineout_layout.addRow("Direction", self.lineout_direction)
        self.lineout_axis_label = QLabel("Position")
        self.lineout_slider = QSlider(Qt.Orientation.Horizontal)
        self.lineout_slider.setRange(0, SLICE_SLIDER_STEPS)
        self.lineout_slider.valueChanged.connect(self._lineout_slider_moved)
        lineout_layout.addRow(self.lineout_axis_label, self.lineout_slider)
        lineout_position_row = QHBoxLayout()
        lineout_previous = QPushButton("− cell")
        lineout_previous.clicked.connect(lambda: self._step_lineout(-1))
        lineout_position_row.addWidget(lineout_previous)
        self.lineout_position = ScientificDoubleSpinBox()
        self.lineout_position.setDecimals(100)
        self.lineout_position.setRange(-1.0e100, 1.0e100)
        self.lineout_position.editingFinished.connect(self._lineout_changed)
        lineout_position_row.addWidget(self.lineout_position, 1)
        lineout_next = QPushButton("+ cell")
        lineout_next.clicked.connect(lambda: self._step_lineout(1))
        lineout_position_row.addWidget(lineout_next)
        lineout_layout.addRow("Position", lineout_position_row)
        self.lineout_group.setVisible(False)
        panel_layout.addWidget(self.lineout_group)

        self.reflect_group = QGroupBox("Reflect across domain boundary")
        reflect_layout = QGridLayout(self.reflect_group)
        self.reflect_boxes: Dict[str, QCheckBox] = {}
        for index, (name, label) in enumerate(
            (
                ("x_min", "x min"),
                ("x_max", "x max"),
                ("y_min", "y min"),
                ("y_max", "y max"),
            )
        ):
            box = QCheckBox(label)
            box.toggled.connect(self._reflection_changed)
            self.reflect_boxes[name] = box
            reflect_layout.addWidget(box, index // 2, index % 2)
        self.reflect_group.setVisible(False)
        panel_layout.addWidget(self.reflect_group)

        panel_form = QFormLayout()
        self.colormap = QComboBox()
        self.colormap.setEditable(True)
        self.colormap.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.colormap.addItems(available_colormaps())
        self.colormap.currentTextChanged.connect(self._colormap_changed)
        panel_form.addRow("Colormap", self.colormap)
        self.reverse_colormap = QCheckBox("Reverse colormap")
        self.reverse_colormap.toggled.connect(
            lambda _enabled: self._panel_edited("colormap")
        )
        panel_form.addRow(self.reverse_colormap)
        self.y_axis_label = QLineEdit()
        self.y_axis_label.setPlaceholderText("Automatic")
        self.y_axis_label.editingFinished.connect(lambda: self._panel_edited("y_label"))
        panel_form.addRow("Y-axis label", self.y_axis_label)
        panel_layout.addLayout(panel_form)
        self.log_scale = QCheckBox("Log scale")
        self.log_scale.toggled.connect(self._log_changed)
        panel_layout.addWidget(self.log_scale)
        self.block_outlines = QCheckBox("Block outlines")
        self.block_outlines.toggled.connect(
            lambda _enabled: self._panel_edited("outlines")
        )
        panel_layout.addWidget(self.block_outlines)
        self.equal_aspect = QCheckBox("Equal aspect")
        self.equal_aspect.setChecked(True)
        self.equal_aspect.toggled.connect(lambda _enabled: self._panel_edited("aspect"))
        panel_layout.addWidget(self.equal_aspect)
        show_label = QLabel("Show")
        show_label.setObjectName("heading")
        panel_layout.addWidget(show_label)
        show_grid = QGridLayout()
        self.show_boxes: Dict[str, QCheckBox] = {}
        for index, (name, label) in enumerate(
            (
                ("show_colorbar", "Colorbar"),
                ("show_axis_labels", "Axis labels"),
                ("show_tick_labels", "Tick labels"),
                ("show_ticks", "Ticks"),
            )
        ):
            box = QCheckBox(label)
            box.setChecked(True)
            box.toggled.connect(lambda _checked: self._panel_edited("decor"))
            self.show_boxes[name] = box
            show_grid.addWidget(box, index // 2, index % 2)
        panel_layout.addLayout(show_grid)
        limits_label = QLabel("Plot limits")
        limits_label.setObjectName("heading")
        panel_layout.addWidget(limits_label)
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
            group = "limits_" + low_name[:-4]
            low_editor.editingFinished.connect(
                lambda group=group: self._panel_edited(group)
            )
            high_editor.editingFinished.connect(
                lambda group=group: self._panel_edited(group)
            )
            limits_grid.addWidget(QLabel(low_label), row, 0)
            limits_grid.addWidget(low_editor, row, 1)
            limits_grid.addWidget(QLabel(high_label), row, 2)
            limits_grid.addWidget(high_editor, row, 3)
        panel_layout.addLayout(limits_grid)
        auto_ranges = QPushButton("Auto ranges")
        auto_ranges.clicked.connect(self._auto_ranges_selected)
        panel_layout.addWidget(auto_ranges)
        controls_layout.addWidget(panel_group)

        global_group = QGroupBox("Global settings (all panels)")
        global_layout = QVBoxLayout(global_group)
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
        global_layout.addWidget(self.slice_group)

        style_form = QFormLayout()
        self.theme = QComboBox()
        for theme_id, theme_label in THEMES:
            if theme_id != "dark" or supports_plot_appearance(self._rshow):
                self.theme.addItem(theme_label, theme_id)
        self.theme.currentIndexChanged.connect(self._theme_changed)
        style_form.addRow("Theme", self.theme)
        self.layout_mode = QComboBox()
        self.layout_mode.addItem("Auto", "auto")
        self.layout_mode.addItem("Left–right", "horizontal")
        self.layout_mode.addItem("Top–bottom", "vertical")
        self.layout_mode.currentIndexChanged.connect(lambda _index: self._render())
        style_form.addRow("Panel layout", self.layout_mode)
        self.font_size = QDoubleSpinBox()
        self.font_size.setRange(6.0, 36.0)
        self.font_size.setValue(14.0)
        self.font_size.valueChanged.connect(lambda _value: self._render())
        style_form.addRow("Base font size", self.font_size)
        self.text_rendering = QComboBox()
        available = dict(available_text_rendering())
        for mode, label in TEXT_RENDERING_MODES:
            if mode in available:
                self.text_rendering.addItem(label, mode)
        self.text_rendering.setToolTip(
            "Computer Modern needs no TeX installation. LaTeX typesets every label "
            "with TeX (requires latex and dvipng) and is noticeably slower."
        )
        self.text_rendering.currentIndexChanged.connect(self._text_rendering_changed)
        style_form.addRow("Text rendering", self.text_rendering)
        self.font_scale = QDoubleSpinBox()
        self.font_scale.setRange(25.0, 400.0)
        self.font_scale.setSingleStep(5.0)
        self.font_scale.setDecimals(0)
        self.font_scale.setSuffix(" %")
        self.font_scale.setValue(100.0)
        self.font_scale.valueChanged.connect(lambda _value: self._render())
        style_form.addRow("Font scale", self.font_scale)
        self.log_floor = QLineEdit("1e-30")
        self.log_floor.editingFinished.connect(self._log_floor_changed)
        style_form.addRow("Log floor", self.log_floor)
        global_layout.addLayout(style_form)

        self.auto_style = QCheckBox("Auto-scale plot styling")
        self.auto_style.setChecked(True)
        self.auto_style.toggled.connect(lambda _enabled: self._render())
        global_layout.addWidget(self.auto_style)
        self.fast_render = QCheckBox("Fast AMR rendering")
        self.fast_render.setChecked(True)
        self.fast_render.setVisible(
            supports_capability(self._rshow, "fast_amr_rendering_v1")
        )
        self.fast_render.toggled.connect(lambda _enabled: self._render())
        global_layout.addWidget(self.fast_render)
        self.figure_title = QCheckBox("Show info in figure title")
        self.figure_title.setToolTip(
            "Put the dump name, time and position in the plot itself (useful for "
            "saved figures and movies). The window always shows them above the plot."
        )
        self.figure_title.setVisible(
            supports_capability(self._rshow, "figure_title_v1")
        )
        self.figure_title.toggled.connect(lambda _enabled: self._render_fresh())
        global_layout.addWidget(self.figure_title)
        self.lock_value_scale = QCheckBox("Lock value scale across dumps")
        self.lock_value_scale.setVisible(self._viewer is not None)
        self.lock_value_scale.toggled.connect(self._lock_value_scale_changed)
        global_layout.addWidget(self.lock_value_scale)
        self.series_ranges_button = QPushButton("Find ranges over series")
        self.series_ranges_button.setToolTip(
            "Read every dump of the series, set each panel's color (and line y) "
            "range to its minimum and maximum over all of them, and lock the scale "
            "so it stays fixed during playback."
        )
        self.series_ranges_button.setVisible(self._viewer is not None)
        self.series_ranges_button.clicked.connect(self._find_series_ranges)
        global_layout.addWidget(self.series_ranges_button)
        self.series_ranges_label = QLabel("")
        self.series_ranges_label.setObjectName("secondary")
        self.series_ranges_label.setWordWrap(True)
        global_layout.addWidget(self.series_ranges_label)

        controls_layout.addWidget(global_group)

        plot = QPushButton("Plot")
        plot.clicked.connect(self._render_fresh)
        controls_layout.addWidget(plot)
        export_buttons = QHBoxLayout()
        save = QPushButton("Save figure…")
        save.clicked.connect(self._save_figure)
        export_buttons.addWidget(save)
        movie = QPushButton("Export movie…")
        movie.clicked.connect(lambda _checked=False: self._export_movie())
        export_buttons.addWidget(movie)
        controls_layout.addLayout(export_buttons)
        controls_layout.addStretch()

        figure_panel = QFrame()
        figure_panel.setObjectName("plotSurface")
        figure_layout = QVBoxLayout(figure_panel)
        figure_layout.setContentsMargins(0, 0, 0, 0)
        # Dump name, time, slice or lineout position and run B live here, not in the
        # plot titles. The Ignored size policy stops long text from widening the window.
        self.info_label = QLabel()
        self.info_label.setObjectName("secondary")
        self.info_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.info_label.setMinimumWidth(0)
        self.info_label.setContentsMargins(8, 4, 8, 0)
        figure_layout.addWidget(self.info_label)
        figure_layout.addWidget(self.canvas, 1)
        self.navigation.setObjectName("plotToolbar")
        figure_layout.addWidget(self.navigation)
        splitter.addWidget(controls_scroll)
        splitter.addWidget(figure_panel)
        # Size the control column to its contents (plus scrollbar and frame) so the
        # whole panel is visible at launch without a horizontal scrollbar.
        needed = (
            controls.sizeHint().width()
            + controls_scroll.verticalScrollBar().sizeHint().width()
            + 2 * controls_scroll.frameWidth()
            + 6
        )
        controls_scroll.setMinimumWidth(max(310, needed))
        controls_scroll.setMaximumWidth(max(390, needed + 80))
        splitter.setSizes([needed, max(910, 1300 - needed)])
        splitter.setCollapsible(1, False)
        self.status_label = QLabel()
        self.status_label.setObjectName("secondary")
        # Ignore the text's size hint so a long message is clipped instead of
        # forcing the whole window wider than the screen.
        self.status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.status_label.setMinimumWidth(0)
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
        theme = normalize_theme(theme)
        theme_index = self.theme.findData(theme)
        self.theme.setCurrentIndex(max(theme_index, 0))
        self._apply_canvas_theme()
        layout = str(self._settings.value(self._setting("layout"), "auto"))
        index = self.layout_mode.findData(layout)
        if index >= 0:
            self.layout_mode.setCurrentIndex(index)
        self.reverse_colormap.setChecked(
            str(self._settings.value(self._setting("reverseColormap"), "false")).lower()
            == "true"
        )
        self.font_size.setValue(
            float(self._settings.value(self._setting("fontSize"), 14.0))
        )
        self.font_scale.setValue(
            float(self._settings.value(self._setting("fontScale"), 100.0))
        )
        stored_text = normalize_text_rendering(
            str(
                self._settings.value(
                    self._setting("textRendering"), DEFAULT_TEXT_RENDERING
                )
            )
        )
        self.text_rendering.setCurrentIndex(
            max(self.text_rendering.findData(stored_text), 0)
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
        self.figure_title.setChecked(
            str(self._settings.value(self._setting("figureTitle"), "false")).lower()
            == "true"
        )
        self.lock_value_scale.setChecked(
            str(self._settings.value(self._setting("lockValueScale"), "false")).lower()
            == "true"
        )
        try:
            self._save_defaults = dict(
                json.loads(
                    str(self._settings.value(self._setting("saveFigureOptions"), "{}"))
                )
            )
        except Exception:
            self._save_defaults = {}
        match_mode = str(
            self._settings.value(
                self._setting("matchMode"),
                self._settings.value(self._setting("comparisonMode"), "time"),
            )
        )
        match_index = self.match_mode.findData(match_mode)
        blocked = self.match_mode.blockSignals(True)
        self.match_mode.setCurrentIndex(max(match_index, 0))
        self.match_mode.blockSignals(blocked)

    def _save_settings(self) -> None:
        values = {
            "fps": self.fps.value(),
            "loop": self.loop.isChecked(),
            "colormap": self.colormap.currentText(),
            "theme": self.theme.currentData(),
            "reverseColormap": self.reverse_colormap.isChecked(),
            "layout": self.layout_mode.currentData(),
            "fontSize": self.font_size.value(),
            "fontScale": self.font_scale.value(),
            "textRendering": self.text_rendering.currentData(),
            "logFloor": self.log_floor.text().strip(),
            "blockOutlines": self.block_outlines.isChecked(),
            "equalAspect": self.equal_aspect.isChecked(),
            "autoStyle": self.auto_style.isChecked(),
            "fastRender": self.fast_render.isChecked(),
            "figureTitle": self.figure_title.isChecked(),
            "lockValueScale": self.lock_value_scale.isChecked(),
            "saveFigureOptions": json.dumps(self._save_defaults, sort_keys=True),
            "matchMode": self.match_mode.currentData(),
        }
        for key, value in values.items():
            self._settings.setValue(self._setting(key), value)
        self._settings.sync()

    @Slot(int)
    def _text_rendering_changed(self, _index: int) -> None:
        if self._updating:
            return
        self._activate_text_rendering()
        self._render_fresh()

    def _activate_text_rendering(self) -> str:
        """Apply the selected mode, reverting the control if it cannot be used."""
        requested = normalize_text_rendering(str(self.text_rendering.currentData()))
        effective, warning = activate_text_rendering(requested)
        if effective != requested:
            blocked = self.text_rendering.blockSignals(True)
            self.text_rendering.setCurrentIndex(
                max(self.text_rendering.findData(effective), 0)
            )
            self.text_rendering.blockSignals(blocked)
            self.status_label.setText(warning)
            QMessageBox.warning(self, "Text rendering", warning)
        return effective

    @Slot(int)
    def _theme_changed(self, _index: int) -> None:
        self._apply_canvas_theme()
        self._render()

    def _apply_canvas_theme(self) -> None:
        background = theme_background(str(self.theme.currentData()))
        self.figure.set_facecolor(background)
        self.canvas.setStyleSheet("background-color: {};".format(background))

    def _customize_render(self, artifacts: Any, _request: Any) -> None:
        customize_render(
            self._rshow,
            artifacts,
            str(self.theme.currentData()),
            [],
        )

    @Slot()
    def _choose_dump(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open PHDF dump",
            str(self._dialog_directory()),
            "PHDF dumps (*.phdf);;All files (*)",
        )
        if filename:
            self.add_dataset(Path(filename))

    def _dialog_directory(self) -> Path:
        """Where file dialogs start: the open series, else the last one used.

        The directory is looked up fresh every time, so one that was deleted and
        regenerated (or removed) still gives a sensible place to start.
        """
        entries = self._entries()
        if entries:
            self._last_directory = entries[min(self._active, len(entries) - 1)].path.parent
        return existing_directory(self._last_directory or Path.cwd())

    def _open_dump(
        self, path: Path, pause_playback: bool = True, index: Optional[int] = None
    ) -> None:
        """Open ``path`` in the primary dataset, or in dataset ``index`` when given."""
        if pause_playback:
            self._pause_playback()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.status_label.setText("Loading {}…".format(Path(path).name))
        try:
            previous_variable = self.variable.currentText()
            previous_indices = self.indices.text()
            if self._viewer is not None and self._session.dataset is not None:
                try:
                    # Remember the current control state, but a stale or invalid entry
                    # (for example bad selector indices) must not block opening a dump.
                    self._plot_request()
                except Exception:
                    pass
            if self._viewer is None:
                info = self._session.open(path)
            elif index and self._session.dataset is not None:
                self._viewer.open_in(index, path)
                info = self._session.dump_info
            else:
                info = self._viewer.open(path)
            if self._playing and self._viewer is not None:
                # Read the following frames of every linked dataset on a worker
                # thread while this one renders.
                self._viewer.prefetch_next(loop=self.loop.isChecked(), index=index or 0)
            self._suspended_path = None
            self._suspended_signature = None
            # The dump is now open in the viewer, so the controls must be brought in
            # line with it even if one of the refresh steps fails; otherwise the UI
            # would keep describing the previous dump.
            self._refresh_after_open(info, previous_variable, previous_indices)
        except Exception as exc:
            self._updating = False
            self._show_error("Open results", exc, critical=True)
        finally:
            QApplication.restoreOverrideCursor()

    def _refresh_after_open(
        self, info: Any, previous_variable: str, previous_indices: str
    ) -> None:
        failure: Optional[Exception] = None

        def attempt(step: Any, *args: Any, **kwargs: Any) -> None:
            nonlocal failure
            try:
                step(*args, **kwargs)
            except Exception as exc:  # keep refreshing the remaining controls
                failure = failure or exc

        self._updating = True
        try:
            self._fill_datasets(info)
            self.variable.clear()
            self.variable.addItems([variable.name for variable in info.variables])
            fresh = not self._panels
            if self._viewer is not None:
                specs = list(self._viewer.panels)
            else:
                known = {variable.name for variable in info.variables}
                specs = [
                    panel for panel in self._panels if panel.selection.variable in known
                ] or [
                    self._rshow.PanelSpec(
                        self._rshow.FieldSelection(
                            info.variables[0].name,
                            tuple(0 for _ in info.variables[0].selectable_shape),
                        )
                    )
                ]
            if fresh:
                # Seed the first panel from the (restored) controls.
                specs = [
                    replace(spec, settings=self._settings_from_controls(spec.settings))
                    for spec in specs
                ]
            self._panels = specs
            self._current_panel = min(self._current_panel, len(specs) - 1)
            self._refresh_panels()
        except Exception as exc:
            failure = exc
        finally:
            self._updating = False
        attempt(self._load_panel_controls)
        attempt(self._sync_slice_controls)
        self._show_notices()
        preserve_spatial_limits = bool(
            self._viewer is not None
            and hasattr(self._rshow, "ResultTransition")
            and self._viewer.last_result_transition
            is self._rshow.ResultTransition.SAME_SERIES
        )
        if failure is not None:
            self._show_error("Open results", failure, critical=True)
            return
        self._auto_ranges(render=False, preserve_spatial_limits=preserve_spatial_limits)
        self._render()
        self.dump_changed.emit(str(info.path))

    @Slot()
    def _reload_dump(self) -> None:
        entries = self._viewer.datasets if self._viewer is not None else ()
        if entries:
            entry = entries[min(self._active, len(entries) - 1)]
            self._open_dump(entry.path, index=entry.index)
        elif self._session.dump_info is not None:
            self._open_dump(self._session.dump_info.path)

    @Slot(int)
    def _dump_selected(self, index: int) -> None:
        if self._updating or index < 0:
            return
        path = self.dump_combo.itemData(index)
        if path:
            self._open_dump(Path(str(path)), index=self._active)

    def _step_dump(self, amount: int) -> None:
        if self.dump_combo.count() == 0:
            return
        target = max(
            0, min(self.dump_combo.count() - 1, self.dump_combo.currentIndex() + amount)
        )
        if target == self.dump_combo.currentIndex():
            return
        self._open_dump(Path(str(self.dump_combo.itemData(target))), index=self._active)

    # ------------------------------------------------------------------ datasets
    def _show_notices(self) -> None:
        if self._viewer is not None:
            for notice in self._viewer.consume_notices():
                self.status_label.setText(notice)

    def _dataset_text(self, entry: Any) -> str:
        return "{}{}".format(
            entry.label,
            "" if entry.time is None else "  ·  t = {:.4g}".format(entry.time),
        )

    @staticmethod
    def _fit_tree_height(tree: Any, max_rows: int = 8) -> None:
        """Size a list to its rows: it grows as rows are added, up to ``max_rows``.

        Beyond that the list scrolls, so a long list cannot push the other controls
        out of sight.
        """
        rows = tree.topLevelItemCount()
        row_height = tree.sizeHintForRow(0) if rows else tree.fontMetrics().height() + 6
        row_height = max(row_height, 16)
        header = 0 if tree.isHeaderHidden() else tree.header().sizeHint().height()
        visible = min(max(rows, 1), max_rows)
        tree.setFixedHeight(header + visible * row_height + 2 * tree.frameWidth() + 4)

    def _fill_datasets(self, info: Any = None) -> None:
        """Rebuild the dataset list and the dump combo of the active dataset."""
        entries = self._entries()
        self._active = min(max(self._active, 0), max(len(entries) - 1, 0))
        if entries:  # where the next file dialog should start, even after a close
            self._last_directory = entries[self._active].path.parent
        previous = self._updating
        self._updating = True
        try:
            blocked = self.datasets.blockSignals(True)
            try:
                self.datasets.clear()
                for entry in entries:
                    item = QTreeWidgetItem(["", "", entry.label])
                    item.setFlags(
                        Qt.ItemFlag.ItemIsEnabled
                        | Qt.ItemFlag.ItemIsSelectable
                        | Qt.ItemFlag.ItemIsUserCheckable
                        | Qt.ItemFlag.ItemIsEditable
                    )
                    item.setCheckState(
                        0,
                        (
                            Qt.CheckState.Checked
                            if entry.hidden
                            else Qt.CheckState.Unchecked
                        ),
                    )
                    item.setCheckState(
                        1,
                        (
                            Qt.CheckState.Checked
                            if entry.linked
                            else Qt.CheckState.Unchecked
                        ),
                    )
                    item.setToolTip(0, "Hide this dataset")
                    item.setToolTip(1, "Move together with the other linked datasets")
                    item.setToolTip(
                        2,
                        "{}{}\nDouble-click to rename; clear the name to restore "
                        "'{}'.".format(
                            entry.path,
                            (
                                ""
                                if entry.time is None
                                else "\nt = {:.6g}".format(entry.time)
                            ),
                            entry.default_label,
                        ),
                    )
                    self.datasets.addTopLevelItem(item)
                if entries:
                    self.datasets.setCurrentItem(
                        self.datasets.topLevelItem(self._active)
                    )
            finally:
                self.datasets.blockSignals(blocked)
            self._fit_tree_height(self.datasets)
            self.dump_combo.clear()
            if entries:
                entry = entries[self._active]
                for dump_path in entry.paths:
                    self.dump_combo.addItem(dump_path.name, str(dump_path))
                self.dump_combo.setCurrentIndex(max(entry.dump_index, 0))
            self.close_dataset_button.setEnabled(bool(entries))
        finally:
            self._updating = previous

    def _refresh_datasets(self) -> None:
        self._fill_datasets()
        self._show_notices()

    def _dataset_row_changed(self, current: Any, _previous: Any) -> None:
        if self._updating or current is None:
            return
        row = self.datasets.indexOfTopLevelItem(current)
        if row < 0 or row == self._active:
            return
        self._active = row
        self._fill_datasets()

    def _dataset_item_changed(self, item: Any, column: int) -> None:
        if self._updating or self._viewer is None or column not in (0, 1, 2):
            return
        row = self.datasets.indexOfTopLevelItem(item)
        if row < 0:
            return
        if column == 2:  # the name was edited
            try:
                self._viewer.set_dataset_name(row, item.text(2))
            except Exception as exc:
                self._show_error("Rename dataset", exc)
            self._refresh_datasets()
            if self._session.dataset is not None:
                self._render_fresh()
            return
        checked = item.checkState(column) == Qt.CheckState.Checked
        try:
            self._pause_playback()
            if column == 0:
                self._viewer.set_dataset_hidden(row, checked)
            else:
                self._viewer.set_dataset_linked(row, checked)
        except Exception as exc:
            self._show_error("Update dataset", exc)
        self._refresh_datasets()
        if self._session.dataset is not None:
            self._auto_ranges()

    @Slot(int)
    def _match_mode_changed(self, _index: int) -> None:
        if self._updating or self._viewer is None:
            return
        try:
            self._viewer.set_match_mode(str(self.match_mode.currentData()))
        except Exception as exc:
            self._show_error("Update dataset matching", exc)
            return
        self._refresh_datasets()
        if self._session.dataset is not None:
            self._auto_ranges()

    def add_dataset(self, path: Path) -> None:
        """Open ``path`` next to the datasets already open (or as the first one)."""
        if self._viewer is None or self._session.dataset is None:
            self._open_dump(Path(path))
            return
        self._pause_playback()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            try:
                self._plot_request()
            except Exception:
                pass
            self._viewer.set_match_mode(str(self.match_mode.currentData()))
            self._viewer.add_dataset(Path(path))
            self._active = len(self._viewer.datasets) - 1
            self._refresh_datasets()
            self._auto_ranges()
        except Exception as exc:
            self._show_error("Open dataset", exc, critical=True)
        finally:
            QApplication.restoreOverrideCursor()

    @Slot()
    def _close_dataset(self) -> None:
        if self._viewer is None or not self._entries():
            return
        self._pause_playback()
        closing_primary = self._active == 0
        try:
            self._viewer.close_dataset(self._active)
        except Exception as exc:
            self._show_error("Close dataset", exc)
            return
        remaining = self._entries()
        if not remaining:
            self._active = 0
            self._fill_datasets()
            self.figure.clear()
            self.canvas.draw_idle()
            self.info_label.setText("")
            self.status_label.setText("Choose a PHDF dump to begin")
            return
        self._active = min(self._active, len(remaining) - 1)
        if closing_primary:
            self._refresh_after_open(self._session.dump_info, "", "")
        else:
            self._refresh_datasets()
            self._auto_ranges()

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
                if self._viewer.render_mode is self._rshow.RenderMode.SCENE_3D:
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
        if self._viewer is None or self._viewer.slice_state is None:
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
        if (
            self._viewer is None
            or self._viewer.slice_state is None
            or self.scene_slices.currentRow() < 0
        ):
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
        if (
            self._viewer is None
            or self._viewer.slice_state is None
            or self.scene_slices.currentRow() < 0
        ):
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

    # ------------------------------------------------------------------ panels
    # Each setting group is the unit that "Apply changes to all panels" copies.
    @staticmethod
    def _copy_group(
        group: str, source: Any, target: Any, one_dimensional: bool = False
    ) -> Any:
        """Return ``target`` with the ``group`` of settings taken from ``source``."""
        if group == "colormap":
            return replace(target, colormap=source.colormap)
        if group == "logarithmic":
            return replace(target, logarithmic=source.logarithmic)
        if group == "outlines":
            return replace(target, show_block_outlines=source.show_block_outlines)
        if group == "aspect":
            return replace(target, equal_aspect=source.equal_aspect)
        if group == "lineout":
            return replace(target, as_lineout=source.as_lineout, lineout=source.lineout)
        if group == "reflection":
            return replace(target, reflection=source.reflection)
        if group == "decor":
            return replace(
                target,
                show_colorbar=source.show_colorbar,
                show_axis_labels=source.show_axis_labels,
                show_tick_labels=source.show_tick_labels,
                show_ticks=source.show_ticks,
            )
        names = {
            "limits_x": ("x_min", "x_max"),
            "limits_y": ("y_min", "y_max"),
        }.get(group)
        if names is None:  # color ranges belong to their variable: never shared
            return target
        names = tuple(
            name
            for name in names
            if name in shareable_limits(source, target, one_dimensional)
        )
        return replace(
            target,
            limits=replace(
                target.limits, **{name: getattr(source.limits, name) for name in names}
            ),
        )

    COPYABLE_GROUPS = (
        "colormap",
        "logarithmic",
        "outlines",
        "aspect",
        "lineout",
        "reflection",
        "decor",
        "limits_x",
        "limits_y",
    )

    def _panel_label(self, spec: Any) -> str:
        selection = spec.selection
        text = spec.settings.name or selection.variable
        if selection.indices:
            text += " [{}]".format(self._rshow.format_indices(selection.indices))
        if spec.settings.as_lineout and self._lineout_capable:
            text += " · lineout"
        return text

    def _refresh_panels(self) -> None:
        """Rebuild the panel list from the model, keeping the current row selected."""
        self._current_panel = min(max(self._current_panel, 0), len(self._panels) - 1)
        blocked = self.panels.blockSignals(True)
        try:
            self.panels.clear()
            for spec in self._panels:
                item = QTreeWidgetItem(["", self._panel_label(spec)])
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                item.setCheckState(
                    0,
                    (
                        Qt.CheckState.Checked
                        if spec.settings.hidden
                        else Qt.CheckState.Unchecked
                    ),
                )
                item.setToolTip(0, "Hide this panel")
                self.panels.addTopLevelItem(item)
            if self._panels:
                self.panels.setCurrentItem(
                    self.panels.topLevelItem(self._current_panel)
                )
        finally:
            self.panels.blockSignals(blocked)
        self._fit_tree_height(self.panels)
        self.remove_panel_button.setEnabled(len(self._panels) > 1)

    def _update_panel_label(self) -> None:
        item = self.panels.topLevelItem(self._current_panel)
        if item is not None and self._panels:
            item.setText(1, self._panel_label(self._panels[self._current_panel]))

    def _panel_row_changed(self, current: Any, _previous: Any) -> None:
        if self._updating or current is None or not self._panels:
            return
        row = self.panels.indexOfTopLevelItem(current)
        if row < 0 or row == self._current_panel:
            return
        self._store_controls()
        self._current_panel = row
        self._load_panel_controls()

    def _panel_item_changed(self, item: Any, column: int) -> None:
        if self._updating or column != 0 or not self._panels:
            return
        row = self.panels.indexOfTopLevelItem(item)
        if row < 0 or row >= len(self._panels):
            return
        spec = self._panels[row]
        hidden = item.checkState(0) == Qt.CheckState.Checked
        if hidden != spec.settings.hidden:
            self._panels[row] = replace(
                spec, settings=replace(spec.settings, hidden=hidden)
            )
            self._render()

    def _selection_from_controls(self) -> Any:
        info = self._session.dataset.variable_info(self.variable.currentText())
        return self._rshow.FieldSelection(
            info.name,
            self._rshow.parse_indices(self.indices.text(), len(info.selectable_shape)),
        )

    def _settings_from_controls(self, base: Any) -> Any:
        """Read the selected-panel controls into settings (``hidden`` comes from base)."""
        limits = self._rshow.AxisLimits(
            _optional_float(self.limit_editors["x_min"]),
            _optional_float(self.limit_editors["x_max"]),
            _optional_float(self.limit_editors["y_min"]),
            _optional_float(self.limit_editors["y_max"]),
            _optional_float(self.limit_editors["value_min"]),
            _optional_float(self.limit_editors["value_max"]),
        )
        lineout = base.lineout
        if self._lineout_capable:
            lineout = self._rshow.LineoutSpec(
                self._rshow.LineoutDirection(str(self.lineout_direction.currentData())),
                self.lineout_position.value(),
            )
        return replace(
            base,
            colormap=colormap_name(
                self.colormap.currentText() or base.colormap,
                self.reverse_colormap.isChecked(),
            ),
            logarithmic=self.log_scale.isChecked(),
            show_block_outlines=self.block_outlines.isChecked(),
            equal_aspect=self.equal_aspect.isChecked(),
            as_lineout=self._lineout_capable and self.lineout_mode.isChecked(),
            lineout=lineout,
            reflection=self._reflection() if self._lineout_capable else base.reflection,
            limits=limits,
            y_label=self.y_axis_label.text().strip(),
            name=self._custom_name(),
            **{name: box.isChecked() for name, box in self.show_boxes.items()},
        )

    def _custom_name(self) -> str:
        """The display-name box as settings value: blank unless it differs from the variable."""
        text = self.panel_name.text().strip()
        return "" if text == self.variable.currentText() else text

    @Slot()
    def _name_edited(self) -> None:
        """Remember the display name for the panel's variable, for every panel."""
        if self._updating or not self._panels:
            return
        variable = self._panels[self._current_panel].selection.variable
        self._names.set(variable, self.panel_name.text())
        self._panels = self._names.apply(self._panels, variable)
        self.panel_name.setText(self._names.get(variable))
        self._refresh_panels()
        self._render_fresh()

    def _store_controls(self, strict: bool = False) -> None:
        """Write the controls into the selected panel of the model."""
        if self._updating or not self._panels or self._session.dataset is None:
            return
        spec = self._panels[self._current_panel]
        try:
            selection = self._selection_from_controls()
            settings = self._settings_from_controls(spec.settings)
        except Exception:
            if strict:
                raise
            return
        self._panels[self._current_panel] = replace(
            spec, selection=selection, settings=settings
        )

    def _load_panel_controls(self) -> None:
        """Show the selected panel's selection and settings in the controls."""
        if not self._panels:
            return
        spec = self._panels[self._current_panel]
        settings = spec.settings
        previous, self._updating = self._updating, True
        try:
            name = spec.selection.variable
            if self.variable.findText(name) >= 0:
                self.variable.setCurrentText(name)
            self._describe_variable(name)
            self.indices.setText(self._rshow.format_indices(spec.selection.indices))
            colormap = settings.colormap
            reverse = colormap.endswith("_r")
            self.colormap.setCurrentText(colormap[:-2] if reverse else colormap)
            self.reverse_colormap.setChecked(reverse)
            self.log_scale.setChecked(settings.logarithmic)
            self.block_outlines.setChecked(settings.show_block_outlines)
            self.equal_aspect.setChecked(settings.equal_aspect)
            self.y_axis_label.setText(settings.y_label)
            self.panel_name.setText(settings.name or spec.selection.variable)
            for name_, box in self.show_boxes.items():
                box.setChecked(getattr(settings, name_))
            for name_, editor in self.limit_editors.items():
                value = getattr(settings.limits, name_)
                editor.setText("" if value is None else "{:.8g}".format(value))
            for name_, box in self.reflect_boxes.items():
                box.setChecked(getattr(settings.reflection, name_))
            self._sync_lineout_controls()
        finally:
            self._updating = previous
        self._update_panel_label()

    def _describe_variable(self, name: str) -> None:
        if not name or self._session.dataset is None:
            return
        info = self._session.dataset.variable_info(name)
        self.shape.setText(
            "Shape {} · {}-D plot · selectable axes {}".format(
                info.shape,
                self._session.dump_info.dimension.value,
                info.selectable_shape or "none",
            )
        )

    def _targets(self, group: Optional[str] = None) -> List[int]:
        """Panels a change should reach: the selected one, or all when applying to all."""
        if self.apply_all.isChecked() and (
            group is None or group in self.COPYABLE_GROUPS
        ):
            return list(range(len(self._panels)))
        return [self._current_panel]

    def _carry_changes(self, before: Any, after: Any, targets: Sequence[int]) -> None:
        """Copy just the settings that changed from ``before`` to ``after``."""
        for index in targets:
            if index != self._current_panel:
                other = self._panels[index]
                self._panels[index] = replace(
                    other,
                    settings=propagate_changes(
                        before, after, other.settings, self._one_dimensional()
                    ),
                )

    def _one_dimensional(self) -> bool:
        info = self._session.dump_info
        return info is not None and info.dimension is self._rshow.PlotDimension.ONE_D

    def _panel_edited(self, group: str) -> None:
        """A control of the selected panel changed: store it, propagate, redraw."""
        if self._updating or not self._panels or self._session.dataset is None:
            return
        try:
            before = self._panels[self._current_panel].settings
            self._store_controls(strict=True)
            source = self._panels[self._current_panel].settings
            targets = self._targets(group)
            self._carry_changes(before, source, targets)
        except Exception as exc:
            self._show_error("Update panel", exc)
            return
        self._update_panel_label()
        if group in ("lineout", "reflection"):
            self._auto_ranges(panels=targets)
        elif group.startswith("limits") or group == "y_label":
            self._render_fresh()
        else:
            self._render()

    def _copy_settings_to_all(self) -> None:
        if not self._panels or self._session.dataset is None:
            return
        try:
            self._store_controls(strict=True)
        except Exception as exc:
            self._show_error("Update panel", exc)
            return
        source = self._panels[self._current_panel].settings
        for index, other in enumerate(self._panels):
            settings = other.settings
            for group in self.COPYABLE_GROUPS:
                settings = self._copy_group(
                    group, source, settings, self._one_dimensional()
                )
            self._panels[index] = replace(other, settings=settings)
        self._auto_ranges(
            panels=list(range(len(self._panels))), preserve_spatial_limits=True
        )

    @Slot()
    def _indices_edited(self) -> None:
        if self._updating:
            return
        try:
            self._store_controls(strict=True)
        except Exception as exc:
            self._show_error("Panel selection", exc)
            return
        self._update_panel_label()
        self._auto_ranges(panels=[self._current_panel])

    def _add_panel(self) -> None:
        if self._session.dataset is None or not self._panels:
            return
        self._store_controls()
        dialog = PanelDialog(
            self._rshow,
            self._session.dataset,
            self,
            preferred_variable=self.variable.currentText(),
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            template = self._panels[self._current_panel].settings
            settings = replace(
                template,
                hidden=False,
                y_label="",
                limits=self._rshow.AxisLimits(),
            )
            selection = dialog.selection()
            settings = replace(settings, name=self._names.stored(selection.variable))
            self._panels.append(self._rshow.PanelSpec(selection, settings))
            self._current_panel = len(self._panels) - 1
            self._refresh_panels()
            self._load_panel_controls()
            self._auto_ranges(panels=[self._current_panel])

    def _remove_panel(self) -> None:
        if len(self._panels) < 2:
            return
        del self._panels[self._current_panel]
        self._current_panel = min(self._current_panel, len(self._panels) - 1)
        self._refresh_panels()
        self._load_panel_controls()
        self._render_fresh()

    @Slot(str)
    def _colormap_changed(self, name: str) -> None:
        # The combo box is editable: only render once the text names a real colormap.
        if is_valid_colormap(colormap_name(name, False)):
            self._panel_edited("colormap")

    def _variable_changed(
        self, name: str, preferred_indices: Optional[str] = None
    ) -> None:
        if self._updating or not name or self._session.dataset is None:
            return
        self._describe_variable(name)
        info = self._session.dataset.variable_info(name)
        self.indices.setText(",".join("0" for _ in info.selectable_shape))
        self.panel_name.setText(self._names.get(name))
        try:
            self._store_controls(strict=True)
        except Exception as exc:
            self._show_error("Panel selection", exc)
            return
        self._update_panel_label()
        self._auto_ranges(panels=[self._current_panel])

    # ------------------------------------------------------------------ lineouts
    def _sync_lineout_controls(self) -> None:
        spec = self._panels[self._current_panel] if self._panels else None
        state = (
            None
            if self._viewer is None or spec is None
            else self._viewer.lineout_state_for(spec.settings.lineout)
        )
        capable = state is not None and supports_capability(self._rshow, "lineout_v1")
        self._lineout_capable = capable
        self.lineout_group.setVisible(capable)
        self.reflect_group.setVisible(
            capable and supports_capability(self._rshow, "reflection_v1")
        )
        if not capable:
            blocked = self.lineout_mode.blockSignals(True)
            self.lineout_mode.setChecked(False)
            self.lineout_mode.blockSignals(blocked)
            return
        widgets = (
            self.lineout_direction,
            self.lineout_slider,
            self.lineout_position,
            self.lineout_mode,
        )
        blocked = [widget.blockSignals(True) for widget in widgets]
        try:
            self.lineout_direction.setCurrentIndex(
                self.lineout_direction.findData(state.spec.direction.value)
            )
            self._lineout_slider_minimum = state.minimum
            self._lineout_slider_maximum = state.maximum
            self._lineout_step = state.step
            extent = state.maximum - state.minimum
            fraction = (
                0.0 if extent <= 0.0 else (state.spec.position - state.minimum) / extent
            )
            self.lineout_slider.setValue(
                round(max(0.0, min(1.0, fraction)) * SLICE_SLIDER_STEPS)
            )
            self.lineout_position.setRange(state.minimum, state.maximum)
            self.lineout_position.setSingleStep(state.step)
            self.lineout_position.setValue(state.spec.position)
            self.lineout_axis_label.setText(
                "{} =".format("y" if state.spec.direction.value == "x" else "x")
            )
            self.lineout_mode.setChecked(spec.settings.as_lineout)
        finally:
            for widget, previous in zip(widgets, blocked):
                widget.blockSignals(previous)

    def _reflection(self) -> Any:
        return self._rshow.Reflection(
            **{name: box.isChecked() for name, box in self.reflect_boxes.items()}
        )

    @Slot(bool)
    def _lineout_mode_changed(self, _enabled: bool) -> None:
        if self._updating or not self._lineout_capable:
            return
        self._panel_edited("lineout")

    @Slot(int)
    def _lineout_direction_changed(self, _index: int) -> None:
        if self._updating or not self._lineout_capable or self._viewer is None:
            return
        self.lineout_timer.stop()
        direction = self._rshow.LineoutDirection(
            str(self.lineout_direction.currentData())
        )
        state = self._viewer.lineout_state_for(self._rshow.LineoutSpec(direction, None))
        spec = self._panels[self._current_panel]
        self._panels[self._current_panel] = replace(
            spec, settings=replace(spec.settings, lineout=state.spec)
        )
        self._sync_lineout_controls()
        self._panel_edited("lineout")

    @Slot(int)
    def _lineout_slider_moved(self, value: int) -> None:
        if self._updating or not self._lineout_capable:
            return
        position = self._lineout_slider_minimum + (value / SLICE_SLIDER_STEPS) * (
            self._lineout_slider_maximum - self._lineout_slider_minimum
        )
        self.lineout_position.setValue(position)
        self.lineout_timer.start()

    @Slot()
    def _lineout_changed(self) -> None:
        if self._updating or not self._lineout_capable:
            return
        self.lineout_timer.stop()
        self.lineout_position.interpretText()
        self._panel_edited("lineout")

    def _step_lineout(self, cells: int) -> None:
        if not self._lineout_capable:
            return
        self.lineout_timer.stop()
        self.lineout_position.setValue(
            self.lineout_position.value() + cells * self._lineout_step
        )
        self._lineout_changed()

    @Slot(bool)
    def _reflection_changed(self, _checked: bool) -> None:
        if self._updating or not self._lineout_capable:
            return
        self._panel_edited("reflection")

    # ------------------------------------------------------------------ requests
    def _plot_request(self) -> Any:
        layout = {
            "auto": self._rshow.PanelLayout.AUTO,
            "horizontal": self._rshow.PanelLayout.HORIZONTAL,
            "vertical": self._rshow.PanelLayout.VERTICAL,
        }[str(self.layout_mode.currentData())]
        self._store_controls(strict=True)
        first = self._panels[0].settings
        style_values = dict(
            colormap=first.colormap,
            logarithmic=first.logarithmic,
            log_floor=float(self.log_floor.text()),
            show_block_outlines=first.show_block_outlines,
            equal_aspect=first.equal_aspect,
            auto_scale_style=self.auto_style.isChecked(),
            base_font_size=self.font_size.value(),
            panel_layout=layout,
        )
        if supports_capability(self._rshow, "figure_title_v1"):
            style_values["show_figure_title"] = self.figure_title.isChecked()
        if supports_capability(self._rshow, "font_scale_v1"):
            style_values["font_scale"] = self.font_scale.value() / 100.0
        if supports_capability(self._rshow, "fast_amr_rendering_v1"):
            style_values["fast_render"] = self.fast_render.isChecked()
        text_rendering = self._activate_text_rendering()
        appearance = build_plot_appearance(
            self._rshow, str(self.theme.currentData()), text_rendering
        )
        if appearance is not None:
            style_values["appearance"] = appearance
        style = self._rshow.PlotStyle(**style_values)
        panels = tuple(self._panels)
        if self._viewer is None:
            return self._rshow.PlotRequest(
                panels[0].selection,
                tuple(panel.selection for panel in panels[1:]),
                first.limits,
                style,
                panels=panels,
            )
        self._viewer.set_style(style)
        self._viewer.set_panels(panels)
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

    def _auto_ranges(
        self,
        render: bool = True,
        preserve_spatial_limits: bool = False,
        panels: Optional[Sequence[int]] = None,
    ) -> None:
        """Fill the plot limits of ``panels`` (default: every panel) from the data."""
        if self._session.dataset is None or not self._panels:
            return
        try:
            self._plot_request()
            targets = range(len(self._panels)) if panels is None else panels
            for index in targets:
                spec = self._panels[index]
                if self._viewer is not None:
                    ranges = self._viewer.suggested_ranges(
                        self._viewer.panels[index].selection,
                        preserve_spatial_limits=preserve_spatial_limits,
                        panel=index,
                    )
                else:
                    ranges = self._rshow.suggest_ranges(
                        self._session.dataset,
                        spec.selection,
                        spec.settings.logarithmic,
                        float(self.log_floor.text()),
                    )
                self._panels[index] = replace(
                    spec, settings=replace(spec.settings, limits=ranges.limits)
                )
            self._load_panel_controls()
            if render:
                self._render_fresh()
        except Exception as exc:
            self._show_error("Automatic plot ranges", exc)

    def _auto_ranges_selected(self) -> None:
        self._auto_ranges(panels=self._targets())

    @Slot(bool)
    def _log_changed(self, enabled: bool) -> None:
        if self._updating or self._session.dataset is None or not self._panels:
            return
        try:
            before = self._panels[self._current_panel].settings
            self._store_controls(strict=True)
            source = self._panels[self._current_panel].settings
            targets = self._targets("logarithmic")
            self._carry_changes(before, source, targets)
            if self._viewer is not None:
                self._viewer.clear_locked_ranges()
            self._auto_ranges(preserve_spatial_limits=True, panels=targets)
        except Exception as exc:
            self._show_error("Update logarithmic scale", exc)

    @Slot()
    def _log_floor_changed(self) -> None:
        if self._session.dataset is None or not self._panels:
            return
        if self._viewer is not None:
            self._viewer.clear_locked_ranges()
        self._auto_ranges(preserve_spatial_limits=True)

    @Slot()
    def _find_series_ranges(self) -> None:
        if self._viewer is None or self._session.dataset is None or not self._panels:
            return
        self._pause_playback()
        progress = QProgressDialog("Scanning the series…", "Cancel", 0, 100, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(300)

        def report(done: int, total: int) -> bool:
            progress.setMaximum(max(total, 1))
            progress.setValue(done)
            QApplication.processEvents()
            return not progress.wasCanceled()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._plot_request()
            found = self._viewer.find_series_ranges(report)
        except Exception as exc:
            progress.close()
            QApplication.restoreOverrideCursor()
            self._show_error("Find series ranges", exc)
            return
        progress.close()
        QApplication.restoreOverrideCursor()
        if found is None:
            self.status_label.setText("Series range search cancelled")
            return
        blocked = self.lock_value_scale.blockSignals(True)
        self.lock_value_scale.setChecked(True)
        self.lock_value_scale.blockSignals(blocked)
        lines = []
        for spec, limits in zip(self._panels, found):
            if limits.value_min is not None:
                lines.append(
                    "{}: {:.6g} … {:.6g}".format(
                        spec.selection.variable, limits.value_min, limits.value_max
                    )
                )
        self.series_ranges_label.setText(
            "Range over {} dumps (locked)\n{}".format(
                len(self._session.dump_info.neighboring_dumps) or 1, "\n".join(lines)
            )
        )
        self._auto_ranges()

    @Slot(bool)
    def _lock_value_scale_changed(self, enabled: bool) -> None:
        if self._viewer is None:
            return
        self._viewer.set_value_scale_locked(enabled)
        if not enabled:
            self.series_ranges_label.setText("")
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
            self.info_label.setText(brief(result.title, 400))
            self.info_label.setToolTip(result.title)
            self.status_label.setText(
                "{} panel{}".format(
                    result.panel_count, "s" if result.panel_count != 1 else ""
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

    def _view_changed(self, event: Any = None) -> None:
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
        if self.play_timer.isActive() or getattr(self, "_playing", False):
            self._pause_playback()
            return
        if self.dump_combo.count() < 2:
            self._show_error(
                "Playback",
                ValueError("Open a directory containing at least two PHDF dumps"),
            )
            return
        self._update_playback_interval()
        self._playing = True
        self._hold_text(True)
        self.play_timer.start()
        self.play_button.setText("Pause")

    def _auto_borders(self) -> None:
        reset = getattr(self._renderer, "reset_manual_layout", None)
        if callable(reset):
            reset()
            self._render_fresh()

    def _hold_text(self, enabled: bool) -> None:
        """Keep plot text sizes steady while frames play."""
        hold = getattr(getattr(self, "_renderer", None), "hold_text_scales", None)
        if callable(hold):
            hold(enabled)

    def _pause_playback(self) -> None:
        if getattr(self, "_playing", False):
            self._hold_text(False)
        self._playing = False
        if hasattr(self, "play_timer"):
            self.play_timer.stop()
        if hasattr(self, "play_button"):
            self.play_button.setText("Play")

    def pause_playback(self) -> None:
        self._pause_playback()

    def _show_error(self, title: str, error: Exception, critical: bool = False) -> None:
        was_playing = getattr(self, "_playing", False) or (
            hasattr(self, "play_timer") and self.play_timer.isActive()
        )
        self._pause_playback()
        if hasattr(self, "resize_timer"):
            self.resize_timer.stop()
        if hasattr(self, "status_label"):
            prefix = "Playback stopped" if was_playing else "Error"
            self.status_label.setText("{} · {}".format(prefix, brief(error, 300)))
            self.status_label.setToolTip(brief(error, 1500))
        if self._showing_error:
            return
        self._showing_error = True
        try:
            show_dialog = QMessageBox.critical if critical else QMessageBox.warning
            show_dialog(self, title, brief(error, 1500))
        finally:
            self._showing_error = False

    def _play_next(self) -> None:
        """Timer slot: show the next frame, then schedule the following one.

        The timer is stopped while a frame loads and renders and restarted
        afterwards with the time already spent subtracted. A fixed repeating timer
        fires again as soon as a slow frame finishes, which queues frames
        back-to-back and starves the event loop (frozen buttons and window).
        """
        started = time.monotonic()
        self.play_timer.stop()
        try:
            self._advance_frame()
        finally:
            if getattr(self, "_playing", False):
                elapsed_ms = (time.monotonic() - started) * 1000.0
                # Always leave a few milliseconds so input events are processed.
                delay = max(5, round(1000.0 / self.fps.value() - elapsed_ms))
                self.play_timer.start(delay)

    def _advance_frame(self) -> None:
        if self._viewer is not None:
            next_path = self._viewer.next_path(
                loop=self.loop.isChecked(), index=self._active
            )
            if next_path is None:
                self._pause_playback()
                return
            self._open_dump(next_path, pause_playback=False, index=self._active)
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
        dialog = SaveFigureDialog(self, self._save_defaults)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        options = dialog.options()
        self._save_defaults = options
        extension = options["format"]
        movie = extension in {"mp4", "gif"}
        default = "{}_{}.{}".format(
            self._session.dump_info.path.stem,
            self.variable.currentText().replace(".", "_"),
            extension,
        )
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save movie" if movie else "Save figure",
            str(self._session.dump_info.path.parent / default),
            "{} (*.{});;All files (*)".format(extension.upper(), extension),
        )
        if not filename:
            return
        if Path(filename).suffix.lower() != "." + extension:
            filename += "." + extension
        if movie:
            self._export_movie(filename)
            return
        try:
            save_publication_figure(
                self._rshow,
                self._renderer,
                self.figure,
                Path(filename),
                dpi=options["dpi"],
                quality=options["quality"] if extension == "jpg" else None,
                transparent=options["transparent"],
            )
            self.status_label.setText("Saved {}".format(filename))
        except Exception as exc:
            self._show_error("Save figure", exc, critical=True)

    def _export_movie(self, filename: Optional[str] = None) -> None:
        if self._session.dump_info is None:
            return
        self._pause_playback()
        paths = self._session.dump_info.neighboring_dumps
        if len(paths) < 2:
            self._show_error(
                "Export movie",
                ValueError("Open a directory containing at least two PHDF dumps"),
            )
            return
        if not math.isfinite(self.fps.value()) or self.fps.value() <= 0:
            self._show_error(
                "Export movie", ValueError("FPS must be a positive number")
            )
            return
        if not isinstance(filename, str) or not filename:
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
            export_options = {
                "on_progress": update,
                "is_cancelled": progress.wasCanceled,
            }
            if self._viewer is not None:
                paths, extra_paths, labels = self._viewer.movie_plan()
                export_options["extra_paths"] = extra_paths
                export_options["run_labels"] = labels
            self._rshow.export_movie(
                paths,
                Path(filename),
                self.fps.value(),
                self.figure,
                self._plot_request(),
                self._renderer,
                **export_options,
            )
            self.status_label.setText("Saved movie: {}".format(filename))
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
    parser.add_argument(
        "phdf",
        nargs="*",
        help="dumps to open: the first is the main dataset, the others are added",
    )
    args = parser.parse_args(argv)
    quiet_accessibility_warnings()
    application = QApplication.instance() or QApplication(sys.argv[:1])
    application.setApplicationName("rshow")
    application.setOrganizationName("riot")
    window = QMainWindow()
    window.setWindowTitle("PHDF Plot Viewer")
    viewer = ResultsViewerWidget(
        Path(args.phdf[0]) if args.phdf else None,
        parent=window,
        extra_dumps=[Path(path) for path in args.phdf[1:]],
    )
    window.setCentralWidget(viewer)
    window.resize(1300, 920)
    window.show()
    result = application.exec()
    viewer.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
