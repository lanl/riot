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

"""PySide6 front end for the rshow PHDF viewer.

``ResultsViewerWidget`` is an embeddable ``QWidget``; applications such as RiotUI
use it directly (optionally subclassing it) instead of re-implementing the viewer.
``main`` runs it as a standalone window. Importing this module requires PySide6; the
rest of ``rshowlib`` does not. What the viewer does is implemented once for every front
end in :mod:`rshowlib.frontend`; this module holds the widgets.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import math
import os
from pathlib import Path
import re
import sys

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QLoggingCategory, Qt, QTimer, Signal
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
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .appearance import THEMES, available_colormaps
from .exporting import (
    DEFAULT_FIGURE_DPI,
    DEFAULT_FIGURE_FORMAT,
    DEFAULT_JPEG_QUALITY,
    FIGURE_FORMATS,
    MOVIE_FORMATS,
)
from .frontend import (
    LIMITS,
    LINEOUT_DIRECTIONS,
    MATCH_MODES,
    PANEL_LAYOUTS,
    REFLECTIONS,
    SHOW_OPTIONS,
    SLICE_PLANES,
    WINDOW_TITLE,
    Progress,
    RshowToolbarMixin,
    ViewerFrontend,
)
from .texfonts import available_text_rendering

SCIENTIFIC_NUMBER_PATTERN = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d*)?$"
)
SLIDER_STEPS = 10000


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


# -- widgets as controls of the shared front end -------------------------------------


class _Control:
    """A widget's value, set without triggering the widget's signals."""

    def __init__(self, widget, get, put):
        self._widget, self.get, self._put = widget, get, put

    def set(self, value) -> None:
        blocked = self._widget.blockSignals(True)
        try:
            self._put(value)
        finally:
            self._widget.blockSignals(blocked)


def _check(box: QCheckBox) -> _Control:
    return _Control(box, box.isChecked, lambda value: box.setChecked(bool(value)))


def _number(spin: QDoubleSpinBox) -> _Control:
    return _Control(spin, spin.value, lambda value: spin.setValue(float(value)))


def _text(widget) -> _Control:
    """A line edit, label, or combo box exchanged as its text."""
    if isinstance(widget, QComboBox):
        return _Control(widget, widget.currentText, widget.setCurrentText)
    return _Control(widget, widget.text, lambda value: widget.setText(str(value)))


def _choice(combo: QComboBox) -> _Control:
    """A combo box exchanged as the key stored with each item."""
    return _Control(
        combo,
        combo.currentData,
        lambda key: combo.setCurrentIndex(max(combo.findData(key), 0)),
    )


class ScientificDoubleSpinBox(QDoubleSpinBox):
    """A spin box that accepts scientific notation and shows 15 digits."""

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


class PositionEditor(QWidget):
    """A coordinate chosen with a slider, a number, or cell by cell.

    ``moved`` is emitted while the slider moves and ``edited`` when a number was
    entered. As a control, it holds the position.
    """

    moved = Signal()
    edited = Signal()
    stepped = Signal(int)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, SLIDER_STEPS)
        self.slider.valueChanged.connect(self._slider_moved)
        layout.addWidget(self.slider)
        row = QHBoxLayout()
        self.number = ScientificDoubleSpinBox()
        self.number.setDecimals(100)
        self.number.editingFinished.connect(self.edited)
        for text, cells in (("− cell", -1), (None, 0), ("+ cell", 1)):
            if text is None:
                row.addWidget(self.number, 1)
                continue
            button = QPushButton(text)
            button.clicked.connect(
                lambda _=False, cells=cells: self.stepped.emit(cells)
            )
            row.addWidget(button)
        layout.addLayout(row)

    def set_range(self, low: float, high: float, step: float) -> None:
        blocked = self.number.blockSignals(True)
        self.number.setRange(low, high)
        self.number.setSingleStep(step)
        self.number.blockSignals(blocked)

    def get(self) -> float:
        return self.number.value()

    def set(self, position: float) -> None:
        low, high = self.number.minimum(), self.number.maximum()
        fraction = (position - low) / (high - low) if high > low else 0.0
        for widget, value in (
            (self.slider, round(min(max(fraction, 0.0), 1.0) * SLIDER_STEPS)),
            (self.number, position),
        ):
            blocked = widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(blocked)

    def _slider_moved(self, value: int) -> None:
        low, high = self.number.minimum(), self.number.maximum()
        blocked = self.number.blockSignals(True)
        self.number.setValue(low + value / SLIDER_STEPS * (high - low))
        self.number.blockSignals(blocked)
        self.moved.emit()


class RshowNavigationToolbar(RshowToolbarMixin, NavigationToolbar2QT):
    def __init__(self, canvas, frontend):
        self.frontend = frontend
        super().__init__(canvas, frontend)
        action = self.addAction("Auto borders")
        action.setToolTip(
            "Forget borders set with Configure subplots and fit them automatically"
        )
        action.triggered.connect(lambda _checked=False: frontend._auto_borders())


# -- dialogs ---------------------------------------------------------------------------


def _dialog_buttons(dialog: QDialog, accept) -> QDialogButtonBox:
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
    )
    buttons.accepted.connect(accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


class SaveFigureDialog(QDialog):
    """Choose the file format and quality options for saving a figure."""

    def __init__(self, parent: QWidget | None, defaults: dict | None = None):
        super().__init__(parent)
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
        self.movie_note = _secondary(
            QLabel("A movie renders every dump of the series at screen size.")
        )
        layout.addRow(self.movie_note)
        layout.addRow(_dialog_buttons(self, self.accept))
        self.format.currentIndexChanged.connect(self._format_changed)
        self._format_changed()

    def _format_changed(self, _index: int = 0) -> None:
        extension = self.format.currentData()
        movie = extension in dict(MOVIE_FORMATS)
        self.dpi.setEnabled(not movie)
        self.quality.setVisible(extension == "jpg")
        self.quality_label.setVisible(extension == "jpg")
        self.transparent.setVisible(not movie and extension != "jpg")
        self.movie_note.setVisible(movie)

    def options(self) -> dict:
        return {
            "format": self.format.currentData(),
            "dpi": self.dpi.value(),
            "quality": self.quality.value(),
            "transparent": self.transparent.isChecked(),
        }


class PanelDialog(QDialog):
    """Choose the variable and selector indices of a new panel."""

    def __init__(self, viewer: ViewerFrontend, names, offered: str) -> None:
        super().__init__(viewer)
        self._viewer = viewer
        self.setWindowTitle("Add panel")
        layout = QFormLayout(self)
        self.variable = QComboBox()
        self.variable.addItems(names)
        self.variable.setCurrentText(offered)
        layout.addRow("Variable", self.variable)
        self.indices = QLineEdit()
        layout.addRow("Selector indices", self.indices)
        self.shape = QLabel()
        self.shape.setWordWrap(True)
        layout.addRow("Field shape", self.shape)
        layout.addRow(_dialog_buttons(self, self._accept_selection))
        self.variable.currentTextChanged.connect(self._variable_changed)
        self._variable_changed(offered)

    def _variable_changed(self, name: str) -> None:
        shape, indices = self._viewer._describe_variable(name)
        self.shape.setText(shape)
        self.indices.setText(indices)

    def selection(self):
        return self._viewer._selection(self.variable.currentText(), self.indices.text())

    def _accept_selection(self) -> None:
        try:
            self.selection()
        except Exception as exc:
            QMessageBox.warning(self, "Panel selection", str(exc))
            return
        self.accept()


class _ProgressDialog(Progress):
    def __init__(self, parent: QWidget, title: str):
        self._dialog = QProgressDialog(title + "…", "Cancel", 0, 1, parent)
        self._dialog.setWindowTitle(title)
        self._dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self._dialog.setMinimumDuration(0)
        self._dialog.setAutoReset(False)

    @property
    def cancelled(self) -> bool:
        return self._dialog.wasCanceled()

    def update(self, done: int, total: int, text: str) -> None:
        self._dialog.setMaximum(max(total, 1))
        self._dialog.setLabelText(text)
        self._dialog.setValue(done)
        QApplication.processEvents()

    def close(self) -> None:
        self._dialog.close()
        self._dialog.deleteLater()


# -- the viewer ----------------------------------------------------------------------------


def _secondary(label: QLabel) -> QLabel:
    label.setObjectName("secondary")
    label.setWordWrap(True)
    return label


def _single_line(label: QLabel) -> QLabel:
    """A label whose text is clipped rather than widening the window."""
    label.setObjectName("secondary")
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    label.setMinimumWidth(0)
    return label


def _heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("heading")
    return label


def _labeled(label: str, widget: QWidget) -> QWidget:
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(QLabel(label))
    layout.addWidget(widget)
    return container


def _combo(choices) -> QComboBox:
    combo = QComboBox()
    for key, label in choices:
        combo.addItem(label, key)
    return combo


def _spin(low, high, value, decimals=1, step=1.0, suffix="") -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setSuffix(suffix)
    spin.setValue(value)
    return spin


def _list(*headers: str) -> QTreeWidget:
    """A list whose last column takes the space that the others leave."""
    tree = QTreeWidget()
    tree.setHeaderLabels(list(headers))
    tree.setRootIsDecorated(False)
    header = tree.header()
    for column in range(len(headers) - 1):
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(len(headers) - 1, QHeaderView.ResizeMode.Stretch)
    _fit_height(tree)  # room for one row until rows arrive
    return tree


def _fit_height(tree: QTreeWidget, max_rows: int = 8) -> None:
    """Size a list to its rows: it grows as rows are added, up to ``max_rows``.

    Beyond that the list scrolls, so a long list cannot push the other controls
    out of sight.
    """
    rows = tree.topLevelItemCount()
    height = tree.sizeHintForRow(0) if rows else tree.fontMetrics().height() + 6
    visible = min(max(rows, 1), max_rows) * max(height, 16)
    header = tree.header().sizeHint().height()
    tree.setFixedHeight(header + visible + 2 * tree.frameWidth() + 4)


def _show_rows(tree: QTreeWidget, rows, tooltips=(), editable=False) -> None:
    """Show ``(label, checks)`` rows: check boxes in the first columns, then the label.

    Existing rows are updated rather than replaced: this runs while a row reports that
    the user changed it, and Qt must not see that row deleted under its feet.
    """
    removed = []
    while tree.topLevelItemCount() > len(rows):
        removed.append(tree.takeTopLevelItem(tree.topLevelItemCount() - 1))
    if removed:  # keep them alive until Qt is done with the current event
        QTimer.singleShot(0, removed.clear)
    flags = (
        Qt.ItemFlag.ItemIsEnabled
        | Qt.ItemFlag.ItemIsSelectable
        | Qt.ItemFlag.ItemIsUserCheckable
    )
    for row, (label, checks) in enumerate(rows):
        item = tree.topLevelItem(row)
        if item is None:
            item = QTreeWidgetItem()
            item.setFlags(flags | Qt.ItemFlag.ItemIsEditable if editable else flags)
            for column, text in enumerate(tooltips):
                item.setToolTip(column, text)
            tree.addTopLevelItem(item)
        for column, checked in enumerate(checks):
            item.setCheckState(
                column, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
            )
        item.setText(len(checks), label)
    _fit_height(tree)


class ResultsViewerWidget(ViewerFrontend, QWidget):
    dump_changed = Signal(str)

    def __init__(
        self,
        initial_dump: Path | None = None,
        rshow=None,
        parent: QWidget | None = None,
        settings=None,
        extra_dumps=(),
    ) -> None:
        """Create the viewer, open on ``initial_dump`` and ``extra_dumps`` if given.

        ``settings`` stores preferences (``QSettings`` or
        ``rshowlib.preferences.Preferences``). ``rshow`` is the ``rshowlib`` package
        itself, which hosts pass along to subclasses as ``self._rshow``.
        """
        QWidget.__init__(self, parent)
        quiet_accessibility_warnings()
        self._rshow = rshow or importlib.import_module(__package__)
        self._timers: dict[str, QTimer] = {}
        self._init_frontend(settings)
        self.figure = Figure(figsize=(8, 7), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("button_release_event", self._view_changed)
        self.canvas.mpl_connect("scroll_event", self._view_scrolled)
        self.navigation = RshowNavigationToolbar(self.canvas, self)
        self._build_widgets()
        self.controls = self._collect_controls()
        self._start([] if initial_dump is None else [initial_dump, *extra_dumps])

    def open_result(self, path: Path) -> None:
        """Replace the first dataset's dump."""
        self._open_dump(path)

    # -- building the window -------------------------------------------------------------

    def _build_widgets(self) -> None:
        controls = QWidget()
        column = QVBoxLayout(controls)
        self._build_playback(column)
        for title, build in (
            ("Datasets", self._build_datasets),
            ("Panels", self._build_panels),
            ("Selected panel", self._build_selected_panel),
            ("Global settings (all panels)", self._build_global),
        ):
            group = QGroupBox(title)
            build(QVBoxLayout(group))
            column.addWidget(group)
        self._button(column, "Plot", self._replot)
        self._buttons(
            column,
            ("Save figure…", self._save_figure),
            ("Export movie…", self._export_movie),
        )
        column.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        plot = QFrame()
        plot.setObjectName("plotSurface")
        plot_layout = QVBoxLayout(plot)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        # Dump names, times and positions are shown here, not in the plot titles.
        self.info_label = _single_line(QLabel())
        self.info_label.setContentsMargins(8, 4, 8, 0)
        plot_layout.addWidget(self.info_label)
        plot_layout.addWidget(self.canvas, 1)
        self.navigation.setObjectName("plotToolbar")
        plot_layout.addWidget(self.navigation)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(scroll)
        splitter.addWidget(plot)
        # Size the control column to its contents (plus scrollbar and frame) so the
        # whole panel is visible at launch without a horizontal scrollbar.
        needed = (
            controls.sizeHint().width()
            + scroll.verticalScrollBar().sizeHint().width()
            + 2 * scroll.frameWidth()
            + 6
        )
        scroll.setMinimumWidth(max(310, needed))
        scroll.setMaximumWidth(max(390, needed + 80))
        splitter.setSizes([needed, max(910, 1300 - needed)])
        splitter.setCollapsible(1, False)
        self.status_label = _single_line(QLabel())
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(splitter, 1)
        root.addWidget(self.status_label)

    @staticmethod
    def _button(layout, text: str, clicked, tooltip: str = "") -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tooltip)
        button.clicked.connect(lambda _checked=False: clicked())
        layout.addWidget(button)
        return button

    def _buttons(self, layout, *buttons) -> list[QPushButton]:
        row = QHBoxLayout()
        made = [self._button(row, *button) for button in buttons]
        layout.addLayout(row)
        return made

    @staticmethod
    def _check(layout, text: str, toggled, tooltip: str = "", place=()) -> QCheckBox:
        box = QCheckBox(text)
        box.setToolTip(tooltip)
        box.toggled.connect(lambda _checked: toggled())
        layout.addWidget(box, *place)
        return box

    def _build_playback(self, layout) -> None:
        self.dump_combo = QComboBox()
        self.dump_combo.currentIndexChanged.connect(self._dump_selected)
        layout.addWidget(_labeled("Dump", self.dump_combo))
        _previous, self.play_button, _next = self._buttons(
            layout,
            ("Previous", lambda: self._step_dump(-1)),
            ("Play", self._toggle_playback),
            ("Next", lambda: self._step_dump(1)),
        )
        row = QHBoxLayout()
        self.fps = _spin(0.1, 120.0, 5.0)
        row.addWidget(QLabel("FPS"))
        row.addWidget(self.fps)
        self.loop = QCheckBox("Loop")
        row.addWidget(self.loop)
        layout.addLayout(row)

    def _build_datasets(self, layout) -> None:
        self.datasets = _list("Hide", "Link", "Dataset")
        self.datasets.currentItemChanged.connect(self._dataset_row_changed)
        self.datasets.itemChanged.connect(self._dataset_item_changed)
        layout.addWidget(self.datasets)
        _open, self.close_dataset_button, _reload = self._buttons(
            layout,
            ("Open…", self._choose_dump),
            ("Close", self._close_dataset),
            (
                "Reload",
                self._reload_dump,
                "Read the selected dataset's current dump again",
            ),
        )
        self.match_mode = _combo(MATCH_MODES)
        self.match_mode.setToolTip(
            "How linked datasets are matched when one of them steps."
        )
        self.match_mode.currentIndexChanged.connect(
            lambda _index: self._match_mode_changed()
        )
        layout.addWidget(self.match_mode)

    def _build_panels(self, layout) -> None:
        self.panels = _list("Hide", "Panel")
        self.panels.currentItemChanged.connect(self._panel_row_changed)
        self.panels.itemChanged.connect(self._panel_item_changed)
        layout.addWidget(self.panels)
        _add, self.remove_panel_button = self._buttons(
            layout, ("Add…", self._add_panel), ("Remove", self._remove_panel)
        )

    def _build_selected_panel(self, layout) -> None:
        edited = self._panel_edited

        def line_edit(finished) -> QLineEdit:
            editor = QLineEdit()
            editor.editingFinished.connect(finished)
            return editor

        row = QHBoxLayout()
        self.apply_all = QCheckBox("Apply changes to all panels")
        self.apply_all.setToolTip(
            "When checked, changing a setting below sets it on every panel, not only "
            "the selected one."
        )
        row.addWidget(self.apply_all)
        self._button(
            row,
            "Copy to all",
            self._copy_settings_to_all,
            "Copy the selected panel's settings (not its variable, hidden state, "
            "label or color range) to every other panel.",
        )
        layout.addLayout(row)
        self.variable = QComboBox()
        self.variable.currentTextChanged.connect(lambda _name: self._variable_changed())
        layout.addWidget(_labeled("Variable", self.variable))
        self.panel_name = line_edit(self._name_edited)
        self.panel_name.setToolTip(
            "Name shown for this variable on colorbars and line plots, in every panel "
            "and for the rest of the session. LaTeX-style math works: \\alpha_0 or "
            "T_e [K] are typeset automatically, or put math between $ signs."
        )
        layout.addWidget(_labeled("Display name", self.panel_name))
        self.indices = line_edit(edited)
        layout.addWidget(_labeled("Selector indices", self.indices))
        self.shape = _secondary(QLabel("No field loaded"))
        layout.addWidget(self.shape)
        layout.addWidget(_secondary(QLabel("Example: component,z = 4,0")))
        self._build_lineout(layout)

        form = QFormLayout()
        self.colormap = QComboBox()
        self.colormap.setEditable(True)
        self.colormap.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.colormap.addItems(available_colormaps())
        self.colormap.currentTextChanged.connect(lambda _name: edited())
        form.addRow("Colormap", self.colormap)
        self.reverse_colormap = QCheckBox("Reverse colormap")
        self.reverse_colormap.toggled.connect(lambda _checked: edited())
        form.addRow(self.reverse_colormap)
        self.y_axis_label = line_edit(edited)
        self.y_axis_label.setPlaceholderText("Automatic")
        form.addRow("Y-axis label", self.y_axis_label)
        layout.addLayout(form)
        self.log_scale = self._check(layout, "Log scale", edited)
        self.block_outlines = self._check(layout, "Block outlines", edited)
        self.equal_aspect = self._check(layout, "Equal aspect", edited)
        layout.addWidget(_heading("Show"))
        grid = QGridLayout()
        self.show_boxes = {
            name: self._check(grid, label, edited, place=divmod(index, 2))
            for index, (name, label) in enumerate(SHOW_OPTIONS)
        }
        layout.addLayout(grid)
        layout.addWidget(_heading("Plot limits"))
        grid = QGridLayout()
        self.limit_editors = {}
        for index, (name, label) in enumerate(LIMITS):
            line, side = divmod(index, 2)
            self.limit_editors[name] = line_edit(edited)
            grid.addWidget(QLabel(label), line, 2 * side)
            grid.addWidget(self.limit_editors[name], line, 2 * side + 1)
        layout.addLayout(grid)
        self._button(layout, "Auto ranges", self._auto_ranges_selected)

    def _build_lineout(self, layout) -> None:
        edited = self._panel_edited
        self.lineout_group = QGroupBox("2-D lineout")
        form = QFormLayout(self.lineout_group)
        self.lineout_mode = QCheckBox("Plot 1-D lineout instead of image")
        self.lineout_mode.toggled.connect(lambda _checked: edited())
        form.addRow(self.lineout_mode)
        self.lineout_direction = _combo(LINEOUT_DIRECTIONS)
        self.lineout_direction.currentIndexChanged.connect(lambda _index: edited())
        form.addRow("Direction", self.lineout_direction)
        self.lineout_axis_label = QLabel("Position")
        self.lineout_position = self._position_editor("lineout", edited)
        self.lineout_position.stepped.connect(self._step_lineout)
        form.addRow(self.lineout_axis_label, self.lineout_position)
        self.lineout_group.setVisible(False)
        layout.addWidget(self.lineout_group)
        self.reflect_group = QGroupBox("Reflect across domain boundary")
        grid = QGridLayout(self.reflect_group)
        self.reflect_boxes = {
            name: self._check(grid, label, edited, place=divmod(index, 2))
            for index, (name, label) in enumerate(REFLECTIONS)
        }
        self.reflect_group.setVisible(False)
        layout.addWidget(self.reflect_group)

    def _position_editor(self, name: str, edited) -> PositionEditor:
        """A position whose slider redraws once it pauses rather than at every step."""
        editor = PositionEditor()
        editor.edited.connect(edited)
        editor.moved.connect(lambda: self._slider_moved(name, edited))
        return editor

    def _build_global(self, layout) -> None:
        self._build_slices(layout)

        def render(_value=None):
            self._render()

        form = QFormLayout()
        self.theme = _combo(THEMES)
        self.theme.currentIndexChanged.connect(lambda _index: self._theme_changed())
        form.addRow("Theme", self.theme)
        self.layout_mode = _combo(PANEL_LAYOUTS)
        self.layout_mode.currentIndexChanged.connect(render)
        form.addRow("Panel layout", self.layout_mode)
        self.font_size = _spin(6.0, 36.0, 14.0)
        self.font_size.valueChanged.connect(render)
        form.addRow("Base font size", self.font_size)
        self.text_rendering = _combo(available_text_rendering())
        self.text_rendering.setToolTip(
            "Computer Modern needs no TeX installation. LaTeX typesets every label "
            "with TeX (requires latex and dvipng) and is noticeably slower."
        )
        self.text_rendering.currentIndexChanged.connect(
            lambda _index: self._render_fresh()
        )
        form.addRow("Text rendering", self.text_rendering)
        self.font_scale = _spin(25.0, 400.0, 100.0, 0, 5.0, " %")
        self.font_scale.valueChanged.connect(render)
        form.addRow("Font scale", self.font_scale)
        self.log_floor = QLineEdit()
        self.log_floor.editingFinished.connect(self._log_floor_changed)
        form.addRow("Log floor", self.log_floor)
        layout.addLayout(form)
        self.auto_style = self._check(layout, "Auto-scale plot styling", render)
        self.fast_render = self._check(layout, "Fast AMR rendering", render)
        self.figure_title = self._check(
            layout,
            "Show info in figure title",
            self._render_fresh,
            "Put the dump name, time and position in the plot itself (useful for "
            "saved figures and movies). The window always shows them above the plot.",
        )
        self.lock_value_scale = self._check(
            layout, "Lock value scale across dumps", self._lock_scale_changed
        )
        self.series_ranges_button = self._button(
            layout,
            "Find ranges over series",
            self._find_series_ranges,
            "Read every dump of the series, set each panel's color (and line y) range "
            "to its minimum and maximum over all of them, and lock the scale so it "
            "stays fixed during playback.",
        )
        self.series_ranges_label = _secondary(QLabel(""))
        layout.addWidget(self.series_ranges_label)

    def _build_slices(self, layout) -> None:
        edited = self._slice_edited
        self.slice_group = QGroupBox("3-D slice")
        form = QFormLayout(self.slice_group)
        self.slice_plane = _combo(SLICE_PLANES)
        self.slice_plane.currentIndexChanged.connect(lambda _index: edited())
        form.addRow("Plane", self.slice_plane)
        self.slice_axis_label = QLabel("Position")
        self.slice_position = self._position_editor("slice", edited)
        self.slice_position.stepped.connect(self._step_slice)
        form.addRow(self.slice_axis_label, self.slice_position)
        self.slice_swap_axes = QCheckBox("Swap displayed axes")
        self.slice_swap_axes.toggled.connect(lambda _checked: edited())
        form.addRow(self.slice_swap_axes)
        self.scene_mode = QCheckBox("Render slices in interactive 3-D")
        self.scene_mode.toggled.connect(lambda _checked: self._scene_mode_changed())
        form.addRow(self.scene_mode)
        self.scene_slices = QListWidget()
        self.scene_slices.setMaximumHeight(90)
        self.scene_slices.currentRowChanged.connect(
            lambda _row: self._scene_slice_selected()
        )
        form.addRow("Scene slices", self.scene_slices)
        self.scene_opacity = _spin(0.0, 1.0, 1.0, 2, 0.1)
        form.addRow("Opacity", self.scene_opacity)
        self._buttons(
            _FormRow(form),
            ("Add", self._scene_slice_add),
            ("Update", self._scene_slice_update),
            ("Remove", self._scene_slice_remove),
        )
        (self.scene_reset_camera,) = self._buttons(
            _FormRow(form), ("Reset 3-D view", self._reset_scene_camera)
        )
        self.slice_group.setVisible(False)
        layout.addWidget(self.slice_group)

    def _collect_controls(self) -> dict:
        checks = {
            "reverse_colormap": self.reverse_colormap,
            "logarithmic": self.log_scale,
            "show_block_outlines": self.block_outlines,
            "equal_aspect": self.equal_aspect,
            "as_lineout": self.lineout_mode,
            "apply_all": self.apply_all,
            "auto_style": self.auto_style,
            "fast_render": self.fast_render,
            "figure_title": self.figure_title,
            "lock_scale": self.lock_value_scale,
            "slice_swap": self.slice_swap_axes,
            "scene_mode": self.scene_mode,
            "loop": self.loop,
            **self.show_boxes,
            **{"reflect_" + side: box for side, box in self.reflect_boxes.items()},
        }
        texts = {
            "variable": self.variable,
            "indices": self.indices,
            "display_name": self.panel_name,
            "colormap": self.colormap,
            "y_label": self.y_axis_label,
            "log_floor": self.log_floor,
            "status": self.status_label,
            "info": self.info_label,
            "shape": self.shape,
            "series_ranges": self.series_ranges_label,
            "slice_axis": self.slice_axis_label,
            "lineout_axis": self.lineout_axis_label,
            **{"limit_" + name: edit for name, edit in self.limit_editors.items()},
        }
        choices = {
            "lineout_direction": self.lineout_direction,
            "theme": self.theme,
            "layout": self.layout_mode,
            "text_rendering": self.text_rendering,
            "slice_plane": self.slice_plane,
            "match_mode": self.match_mode,
        }
        numbers = {
            "font_size": self.font_size,
            "font_scale": self.font_scale,
            "scene_opacity": self.scene_opacity,
            "fps": self.fps,
        }
        return {
            **{name: _check(widget) for name, widget in checks.items()},
            **{name: _text(widget) for name, widget in texts.items()},
            **{name: _choice(widget) for name, widget in choices.items()},
            **{name: _number(widget) for name, widget in numbers.items()},
            "lineout_position": self.lineout_position,
            "slice_position": self.slice_position,
        }

    # -- Qt events -------------------------------------------------------------------------

    def _dataset_row_changed(self, current, _previous) -> None:
        row = self.datasets.indexOfTopLevelItem(current)
        if row >= 0:
            self._select_dataset(row)

    def _dataset_item_changed(self, item, column: int) -> None:
        row = self.datasets.indexOfTopLevelItem(item)
        if self._updating or row < 0:
            return
        if column == 2:  # the name was edited
            self._rename_dataset(row, item.text(2))
            return
        checked = item.checkState(column) == Qt.CheckState.Checked
        change = self._set_dataset_linked if column else self._set_dataset_hidden
        change(row, checked)

    def _panel_row_changed(self, current, _previous) -> None:
        row = self.panels.indexOfTopLevelItem(current)
        if row >= 0:
            self._select_panel(row)

    def _panel_item_changed(self, item, column: int) -> None:
        row = self.panels.indexOfTopLevelItem(item)
        if column == 0 and row >= 0:
            self._set_panel_hidden(row, item.checkState(0) == Qt.CheckState.Checked)

    def _view_scrolled(self, event) -> None:
        steps = float(event.step)
        gui_event = getattr(event, "guiEvent", None)
        if gui_event is not None and not gui_event.pixelDelta().isNull():
            steps /= 10.0  # a trackpad reports pixels
        if not self._zoom_scene(event.inaxes, steps, event):
            self._view_changed(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._canvas_resized()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)

    # -- hooks of the shared front end ---------------------------------------------------------

    def _dump_opened(self, path: Path) -> None:
        self.dump_changed.emit(str(path))

    @contextmanager
    def _busy(self, status: str):
        if not status:
            yield
            return
        self.status_label.setText(status)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            yield
        finally:
            QApplication.restoreOverrideCursor()

    @contextmanager
    def _progress(self, title: str):
        progress = _ProgressDialog(self, title)
        try:
            yield progress
        finally:
            progress.close()

    def _message_box(self, title: str, text: str, critical: bool) -> None:
        show = QMessageBox.critical if critical else QMessageBox.warning
        QApplication.setOverrideCursor(Qt.CursorShape.ArrowCursor)
        try:
            show(self, title, text)
        finally:
            QApplication.restoreOverrideCursor()

    def _ask_open_path(self, directory: Path) -> str:
        return QFileDialog.getOpenFileName(
            self,
            "Open PHDF dump",
            str(directory),
            "PHDF dumps (*.phdf);;All files (*)",
        )[0]

    def _ask_save_path(self, title: str, directory: Path, name: str, formats) -> str:
        filters = ["{} (*.{})".format(label, ext) for label, ext in formats]
        return QFileDialog.getSaveFileName(
            self, title, str(directory / name), ";;".join([*filters, "All files (*)"])
        )[0]

    def _ask_save_options(self, defaults: dict) -> dict | None:
        dialog = SaveFigureDialog(self, defaults)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        return dialog.options() if accepted else None

    def _ask_panel(self, names, offered: str):
        dialog = PanelDialog(self, names, offered)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        return dialog.selection() if accepted else None

    def _schedule(self, name: str, milliseconds: int, callback) -> None:
        self._unschedule(name)
        timer = self._timers[name] = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(callback)
        timer.start(milliseconds)

    def _unschedule(self, name: str) -> None:
        timer = self._timers.pop(name, None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()

    def _canvas_size(self) -> tuple[int, int]:
        return self.canvas.width(), self.canvas.height()

    def _set_canvas_background(self, color: str) -> None:
        self.canvas.setStyleSheet("background-color: {};".format(color))

    def _redraw(self) -> None:
        self.canvas.draw_idle()

    def _navigation_reset(self) -> None:
        self.navigation.update()
        self.navigation.push_current()

    def _navigation_push(self) -> None:
        self.navigation.push_current()

    def _show_playing(self, playing: bool) -> None:
        self.play_button.setText("Pause" if playing else "Play")

    def _show_group(self, group: str, available: bool) -> None:
        if group == "slice":
            self.slice_group.setVisible(available)
        else:
            self.lineout_group.setVisible(available)
            self.reflect_group.setVisible(available)

    def _list_datasets(self, entries, active: int) -> None:
        _show_rows(
            self.datasets,
            [(entry.label, (entry.hidden, entry.linked)) for entry in entries],
            ("Hide this dataset", "Move together with the other linked datasets"),
            editable=True,
        )
        self.datasets.setCurrentItem(self.datasets.topLevelItem(active))
        self.close_dataset_button.setEnabled(bool(entries))

    def _describe_datasets(self, entries) -> None:
        for row, entry in enumerate(entries):
            time = "" if entry.time is None else "\nt = {:.6g}".format(entry.time)
            self.datasets.topLevelItem(row).setToolTip(
                2,
                "{}{}\nDouble-click to rename; clear the name to restore '{}'.".format(
                    entry.path, time, entry.default_label
                ),
            )

    def _list_dumps(self, names) -> None:
        self.dump_combo.clear()
        self.dump_combo.addItems(names)

    def _select_dump(self, index: int) -> None:
        self.dump_combo.setCurrentIndex(index)

    def _list_variables(self, names) -> None:
        self.variable.clear()
        self.variable.addItems(names)

    def _list_panels(self, rows, current: int) -> None:
        _show_rows(
            self.panels,
            [(label, (hidden,)) for label, hidden in rows],
            ("Hide this panel",),
        )
        self.panels.setCurrentItem(self.panels.topLevelItem(current))
        self.remove_panel_button.setEnabled(len(rows) > 1)

    def _list_scene_slices(self, texts, current: int) -> None:
        self.scene_slices.clear()
        self.scene_slices.addItems(texts)
        self._select_scene_row(current)

    def _selected_scene_slice(self) -> int | None:
        row = self.scene_slices.currentRow()
        return row if row >= 0 else None

    def _select_scene_row(self, row: int) -> None:
        with self._programmatic():
            self.scene_slices.setCurrentRow(row)


class _FormRow:
    """Lets :meth:`ResultsViewerWidget._buttons` add a row to a form layout."""

    def __init__(self, form: QFormLayout):
        self.addLayout = form.addRow


def main(argv=None) -> int:
    import argparse

    from PySide6.QtWidgets import QMainWindow

    parser = argparse.ArgumentParser(description="Interactive PHDF plot viewer (Qt)")
    parser.add_argument(
        "phdf",
        nargs="*",
        type=Path,
        help="dumps to open: the first is the main dataset, the others are added",
    )
    dumps = parser.parse_args(argv).phdf
    quiet_accessibility_warnings()
    application = QApplication.instance() or QApplication(sys.argv[:1])
    application.setApplicationName("rshow")
    application.setOrganizationName("riot")
    window = QMainWindow()
    window.setWindowTitle(WINDOW_TITLE)
    viewer = ResultsViewerWidget(
        dumps[0] if dumps else None, parent=window, extra_dumps=dumps[1:]
    )
    window.setCentralWidget(viewer)
    window.resize(1300, 920)
    window.show()
    result = application.exec()
    viewer.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
