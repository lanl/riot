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

"""Behavior shared by the graphical front ends.

:class:`ViewerFrontend` implements everything the viewer does in response to the user:
opening and stepping dumps, editing panels, slices and scenes, playback, saving, movies
and preferences. A front end for a toolkit derives from it and supplies two things:

* **Controls.** ``self.controls`` maps each name in :data:`CONTROLS` to an object with
  ``get()`` and ``set(value)`` for the widget holding that value; ``set`` must not
  trigger the widget's own change callback. Choices are exchanged as their keys
  (``"auto"``), not as displayed labels. The two position controls also have
  ``set_range(low, high, step)``.
* **Hooks.** The methods at the end of the class: lists, dialogs, timers and redrawing.

The toolkit's callbacks then call the shared handlers (``_panel_edited`` after any
control of the selected panel changed, ``_slice_edited``, ``_toggle_playback``, ...).
"""

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import re
import time

from .appearance import (
    DEFAULT_COLORMAP,
    DEFAULT_THEME,
    build_plot_appearance,
    colormap_name,
    is_valid_colormap,
    normalize_theme,
    theme_background,
)
from .applyall import copy_settings, propagate_changes
from .datasets import existing_directory
from .errors import ExportCancelled, brief
from .exporting import MOVIE_FORMATS, export_movie, save_figure
from .models import (
    AxisLimits,
    CameraState,
    FieldSelection,
    LineoutDirection,
    LineoutSpec,
    PanelLayout,
    PanelSettings,
    PanelSpec,
    PlotDimension,
    PlotStyle,
    Reflection,
    RenderMode,
    ResultTransition,
    SlicePlane,
)
from .names import DisplayNames
from .prefetch import file_signature
from .preferences import Preferences
from .ranges import format_indices, parse_indices
from .rendering import RshowRenderer
from .texfonts import (
    DEFAULT_TEXT_RENDERING,
    TEXT_RENDERING_MODES,
    activate_text_rendering,
)
from .viewer import RshowViewer

# -- choices and labels, so that every front end words them alike --------------------

PANEL_LAYOUTS = (
    ("auto", "Auto"),
    ("horizontal", "Left–right"),
    ("vertical", "Top–bottom"),
)
MATCH_MODES = (
    ("time", "Match by simulation time"),
    ("index", "Match by output index"),
)
LINEOUT_DIRECTIONS = (("x", "Along x"), ("y", "Along y"))
SLICE_PLANES = (("xy", "XY"), ("xz", "XZ"), ("yz", "YZ"))
PLANE_NORMALS = {"xy": "z", "xz": "y", "yz": "x"}
REFLECTIONS = (
    ("x_min", "x min"),
    ("x_max", "x max"),
    ("y_min", "y min"),
    ("y_max", "y max"),
)
SHOW_OPTIONS = (
    ("show_colorbar", "Colorbar"),
    ("show_axis_labels", "Axis labels"),
    ("show_tick_labels", "Tick labels"),
    ("show_ticks", "Ticks"),
)
LIMITS = (
    ("x_min", "x min"),
    ("x_max", "x max"),
    ("y_min", "y min"),
    ("y_max", "y max"),
    ("value_min", "Color min"),
    ("value_max", "Color max"),
)
# What the first index of a field means, by where its values live.
DIRECTIONS = {"Face": "face normal", "Edge": "edge"}
NOTHING_OPEN = "Choose a PHDF dump to begin"
WINDOW_TITLE = "PHDF Plot Viewer"

# Settings of the selected panel whose control simply holds the field's value.
PANEL_FLAGS = (
    "logarithmic",
    "show_block_outlines",
    "equal_aspect",
    *(name for name, _label in SHOW_OPTIONS),
)
CONTROLS = (
    # the selected panel
    *("variable", "indices", "display_name", "colormap", "reverse_colormap", "y_label"),
    *PANEL_FLAGS,
    *("as_lineout", "lineout_direction", "lineout_position"),
    *("reflect_" + name for name, _label in REFLECTIONS),
    *("limit_" + name for name, _label in LIMITS),
    # the whole figure
    *("apply_all", "theme", "layout", "font_size", "font_scale", "text_rendering"),
    *("log_floor", "auto_style", "fast_render", "figure_title", "lock_scale"),
    *("slice_plane", "slice_position", "slice_swap", "scene_mode", "scene_opacity"),
    *("fps", "loop", "match_mode"),
    # texts shown to the user
    *("status", "info", "shape", "series_ranges", "slice_axis", "lineout_axis"),
)


def _flag(value) -> bool:
    # ``QSettings`` may return booleans as text.
    return {"true": True, "1": True, "false": False, "0": False}[str(value).lower()]


def _number(low: float, high: float):
    def convert(value) -> float:
        number = float(value)
        if not low <= number <= high:
            raise ValueError("must be between {:g} and {:g}".format(low, high))
        return number

    return convert


def _choice(*keys: str):
    def convert(value) -> str:
        if value not in keys:
            raise ValueError("must be one of " + ", ".join(keys))
        return value

    return convert


def _colormap(value) -> str:
    if not is_valid_colormap(str(value)):
        raise ValueError("is not a registered colormap")
    return str(value)


# Remembered between sessions: stored name -> (control, default, conversion). A value the
# conversion rejects is replaced by the default, so a damaged file, or text left
# unfinished in an entry field, never keeps the viewer from starting.
PREFERENCES = {
    "fps": ("fps", 5.0, _number(0.1, 120.0)),
    "loop": ("loop", True, _flag),
    "colormap": ("colormap", DEFAULT_COLORMAP, _colormap),
    "reverseColormap": ("reverse_colormap", False, _flag),
    "theme": ("theme", DEFAULT_THEME, normalize_theme),
    "layout": ("layout", "auto", _choice(*dict(PANEL_LAYOUTS))),
    "fontSize": ("font_size", 14.0, _number(6.0, 36.0)),
    "fontScale": ("font_scale", 100.0, _number(25.0, 400.0)),
    "textRendering": (
        "text_rendering",
        DEFAULT_TEXT_RENDERING,
        _choice(*dict(TEXT_RENDERING_MODES)),
    ),
    "logFloor": ("log_floor", 1.0e-30, _number(5.0e-324, 1.0e300)),
    "blockOutlines": ("show_block_outlines", False, _flag),
    "equalAspect": ("equal_aspect", True, _flag),
    "autoStyle": ("auto_style", True, _flag),
    "fastRender": ("fast_render", True, _flag),
    "figureTitle": ("figure_title", False, _flag),
    "lockValueScale": ("lock_scale", False, _flag),
    "matchMode": ("match_mode", "time", _choice(*dict(MATCH_MODES))),
}


def limit_text(value: float | None) -> str:
    return "" if value is None else "{:.8g}".format(value)


class Progress:
    """Reports a long operation; front ends subclass it with a cancellable dialog."""

    cancelled = False

    def update(self, done: int, total: int, text: str) -> None:
        """Show the state and let the toolkit process events."""


class RshowToolbarMixin:
    """Matplotlib toolbar behavior common to the toolkits' toolbar classes.

    List it before the toolkit's ``NavigationToolbar2`` subclass and set ``frontend``
    before the toolbar's own constructor runs.
    """

    frontend = None

    def save_figure(self, *_args):
        # The save icon offers the same formats and options as **Save figure**.
        self.frontend._save_figure()

    def home(self, *args):
        super().home(*args)
        self.frontend._view_changed()

    def back(self, *args):
        super().back(*args)
        self.frontend._view_changed()

    def forward(self, *args):
        super().forward(*args)
        self.frontend._view_changed()

    def release_zoom(self, event):
        info = self._zoom_info
        if info is None or not any(axis.name == "3d" for axis in info.axes):
            super().release_zoom(event)
            self.frontend._view_changed(event)
            return
        start_x, start_y = info.start_xy
        self._cleanup_post_zoom()
        if abs(event.x - start_x) < 5 or abs(event.y - start_y) < 5:
            return
        direction = "in" if info.button == 1 else "out"
        for axis in info.axes:
            RshowRenderer.zoom_3d_axis_to_rectangle(
                axis, (start_x, start_y, event.x, event.y), direction, event.key
            )
        self.push_current()
        self.frontend._view_changed(event)


class ViewerFrontend:
    """The toolkit-independent half of a graphical front end (see the module docs)."""

    SETTINGS_PREFIX = "visualization"

    # Provided by the front end before it calls :meth:`_start`.
    controls: dict
    figure: object

    def _init_frontend(self, settings=None) -> None:
        """Create the shared state; call it before building the widgets."""
        self._settings = settings if settings is not None else Preferences()
        self._viewer = RshowViewer()
        self._renderer = RshowRenderer()
        self._panels: list[PanelSpec] = []
        self._current_panel = 0
        self._active = 0  # the dataset that the dump selector and playback act on
        self._names = DisplayNames()
        self._save_options: dict = {}
        self._last_directory: Path | None = None
        self._suspended: list | None = None
        self._playing = False
        self._frame_due = 0.0
        self._updating = False  # controls are being set by the program
        self._showing_error = False
        self._listed: dict = {}  # what each list shows, to rebuild it only on change

    def _start(self, dumps=()) -> None:
        """Restore the preferences and open ``dumps``; call it once widgets exist."""
        with self._programmatic():
            for flag in PANEL_FLAGS:
                self._set(flag, getattr(PanelSettings(), flag))
            self._set("scene_opacity", 1.0)
        self._restore_settings()
        self._apply_theme()
        self._set("status", NOTHING_OPEN)
        for path in dumps:
            self.add_dataset(Path(path))

    @property
    def _session(self):
        return self._viewer.session

    def _get(self, name: str):
        return self.controls[name].get()

    def _set(self, name: str, value) -> None:
        self.controls[name].set(value)

    @contextmanager
    def _programmatic(self):
        """Changes made to widgets in this block are not the user's."""
        previous, self._updating = self._updating, True
        try:
            yield
        finally:
            self._updating = previous

    def _ready(self) -> bool:
        """Whether a user's change can be acted on now."""
        return bool(
            not self._updating and self._panels and self._viewer.dataset is not None
        )

    # -- preferences -----------------------------------------------------------------

    def _restore_settings(self) -> None:
        with self._programmatic():
            for key, (control, default, convert) in PREFERENCES.items():
                stored = self._settings.value(self._setting(key), default)
                try:
                    value = convert(stored)
                except (KeyError, TypeError, ValueError):
                    value = default
                self._set(control, value)
        self._viewer.set_match_mode(self._get("match_mode"))
        try:
            stored = self._settings.value(self._setting("saveFigureOptions"), "{}")
            self._save_options = dict(json.loads(stored))
        except (TypeError, ValueError):
            self._save_options = {}

    def _save_settings(self) -> None:
        for key, (control, default, convert) in PREFERENCES.items():
            try:
                value = convert(self._get(control))
            except (KeyError, TypeError, ValueError):
                value = default
            self._settings.setValue(self._setting(key), value)
        options = json.dumps(self._save_options, sort_keys=True)
        self._settings.setValue(self._setting("saveFigureOptions"), options)
        self._settings.sync()

    def _setting(self, name: str) -> str:
        return "{}/{}".format(self.SETTINGS_PREFIX, name)

    def _global_number(self, key: str, label: str) -> float:
        """A numeric global option, or a readable complaint about what was typed."""
        control, _default, convert = PREFERENCES[key]
        text = self._get(control)
        try:
            return convert(text)
        except (TypeError, ValueError) as exc:
            reason = str(exc) if "between" in str(exc) else "must be a number"
            raise ValueError("{} {} (it is '{}')".format(label, reason, text)) from None

    # -- opening dumps ---------------------------------------------------------------

    @property
    def current_path(self) -> Path | None:
        """The active dataset's dump (also while file access is suspended)."""
        entries = self._viewer.datasets
        if entries:
            return entries[min(self._active, len(entries) - 1)].path
        return self._suspended[0]["active"] if self._suspended else None

    def _dialog_directory(self) -> Path:
        """Where file dialogs start: the open series, else the last one used.

        The directory is looked up fresh every time, so one that was deleted and
        regenerated (or removed) still gives a sensible place to start.
        """
        if self._viewer.datasets:
            self._last_directory = self.current_path.parent
        return existing_directory(self._last_directory or Path.cwd())

    def _choose_dump(self) -> None:
        self._pause_playback()
        filename = self._ask_open_path(self._dialog_directory())
        if filename:
            self.add_dataset(Path(filename))

    def _open_dump(self, path: Path, index: int = 0, playing: bool = False) -> None:
        """Show ``path`` in dataset ``index`` (the first one when nothing is open)."""
        if not playing:
            self._pause_playback()
        try:
            with self._busy("" if playing else "Loading {}…".format(Path(path).name)):
                if not playing:
                    self._commit_quietly()
                self._viewer.open_in(index if self._viewer.datasets else 0, path)
                if self._playing:
                    # Read the following frames of every linked dataset on a worker
                    # thread while this one is drawn.
                    self._viewer.prefetch_next(self._get("loop"), self._active)
                self._suspended = None
                self._refresh_after_open()
        except Exception as exc:
            self._show_error("Open results", exc, critical=True)

    def add_dataset(self, path: Path) -> None:
        """Open ``path`` next to the datasets already open (or as the first one)."""
        if self._viewer.dataset is None:
            self._active = 0
            self._open_dump(path)
            return
        self._pause_playback()
        try:
            with self._busy("Loading {}…".format(Path(path).name)):
                self._commit_quietly()
                self._viewer.add_dataset(path)
                self._active = len(self._viewer.datasets) - 1
                self._refresh_datasets()
                self._auto_ranges()  # fit the new dataset's domain too
                self._show_notices()
        except Exception as exc:
            self._show_error("Open dataset", exc, critical=True)

    def _commit_quietly(self) -> None:
        """Hand the viewer the controls' state; invalid entries must not block opening."""
        try:
            self._sync_viewer()
        except Exception:
            pass

    def _refresh_after_open(self) -> None:
        """Bring every control in line with the dumps the viewer has open and redraw."""
        fresh = not self._panels
        self._panels = [
            replace(
                panel,
                selection=FieldSelection(
                    panel.selection.variable, panel.selection.indices
                ),
            )
            for panel in self._viewer.panels
        ]
        if fresh:  # the first panel starts with the look chosen before (or last time)
            first = self._panels[0]
            self._panels[0] = replace(first, settings=self._look(first.settings))
        failure = None
        for step in (
            self._refresh_datasets,
            self._refresh_variables,
            self._refresh_panels,
            self._show_panel_controls,
            self._show_slice_controls,
        ):
            # The dump is open now, so refresh as much as possible even if a step
            # fails; the controls would otherwise keep describing the previous dump.
            try:
                step()
            except Exception as exc:
                failure = failure or exc
        if failure is not None:
            raise failure
        same_series = (
            self._viewer.last_result_transition is ResultTransition.SAME_SERIES
        )
        if self._auto_ranges(preserve=same_series, render=False):
            self._render()
        self._show_notices()
        self._dump_opened(self._viewer.dump_info.path)

    def _refresh_variables(self) -> None:
        names = tuple(item.name for item in self._viewer.dump_info.variables)
        if self._changed("variables", names):
            with self._programmatic():
                self._list_variables(names)

    def _changed(self, name: str, content) -> bool:
        """Whether a list must be rebuilt to show ``content``."""
        if self._listed.get(name) == content:
            return False
        self._listed[name] = content
        return True

    def _show_notices(self) -> None:
        for notice in self._viewer.consume_notices():
            self._set("status", notice)

    def _reload_dump(self) -> None:
        if self._viewer.dataset is None:
            return
        self._pause_playback()
        try:
            self._viewer.reload(self._active)
            self._refresh_after_open()
        except Exception as exc:
            self._show_error("Reload dump", exc, critical=True)

    def _step_dump(self, amount: int) -> None:
        self._pause_playback()
        if self._viewer.dataset is None:
            return
        try:
            self._commit_quietly()
            if self._viewer.step(amount, self._active) is not None:
                self._refresh_after_open()
        except Exception as exc:
            self._show_error("Step dump", exc, critical=True)

    def _dump_selected(self, index: int) -> None:
        """The user chose dump ``index`` of the active dataset's series."""
        if self._updating or not self._viewer.datasets:
            return
        entry = self._viewer.datasets[self._active]
        if 0 <= index < len(entry.paths) and index != entry.dump_index:
            self._open_dump(entry.paths[index], self._active)

    # -- file access around a simulation run (for host applications) --------------------

    @property
    def file_access_suspended(self) -> bool:
        return self._suspended is not None

    def suspend_file_access(self) -> bool:
        """Close every file so a simulation can overwrite it; False if none is open."""
        entries = self._viewer.datasets
        if not entries:
            return False
        self._pause_playback()
        active = self.current_path
        self._suspended = [
            {
                "active": active,
                "path": entry.path,
                "hidden": entry.hidden,
                "linked": entry.linked,
                "name": "" if entry.label == entry.default_label else entry.label,
                "signature": file_signature(entry.path),
            }
            for entry in entries
        ]
        while self._viewer.datasets:
            self._viewer.close_dataset(0)
        self._refresh_datasets()
        self._set("status", "Waiting for the local run to finish…")
        return True

    def resume_file_access(self) -> None:
        """Reopen the suspended datasets, unless the run replaced their files."""
        suspended = self._suspended
        if suspended is None:
            return
        unchanged = [
            item
            for item in suspended
            if file_signature(item["path"]) == item["signature"]
        ]
        if not unchanged or unchanged[0] is not suspended[0]:
            self._set(
                "status",
                "Source result was replaced by the run · open it again to load the new "
                "dataset",
            )
            return
        for item in unchanged:
            self.add_dataset(item["path"])
        for index, item in enumerate(unchanged[: len(self._viewer.datasets)]):
            self._viewer.set_dataset_name(index, item["name"])
            self._viewer.set_dataset_hidden(index, item["hidden"])
            self._viewer.set_dataset_linked(index, item["linked"])
            if item["path"] == item["active"]:
                self._active = index
        self._refresh_datasets()
        self._render_fresh()

    # -- datasets --------------------------------------------------------------------

    def _refresh_datasets(self) -> None:
        """Show the open datasets, and the dumps of the active one."""
        entries = self._viewer.datasets
        self._active = max(0, min(self._active, len(entries) - 1))
        rows = tuple((entry.label, entry.hidden, entry.linked) for entry in entries)
        with self._programmatic():
            if self._changed("datasets", (rows, self._active)):
                self._list_datasets(entries, self._active)
            self._describe_datasets(entries)
            paths = entries[self._active].paths if entries else ()
            if self._changed("dumps", paths):
                self._list_dumps([path.name for path in paths])
            if entries:  # where the next file dialog starts, even after a close
                self._last_directory = entries[self._active].path.parent
                self._select_dump(entries[self._active].dump_index)

    def _select_dataset(self, index: int) -> None:
        if self._updating or index == self._active:
            return
        self._pause_playback()
        self._active = index
        self._refresh_datasets()

    def _change_dataset(self, change, *args, preserve: bool) -> None:
        """Apply ``change`` to the viewer's datasets and show the result."""
        self._pause_playback()
        try:
            change(*args)
        except Exception as exc:
            self._show_error("Update dataset", exc)
        self._refresh_datasets()
        self._auto_ranges(preserve=preserve)
        self._show_notices()

    def _set_dataset_hidden(self, index: int, hidden: bool) -> None:
        self._change_dataset(
            self._viewer.set_dataset_hidden, index, hidden, preserve=False
        )

    def _set_dataset_linked(self, index: int, linked: bool) -> None:
        self._change_dataset(
            self._viewer.set_dataset_linked, index, linked, preserve=True
        )

    def _match_mode_changed(self) -> None:
        if not self._updating:
            self._change_dataset(
                self._viewer.set_match_mode, self._get("match_mode"), preserve=True
            )

    def _rename_dataset(self, index: int, name: str) -> None:
        """Name a dataset (blank restores the automatic name)."""
        self._viewer.set_dataset_name(index, name)
        self._listed.pop("datasets", None)  # the row may show the text as typed
        self._refresh_datasets()
        self._render_fresh()

    def _close_dataset(self) -> None:
        """Close the active dataset."""
        if self._viewer.dataset is None:
            return
        self._pause_playback()
        closing_first = self._active == 0
        self._commit_quietly()
        self._viewer.close_dataset(self._active)
        try:
            if self._viewer.dataset is None:
                self._refresh_datasets()
                self.figure.clear()
                self._redraw()
                self._set("info", "")
                self._set("status", NOTHING_OPEN)
            elif closing_first:
                self._refresh_after_open()
            else:
                self._refresh_datasets()
                self._auto_ranges()
        except Exception as exc:
            self._show_error("Close dataset", exc)

    # -- panels ------------------------------------------------------------------------

    def _panel_label(self, panel: PanelSpec) -> str:
        text = panel.settings.name or panel.selection.variable
        if panel.selection.indices:
            text += " [{}]".format(format_indices(panel.selection.indices))
        if panel.settings.as_lineout and self._lineout_state() is not None:
            text += " · lineout"
        return text

    def _refresh_panels(self) -> None:
        """Show the panel list, keeping the current row selected."""
        self._current_panel = max(0, min(self._current_panel, len(self._panels) - 1))
        rows = tuple(
            (self._panel_label(panel), panel.settings.hidden) for panel in self._panels
        )
        if self._changed("panels", (rows, self._current_panel)):
            with self._programmatic():
                self._list_panels(rows, self._current_panel)

    def _lineout_state(self, spec: LineoutSpec = LineoutSpec()):
        return self._viewer.lineout_state_for(spec)

    def _one_dimensional(self) -> bool:
        return self._viewer.dump_info.dimension is PlotDimension.ONE_D

    def _selection(self, variable: str, indices: str) -> FieldSelection:
        shape = self._viewer.dataset.variable_info(variable).selectable_shape
        return FieldSelection(variable, parse_indices(indices, len(shape)))

    def _describe_variable(self, variable: str) -> tuple[str, str]:
        """``(description, default selector indices)`` of a variable."""
        info = self._viewer.dataset.variable_info(variable)
        text = "Shape {} · {}-centered · {}-D plot · selectable axes {}".format(
            info.shape,
            info.location.lower(),
            self._viewer.dump_info.dimension.value,
            info.selectable_shape or "none",
        )
        if info.location in DIRECTIONS:
            text += " · first index: {} direction (0 = x, 1 = y, 2 = z)".format(
                DIRECTIONS[info.location]
            )
        return text, format_indices([0] * len(info.selectable_shape))

    def _look(self, base: PanelSettings) -> PanelSettings:
        """``base`` with the colormap and the on/off options of the controls."""
        colormap = self._get("colormap")
        if is_valid_colormap(colormap_name(colormap, False)):
            colormap = colormap_name(colormap, self._get("reverse_colormap"))
        else:  # being typed
            colormap = base.colormap
        flags = {flag: bool(self._get(flag)) for flag in PANEL_FLAGS}
        return replace(base, colormap=colormap, **flags)

    def _settings_from_controls(self, base: PanelSettings) -> PanelSettings:
        """``base`` updated with the selected-panel controls."""
        limits = {}
        for name, label in LIMITS:
            text = str(self._get("limit_" + name)).strip()
            shown = getattr(base.limits, name)
            if text == limit_text(shown):
                # Untouched: keep the exact value rather than its rounded text.
                limits[name] = shown
                continue
            try:
                limits[name] = float(text) if text else None
            except ValueError:
                raise ValueError("{} must be a number".format(label)) from None
        name = self._get("display_name").strip()
        values = {}
        if self._lineout_state() is not None:
            direction = LineoutDirection(self._get("lineout_direction"))
            position = None  # a new direction starts in the middle
            if direction is base.lineout.direction:
                position = float(self._get("lineout_position"))
            values.update(
                as_lineout=bool(self._get("as_lineout")),
                lineout=self._lineout_state(LineoutSpec(direction, position)).spec,
                reflection=Reflection(
                    **{
                        side: bool(self._get("reflect_" + side))
                        for side, _label in REFLECTIONS
                    }
                ),
            )
        return replace(
            self._look(base),
            limits=AxisLimits(**limits),
            y_label=self._get("y_label").strip(),
            name="" if name == self._get("variable") else name,
            **values,
        )

    def _show_panel_controls(self) -> None:
        """Show the selected panel's variable and settings in the controls."""
        if not self._panels:
            return
        panel = self._panels[self._current_panel]
        variable, settings = panel.selection.variable, panel.settings
        reverse = settings.colormap.endswith("_r")
        lineout = self._lineout_state(settings.lineout)
        with self._programmatic():
            self._set("variable", variable)
            self._set("shape", self._describe_variable(variable)[0])
            self._set("indices", format_indices(panel.selection.indices))
            self._set("display_name", settings.name or variable)
            self._set("colormap", settings.colormap[: -2 if reverse else None])
            self._set("reverse_colormap", reverse)
            self._set("y_label", settings.y_label)
            for flag in PANEL_FLAGS:
                self._set(flag, getattr(settings, flag))
            for name, _label in LIMITS:
                self._set("limit_" + name, limit_text(getattr(settings.limits, name)))
            self._show_group("lineout", lineout is not None)
            if lineout is None:
                return
            direction = lineout.spec.direction.value
            self._set("as_lineout", settings.as_lineout)
            self._set("lineout_direction", direction)
            self._set("lineout_axis", "{} =".format("y" if direction == "x" else "x"))
            self.controls["lineout_position"].set_range(
                lineout.minimum, lineout.maximum, lineout.step
            )
            self._set("lineout_position", lineout.spec.position)
            for side, _label in REFLECTIONS:
                self._set("reflect_" + side, getattr(settings.reflection, side))

    def _panel_edited(self) -> bool:
        """Act on a change of the selected panel's controls; False if there is none.

        What changed is found by comparing with the stored panel, so it is safe (and
        cheap) to call whenever a control might have changed.
        """
        if not self._ready():
            return False
        before = self._panels[self._current_panel]
        try:
            after = PanelSpec(
                self._selection(self._get("variable"), self._get("indices")),
                self._settings_from_controls(before.settings),
            )
        except Exception as exc:
            self._show_error("Update panel", exc)
            return True
        if after == before:
            return False
        old, new = before.settings, after.settings
        self._panels[self._current_panel] = after
        targets = self._targets()
        for index in targets:
            if index != self._current_panel:
                other = self._panels[index]
                settings = propagate_changes(
                    old, new, other.settings, self._one_dimensional()
                )
                self._panels[index] = replace(other, settings=settings)
        self._refresh_panels()
        as_lines = any(self._panels[index].settings.as_lineout for index in targets)
        if after.selection != before.selection:
            self._auto_ranges([self._current_panel])
        elif (old.as_lineout, old.reflection) != (new.as_lineout, new.reflection) or (
            as_lines and old.lineout.direction is not new.lineout.direction
        ):
            self._auto_ranges(targets)
        elif as_lines and old.lineout != new.lineout:
            # Sliding the line keeps the view and the borders.
            self._auto_ranges(targets, preserve=True, fresh=False)
        elif old.logarithmic != new.logarithmic:
            self._auto_ranges(targets, preserve=True)
        elif (old.limits, old.y_label) != (new.limits, new.y_label):
            if old.limits != new.limits:
                self._lock_typed_limits()
            self._render_fresh()
        elif replace(old, lineout=new.lineout) != new:
            self._render()
        else:  # a lineout that is not shown was moved
            self._show_panel_controls()
        return True

    def _step_lineout(self, cells: int) -> None:
        """Move the selected panel's lineout by a number of cells."""
        if not self._ready():
            return
        spec = self._panels[self._current_panel].settings.lineout
        state = self._lineout_state(spec)
        if state is not None:
            self._unschedule("lineout")
            position = state.spec.position + cells * state.step
            target = self._lineout_state(replace(spec, position=position)).spec
            self._set("lineout_position", target.position)
            self._panel_edited()

    def _slider_moved(self, name: str, edited) -> None:
        """Act on a position slider shortly after its last movement."""
        if not self._updating:
            self._schedule(name, 80, edited)

    def _lock_typed_limits(self) -> None:
        """Limits typed while the value scale is locked become the locked ones."""
        try:
            self._sync_viewer()
            self._viewer.lock_range(self._current_panel)
        except Exception as exc:
            self._show_error("Update panel", exc)

    def _targets(self) -> list[int]:
        """Panels a change reaches: the selected one, or all when applying to all."""
        if self._get("apply_all"):
            return list(range(len(self._panels)))
        return [self._current_panel]

    def _variable_changed(self) -> None:
        """Another variable was chosen for the selected panel."""
        if not self._ready():
            return
        variable = self._get("variable")
        with self._programmatic():
            self._set("indices", self._describe_variable(variable)[1])
            self._set("display_name", self._names.get(variable))
        self._panel_edited()

    def _name_edited(self) -> None:
        """Remember the display name for the panel's variable, for every panel."""
        if not self._ready():
            return
        variable = self._panels[self._current_panel].selection.variable
        if self._get("display_name").strip() == self._names.get(variable):
            return
        self._names.set(variable, self._get("display_name"))
        self._panels = self._names.apply(self._panels, variable)
        self._show_panel_controls()
        self._refresh_panels()
        self._render_fresh()

    def _select_panel(self, index: int) -> None:
        if self._updating or index == self._current_panel:
            return
        self._panel_edited()  # an entry may hold text that was not confirmed
        self._current_panel = index
        self._refresh_panels()
        self._show_panel_controls()

    def _set_panel_hidden(self, index: int, hidden: bool) -> None:
        if self._updating:
            return
        panel = self._panels[index]
        self._panels[index] = replace(
            panel, settings=replace(panel.settings, hidden=hidden)
        )
        self._refresh_panels()
        self._render()

    def _add_panel(self) -> None:
        if not self._ready():
            return
        self._panel_edited()
        # Offer the first variable other than the selected panel's.
        shown = self._panels[self._current_panel]
        names = [item.name for item in self._viewer.dump_info.variables]
        offered = next((n for n in names if n != shown.selection.variable), names[0])
        selection = self._ask_panel(names, offered)
        if selection is None:
            return
        settings = replace(
            shown.settings,
            hidden=False,
            y_label="",
            name=self._names.stored(selection.variable),
            limits=AxisLimits(),
        )
        self._panels.append(PanelSpec(selection, settings))
        self._current_panel = len(self._panels) - 1
        self._refresh_panels()
        self._show_panel_controls()
        self._auto_ranges([self._current_panel])

    def _remove_panel(self) -> None:
        if len(self._panels) < 2:
            return
        del self._panels[self._current_panel]
        self._refresh_panels()
        self._show_panel_controls()
        self._render_fresh()

    def _copy_settings_to_all(self) -> None:
        """Give every panel the selected one's look (not its field or labels)."""
        if not self._ready():
            return
        self._panel_edited()
        source = self._panels[self._current_panel].settings
        for index, other in enumerate(self._panels):
            if index != self._current_panel:
                settings = copy_settings(
                    source, other.settings, self._one_dimensional()
                )
                self._panels[index] = replace(other, settings=settings)
        self._refresh_panels()
        self._auto_ranges(preserve=True)

    def apply_controls(self) -> None:
        """Act on controls that a host application changed itself, and redraw."""
        self._apply_theme()
        self._replot()

    @property
    def panel_specs(self) -> tuple[PanelSpec, ...]:
        """Every panel's field and settings, for host applications."""
        return tuple(self._panels)

    def set_panel_specs(self, panels, fit: bool = True) -> None:
        """Replace every panel and redraw; ``fit`` finds their limits automatically.

        Raises if the open dumps do not have a requested field.
        """
        self._viewer.set_panels(panels)  # rejects them before anything is changed
        self._panels = list(panels)
        self._refresh_panels()
        self._show_panel_controls()
        if fit:
            self._auto_ranges()
        else:
            self._render_fresh()

    # -- 3-D slices and scenes ---------------------------------------------------------

    def _show_slice_controls(self) -> None:
        state = self._viewer.slice_state
        self._show_group("slice", state is not None)
        if state is None:
            self._viewer.set_render_mode(RenderMode.SLICE_2D)
            return
        plane = state.spec.plane.value
        scene = self._viewer.render_mode is RenderMode.SCENE_3D
        with self._programmatic():
            self._set("slice_plane", plane)
            self._set("slice_axis", "{} =".format(PLANE_NORMALS[plane]))
            self.controls["slice_position"].set_range(
                state.minimum, state.maximum, state.step
            )
            self._set("slice_position", state.spec.position)
            self._set("slice_swap", state.spec.swap_axes)
            self._set("scene_mode", scene)
            texts = tuple(
                "{}  {}={:.8g}  opacity={:.2g}".format(
                    item.spec.plane.value,
                    PLANE_NORMALS[item.spec.plane.value],
                    item.spec.position,
                    item.opacity,
                )
                for item in self._viewer.scene_slices
            )
            row = self._selected_scene_slice()
            row = min(0 if row is None else row, len(texts) - 1)
            if self._changed("scene_slices", (texts, row)):
                self._list_scene_slices(texts, row)

    def _slice_edited(self) -> None:
        """Move the active slice to what its controls say."""
        if self._updating or self._viewer.slice_state is None:
            return
        plane = SlicePlane(self._get("slice_plane"))
        same = plane is self._viewer.slice_state.spec.plane
        self._change_slice(
            self._viewer.set_slice,
            plane,
            float(self._get("slice_position")) if same else None,
            bool(self._get("slice_swap")),
            not same,  # another plane starts in the middle
        )

    def _step_slice(self, cells: int) -> None:
        if self._viewer.slice_state is not None:
            self._change_slice(self._viewer.step_slice, cells)

    def _change_slice(self, change, *args) -> None:
        before = self._viewer.slice_state.spec
        self._unschedule("slice")
        try:
            after = change(*args).spec
            row = self._selected_scene_slice()
            if after != before and row is not None:
                self._viewer.update_scene_slice(row, after)
            self._show_slice_controls()
            if after != before:
                # Sliding along the normal keeps the view and the borders.
                moved = replace(after, position=before.position) == before
                self._auto_ranges(preserve=moved, fresh=not moved)
        except Exception as exc:
            self._show_error("Update slice", exc)

    def _change_scene(self, title: str, change, *args) -> None:
        if self._updating or self._viewer.slice_state is None:
            return
        try:
            change(*args)
            self._show_slice_controls()
            self._auto_ranges()
        except Exception as exc:
            self._show_error(title, exc)

    def _scene_mode_changed(self) -> None:
        mode = RenderMode.SCENE_3D if self._get("scene_mode") else RenderMode.SLICE_2D
        self._change_scene("Update 3-D scene", self._viewer.set_render_mode, mode)

    def _scene_slice_add(self) -> None:
        def add():
            spec = self._viewer.slice_state.spec
            self._viewer.add_scene_slice(spec, float(self._get("scene_opacity")))
            self._show_slice_controls()
            self._select_scene_row(len(self._viewer.scene_slices) - 1)

        self._change_scene("Add 3-D slice", add)

    def _scene_slice_update(self) -> None:
        row = self._selected_scene_slice()
        if row is not None:
            self._change_scene(
                "Update 3-D slice",
                lambda: self._viewer.update_scene_slice(
                    row,
                    self._viewer.slice_state.spec,
                    float(self._get("scene_opacity")),
                ),
            )

    def _scene_slice_remove(self) -> None:
        row = self._selected_scene_slice()
        if row is not None:
            self._change_scene("Remove 3-D slice", self._viewer.remove_scene_slice, row)

    def _scene_slice_selected(self) -> None:
        """Make the stored slice chosen in the list the active one."""
        row = self._selected_scene_slice()
        if self._updating or row is None or row >= len(self._viewer.scene_slices):
            return
        try:
            self._viewer.activate_scene_slice(row)
            self._set("scene_opacity", self._viewer.scene_slices[row].opacity)
            self._show_slice_controls()
            if self._viewer.render_mode is RenderMode.SLICE_2D:
                self._auto_ranges()
        except Exception as exc:
            self._show_error("Select 3-D slice", exc)

    def _reset_scene_camera(self) -> None:
        self._viewer.reset_camera()
        self._render_fresh()

    # -- drawing -------------------------------------------------------------------------

    def _plot_style(self) -> PlotStyle:
        return PlotStyle(
            log_floor=self._global_number("logFloor", "Log floor"),
            auto_scale_style=bool(self._get("auto_style")),
            base_font_size=self._global_number("fontSize", "Base font size"),
            font_scale=self._global_number("fontScale", "Font scale") / 100.0,
            panel_layout=PanelLayout(self._get("layout")),
            appearance=build_plot_appearance(
                self._get("theme"), self._activate_text_rendering()
            ),
            fast_render=bool(self._get("fast_render")),
            show_figure_title=bool(self._get("figure_title")),
        )

    def _activate_text_rendering(self) -> str:
        """Apply the selected mode, reverting the control if it cannot be used."""
        requested = self._get("text_rendering")
        effective, warning = activate_text_rendering(requested)
        if effective != requested:
            with self._programmatic():
                self._set("text_rendering", effective)
            self._set("status", warning)
            self._message_box("Text rendering", warning, critical=False)
        return effective

    def _sync_viewer(self) -> None:
        """Hand the viewer the panels and the options of the whole figure."""
        self._viewer.set_style(self._plot_style())
        self._viewer.set_panels(self._panels)
        self._viewer.set_value_scale_locked(bool(self._get("lock_scale")))

    def _auto_ranges(
        self, panels=None, preserve=False, render=True, fresh=True
    ) -> bool:
        """Fill in the limits of ``panels`` (default: all) from the data and redraw.

        ``preserve`` keeps the spatial limits; ``fresh`` also refits the borders.
        Returns whether it succeeded.
        """
        if self._viewer.dataset is None or not self._panels:
            return False
        try:
            self._sync_viewer()
            for index in range(len(self._panels)) if panels is None else panels:
                panel = self._panels[index]
                limits = self._viewer.suggested_ranges(
                    panel.selection, preserve_spatial_limits=preserve, panel=index
                ).limits
                settings = replace(panel.settings, limits=limits)
                self._panels[index] = replace(panel, settings=settings)
            self._show_panel_controls()
        except Exception as exc:
            self._show_error("Automatic plot ranges", exc)
            return False
        if render:
            self._render_fresh() if fresh else self._render()
        return True

    def _auto_ranges_selected(self) -> None:
        self._panel_edited()
        self._auto_ranges(self._targets())

    def _replot(self) -> None:
        """The **Plot** button: apply what is in the controls and draw afresh."""
        if not self._panel_edited():
            self._render_fresh()

    def _render(self) -> None:
        if self._updating or self._viewer.dataset is None or not self._panels:
            return
        try:
            self._sync_viewer()
            result = self._viewer.render(
                self._renderer, self.figure, self._canvas_size()
            )
        except Exception as exc:
            self._show_error("Plot results", exc)
            return
        self._navigation_reset()
        self._redraw()
        self._set("info", brief(result.title, 400))
        count = result.panel_count
        self._set("status", "{} panel{}".format(count, "" if count == 1 else "s"))

    def _render_fresh(self) -> None:
        """Redraw with borders fitted anew instead of kept from earlier frames."""
        self._renderer.reset_layout(self.figure)
        self._render()

    def _theme_changed(self) -> None:
        if not self._updating:
            self._apply_theme()
            self._render()

    def _apply_theme(self) -> None:
        background = theme_background(self._get("theme"))
        self.figure.set_facecolor(background)
        self._set_canvas_background(background)

    def _log_floor_changed(self) -> None:
        if not self._updating:
            self._auto_ranges(preserve=True)

    def _auto_borders(self) -> None:
        """Forget borders set with Configure subplots and fit them automatically."""
        self._renderer.reset_manual_layout()
        self._render_fresh()

    def _view_changed(self, event=None) -> None:
        """The user moved the view with the mouse or the toolbar."""
        if self._viewer.render_mode is RenderMode.SCENE_3D:
            axis = getattr(event, "inaxes", None)
            if getattr(axis, "name", None) != "3d":
                axis = next((a for a in self.figure.axes if a.name == "3d"), None)
            if axis is not None:
                self._viewer.set_camera(
                    CameraState(
                        float(axis.elev),
                        float(axis.azim),
                        float(axis.roll),
                        tuple(float(value) for value in axis.get_xlim3d()),
                        tuple(float(value) for value in axis.get_ylim3d()),
                        tuple(float(value) for value in axis.get_zlim3d()),
                    )
                )
        elif self._renderer.refresh_rasters(self.figure):
            self._redraw()

    def _zoom_scene(self, axis, steps: float, event=None) -> bool:
        """Zoom a 3-D scene by wheel or trackpad steps; False if there is none."""
        if self._viewer.render_mode is not RenderMode.SCENE_3D:
            return False
        if not self._renderer.zoom_3d_axis(axis, steps):
            return False
        self._view_changed(event)
        self._navigation_push()
        self._redraw()
        return True

    # -- value scale -----------------------------------------------------------------------

    def _lock_scale_changed(self) -> None:
        if self._updating:
            return
        self._viewer.set_value_scale_locked(bool(self._get("lock_scale")))
        if not self._get("lock_scale"):
            self._set("series_ranges", "")
        self._auto_ranges(preserve=True)

    def _find_series_ranges(self) -> None:
        """Lock the value scale to the range over every dump of the series."""
        if not self._ready():
            return
        self._pause_playback()
        try:
            self._sync_viewer()
            with self._progress("Scanning the series") as progress:

                def report(done: int, total: int) -> bool:
                    text = "Scanning the series… {}/{}".format(done, total)
                    progress.update(done, total, text)
                    return not progress.cancelled

                found = self._viewer.find_series_ranges(report)
        except Exception as exc:
            self._show_error("Find series ranges", exc)
            return
        if found is None:
            self._set("status", "Series range search cancelled")
            return
        with self._programmatic():
            self._set("lock_scale", True)
        lines = [
            "{}: {:.6g} … {:.6g}".format(
                panel.selection.variable, limits.value_min, limits.value_max
            )
            for panel, limits in zip(self._panels, found)
            if limits.value_min is not None
        ]
        count = len(self._viewer.dump_info.neighboring_dumps)
        heading = "Range over {} dumps (locked)".format(count)
        self._set("series_ranges", "\n".join([heading, *lines]))
        self._auto_ranges(preserve=True)

    # -- playback --------------------------------------------------------------------------

    def _toggle_playback(self) -> None:
        if self._playing:
            self._pause_playback()
            return
        entries = self._viewer.datasets
        try:
            period = self._frame_period()
            if not entries or len(entries[self._active].paths) < 2:
                raise ValueError("Open a series containing at least two PHDF dumps")
        except ValueError as exc:
            self._show_error("Playback", exc)
            return
        self._commit_quietly()
        self._playing = True
        self._renderer.hold_text_scales(True)
        self._show_playing(True)
        self._frame_due = time.monotonic() + period
        self._schedule("play", round(1000.0 * period), self._play_next)

    def _pause_playback(self) -> None:
        if not self._playing:
            return
        self._playing = False
        self._unschedule("play")
        self._renderer.hold_text_scales(False)
        self._show_playing(False)

    def pause_playback(self) -> None:
        self._pause_playback()

    def _frame_period(self) -> float:
        return 1.0 / self._global_number("fps", "FPS")

    def _play_next(self) -> None:
        """Show the next frame, then schedule the following one.

        Frames are due at a fixed rate, so the time spent loading and drawing one is
        taken off the wait for the next. Frames that take too long are shown late rather
        than skipped, and a pause of a few milliseconds is always left so the window
        keeps responding.
        """
        if not self._playing:
            return
        self._advance_frame()
        if not self._playing:  # the end of the series, or an error
            return
        try:
            now, period = time.monotonic(), self._frame_period()
        except ValueError as exc:
            self._show_error("Playback", exc)
            return
        self._frame_due = max(self._frame_due + period, now)
        delay = max(5, round(1000.0 * (self._frame_due - now)))
        self._schedule("play", delay, self._play_next)

    def _advance_frame(self) -> None:
        path = self._viewer.next_path(self._get("loop"), self._active)
        if path is None:
            self._pause_playback()
        else:
            self._open_dump(path, self._active, playing=True)
            self._flush_drawing()

    # -- saving ----------------------------------------------------------------------------

    def _suggested_name(self, extension: str, stem: str = "") -> str:
        variable = self._panels[self._current_panel].selection.variable
        return "{}{}.{}".format(stem, re.sub(r"\W+", "_", variable), extension)

    def _save_figure(self) -> None:
        if self._viewer.dataset is None:
            return
        self._pause_playback()
        options = self._ask_save_options(self._save_options)
        if options is None:
            return
        self._save_options = options
        extension = options["format"]
        movie = extension in dict(MOVIE_FORMATS)
        path = self._viewer.dump_info.path
        filename = self._ask_save_path(
            "Save movie" if movie else "Save figure",
            path.parent,
            self._suggested_name(extension, path.stem + "_"),
            [(extension.upper(), extension)],
        )
        if not filename:
            return
        target = Path(filename)
        if target.suffix.lower() != "." + extension:
            target = target.with_name(target.name + "." + extension)
        if movie:
            self._export_movie(target)
            return
        try:
            self._renderer.refresh_rasters(self.figure, dpi=options["dpi"])
            save_figure(
                self.figure,
                target,
                dpi=options["dpi"],
                quality=options["quality"] if extension == "jpg" else None,
                transparent=options["transparent"],
            )
            self._set("status", "Saved {}".format(target))
        except Exception as exc:
            self._show_error("Save figure", exc, critical=True)
        finally:
            self._renderer.refresh_rasters(self.figure)  # back to screen resolution

    def _export_movie(self, target: Path | None = None) -> None:
        """Render every dump of the first dataset's series to a movie."""
        if self._viewer.dataset is None:
            return
        self._pause_playback()
        try:
            fps = self._global_number("fps", "FPS")
            paths, extra_paths, labels = self._viewer.movie_plan()
            if len(paths) < 2:
                raise ValueError("Open a series containing at least two PHDF dumps")
            if target is None:
                formats = [(label, extension) for extension, label in MOVIE_FORMATS]
                target = self._ask_save_path(
                    "Export movie",
                    self._viewer.dump_info.path.parent,
                    self._suggested_name("mp4"),
                    formats,
                )
            if not target:
                return
            self._sync_viewer()
            with self._progress("Exporting movie") as progress:
                export_movie(
                    paths,
                    Path(target),
                    fps,
                    self.figure,
                    self._viewer.plot_request(),
                    self._renderer,
                    self._viewer.reader_factory,
                    on_progress=lambda number, count, path: progress.update(
                        number,
                        count,
                        "Exporting frame {}/{}: {}".format(number, count, path.name),
                    ),
                    is_cancelled=lambda: progress.cancelled,
                    extra_paths=extra_paths,
                    run_labels=labels,
                )
            self._set("status", "Saved movie: {}".format(target))
        except ExportCancelled:
            self._set("status", "Movie export cancelled")
        except Exception as exc:
            self._show_error("Export movie", exc, critical=True)

    # -- errors and shutdown -----------------------------------------------------------------

    def _show_error(self, title: str, error: Exception, critical: bool = False) -> None:
        prefix = "Playback stopped" if self._playing else "Error"
        self._pause_playback()
        self._unschedule("resize")
        self._set("status", "{} · {}".format(prefix, brief(error, 300)))
        if self._showing_error:  # one dialog at a time
            return
        self._showing_error = True
        try:
            self._message_box(title, brief(error, 1500), critical)
        finally:
            self._showing_error = False

    def _canvas_resized(self) -> None:
        self._schedule("resize", 150, self._render)

    def shutdown(self) -> None:
        """Stop playback, save the preferences and close every file."""
        self._pause_playback()
        for name in ("resize", "slice", "lineout"):
            self._unschedule(name)
        self._save_settings()
        self._viewer.close()

    # -- hooks: what a toolkit provides --------------------------------------------------------

    def _dump_opened(self, path: Path) -> None:
        """A dump was opened and drawn (optional)."""

    def _describe_datasets(self, entries) -> None:
        """Update details of the dataset rows, such as tooltips (optional)."""

    def _flush_drawing(self) -> None:
        """Paint a playback frame now if a busy timer could starve it (optional)."""

    def _busy(self, status: str):
        """Context manager: show ``status`` and a wait cursor (neither when blank)."""
        raise NotImplementedError

    def _progress(self, title: str):
        """Context manager giving a :class:`Progress` that blocks other input."""
        raise NotImplementedError

    def _message_box(self, title: str, text: str, critical: bool) -> None:
        raise NotImplementedError

    def _ask_open_path(self, directory: Path) -> str:
        """A PHDF file chosen by the user (blank if cancelled)."""
        raise NotImplementedError

    def _ask_save_path(self, title: str, directory: Path, name: str, formats) -> str:
        """A file to write; ``formats`` holds ``(description, extension)`` pairs."""
        raise NotImplementedError

    def _ask_save_options(self, defaults: dict) -> dict | None:
        """``format``, ``dpi``, ``quality`` and ``transparent`` for a saved figure."""
        raise NotImplementedError

    def _ask_panel(self, names: list, offered: str) -> FieldSelection | None:
        """The variable and indices for a new panel (see ``_describe_variable``)."""
        raise NotImplementedError

    def _schedule(self, name: str, milliseconds: int, callback) -> None:
        """Call ``callback`` once after a delay, replacing a pending call ``name``."""
        raise NotImplementedError

    def _unschedule(self, name: str) -> None:
        raise NotImplementedError

    def _canvas_size(self) -> tuple[int, int]:
        raise NotImplementedError

    def _set_canvas_background(self, color: str) -> None:
        raise NotImplementedError

    def _redraw(self) -> None:
        raise NotImplementedError

    def _navigation_reset(self) -> None:
        """Make the current view the toolbar's home view."""
        raise NotImplementedError

    def _navigation_push(self) -> None:
        """Add the current view to the toolbar's history."""
        raise NotImplementedError

    def _show_playing(self, playing: bool) -> None:
        raise NotImplementedError

    def _show_group(self, group: str, available: bool) -> None:
        """Show or hide the ``"slice"`` or ``"lineout"`` (and reflection) controls."""
        raise NotImplementedError

    def _list_datasets(self, entries, active: int) -> None:
        raise NotImplementedError

    def _list_dumps(self, names: list) -> None:
        raise NotImplementedError

    def _select_dump(self, index: int) -> None:
        raise NotImplementedError

    def _list_variables(self, names) -> None:
        raise NotImplementedError

    def _list_panels(self, rows, current: int) -> None:
        """Show ``(label, hidden)`` rows."""
        raise NotImplementedError

    def _list_scene_slices(self, texts, current: int) -> None:
        raise NotImplementedError

    def _selected_scene_slice(self) -> int | None:
        raise NotImplementedError

    def _select_scene_row(self, row: int) -> None:
        raise NotImplementedError
