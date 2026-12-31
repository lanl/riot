#!/usr/bin/env python3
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

"""Tk front end for the rshow PHDF viewer.

What the viewer does is implemented once for every front end in
:mod:`rshowlib.frontend`; this module holds the widgets.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .appearance import THEMES, available_colormaps, colormap_name, is_valid_colormap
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

PLAY, PAUSE = "▶ Play", "⏸ Pause"


class _Choice:
    """A variable holding a displayed label, exchanged as the choice's key."""

    def __init__(self, variable: tk.StringVar, choices):
        self._variable = variable
        self._labels = dict(choices)
        self._keys = {label: key for key, label in choices}

    def get(self) -> str:
        return self._keys.get(self._variable.get(), next(iter(self._labels)))

    def set(self, key: str) -> None:
        default = next(iter(self._labels.values()))
        self._variable.set(self._labels.get(key, default))


class PositionEditor(ttk.Frame):
    """A coordinate chosen with a slider, a number, or cell by cell.

    As a control, it holds the position; the entry shows it rounded.
    """

    def __init__(self, parent, moved, edited, stepped):
        super().__init__(parent)
        self._value = tk.DoubleVar(self, value=0.0)
        self._text = tk.StringVar(self)
        self._moved, self._edited = moved, edited
        self._scale = ttk.Scale(self, variable=self._value, command=self._slid)
        self._scale.pack(fill=tk.X)
        row = ttk.Frame(self)
        row.pack(fill=tk.X)
        ttk.Button(row, text="− cell", command=lambda: stepped(-1)).pack(side=tk.LEFT)
        entry = ttk.Entry(row, textvariable=self._text, width=12)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        entry.bind("<Return>", self._typed)
        entry.bind("<FocusOut>", self._typed)
        ttk.Button(row, text="+ cell", command=lambda: stepped(1)).pack(side=tk.LEFT)

    def set_range(self, low: float, high: float, _step: float) -> None:
        self._scale.configure(from_=low, to=high)

    def get(self) -> float:
        return float(self._value.get())

    def set(self, position: float) -> None:
        self._value.set(position)
        self._text.set("{:.8g}".format(position))

    def _slid(self, _value) -> None:
        self._text.set("{:.8g}".format(self.get()))
        self._moved()

    def _typed(self, _event=None) -> None:
        text = self._text.get().strip()
        if text == "{:.8g}".format(self.get()):
            return  # unchanged: keep the exact position
        try:
            self._value.set(float(text))
        except ValueError:
            self._text.set("{:.8g}".format(self.get()))
            return
        self._edited()


class RshowNavigationToolbar(RshowToolbarMixin, NavigationToolbar2Tk):
    def __init__(self, canvas, window, frontend):
        self.frontend = frontend
        super().__init__(canvas, window, pack_toolbar=False)
        ttk.Button(self, text="Auto borders", command=frontend._auto_borders).pack(
            side=tk.LEFT, padx=(8, 0)
        )


# -- dialogs ---------------------------------------------------------------------------


class _Dialog(tk.Toplevel):
    """A modal dialog; ``result`` stays ``None`` unless it was accepted."""

    def __init__(self, parent, title: str):
        super().__init__(parent)
        self.title(title)
        self.transient(parent)
        self.resizable(False, False)
        self.result = None
        self.body = ttk.Frame(self, padding=10)
        self.body.pack(fill=tk.BOTH, expand=True)
        self.body.columnconfigure(1, weight=1)

    def add(self, row: int, label: str, widget, sticky="ew"):
        ttk.Label(self.body, text=label).grid(row=row, column=0, sticky="w")
        widget.grid(row=row, column=1, sticky=sticky, padx=(8, 0), pady=2)
        return widget

    def ask(self, row: int, focus):
        """Show the dialog with its buttons in ``row`` and wait for the answer."""
        buttons = ttk.Frame(self.body)
        buttons.grid(row=row, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Button(buttons, text="OK", command=self._accept).pack(side=tk.LEFT)
        self.bind("<Return>", lambda _event: self._accept())
        self.bind("<Escape>", lambda _event: self.destroy())
        self.grab_set()
        focus.focus_set()
        self.master.wait_window(self)
        return self.result

    def _accept(self) -> None:
        try:
            self.result = self.answer()
        except Exception as exc:
            messagebox.showerror(self.title(), str(exc), parent=self)
            return
        self.destroy()

    def answer(self):
        raise NotImplementedError


class SaveFigureDialog(_Dialog):
    """Choose the file format and quality options for saving a figure."""

    def __init__(self, parent, defaults: dict):
        super().__init__(parent, "Save figure")
        formats = [
            (extension, "{} (.{})".format(label, extension))
            for extension, label in (*FIGURE_FORMATS, *MOVIE_FORMATS)
        ]
        self._format_var = tk.StringVar(self)
        self.format = _Choice(self._format_var, formats)
        self.format.set(defaults.get("format", DEFAULT_FIGURE_FORMAT))
        dpi = float(defaults.get("dpi", DEFAULT_FIGURE_DPI))
        self.dpi = tk.StringVar(self, value="{:g}".format(dpi))
        quality = int(defaults.get("quality", DEFAULT_JPEG_QUALITY))
        self.quality = tk.StringVar(self, value=str(quality))
        self.transparent = tk.BooleanVar(
            self, value=bool(defaults.get("transparent", False))
        )
        self._combo = ttk.Combobox(
            self.body,
            textvariable=self._format_var,
            values=[label for _extension, label in formats],
            state="readonly",
            width=26,
        )
        self.add(0, "Format", self._combo)
        self._combo.bind("<<ComboboxSelected>>", lambda _event: self._refresh())
        self._dpi_entry = ttk.Entry(self.body, textvariable=self.dpi, width=10)
        self.add(1, "Resolution (dpi)", self._dpi_entry, "w")
        self._quality_label = ttk.Label(self.body, text="JPEG quality (1-100)")
        self._quality_entry = ttk.Entry(self.body, textvariable=self.quality, width=10)
        self._quality_label.grid(row=2, column=0, sticky="w")
        self._quality_entry.grid(row=2, column=1, sticky="w", padx=(8, 0), pady=2)
        self._transparent = ttk.Checkbutton(
            self.body, text="Transparent background", variable=self.transparent
        )
        self._transparent.grid(row=3, column=0, columnspan=2, sticky="w")
        self._note = ttk.Label(
            self.body,
            text="A movie renders every dump of the series at screen size.",
            wraplength=300,
        )
        self._note.grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self._refresh()

    def _refresh(self) -> None:
        extension = self.format.get()
        movie = extension in dict(MOVIE_FORMATS)
        self._dpi_entry.configure(state="disabled" if movie else "normal")
        for widget, shown in (
            (self._quality_label, extension == "jpg"),
            (self._quality_entry, extension == "jpg"),
            (self._transparent, not movie and extension != "jpg"),
            (self._note, movie),
        ):
            widget.grid() if shown else widget.grid_remove()

    def answer(self) -> dict:
        dpi, quality = float(self.dpi.get()), int(self.quality.get())
        if not 30 <= dpi <= 2400:
            raise ValueError("Resolution must be between 30 and 2400 dpi")
        if not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be between 1 and 100")
        return {
            "format": self.format.get(),
            "dpi": dpi,
            "quality": quality,
            "transparent": bool(self.transparent.get()),
        }

    def ask_options(self) -> dict | None:
        return self.ask(5, self._combo)


class PanelDialog(_Dialog):
    """Choose the variable and selector indices of a new panel."""

    def __init__(self, viewer: "PhdfPlotGui", names, offered: str):
        super().__init__(viewer, "Add panel")
        self._viewer = viewer
        self.variable = tk.StringVar(self, value=offered)
        self.indices = tk.StringVar(self)
        self._shape = tk.StringVar(self)
        self._combo = ttk.Combobox(
            self.body,
            textvariable=self.variable,
            values=list(names),
            state="readonly",
            width=34,
        )
        self.add(0, "Variable", self._combo)
        self._combo.bind("<<ComboboxSelected>>", lambda _event: self._describe())
        self.add(1, "Selector indices", ttk.Entry(self.body, textvariable=self.indices))
        ttk.Label(self.body, textvariable=self._shape).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(2, 6)
        )
        self._describe()

    def _describe(self) -> None:
        shape, indices = self._viewer._describe_variable(self.variable.get())
        self._shape.set(shape)
        self.indices.set(indices)

    def answer(self):
        return self._viewer._selection(self.variable.get(), self.indices.get())

    def ask_selection(self):
        return self.ask(3, self._combo)


class _ProgressDialog(tk.Toplevel, Progress):
    def __init__(self, parent: tk.Tk, title: str):
        super().__init__(parent)
        self.title(title)
        self.transient(parent)
        self.resizable(False, False)
        frame = ttk.Frame(self, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        self._text = tk.StringVar(self, value=title + "…")
        ttk.Label(frame, textvariable=self._text, width=48).pack(anchor="w")
        self._bar = ttk.Progressbar(frame, maximum=1, length=320)
        self._bar.pack(fill=tk.X, pady=6)
        ttk.Button(frame, text="Cancel", command=self._cancel).pack(anchor="e")
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        # The event loop runs during the operation: only this dialog may be used.
        self.wait_visibility()
        self.grab_set()

    def _cancel(self) -> None:
        self.cancelled = True
        self._text.set("Cancelling…")

    def update(self, done: int | None = None, total: int = 1, text: str = "") -> None:
        if done is not None:
            if not self.cancelled:
                self._text.set(text)
            self._bar.configure(maximum=max(1, total), value=done)
        super().update()


# -- the viewer ----------------------------------------------------------------------------


class PhdfPlotGui(ViewerFrontend, tk.Tk):
    def __init__(self, dumps=()) -> None:
        tk.Tk.__init__(self)
        self.title(WINDOW_TITLE)
        self.geometry("1100x920")
        self.minsize(850, 600)
        self._jobs: dict[str, str] = {}
        self._init_frontend()
        self._create_variables()
        self._build_controls()
        self._build_figure()
        self.controls = self._collect_controls()
        self._start()
        self.protocol("WM_DELETE_WINDOW", self.close)
        if dumps:  # once the window is up
            self.after(50, lambda: [self.add_dataset(Path(path)) for path in dumps])

    # -- building the window -------------------------------------------------------------

    def _create_variables(self) -> None:
        def text():
            return tk.StringVar(self)

        def flag():
            return tk.BooleanVar(self, value=False)

        # the selected panel
        self.variable_var, self.indices_var, self.name_var = text(), text(), text()
        self.cmap_var, self.cmap_reverse = text(), flag()
        self.log_var, self.mesh_var, self.equal_aspect_var = flag(), flag(), flag()
        self.show_vars = {name: flag() for name, _label in SHOW_OPTIONS}
        self.lineout_mode_var, self.lineout_direction_var = flag(), text()
        self.reflect_vars = {side: flag() for side, _label in REFLECTIONS}
        self.limit_vars = {name: text() for name, _label in LIMITS}
        self.y_label_var, self.apply_all_var = text(), flag()
        # the whole figure
        self.theme_var, self.panel_layout_var = text(), text()
        self.font_size_var, self.font_scale_var = text(), text()
        self.text_rendering_var, self.floor_var = text(), text()
        self.auto_style_var, self.fast_render_var = flag(), flag()
        self.figure_title_var, self.lock_colorscale_var = flag(), flag()
        self.slice_plane_var, self.slice_swap_var = text(), flag()
        self.scene_mode_var, self.opacity_var = flag(), text()
        self.fps_var, self.loop_var, self.match_mode_var = text(), flag(), text()
        # texts shown to the user, and the lists
        self.status_var, self.info_var, self.shape_var = text(), text(), text()
        self.series_ranges_var = text()
        self.slice_axis_var, self.lineout_axis_var = text(), text()
        self.dataset_sel_var, self.sel_var = tk.IntVar(self), tk.IntVar(self)
        self._dataset_hidden_vars: list[tk.BooleanVar] = []
        self._dataset_linked_vars: list[tk.BooleanVar] = []
        self._hidden_vars: list[tk.BooleanVar] = []

    def _collect_controls(self) -> dict:
        return {
            "variable": self.variable_var,
            "indices": self.indices_var,
            "display_name": self.name_var,
            "colormap": self.cmap_var,
            "reverse_colormap": self.cmap_reverse,
            "y_label": self.y_label_var,
            "logarithmic": self.log_var,
            "show_block_outlines": self.mesh_var,
            "equal_aspect": self.equal_aspect_var,
            **self.show_vars,
            "as_lineout": self.lineout_mode_var,
            "lineout_direction": _Choice(
                self.lineout_direction_var, LINEOUT_DIRECTIONS
            ),
            "lineout_position": self.lineout_position,
            **{"reflect_" + side: var for side, var in self.reflect_vars.items()},
            **{"limit_" + name: var for name, var in self.limit_vars.items()},
            "apply_all": self.apply_all_var,
            "theme": _Choice(self.theme_var, THEMES),
            "layout": _Choice(self.panel_layout_var, PANEL_LAYOUTS),
            "font_size": self.font_size_var,
            "font_scale": self.font_scale_var,
            "text_rendering": _Choice(
                self.text_rendering_var, available_text_rendering()
            ),
            "log_floor": self.floor_var,
            "auto_style": self.auto_style_var,
            "fast_render": self.fast_render_var,
            "figure_title": self.figure_title_var,
            "lock_scale": self.lock_colorscale_var,
            "slice_plane": _Choice(self.slice_plane_var, SLICE_PLANES),
            "slice_position": self.slice_position,
            "slice_swap": self.slice_swap_var,
            "scene_mode": self.scene_mode_var,
            "scene_opacity": self.opacity_var,
            "fps": self.fps_var,
            "loop": self.loop_var,
            "match_mode": _Choice(self.match_mode_var, MATCH_MODES),
            "status": self.status_var,
            "info": self.info_var,
            "shape": self.shape_var,
            "series_ranges": self.series_ranges_var,
            "slice_axis": self.slice_axis_var,
            "lineout_axis": self.lineout_axis_var,
        }

    # Rows are added below the ones a frame already has.

    @staticmethod
    def _add(widget, **options):
        """Place ``widget`` in a new row across its parent's two columns."""
        row = widget.master.grid_size()[1]
        options = {"sticky": "ew", "pady": 2, **options}
        widget.grid(row=row, column=0, columnspan=2, **options)
        return widget

    @staticmethod
    def _add_labeled(label, widget):
        """Place ``widget`` in a new row beside a label (text or variable)."""
        row = widget.master.grid_size()[1]
        options = {"text": label} if isinstance(label, str) else {"textvariable": label}
        ttk.Label(widget.master, **options).grid(row=row, column=0, sticky="w")
        widget.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
        return widget

    def _frame(self, parent, title: str) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text=title, padding=4)
        frame.columnconfigure(1, weight=1)
        return self._add(frame, pady=(8, 2))

    def _entry(self, parent, label: str, variable, edited) -> ttk.Entry:
        entry = ttk.Entry(parent, textvariable=variable, width=17)
        return self._add_labeled(label, self._on_edit(entry, edited))

    @staticmethod
    def _on_edit(widget, edited):
        """Call ``edited`` when the text of ``widget`` is confirmed or left."""
        widget.bind("<Return>", lambda _event: edited())
        widget.bind("<FocusOut>", lambda _event: edited())
        return widget

    @staticmethod
    def _combo(parent, variable, choices, selected, **options) -> ttk.Combobox:
        options = {"state": "readonly", "width": 16, **options}
        combo = ttk.Combobox(
            parent,
            textvariable=variable,
            values=[label for _key, label in choices],
            **options,
        )
        combo.bind("<<ComboboxSelected>>", lambda _event: selected())
        return combo

    def _check(self, parent, text: str, variable, command) -> None:
        box = ttk.Checkbutton(parent, text=text, variable=variable, command=command)
        self._add(box, sticky="w", pady=0)

    def _buttons(self, parent, *buttons) -> list[ttk.Button]:
        """A row of equally wide ``(text, command)`` buttons."""
        row = self._add(ttk.Frame(parent))
        made = []
        for column, (text, command) in enumerate(buttons):
            row.columnconfigure(column, weight=1, uniform="buttons")
            button = ttk.Button(row, text=text, command=command)
            button.grid(row=0, column=column, sticky="ew", padx=1)
            made.append(button)
        return made

    def _build_controls(self) -> None:
        self.controls_frame = ttk.Frame(self)
        self.controls_frame.pack(side=tk.LEFT, fill=tk.Y)
        canvas = self.controls_canvas = tk.Canvas(
            self.controls_frame, borderwidth=0, highlightthickness=0
        )
        scrollbar = ttk.Scrollbar(
            self.controls_frame, orient=tk.VERTICAL, command=canvas.yview
        )
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.Y, expand=True)
        column = ttk.Frame(canvas, padding=6)
        window = canvas.create_window((0, 0), window=column, anchor="nw")
        column.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(window, width=event.width),
        )
        column.columnconfigure(1, weight=1)
        self._build_playback(column)
        self._build_datasets(self._frame(column, "Datasets"))
        self._build_panels(self._frame(column, "Panels"))
        self._build_selected_panel(self._frame(column, "Selected panel"))
        self._build_global(self._frame(column, "Global settings (all panels)"))
        self._buttons(column, ("Plot", self._replot))
        self._buttons(
            column,
            ("Save figure…", self._save_figure),
            ("Export movie…", self._export_movie),
        )
        self.update_idletasks()
        canvas.configure(width=column.winfo_reqwidth())
        # Hidden only now: a hidden frame would give its row to the next widget.
        for frame in (self.slice_frame, self.lineout_frame, self.reflect_frame):
            frame.grid_remove()
        self._bind_controls_scrolling()

    def _build_playback(self, frame) -> None:
        self.dump_combo = ttk.Combobox(frame, state="readonly", width=33)
        self.dump_combo.bind(
            "<<ComboboxSelected>>",
            lambda _event: self._dump_selected(self.dump_combo.current()),
        )
        self._add_labeled("Dump", self.dump_combo)
        _previous, self.play_button, _next = self._buttons(
            frame,
            ("Previous", lambda: self._step_dump(-1)),
            (PLAY, self._toggle_playback),
            ("Next", lambda: self._step_dump(1)),
        )
        row = self._add(ttk.Frame(frame))
        ttk.Label(row, text="FPS").pack(side=tk.LEFT, padx=(0, 2))
        ttk.Spinbox(
            row,
            from_=0.1,
            to=120.0,
            increment=1.0,
            textvariable=self.fps_var,
            width=5,
        ).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Checkbutton(row, text="Loop", variable=self.loop_var).pack(side=tk.LEFT)

    def _build_datasets(self, frame) -> None:
        self.dataset_rows_frame = self._add(ttk.Frame(frame))
        self.dataset_rows_frame.columnconfigure(2, weight=1)
        _open, self.close_dataset_button, _reload = self._buttons(
            frame,
            ("Open…", self._choose_dump),
            ("Close", self._close_dataset),
            ("Reload", self._reload_dump),
        )
        self.match_mode_combo = self._add(
            self._combo(
                frame, self.match_mode_var, MATCH_MODES, self._match_mode_changed
            )
        )

    def _build_panels(self, frame) -> None:
        self.panel_rows_frame = self._add(ttk.Frame(frame))
        self.panel_rows_frame.columnconfigure(1, weight=1)
        _add, self.remove_panel_button = self._buttons(
            frame, ("Add…", self._add_panel), ("Remove", self._remove_panel)
        )

    def _build_selected_panel(self, frame) -> None:
        edited = self._panel_edited
        ttk_check = ttk.Checkbutton(
            frame, text="Apply changes to all panels", variable=self.apply_all_var
        )
        self._add(ttk_check, sticky="w", pady=0)
        self._buttons(
            frame, ("Copy settings to all panels", self._copy_settings_to_all)
        )
        self.variable_combo = self._add_labeled(
            "Variable",
            self._combo(frame, self.variable_var, (), self._variable_changed),
        )
        self._entry(frame, "Display name", self.name_var, self._name_edited)
        self._entry(frame, "Selector indices", self.indices_var, edited)
        self._add(ttk.Label(frame, textvariable=self.shape_var, wraplength=260), pady=0)
        self._add(
            ttk.Label(frame, text="Example: component,z = 4,0", foreground="#666666"),
            pady=0,
        )
        self._build_lineout(frame)
        maps = [(name, name) for name in available_colormaps()]
        self.cmap_combo = self._add_labeled(
            "Colormap",
            self._combo(
                frame, self.cmap_var, maps, self._colormap_edited, state="normal"
            ),
        )
        self._on_edit(self.cmap_combo, self._colormap_edited)
        self._check(frame, "Reverse colormap", self.cmap_reverse, edited)
        self._entry(frame, "Y-axis label", self.y_label_var, edited)
        self._check(frame, "Log scale", self.log_var, edited)
        self._check(frame, "Block outlines", self.mesh_var, edited)
        self._check(frame, "Equal aspect", self.equal_aspect_var, edited)
        for name, label in SHOW_OPTIONS:
            self._check(frame, "Show " + label.lower(), self.show_vars[name], edited)
        for name, label in LIMITS:
            self._entry(frame, label, self.limit_vars[name], edited)
        self._buttons(frame, ("Auto ranges", self._auto_ranges_selected))

    def _build_lineout(self, parent) -> None:
        edited = self._panel_edited
        frame = self.lineout_frame = self._frame(parent, "2-D lineout")
        self._check(
            frame, "Plot 1-D lineout instead of image", self.lineout_mode_var, edited
        )
        self._add_labeled(
            "Direction",
            self._combo(frame, self.lineout_direction_var, LINEOUT_DIRECTIONS, edited),
        )
        self.lineout_position = PositionEditor(
            frame,
            lambda: self._slider_moved("lineout", edited),
            edited,
            self._step_lineout,
        )
        self._add_labeled(self.lineout_axis_var, self.lineout_position)
        frame = self.reflect_frame = self._frame(
            parent, "Reflect across domain boundary"
        )
        for index, (side, label) in enumerate(REFLECTIONS):
            ttk.Checkbutton(
                frame, text=label, variable=self.reflect_vars[side], command=edited
            ).grid(row=index // 2, column=index % 2, sticky="w", padx=(0, 12))

    def _build_global(self, frame) -> None:
        self._build_slices(frame)
        self.theme_combo = self._add_labeled(
            "Theme", self._combo(frame, self.theme_var, THEMES, self._theme_changed)
        )
        self._add_labeled(
            "Panel layout",
            self._combo(frame, self.panel_layout_var, PANEL_LAYOUTS, self._render),
        )
        self._entry(frame, "Base font size", self.font_size_var, self._font_edited)
        self._add_labeled(
            "Text rendering",
            self._combo(
                frame,
                self.text_rendering_var,
                available_text_rendering(),
                self._render_fresh,
            ),
        )
        font_scale = ttk.Spinbox(
            frame,
            from_=25,
            to=400,
            increment=5,
            textvariable=self.font_scale_var,
            width=17,
            command=self._font_edited,
        )
        self._add_labeled(
            "Font scale (%)", self._on_edit(font_scale, self._font_edited)
        )
        self._entry(frame, "Log floor", self.floor_var, self._floor_edited)
        for text, variable, command in (
            ("Auto-scale plot styling", self.auto_style_var, self._render),
            ("Fast AMR rendering", self.fast_render_var, self._render),
            ("Show info in figure title", self.figure_title_var, self._render_fresh),
            (
                "Lock value scale across dumps",
                self.lock_colorscale_var,
                self._lock_scale_changed,
            ),
        ):
            self._check(frame, text, variable, command)
        self._buttons(frame, ("Find ranges over series", self._find_series_ranges))
        self._add(ttk.Label(frame, textvariable=self.series_ranges_var, wraplength=260))

    def _build_slices(self, parent) -> None:
        edited = self._slice_edited
        frame = self.slice_frame = self._frame(parent, "3-D slice")
        self._add_labeled(
            "Plane", self._combo(frame, self.slice_plane_var, SLICE_PLANES, edited)
        )
        self.slice_position = PositionEditor(
            frame,
            lambda: self._slider_moved("slice", edited),
            edited,
            self._step_slice,
        )
        self._add_labeled(self.slice_axis_var, self.slice_position)
        self._check(frame, "Swap displayed axes", self.slice_swap_var, edited)
        self._check(
            frame,
            "Render slices in interactive 3-D",
            self.scene_mode_var,
            self._scene_mode_changed,
        )
        self.scene_slice_list = self._add(
            tk.Listbox(frame, height=3, exportselection=False, activestyle="dotbox")
        )
        self.scene_slice_list.bind(
            "<<ListboxSelect>>", lambda _event: self._scene_slice_selected()
        )
        self._buttons(
            frame,
            ("Add", self._scene_slice_add),
            ("Update", self._scene_slice_update),
            ("Remove", self._scene_slice_remove),
        )
        self.scene_opacity_spin = self._add_labeled(
            "Opacity",
            ttk.Spinbox(
                frame,
                from_=0.0,
                to=1.0,
                increment=0.1,
                textvariable=self.opacity_var,
                width=6,
            ),
        )
        (self.scene_reset_button,) = self._buttons(
            frame, ("Reset 3-D view", self._reset_scene_camera)
        )

    def _build_figure(self) -> None:
        right = ttk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.figure = Figure(figsize=(6, 5), dpi=100)
        # Dump names, times and positions are shown here, not in the plot titles.
        # width=1 clips long text rather than letting it widen the window.
        ttk.Label(right, textvariable=self.info_var, anchor="w", width=1).pack(
            fill=tk.X, padx=8, pady=(4, 0)
        )
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)
        # ``add='+'`` keeps the canvas' own binding, which resizes the figure.
        self.canvas_widget.bind(
            "<Configure>", lambda _event: self._canvas_resized(), add="+"
        )
        self.canvas.mpl_connect("button_release_event", self._view_changed)
        self.canvas.mpl_connect("scroll_event", self._view_scrolled)
        self._bind_touchpad(self.canvas_widget.bind, self._view_touchpad_scrolled)
        self.toolbar = RshowNavigationToolbar(self.canvas, right, self)
        self.toolbar.update()
        self.toolbar.pack(fill=tk.X)
        ttk.Label(right, textvariable=self.status_var, anchor="w", width=1).pack(
            fill=tk.X, padx=5
        )

    # -- scrolling the controls ------------------------------------------------------------

    def _bind_controls_scrolling(self) -> None:
        """Scroll the control column wherever the pointer is over it.

        A tag added to every widget there sees the wheel before the widgets do, so
        scrolling never changes a combo box or spin box by accident.
        """
        self._scroll_tag = "RshowControlsScroll{}".format(id(self))
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_class(self._scroll_tag, event, self._scroll_controls)
        self._bind_touchpad(
            lambda event, handler, add: self.bind_class(
                self._scroll_tag, event, handler
            ),
            self._scroll_controls_precise,
        )
        self._tag_for_scrolling(self.controls_canvas)

    @staticmethod
    def _bind_touchpad(bind, handler) -> None:
        try:
            bind("<TouchpadScroll>", handler, add="+")
        except tk.TclError:  # before Tk 9
            pass

    def _tag_for_scrolling(self, widget) -> None:
        tags = widget.bindtags()
        if self._scroll_tag not in tags:
            widget.bindtags((self._scroll_tag, *tags))
        for child in widget.winfo_children():
            self._tag_for_scrolling(child)

    def _scroll_controls(self, event):
        if event.num in (4, 5):
            units = -1 if event.num == 4 else 1
        else:
            units = -int(event.delta / 120.0) or (-1 if event.delta > 0 else 1)
        self.controls_canvas.yview_scroll(units, "units")
        return "break"

    def _touchpad_delta(self, event) -> int:
        deltas = self.tk.call("tk::PreciseScrollDeltas", event.delta)
        return int(self.tk.splitlist(deltas)[1])

    def _scroll_controls_precise(self, event):
        delta = self._touchpad_delta(event)
        if delta:
            self.tk.call("tk::ScrollByPixels", self.controls_canvas, 0, delta)
        return "break"

    # -- Tk events -------------------------------------------------------------------------

    def _view_scrolled(self, event) -> None:
        if not self._zoom_scene(event.inaxes, float(event.step), event):
            self._view_changed(event)

    def _view_touchpad_scrolled(self, event):
        axes = self.figure.axes
        if axes and self._zoom_scene(axes[0], -self._touchpad_delta(event) / 10.0):
            return "break"
        return None

    def _colormap_edited(self) -> None:
        if is_valid_colormap(colormap_name(self.cmap_var.get(), False)):
            self._panel_edited()
        else:
            self._set("status", "Unknown colormap '{}'".format(self.cmap_var.get()))

    def _font_edited(self) -> None:
        if self._changed(
            "fonts", (self.font_size_var.get(), self.font_scale_var.get())
        ):
            self._render_fresh()

    def _floor_edited(self) -> None:
        if self._changed("floor", self.floor_var.get()):
            self._log_floor_changed()

    def _ask_dataset_name(self, index: int) -> None:
        entry = self._viewer.datasets[index]
        name = simpledialog.askstring(
            "Rename dataset",
            "Name shown for this dataset (blank restores '{}'):".format(
                entry.default_label
            ),
            initialvalue=entry.label,
            parent=self,
        )
        if name is not None:
            self._rename_dataset(index, name)

    def close(self) -> None:
        self.shutdown()
        self.destroy()

    # -- hooks of the shared front end ---------------------------------------------------------

    @contextmanager
    def _busy(self, status: str):
        if not status:
            yield
            return
        self.status_var.set(status)
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            yield
        finally:
            self.configure(cursor="")

    @contextmanager
    def _progress(self, title: str):
        progress = _ProgressDialog(self, title)
        try:
            yield progress
        finally:
            progress.destroy()

    def _message_box(self, title: str, text: str, critical: bool) -> None:
        show = messagebox.showerror if critical else messagebox.showwarning
        show(title, text, parent=self)

    def _ask_open_path(self, directory: Path) -> str:
        return filedialog.askopenfilename(
            title="Open a PHDF dump",
            initialdir=str(directory),
            filetypes=(("PHDF dumps", "*.phdf"), ("All files", "*")),
        )

    def _ask_save_path(self, title: str, directory: Path, name: str, formats) -> str:
        return filedialog.asksaveasfilename(
            title=title,
            initialdir=str(directory),
            initialfile=name,
            defaultextension="." + formats[0][1],
            filetypes=[
                *((label, "*." + extension) for label, extension in formats),
                ("All files", "*"),
            ],
        )

    def _ask_save_options(self, defaults: dict) -> dict | None:
        return SaveFigureDialog(self, defaults).ask_options()

    def _ask_panel(self, names, offered: str):
        return PanelDialog(self, names, offered).ask_selection()

    def _schedule(self, name: str, milliseconds: int, callback) -> None:
        self._unschedule(name)

        def run():
            self._jobs.pop(name, None)
            callback()

        self._jobs[name] = self.after(milliseconds, run)

    def _unschedule(self, name: str) -> None:
        job = self._jobs.pop(name, None)
        if job is not None:
            self.after_cancel(job)

    def _flush_drawing(self) -> None:
        # Tk repaints when idle, which slow frames would postpone for ever.
        self.update_idletasks()

    def _canvas_size(self) -> tuple[int, int]:
        return self.canvas_widget.winfo_width(), self.canvas_widget.winfo_height()

    def _set_canvas_background(self, color: str) -> None:
        self.canvas_widget.configure(background=color)

    def _redraw(self) -> None:
        self.canvas.draw_idle()

    def _navigation_reset(self) -> None:
        self.toolbar.update()
        self.toolbar.push_current()

    def _navigation_push(self) -> None:
        self.toolbar.push_current()

    def _show_playing(self, playing: bool) -> None:
        self.play_button.configure(text=PAUSE if playing else PLAY)

    def _show_group(self, group: str, available: bool) -> None:
        if not self._changed("group " + group, available):
            return
        frames = {
            "slice": (self.slice_frame,),
            "lineout": (self.lineout_frame, self.reflect_frame),
        }[group]
        for frame in frames:
            frame.grid() if available else frame.grid_remove()

    def _list_rows(self, frame, rows, selected, select, checks) -> list:
        """Rebuild a list: check boxes, then a radio button choosing the row.

        ``checks`` holds a ``(text, command)`` for each check box of a row, and
        ``rows`` the ``(label, flags)`` to show. Returns the variables by check box.
        """
        for child in frame.winfo_children():
            child.destroy()
        variables = [[] for _ in checks]
        for index, (label, flags) in enumerate(rows):
            for column, ((text, command), value) in enumerate(zip(checks, flags)):
                variable = tk.BooleanVar(self, value=value)
                variables[column].append(variable)
                ttk.Checkbutton(
                    frame,
                    text=text,
                    variable=variable,
                    command=lambda c=command, i=index, v=variable: c(i, v.get()),
                ).grid(row=index, column=column, sticky="w")
            ttk.Radiobutton(
                frame,
                text=label,
                variable=selected,
                value=index,
                command=lambda i=index: select(i),
            ).grid(row=index, column=len(checks), sticky="w", padx=(6, 0))
        self._tag_for_scrolling(frame)
        return variables

    def _list_datasets(self, entries, active: int) -> None:
        self.dataset_sel_var.set(active)
        self._dataset_hidden_vars, self._dataset_linked_vars = self._list_rows(
            self.dataset_rows_frame,
            [(entry.label, (entry.hidden, entry.linked)) for entry in entries],
            self.dataset_sel_var,
            self._select_dataset,
            (("Hide", self._set_dataset_hidden), ("Link", self._set_dataset_linked)),
        )
        names = [
            child
            for child in self.dataset_rows_frame.winfo_children()
            if isinstance(child, ttk.Radiobutton)
        ]
        for index, name in enumerate(names):
            name.bind(
                "<Double-Button-1>", lambda _event, i=index: self._ask_dataset_name(i)
            )
        self.close_dataset_button.configure(state="normal" if entries else "disabled")

    def _list_dumps(self, names) -> None:
        self.dump_combo.configure(values=names)
        if not names:
            self.dump_combo.set("")

    def _select_dump(self, index: int) -> None:
        self.dump_combo.current(index)

    def _list_variables(self, names) -> None:
        self.variable_combo.configure(values=names)

    def _list_panels(self, rows, current: int) -> None:
        self.sel_var.set(current)
        (self._hidden_vars,) = self._list_rows(
            self.panel_rows_frame,
            [(label, (hidden,)) for label, hidden in rows],
            self.sel_var,
            self._select_panel,
            (("Hide", self._set_panel_hidden),),
        )
        self.remove_panel_button.configure(
            state="normal" if len(rows) > 1 else "disabled"
        )

    def _list_scene_slices(self, texts, current: int) -> None:
        self.scene_slice_list.delete(0, tk.END)
        self.scene_slice_list.insert(tk.END, *texts)
        self._select_scene_row(current)

    def _selected_scene_slice(self) -> int | None:
        selected = self.scene_slice_list.curselection()
        return selected[0] if selected else None

    def _select_scene_row(self, row: int) -> None:
        self.scene_slice_list.selection_clear(0, tk.END)
        self.scene_slice_list.selection_set(row)


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Interactive PHDF plot viewer (Tk)")
    parser.add_argument(
        "phdf",
        nargs="*",
        type=Path,
        help="dumps to open: the first is the main dataset, the others are added",
    )
    PhdfPlotGui(parser.parse_args(argv).phdf).mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
