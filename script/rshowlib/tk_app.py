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

"""Interactive PHDF viewer for Matplotlib plots.

Run with

    python phdf_plot_gui.py
    python phdf_plot_gui.py path/to/dump.phdf

The PHDF reader must be importable as either ``phdf`` or
``parthenon_tools.phdf``. Tkinter is included with most python.org and Conda
Python installations on macOS.
"""

from __future__ import annotations

from dataclasses import replace
import importlib
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .appearance import (
    DEFAULT_COLORMAP,
    DEFAULT_THEME,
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
from .errors import ExportCancelled, brief
from .exporting import (
    export_movie as export_movie_file,
    save_figure as save_figure_file,
)
from .models import (
    AxisLimits,
    CameraState,
    ComparisonMode,
    LineoutDirection,
    FieldSelection,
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
from .preferences import Preferences
from .texfonts import (
    DEFAULT_TEXT_RENDERING,
    TEXT_RENDERING_MODES,
    activate_text_rendering,
    available_text_rendering,
    normalize_text_rendering,
)
from .ranges import parse_indices
from .rendering import RshowRenderer
from .viewer import RshowViewer

PUBLICATION_SAVE_DPI = 600.0

SETTINGS_PREFIX = "visualization"
COMPARISON_MODE_LABELS = (
    ("time", "Match by simulation time"),
    ("index", "Match by output index"),
)
LINEOUT_DIRECTION_LABELS = (("x", "Along x"), ("y", "Along y"))
PANEL_LAYOUT_CHOICES = (
    ("auto", "Auto"),
    ("horizontal", "Left–right"),
    ("vertical", "Top–bottom"),
)


def optional_float(text: str) -> float | None:
    text = text.strip()
    return None if not text else float(text)


class RshowNavigationToolbar(NavigationToolbar2Tk):
    def __init__(self, *args, view_changed, **kwargs):
        self._view_changed = view_changed
        super().__init__(*args, **kwargs)

    def home(self, *args):
        super().home(*args)
        self._view_changed()

    def back(self, *args):
        super().back(*args)
        self._view_changed()

    def forward(self, *args):
        super().forward(*args)
        self._view_changed()

    def release_zoom(self, event):
        info = self._zoom_info
        if info is None or not any(
            getattr(axis, "name", None) == "3d" for axis in info.axes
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
                RshowRenderer.zoom_3d_axis_to_rectangle(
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


class PhdfPlotGui(tk.Tk):
    def __init__(
        self, initial_file: str | None = None, compare_file: str | None = None
    ) -> None:
        super().__init__()
        self.title("PHDF Plot Viewer")
        self.geometry("1100x920")
        self.minsize(850, 600)

        self._rshow = importlib.import_module(__package__)
        self.prefs = Preferences()
        self.viewer = RshowViewer()
        self.session = self.viewer.session
        self.renderer = (
            RshowRenderer(customizer=self._customize_render)
            if supports_render_customizer(self._rshow)
            else RshowRenderer()
        )
        self.dump_path: Path | None = None
        self.dump_paths: list[Path] = []
        self._resize_job = None
        self._play_job = None
        self.playing = False
        self.exporting = False

        self.dump_var = tk.StringVar()
        self.variable_var = tk.StringVar()
        self.indices_var = tk.StringVar(value="0")
        self.shape_var = tk.StringVar(value="No field loaded")
        self.cmap_var = tk.StringVar(value=DEFAULT_COLORMAP)
        self.cmap_reverse = tk.BooleanVar(value=False)
        self.font_size_var = tk.StringVar(value="14")
        self.font_scale_var = tk.StringVar(value="100")
        self.text_rendering_var = tk.StringVar(
            value=dict(TEXT_RENDERING_MODES)[DEFAULT_TEXT_RENDERING]
        )
        self.auto_style_var = tk.BooleanVar(value=True)
        self.fps_var = tk.StringVar(value="5")
        self.loop_var = tk.BooleanVar(value=True)
        self.panel_layout_var = tk.StringVar(value="Auto")
        self.log_var = tk.BooleanVar(value=False)
        self.mesh_var = tk.BooleanVar(value=False)
        self.equal_aspect_var = tk.BooleanVar(value=True)
        self.fast_render_var = tk.BooleanVar(value=True)
        self.lock_colorscale_var = tk.BooleanVar(value=False)
        self.compare_var = tk.BooleanVar(value=False)
        self.comparison_mode_var = tk.StringVar(
            value=dict(COMPARISON_MODE_LABELS)["time"]
        )
        self.theme_var = tk.StringVar(value=dict(THEMES)[DEFAULT_THEME])
        self.y_label_var = tk.StringVar()
        self.apply_all_var = tk.BooleanVar(value=False)
        self.sel_var = tk.IntVar(value=0)
        self._panels: list[PanelSpec] = []
        self._sel = 0
        self._hidden_vars: list[tk.BooleanVar] = []
        self._pushed_style = None
        self.opacity_var = tk.StringVar(value="1.0")
        self.lineout_mode_var = tk.BooleanVar(value=False)
        self.lineout_direction_var = tk.StringVar(value=LINEOUT_DIRECTION_LABELS[0][1])
        self.lineout_position_var = tk.DoubleVar(value=0.0)
        self.lineout_position_text = tk.StringVar(value="")
        self.lineout_axis_label = tk.StringVar(value="Position")
        self._lineout_job = None
        self.reflect_vars = {
            name: tk.BooleanVar(value=False)
            for name in ("x_min", "x_max", "y_min", "y_max")
        }
        self.comparison_label_var = tk.StringVar(value="Run B: (none)")
        self.slice_plane_var = tk.StringVar(value="xy")
        self.slice_swap_var = tk.BooleanVar(value=False)
        self.slice_position_var = tk.DoubleVar(value=0.0)
        self.slice_position_text = tk.StringVar()
        self.slice_axis_label = tk.StringVar(value="Position")
        self.scene_mode_var = tk.BooleanVar(value=False)
        self._slice_step_size = 1.0
        self._slice_initialized = False
        self.vmin_var = tk.StringVar()
        self.vmax_var = tk.StringVar()
        self.xmin_var = tk.StringVar()
        self.xmax_var = tk.StringVar()
        self.ymin_var = tk.StringVar()
        self.ymax_var = tk.StringVar()
        self.floor_var = tk.StringVar(value="1e-30")
        self.status_var = tk.StringVar(value="Choose a PHDF dump to begin")
        self.info_var = tk.StringVar(value="")
        self.figure_title_var = tk.BooleanVar(value=False)

        self._build_controls()
        self._build_figure()
        self._install_controls_scroll_tag(self)
        self._restore_preferences()

        self.protocol("WM_DELETE_WINDOW", self.close)
        if initial_file:
            self.after(50, lambda: self._startup(initial_file, compare_file))

    def _startup(self, initial_file: str, compare_file: str | None) -> None:
        if compare_file:
            self._open_comparison(Path(compare_file), replot=False)
        self.load_dump(Path(initial_file))

    def _build_controls(self) -> None:
        self.controls_frame = ttk.Frame(self)
        self.controls_frame.pack(side=tk.LEFT, fill=tk.Y)
        self.controls_canvas = tk.Canvas(
            self.controls_frame, borderwidth=0, highlightthickness=0
        )
        controls_scrollbar = ttk.Scrollbar(
            self.controls_frame,
            orient=tk.VERTICAL,
            command=self.controls_canvas.yview,
        )
        self.controls_canvas.configure(yscrollcommand=controls_scrollbar.set)
        controls_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.controls_canvas.pack(side=tk.LEFT, fill=tk.Y, expand=True)

        panel = ttk.Frame(self.controls_canvas, padding=6)
        self._controls_window = self.controls_canvas.create_window(
            (0, 0), window=panel, anchor="nw"
        )
        panel.bind("<Configure>", self._controls_content_resized)
        self.controls_canvas.bind("<Configure>", self._controls_canvas_resized)
        panel.columnconfigure(1, weight=1)

        row = 0
        ttk.Button(panel, text="Open dump…", command=self.choose_dump).grid(
            row=row, column=0, sticky="ew", padx=2, pady=2
        )
        ttk.Button(panel, text="Reload", command=self.reload_dump).grid(
            row=row, column=1, sticky="ew", padx=2, pady=2
        )
        row += 1

        ttk.Label(panel, text="Dump").grid(row=row, column=0, sticky="w", pady=(8, 2))
        row += 1
        self.dump_combo = ttk.Combobox(
            panel, textvariable=self.dump_var, state="readonly", width=33
        )
        self.dump_combo.grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        self.dump_combo.bind("<<ComboboxSelected>>", self._dump_selected)
        row += 1

        nav = ttk.Frame(panel)
        nav.grid(row=row, column=0, columnspan=2, sticky="ew")
        nav.columnconfigure((0, 1), weight=1)
        ttk.Button(nav, text="Previous", command=lambda: self.step_dump(-1)).grid(
            row=0, column=0, sticky="ew", padx=(0, 2)
        )
        ttk.Button(nav, text="Next", command=lambda: self.step_dump(1)).grid(
            row=0, column=1, sticky="ew", padx=(2, 0)
        )
        row += 1

        playback = ttk.Frame(panel)
        playback.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        playback.columnconfigure(0, weight=1)
        self.play_button = ttk.Button(
            playback, text="▶ Play", command=self.toggle_playback
        )
        self.play_button.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ttk.Label(playback, text="FPS").grid(row=0, column=1, padx=(0, 2))
        ttk.Spinbox(
            playback,
            from_=0.1,
            to=60.0,
            increment=1.0,
            textvariable=self.fps_var,
            width=5,
        ).grid(row=0, column=2, padx=(0, 5))
        ttk.Checkbutton(playback, text="Loop", variable=self.loop_var).grid(
            row=0, column=3
        )
        row += 1

        comparison = ttk.LabelFrame(panel, text="Comparison run", padding=4)
        comparison.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        comparison.columnconfigure((0, 1), weight=1)
        ttk.Button(comparison, text="Open run B…", command=self.choose_comparison).grid(
            row=0, column=0, sticky="ew", padx=(0, 2)
        )
        ttk.Button(comparison, text="Clear", command=self.clear_comparison).grid(
            row=0, column=1, sticky="ew", padx=(2, 0)
        )
        ttk.Label(
            comparison, textvariable=self.comparison_label_var, wraplength=260
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 0))
        ttk.Checkbutton(
            comparison,
            text="Show side-by-side",
            variable=self.compare_var,
            command=self._comparison_toggled,
        ).grid(row=2, column=0, columnspan=2, sticky="w")
        self.comparison_mode_combo = ttk.Combobox(
            comparison,
            textvariable=self.comparison_mode_var,
            values=[label for _, label in COMPARISON_MODE_LABELS],
            state="readonly",
        )
        self.comparison_mode_combo.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.comparison_mode_combo.bind(
            "<<ComboboxSelected>>", self._comparison_toggled
        )
        row += 1

        outer, outer_row = panel, row
        panels_frame = ttk.LabelFrame(outer, text="Panels", padding=4)
        panels_frame.grid(
            row=outer_row, column=0, columnspan=2, sticky="ew", pady=(8, 2)
        )
        panels_frame.columnconfigure((0, 1, 2), weight=1)
        self.panel_rows_frame = ttk.Frame(panels_frame)
        self.panel_rows_frame.grid(row=0, column=0, columnspan=3, sticky="ew")
        ttk.Button(panels_frame, text="Add…", command=self.add_line_panel).grid(
            row=1, column=0, sticky="ew", padx=(0, 2), pady=(3, 0)
        )
        ttk.Button(panels_frame, text="Edit…", command=self.edit_line_panel).grid(
            row=1, column=1, sticky="ew", padx=2, pady=(3, 0)
        )
        self.remove_panel_button = ttk.Button(
            panels_frame, text="Remove", command=self.remove_line_panel
        )
        self.remove_panel_button.grid(
            row=1, column=2, sticky="ew", padx=(2, 0), pady=(3, 0)
        )
        outer_row += 1

        selected_frame = ttk.LabelFrame(outer, text="Selected panel", padding=4)
        selected_frame.grid(
            row=outer_row, column=0, columnspan=2, sticky="ew", pady=(8, 2)
        )
        selected_frame.columnconfigure(1, weight=1)
        panel, row = selected_frame, 0
        ttk.Checkbutton(
            panel, text="Apply changes to all panels", variable=self.apply_all_var
        ).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        ttk.Button(
            panel, text="Copy settings to all panels", command=self.copy_to_all_panels
        ).grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        row += 1
        ttk.Label(panel, text="Variable").grid(
            row=row, column=0, sticky="w", pady=(8, 2)
        )
        row += 1
        self.variable_combo = ttk.Combobox(
            panel, textvariable=self.variable_var, state="readonly", width=33
        )
        self.variable_combo.grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        self.variable_combo.bind("<<ComboboxSelected>>", self._variable_selected)
        row += 1

        ttk.Label(panel, textvariable=self.shape_var, wraplength=260).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=2
        )
        row += 1
        self._entry_row(panel, row, "Selector indices", self.indices_var)
        row += 1
        ttk.Label(panel, text="Example: component,z = 4,0", foreground="#666666").grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1

        ttk.Label(panel, text="Colormap").grid(row=row, column=0, sticky="w")
        self.cmap_combo = ttk.Combobox(
            panel,
            textvariable=self.cmap_var,
            values=available_colormaps(),
            width=16,
        )
        self.cmap_combo.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
        self.cmap_combo.bind("<<ComboboxSelected>>", self._colormap_changed)
        self.cmap_combo.bind("<Return>", self._colormap_changed)
        row += 1
        checks = ttk.Frame(panel)
        checks.grid(row=row, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Checkbutton(
            checks,
            text="Reverse colormap",
            variable=self.cmap_reverse,
            command=self._colormap_changed,
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks, text="Log scale", variable=self.log_var, command=self._log_toggled
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks, text="Block outlines", variable=self.mesh_var, command=self.plot
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Equal aspect",
            variable=self.equal_aspect_var,
            command=self.plot,
        ).pack(anchor="w")
        row += 1
        self.lineout_frame = ttk.LabelFrame(panel, text="2-D lineout", padding=4)
        self.lineout_frame.grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(6, 2)
        )
        self.lineout_frame.columnconfigure(1, weight=1)
        ttk.Checkbutton(
            self.lineout_frame,
            text="Plot 1-D lineout instead of image",
            variable=self.lineout_mode_var,
            command=self._lineout_mode_toggled,
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(self.lineout_frame, text="Direction").grid(
            row=1, column=0, sticky="w"
        )
        self.lineout_direction_combo = ttk.Combobox(
            self.lineout_frame,
            textvariable=self.lineout_direction_var,
            values=[label for _, label in LINEOUT_DIRECTION_LABELS],
            state="readonly",
            width=10,
        )
        self.lineout_direction_combo.grid(row=1, column=1, sticky="w")
        self.lineout_direction_combo.bind(
            "<<ComboboxSelected>>", self._lineout_direction_changed
        )
        ttk.Label(self.lineout_frame, textvariable=self.lineout_axis_label).grid(
            row=2, column=0, sticky="w"
        )
        self.lineout_scale = ttk.Scale(
            self.lineout_frame,
            variable=self.lineout_position_var,
            command=self._lineout_scale_moved,
        )
        self.lineout_scale.grid(row=2, column=1, columnspan=2, sticky="ew", padx=3)
        lineout_navigation = ttk.Frame(self.lineout_frame)
        lineout_navigation.grid(row=3, column=0, columnspan=3, sticky="ew")
        ttk.Button(
            lineout_navigation, text="− cell", command=lambda: self._lineout_step(-1)
        ).pack(side=tk.LEFT)
        lineout_entry = ttk.Entry(
            lineout_navigation, textvariable=self.lineout_position_text, width=12
        )
        lineout_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        lineout_entry.bind("<Return>", self._lineout_entry_set)
        ttk.Button(
            lineout_navigation, text="+ cell", command=lambda: self._lineout_step(1)
        ).pack(side=tk.LEFT)
        row += 1

        self.reflect_frame = ttk.LabelFrame(
            panel, text="Reflect across domain boundary", padding=4
        )
        self.reflect_frame.grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(6, 2)
        )
        for index, (name, label) in enumerate(
            (
                ("x_min", "x min"),
                ("x_max", "x max"),
                ("y_min", "y min"),
                ("y_max", "y max"),
            )
        ):
            ttk.Checkbutton(
                self.reflect_frame,
                text=label,
                variable=self.reflect_vars[name],
                command=self._reflection_toggled,
            ).grid(row=index // 2, column=index % 2, sticky="w", padx=(0, 12))
        self.lineout_frame.grid_remove()
        self.reflect_frame.grid_remove()
        row += 1

        for label, variable in (
            ("x min", self.xmin_var),
            ("x max", self.xmax_var),
            ("y min", self.ymin_var),
            ("y max", self.ymax_var),
            ("Color min", self.vmin_var),
            ("Color max", self.vmax_var),
        ):
            self._entry_row(panel, row, label, variable)
            row += 1
        self._entry_row(panel, row, "Y-axis label", self.y_label_var)
        row += 1
        ttk.Button(panel, text="Auto ranges", command=self.auto_ranges).grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(4, 0)
        )

        outer_row += 1
        global_frame = ttk.LabelFrame(
            outer, text="Global settings (all panels)", padding=4
        )
        global_frame.grid(
            row=outer_row, column=0, columnspan=2, sticky="ew", pady=(8, 2)
        )
        global_frame.columnconfigure(1, weight=1)
        panel, row = global_frame, 0
        ttk.Label(panel, text="Theme").grid(row=row, column=0, sticky="w")
        themes = [
            label
            for key, label in THEMES
            if key != "dark" or supports_plot_appearance(self._rshow)
        ]
        self.theme_combo = ttk.Combobox(
            panel,
            textvariable=self.theme_var,
            values=themes,
            state="readonly",
            width=16,
        )
        self.theme_combo.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
        self.theme_combo.bind("<<ComboboxSelected>>", self._theme_changed)
        row += 1
        ttk.Label(panel, text="Panel layout").grid(row=row, column=0, sticky="w")
        panel_layout = ttk.Combobox(
            panel,
            textvariable=self.panel_layout_var,
            values=("Auto", "Left–right", "Top–bottom"),
            state="readonly",
            width=16,
        )
        panel_layout.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
        panel_layout.bind("<<ComboboxSelected>>", self._panel_layout_changed)
        row += 1
        self._entry_row(panel, row, "Base font size", self.font_size_var)
        row += 1
        ttk.Label(panel, text="Text rendering").grid(row=row, column=0, sticky="w")
        self.text_rendering_combo = ttk.Combobox(
            panel,
            textvariable=self.text_rendering_var,
            values=[label for _, label in available_text_rendering()],
            state="readonly",
            width=16,
        )
        self.text_rendering_combo.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
        self.text_rendering_combo.bind(
            "<<ComboboxSelected>>", self._text_rendering_changed
        )
        row += 1
        ttk.Label(panel, text="Font scale (%)").grid(row=row, column=0, sticky="w")
        font_scale = ttk.Spinbox(
            panel,
            from_=25,
            to=400,
            increment=5,
            textvariable=self.font_scale_var,
            width=17,
            command=self._replot_fresh,
        )
        font_scale.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
        font_scale.bind("<Return>", lambda _event: self._replot_fresh())
        font_scale.bind("<FocusOut>", lambda _event: self._replot_fresh())
        row += 1
        self._entry_row(panel, row, "Log floor", self.floor_var)
        row += 1
        checks = ttk.Frame(panel)
        checks.grid(row=row, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Checkbutton(
            checks,
            text="Auto-scale plot styling",
            variable=self.auto_style_var,
            command=self._replot_fresh,
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Lock value scale across dumps",
            variable=self.lock_colorscale_var,
            command=self._lock_toggled,
        ).pack(anchor="w")
        ttk.Button(
            checks, text="Find ranges over series", command=self._find_series_ranges
        ).pack(anchor="w", pady=2)
        self.series_ranges_label = ttk.Label(checks, text="", wraplength=260)
        self.series_ranges_label.pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Fast AMR rendering",
            variable=self.fast_render_var,
            command=self.plot,
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Show info in figure title",
            variable=self.figure_title_var,
            command=self._replot_fresh,
        ).pack(anchor="w")
        row += 1
        slicing = ttk.LabelFrame(panel, text="3-D slice", padding=4)
        slicing.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        slicing.columnconfigure(1, weight=1)
        ttk.Label(slicing, text="Plane").grid(row=0, column=0, sticky="w")
        self.slice_plane_combo = ttk.Combobox(
            slicing,
            textvariable=self.slice_plane_var,
            values=("xy", "xz", "yz"),
            state="disabled",
            width=6,
        )
        self.slice_plane_combo.grid(row=0, column=1, sticky="w")
        self.slice_plane_combo.bind("<<ComboboxSelected>>", self._slice_plane_changed)
        self.slice_swap_check = ttk.Checkbutton(
            slicing,
            text="Swap displayed axes",
            variable=self.slice_swap_var,
            command=self._slice_changed,
            state="disabled",
        )
        self.slice_swap_check.grid(row=0, column=2, sticky="w")
        ttk.Label(slicing, textvariable=self.slice_axis_label).grid(
            row=1, column=0, sticky="w"
        )
        self.slice_scale = ttk.Scale(
            slicing,
            variable=self.slice_position_var,
            command=self._slice_scale_moved,
            state="disabled",
        )
        self.slice_scale.grid(row=1, column=1, columnspan=2, sticky="ew", padx=3)
        slice_navigation = ttk.Frame(slicing)
        slice_navigation.grid(row=2, column=0, columnspan=3, sticky="ew")
        self.slice_previous_button = ttk.Button(
            slice_navigation,
            text="− cell",
            command=lambda: self._slice_step(-1),
            state="disabled",
        )
        self.slice_previous_button.pack(side=tk.LEFT)
        self.slice_position_entry = ttk.Entry(
            slice_navigation,
            textvariable=self.slice_position_text,
            width=12,
            state="disabled",
        )
        self.slice_position_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        self.slice_position_entry.bind("<Return>", self._slice_entry_set)
        self.slice_next_button = ttk.Button(
            slice_navigation,
            text="+ cell",
            command=lambda: self._slice_step(1),
            state="disabled",
        )
        self.slice_next_button.pack(side=tk.LEFT)
        self.scene_mode_check = ttk.Checkbutton(
            slicing,
            text="Render slices in interactive 3-D",
            variable=self.scene_mode_var,
            command=self._scene_mode_toggled,
            state="disabled",
        )
        self.scene_mode_check.grid(row=3, column=0, columnspan=3, sticky="w")
        self.scene_slice_list = tk.Listbox(
            slicing, height=3, exportselection=False, activestyle="dotbox"
        )
        self.scene_slice_list.grid(row=4, column=0, columnspan=3, sticky="ew")
        opacity_row = ttk.Frame(slicing)
        opacity_row.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        ttk.Label(opacity_row, text="Opacity").pack(side=tk.LEFT)
        self.scene_opacity_spin = ttk.Spinbox(
            opacity_row,
            from_=0.0,
            to=1.0,
            increment=0.1,
            textvariable=self.opacity_var,
            width=6,
            state="disabled",
        )
        self.scene_opacity_spin.pack(side=tk.LEFT, padx=4)
        self.scene_reset_button = ttk.Button(
            opacity_row,
            text="Reset 3-D view",
            command=self._reset_scene_camera,
            state="disabled",
        )
        self.scene_reset_button.pack(side=tk.RIGHT)
        self.scene_slice_list.bind("<<ListboxSelect>>", self._scene_slice_selected)
        scene_buttons = ttk.Frame(slicing)
        scene_buttons.grid(row=5, column=0, columnspan=3, sticky="ew")
        scene_buttons.columnconfigure((0, 1, 2), weight=1)
        self.scene_add_button = ttk.Button(
            scene_buttons, text="Add", command=self._scene_slice_add, state="disabled"
        )
        self.scene_add_button.grid(row=0, column=0, sticky="ew", padx=(0, 2))
        self.scene_update_button = ttk.Button(
            scene_buttons,
            text="Update",
            command=self._scene_slice_update,
            state="disabled",
        )
        self.scene_update_button.grid(row=0, column=1, sticky="ew", padx=2)
        self.scene_remove_button = ttk.Button(
            scene_buttons,
            text="Remove",
            command=self._scene_slice_remove,
            state="disabled",
        )
        self.scene_remove_button.grid(row=0, column=2, sticky="ew", padx=(2, 0))
        self._slice_widgets = (
            self.slice_plane_combo,
            self.slice_swap_check,
            self.slice_scale,
            self.slice_previous_button,
            self.slice_position_entry,
            self.slice_next_button,
            self.scene_mode_check,
            self.scene_slice_list,
            self.scene_add_button,
            self.scene_update_button,
            self.scene_remove_button,
            self.scene_opacity_spin,
            self.scene_reset_button,
        )
        row += 1

        panel, row = outer, outer_row + 1
        ttk.Button(panel, text="Plot", command=self._replot_fresh).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=2, pady=(10, 2)
        )
        row += 1
        ttk.Button(panel, text="Save figure…", command=self.save_figure).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=2, pady=2
        )
        row += 1
        ttk.Button(panel, text="Export movie…", command=self.export_movie).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=2, pady=2
        )
        self.update_idletasks()
        self.controls_canvas.configure(width=panel.winfo_reqwidth())
        self._controls_scroll_tag = f"RshowControlsScroll{id(self)}"
        self.bind_class(
            self._controls_scroll_tag, "<MouseWheel>", self._scroll_controls
        )
        self.bind_class(self._controls_scroll_tag, "<Button-4>", self._scroll_controls)
        self.bind_class(self._controls_scroll_tag, "<Button-5>", self._scroll_controls)
        try:
            self.bind_class(
                self._controls_scroll_tag,
                "<TouchpadScroll>",
                self._scroll_controls_precise,
            )
        except tk.TclError:
            pass
        self._install_controls_scroll_tag(self.controls_canvas)
        self._install_controls_scroll_tag(panel)

    def _controls_content_resized(self, _event=None) -> None:
        self.controls_canvas.configure(scrollregion=self.controls_canvas.bbox("all"))

    def _controls_canvas_resized(self, event) -> None:
        self.controls_canvas.itemconfigure(self._controls_window, width=event.width)

    def _install_controls_scroll_tag(self, widget) -> None:
        tags = widget.bindtags()
        if self._controls_scroll_tag not in tags:
            widget.bindtags((self._controls_scroll_tag, *tags))
        for child in widget.winfo_children():
            self._install_controls_scroll_tag(child)

    def _scroll_controls(self, event):
        if not self._pointer_over_controls():
            return None
        if getattr(event, "num", None) == 4:
            units = -1
        elif getattr(event, "num", None) == 5:
            units = 1
        else:
            delta = float(getattr(event, "delta", 0.0))
            if delta == 0.0:
                return None
            units = (
                -int(delta / 120.0) if abs(delta) >= 120.0 else (-1 if delta > 0 else 1)
            )
        self.controls_canvas.yview_scroll(units, "units")
        return "break"

    def _scroll_controls_precise(self, event):
        if not self._pointer_over_controls():
            return None
        delta_x, delta_y = self.tk.splitlist(
            self.tk.call("tk::PreciseScrollDeltas", event.delta)
        )
        if int(delta_y) != 0:
            self.tk.call("tk::ScrollByPixels", self.controls_canvas, 0, int(delta_y))
        return "break"

    def _pointer_over_controls(self) -> bool:
        widget = self.winfo_containing(*self.winfo_pointerxy())
        while widget is not None and widget is not self.controls_frame:
            widget = getattr(widget, "master", None)
        return widget is self.controls_frame

    @staticmethod
    def _entry_row(
        parent: ttk.Frame, row: int, label: str, variable: tk.StringVar
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        ttk.Entry(parent, textvariable=variable, width=17).grid(
            row=row, column=1, sticky="ew", padx=2, pady=2
        )

    def _build_figure(self) -> None:
        right = ttk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.figure = Figure(figsize=(6, 5), dpi=100, constrained_layout=False)
        # Dump name, time, slice or lineout position and run B are shown here rather
        # than in the plot titles. width=1 keeps long text from widening the window.
        ttk.Label(right, textvariable=self.info_var, anchor="w", width=1).pack(
            fill=tk.X, padx=8, pady=(4, 0)
        )
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)
        # ``add='+'`` is essential: FigureCanvasTkAgg already owns a Configure
        # binding that resizes the Matplotlib figure with the Tk widget.
        # Replacing that binding leaves a fixed 600x500 figure in a large canvas.
        self.canvas_widget.bind("<Configure>", self._canvas_resized, add="+")
        self.canvas.mpl_connect("button_release_event", self._view_changed)
        self.canvas.mpl_connect("scroll_event", self._view_scrolled)
        try:
            self.canvas_widget.bind(
                "<TouchpadScroll>", self._view_touchpad_scrolled, add="+"
            )
        except tk.TclError:
            pass
        self.toolbar = RshowNavigationToolbar(
            self.canvas,
            right,
            pack_toolbar=False,
            view_changed=self._view_changed,
        )
        self.toolbar.update()
        self.toolbar.pack(fill=tk.X)
        # width=1 keeps the label's requested width tiny, so an unexpectedly long
        # message is clipped instead of stretching the whole window.
        ttk.Label(right, textvariable=self.status_var, anchor="w", width=1).pack(
            fill=tk.X, padx=5
        )

    def _canvas_resized(self, _event=None) -> None:
        """Debounce resize events before recalculating responsive layout."""
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(120, self._finish_canvas_resize)

    def _finish_canvas_resize(self) -> None:
        self._resize_job = None
        if self.session.dataset is not None and (
            self.auto_style_var.get() or self.panel_layout_var.get() == "Auto"
        ):
            self.plot()

    def choose_dump(self) -> None:
        self.pause_playback()
        filename = filedialog.askopenfilename(
            title="Open a PHDF dump",
            filetypes=(("PHDF dumps", "*.phdf"), ("All files", "*")),
        )
        if filename:
            self.load_dump(Path(filename))

    def _dump_selected(self, _event=None) -> None:
        self.pause_playback()
        selected = self.dump_var.get()
        for path in self.dump_paths:
            if path.name == selected:
                self.load_dump(path)
                return

    def step_dump(self, amount: int) -> None:
        self.pause_playback()
        if self.viewer.dump_info is None:
            return
        try:
            info = self.viewer.step(amount)
            self._display_open_dump(info)
        except Exception as exc:
            self._show_error("Could not step dump", exc)

    def _fps(self) -> float:
        fps = float(self.fps_var.get())
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("FPS must be a positive number")
        return fps

    def toggle_playback(self) -> None:
        if self.playing:
            self.pause_playback()
            return
        try:
            self._fps()
            if len(self.dump_paths) < 2:
                raise ValueError("Open a directory containing at least two PHDF dumps")
            self.playing = True
            self.renderer.hold_text_scales(True)
            self.play_button.configure(text="⏸ Pause")
            self._schedule_next_frame()
        except Exception as exc:
            self._show_error("Could not start playback", exc)

    def pause_playback(self) -> None:
        if self.playing:
            self.renderer.hold_text_scales(False)
        self.playing = False
        if self._play_job is not None:
            self.after_cancel(self._play_job)
            self._play_job = None
        if hasattr(self, "play_button"):
            self.play_button.configure(text="▶ Play")

    def _schedule_next_frame(self) -> None:
        if self.playing:
            delay_ms = max(1, round(1000.0 / self._fps()))
            self._play_job = self.after(delay_ms, self._play_next_frame)

    def _play_next_frame(self) -> None:
        self._play_job = None
        if not self.playing or self.viewer.dump_info is None:
            return
        try:
            path = self.viewer.next_path(loop=self.loop_var.get())
            if path is None:
                self.pause_playback()
                return
            info = self.viewer.open(path)
            self._display_open_dump(info)
            # Idle callbacks (the canvas repaint) only run when no timer is due, so
            # paint now or slow frames would advance without ever being drawn.
            self.update_idletasks()
            self._schedule_next_frame()
        except Exception as exc:
            self.pause_playback()
            self._show_error("Playback stopped", exc)

    def reload_dump(self) -> None:
        self.pause_playback()
        if self.viewer.dump_info is None:
            return
        try:
            info = self.viewer.reload()
            self._display_open_dump(info)
        except Exception as exc:
            self._show_error("Could not reload dump", exc)

    def choose_comparison(self) -> None:
        self.pause_playback()
        filename = filedialog.askopenfilename(
            title="Open comparison PHDF dump (run B)",
            filetypes=(("PHDF dumps", "*.phdf"), ("All files", "*")),
        )
        if filename:
            self._open_comparison(Path(filename), replot=True)

    def _comparison_mode(self) -> ComparisonMode:
        labels = {label: key for key, label in COMPARISON_MODE_LABELS}
        return ComparisonMode(labels.get(self.comparison_mode_var.get(), "time"))

    def _open_comparison(self, path: Path, replot: bool) -> None:
        try:
            self.viewer.set_comparison_mode(self._comparison_mode())
            info = self.viewer.open_comparison(path)
            self.compare_var.set(True)
            self.comparison_label_var.set(f"Run B: {info.path.name}")
            if self.session.dataset is not None:
                if replot:
                    self.auto_ranges(redraw=False)
                    self.plot()
        except Exception as exc:
            self._show_error("Could not open comparison run", exc)

    def clear_comparison(self) -> None:
        self.pause_playback()
        self.viewer.clear_comparison()
        self.compare_var.set(False)
        self.comparison_label_var.set("Run B: (none)")
        if self.session.dataset is not None:
            self.auto_ranges(redraw=False)
            self.plot()

    def _comparison_toggled(self, _event=None) -> None:
        if self.session.dataset is None:
            return
        try:
            self.viewer.set_comparison_mode(self._comparison_mode())
            self.viewer.set_comparison_enabled(self.compare_var.get())
            if self.viewer.comparison_info is not None:
                self.comparison_label_var.set(
                    f"Run B: {self.viewer.comparison_info.path.name}"
                )
            self.auto_ranges(redraw=False)
            self.plot()
        except Exception as exc:
            self._show_error("Could not update comparison", exc)

    def load_dump(self, path: Path) -> None:
        try:
            path = Path(path).expanduser().resolve()
            self.status_var.set(f"Loading {path.name}…")
            self.configure(cursor="watch")
            self.update_idletasks()
            info = self.viewer.open(path)
            self._display_open_dump(info)
        except Exception as exc:
            self._show_error("Could not load dump", exc)
        finally:
            self.configure(cursor="")

    def _display_open_dump(self, info) -> None:
        if self.playing:
            # Read the following frame on a worker thread while this one renders.
            self.viewer.prefetch(self.viewer.next_path(loop=self.loop_var.get()))
        self.dump_path = info.path
        self.dump_paths = list(info.neighboring_dumps)
        failure = None

        def attempt(step, *args, **kwargs):
            # Keep bringing the controls in line with the new dump even if one
            # step fails; otherwise they would keep describing the previous dump.
            nonlocal failure
            try:
                step(*args, **kwargs)
            except Exception as exc:
                failure = failure or exc

        def populate():
            self.dump_combo["values"] = [path.name for path in self.dump_paths]
            self.dump_var.set(info.path.name)
            self.variable_combo["values"] = [
                variable.name for variable in info.variables
            ]
            self._sync_panels_from_viewer()

        attempt(populate)
        attempt(self._refresh_scene_slice_list)
        attempt(self.load_variable)
        same_series = self.viewer.last_result_transition is ResultTransition.SAME_SERIES
        attempt(
            self._update_slice_range,
            reset=not same_series or not self._slice_initialized,
        )
        comparison = self.viewer.comparison_info
        self.comparison_label_var.set(
            "Run B: (none)" if comparison is None else f"Run B: {comparison.path.name}"
        )
        self.compare_var.set(self.viewer.comparison_active)
        notices = self.viewer.consume_notices()
        if failure is not None:
            self._show_error("Could not load dump", failure)
            return
        attempt(self._sync_lineout_controls)
        attempt(
            self.auto_ranges,
            redraw=False,
            preserve_spatial=same_series,
            all_panels=True,
        )
        self.plot()
        if notices:
            self.status_var.set(notices[-1])

    def _variable_selected(self, _event=None) -> None:
        self.load_variable()
        self.auto_ranges(redraw=False)
        self._refresh_panel_list()
        self.plot()

    def _set_slice_controls_enabled(self, enabled: bool) -> None:
        for widget in self._slice_widgets:
            if widget is self.slice_plane_combo:
                widget.configure(state="readonly" if enabled else "disabled")
            else:
                widget.configure(state="normal" if enabled else "disabled")

    def _update_slice_range(self, reset: bool = False) -> None:
        dataset = self.session.dataset
        if dataset is None or dataset.info.dimension is not PlotDimension.THREE_D:
            self._set_slice_controls_enabled(False)
            self.scene_mode_var.set(False)
            if self.viewer.render_mode is RenderMode.SCENE_3D:
                self.viewer.set_render_mode(RenderMode.SLICE_2D)
            self.slice_axis_label.set("Position")
            self.slice_position_text.set("")
            self._slice_initialized = False
            return
        self._set_slice_controls_enabled(True)
        plane = SlicePlane(self.slice_plane_var.get())
        state = self.viewer.set_slice(
            plane,
            float(self.slice_position_var.get()),
            self.slice_swap_var.get(),
            reset_position=reset,
        )
        low, high, self._slice_step_size = state.minimum, state.maximum, state.step
        self.slice_scale.configure(from_=low, to=high)
        position = state.spec.position
        self._slice_initialized = True
        self.slice_position_var.set(position)
        normal = {"xy": "z", "xz": "y", "yz": "x"}[plane.value]
        self.slice_axis_label.set(f"{normal} =")
        self.slice_position_text.set(f"{position:.8g}")

    def _refresh_scene_slice_list(self, selected: int | None = None) -> None:
        self.scene_slice_list.delete(0, tk.END)
        for item in self.viewer.scene_slices:
            normal = {"xy": "z", "xz": "y", "yz": "x"}[item.spec.plane.value]
            self.scene_slice_list.insert(
                tk.END, f"{item.spec.plane.value}  {normal}={item.spec.position:.8g}"
            )
        if self.viewer.scene_slices:
            index = min(
                len(self.viewer.scene_slices) - 1,
                0 if selected is None else selected,
            )
            self.scene_slice_list.selection_set(index)

    def _scene_mode_toggled(self) -> None:
        mode = RenderMode.SCENE_3D if self.scene_mode_var.get() else RenderMode.SLICE_2D
        self.viewer.set_render_mode(mode)
        self._set_slice_controls_enabled(True)
        self._refresh_scene_slice_list()
        if self.session.dataset is not None:
            self.auto_ranges(redraw=False)
            self.plot()

    def _opacity(self) -> float:
        value = float(self.opacity_var.get())
        if not 0.0 <= value <= 1.0:
            raise ValueError("Slice opacity must be between 0 and 1")
        return value

    def _scene_slice_add(self) -> None:
        try:
            state = self.viewer.set_slice(
                SlicePlane(self.slice_plane_var.get()),
                float(self.slice_position_var.get()),
                self.slice_swap_var.get(),
            )
            self.viewer.add_scene_slice(state.spec, self._opacity())
        except Exception as exc:
            self._show_error("Could not add slice", exc)
            return
        self._refresh_scene_slice_list(len(self.viewer.scene_slices) - 1)
        self.auto_ranges(redraw=True)

    def _scene_slice_update(self) -> None:
        selected = self.scene_slice_list.curselection()
        if not selected:
            return
        try:
            state = self.viewer.set_slice(
                SlicePlane(self.slice_plane_var.get()),
                float(self.slice_position_var.get()),
                self.slice_swap_var.get(),
            )
            self.viewer.update_scene_slice(selected[0], state.spec, self._opacity())
        except Exception as exc:
            self._show_error("Could not update slice", exc)
            return
        self._refresh_scene_slice_list(selected[0])
        self.auto_ranges(redraw=True)

    def _scene_slice_remove(self) -> None:
        selected = self.scene_slice_list.curselection()
        if not selected:
            return
        self.viewer.remove_scene_slice(selected[0])
        self._refresh_scene_slice_list(max(0, selected[0] - 1))
        self.auto_ranges(redraw=True)

    def _scene_slice_selected(self, _event=None) -> None:
        selected = self.scene_slice_list.curselection()
        if not selected:
            return
        state = self.viewer.activate_scene_slice(selected[0])
        spec = state.spec
        self.opacity_var.set(f"{self.viewer.scene_slices[selected[0]].opacity:g}")
        self.slice_plane_var.set(spec.plane.value)
        self.slice_swap_var.set(spec.swap_axes)
        self.slice_position_var.set(spec.position)
        self._update_slice_range()
        if not self.scene_mode_var.get() and self.session.dataset is not None:
            self.auto_ranges(redraw=False)
            self.plot()

    def _slice_plane_changed(self, _event=None) -> None:
        self._update_slice_range(reset=True)
        self._slice_changed()

    def _slice_changed(self) -> None:
        self._slice_job = None
        if self.session.dataset is None:
            return
        try:
            self.viewer.set_slice(
                SlicePlane(self.slice_plane_var.get()),
                float(self.slice_position_var.get()),
                self.slice_swap_var.get(),
            )
            selected = self.scene_slice_list.curselection()
            if selected:
                self.viewer.update_scene_slice(
                    selected[0], self.viewer.slice_state.spec
                )
                self._refresh_scene_slice_list(selected[0])
            self.auto_ranges(redraw=False)
            self.plot()
        except Exception as exc:
            self._show_error("Could not update slice", exc)

    # -- 2-D lineouts and boundary reflection -----------------------------------

    def _lineout_direction(self) -> LineoutDirection:
        labels = {label: key for key, label in LINEOUT_DIRECTION_LABELS}
        return LineoutDirection(labels.get(self.lineout_direction_var.get(), "x"))

    def _reflection(self) -> Reflection:
        return Reflection(
            **{name: var.get() for name, var in self.reflect_vars.items()}
        )

    def _lineout_spec(self) -> LineoutSpec:
        return LineoutSpec(
            self._lineout_direction(), float(self.lineout_position_var.get())
        )

    def _set_lineout_vars(self, state) -> None:
        self.lineout_direction_var.set(
            dict(LINEOUT_DIRECTION_LABELS)[state.spec.direction.value]
        )
        self.lineout_scale.configure(from_=state.minimum, to=state.maximum)
        self.lineout_position_var.set(state.spec.position)
        self.lineout_position_text.set(f"{state.spec.position:.8g}")
        self.lineout_axis_label.set(
            "{} =".format("y" if state.spec.direction is LineoutDirection.X else "x")
        )

    def _sync_lineout_controls(self) -> None:
        """Show the selected panel's lineout and reflection settings."""
        probe = self.viewer.lineout_state_for(LineoutSpec())
        if probe is None or not self._panels:
            self.lineout_frame.grid_remove()
            self.reflect_frame.grid_remove()
            self.lineout_mode_var.set(False)
            return
        settings = self._panels[self._sel].settings
        self.lineout_frame.grid()
        self.reflect_frame.grid()
        self._set_lineout_vars(self.viewer.lineout_state_for(settings.lineout))
        self.lineout_mode_var.set(settings.as_lineout)
        for name, var in self.reflect_vars.items():
            var.set(getattr(settings.reflection, name))

    def _lineout_mode_toggled(self) -> None:
        if self.viewer.lineout_state_for(LineoutSpec()) is None:
            return
        try:
            self.auto_ranges(redraw=False, all_panels=self.apply_all_var.get())
            self.plot()
        except Exception as exc:
            self._show_error("Could not update lineout", exc)

    def _lineout_direction_changed(self, _event=None) -> None:
        if self.viewer.lineout_state_for(LineoutSpec()) is None:
            return
        try:
            self._set_lineout_vars(
                self.viewer.lineout_state_for(LineoutSpec(self._lineout_direction()))
            )
            if self.lineout_mode_var.get():
                self.auto_ranges(redraw=False, all_panels=self.apply_all_var.get())
            self.plot()
        except Exception as exc:
            self._show_error("Could not update lineout", exc)

    def _lineout_scale_moved(self, value: str) -> None:
        self.lineout_position_text.set(f"{float(value):.8g}")
        if self._lineout_job is not None:
            self.after_cancel(self._lineout_job)
        self._lineout_job = self.after(80, self._lineout_changed)

    def _lineout_entry_set(self, _event=None) -> None:
        try:
            self.lineout_position_var.set(float(self.lineout_position_text.get()))
        except ValueError:
            self._show_error("Invalid lineout position", ValueError("Enter a number"))
            return
        self._lineout_changed()

    def _lineout_changed(self) -> None:
        self._lineout_job = None
        if self.viewer.lineout_state_for(LineoutSpec()) is None:
            return
        try:
            self._set_lineout_vars(self.viewer.lineout_state_for(self._lineout_spec()))
            if self.lineout_mode_var.get():
                self.auto_ranges(
                    redraw=False,
                    preserve_spatial=True,
                    all_panels=self.apply_all_var.get(),
                )
                self.plot()
        except Exception as exc:
            self._show_error("Could not update lineout", exc)

    def _lineout_step(self, cells: int) -> None:
        state = self.viewer.lineout_state_for(self._lineout_spec())
        if state is None:
            return
        try:
            position = state.spec.position + cells * state.step
            self._set_lineout_vars(
                self.viewer.lineout_state_for(
                    LineoutSpec(state.spec.direction, position)
                )
            )
            if self.lineout_mode_var.get():
                self.auto_ranges(
                    redraw=False,
                    preserve_spatial=True,
                    all_panels=self.apply_all_var.get(),
                )
                self.plot()
        except Exception as exc:
            self._show_error("Could not update lineout", exc)

    def _reflection_toggled(self) -> None:
        if self.viewer.lineout_state_for(LineoutSpec()) is None:
            return
        try:
            self.auto_ranges(redraw=False, all_panels=self.apply_all_var.get())
            self.plot()
        except Exception as exc:
            self._show_error("Could not update reflection", exc)

    def _slice_scale_moved(self, value: str) -> None:
        self.slice_position_text.set(f"{float(value):.8g}")
        if hasattr(self, "_slice_job") and self._slice_job is not None:
            self.after_cancel(self._slice_job)
        self._slice_job = self.after(80, self._slice_changed)

    def _slice_entry_set(self, _event=None) -> None:
        try:
            self.slice_position_var.set(float(self.slice_position_text.get()))
            self._slice_changed()
        except Exception as exc:
            self._show_error("Invalid slice position", exc)

    def _slice_step(self, cells: int) -> None:
        state = self.viewer.step_slice(cells)
        self.slice_position_var.set(state.spec.position)
        self.slice_position_text.set(f"{self.slice_position_var.get():.8g}")
        self._slice_changed()

    # -- panels ------------------------------------------------------------------

    @staticmethod
    def _panel_label(selection: FieldSelection) -> str:
        indices = ",".join(str(index) for index in selection.indices)
        return f"{selection.variable} [{indices}]" if indices else selection.variable

    def _sync_panels_from_viewer(self) -> None:
        """Adopt the viewer's panels (it drops ones that do not fit a new dump)."""
        panels = list(self.viewer.panels)
        if self._panels:
            # Keep our settings; the viewer only reports which panels survived.
            panels = [PanelSpec(panel.selection, panel.settings) for panel in panels]
        else:
            # First dump: seed the default panel from the restored preferences.
            first = panels[0]
            panels[0] = PanelSpec(first.selection, self._read_settings(first.settings))
        self._panels = panels
        self._sel = min(self._sel, len(panels) - 1)
        self._refresh_panel_list()
        self._load_panel(self._sel)

    def _refresh_panel_list(self) -> None:
        for child in self.panel_rows_frame.winfo_children():
            child.destroy()
        self.panel_rows_frame.columnconfigure(1, weight=1)
        self._hidden_vars = []
        self.sel_var.set(self._sel)
        for index, panel in enumerate(self._panels):
            hidden = tk.BooleanVar(value=panel.settings.hidden)
            self._hidden_vars.append(hidden)
            ttk.Checkbutton(
                self.panel_rows_frame,
                text="Hide",
                variable=hidden,
                command=lambda i=index: self._hidden_toggled(i),
            ).grid(row=index, column=0, sticky="w")
            ttk.Radiobutton(
                self.panel_rows_frame,
                text=self._panel_label(panel.selection),
                variable=self.sel_var,
                value=index,
                command=lambda i=index: self._select_panel(i),
            ).grid(row=index, column=1, sticky="w", padx=(6, 0))
        self.remove_panel_button.configure(
            state="normal" if len(self._panels) > 1 else "disabled"
        )
        self._install_controls_scroll_tag(self.panel_rows_frame)

    def _hidden_toggled(self, index: int) -> None:
        settings = self._panels[index].settings
        self._panels[index] = replace(
            self._panels[index],
            settings=replace(settings, hidden=self._hidden_vars[index].get()),
        )
        if self.viewer.dataset is not None:
            self.plot()

    def _select_panel(self, index: int) -> None:
        if index == self._sel:
            return
        try:
            self._store_panel()
        except Exception as exc:
            self.sel_var.set(self._sel)
            self._show_error("Could not select panel", exc)
            return
        self._sel = index
        self._load_panel(index)

    def _load_panel(self, index: int) -> None:
        """Show panel ``index``'s variable and settings in the controls."""
        panel = self._panels[index]
        settings = panel.settings
        self.variable_var.set(panel.selection.variable)
        self.indices_var.set(",".join(str(i) for i in panel.selection.indices))
        name = settings.colormap
        reverse = name.endswith("_r")
        self.cmap_var.set(name[:-2] if reverse else name)
        self.cmap_reverse.set(reverse)
        self.log_var.set(settings.logarithmic)
        self.mesh_var.set(settings.show_block_outlines)
        self.equal_aspect_var.set(settings.equal_aspect)
        limits = settings.limits
        for variable, value in (
            (self.xmin_var, limits.x_min),
            (self.xmax_var, limits.x_max),
            (self.ymin_var, limits.y_min),
            (self.ymax_var, limits.y_max),
            (self.vmin_var, limits.value_min),
            (self.vmax_var, limits.value_max),
        ):
            variable.set("" if value is None else f"{value:.8g}")
        self.y_label_var.set(settings.y_label)
        if self.viewer.dataset is not None:
            self.load_variable()
            self._sync_lineout_controls()

    def _read_settings(self, base: PanelSettings) -> PanelSettings:
        """Return ``base`` updated from the selected-panel controls."""
        settings = replace(
            base,
            colormap=colormap_name(self.cmap_var.get(), self.cmap_reverse.get()),
            logarithmic=self.log_var.get(),
            show_block_outlines=self.mesh_var.get(),
            equal_aspect=self.equal_aspect_var.get(),
            limits=AxisLimits(
                optional_float(self.xmin_var.get()),
                optional_float(self.xmax_var.get()),
                optional_float(self.ymin_var.get()),
                optional_float(self.ymax_var.get()),
                optional_float(self.vmin_var.get()),
                optional_float(self.vmax_var.get()),
            ),
            y_label=self.y_label_var.get().strip(),
        )
        if self.viewer.lineout_state_for(LineoutSpec()) is not None:
            settings = replace(
                settings,
                as_lineout=self.lineout_mode_var.get(),
                lineout=self._lineout_spec(),
                reflection=self._reflection(),
            )
        return settings

    def _store_panel(self) -> None:
        """Write the controls into the selected panel (and others if requested)."""
        if not self._panels:
            return
        old = self._panels[self._sel]
        selection = self._field_selection(
            self.variable_var.get(), self.indices_var.get()
        )
        new = self._read_settings(old.settings)
        self._panels[self._sel] = PanelSpec(selection, new)
        if not self.apply_all_var.get():
            return
        changed = {}
        for group in (
            ("colormap",),
            ("logarithmic",),
            ("show_block_outlines",),
            ("equal_aspect",),
            ("as_lineout", "lineout"),
            ("reflection",),
        ):
            if any(getattr(new, name) != getattr(old.settings, name) for name in group):
                changed.update({name: getattr(new, name) for name in group})
        limit_changes = {
            name: getattr(new.limits, name)
            for name in ("x_min", "x_max", "y_min", "y_max", "value_min", "value_max")
            if getattr(new.limits, name) != getattr(old.settings.limits, name)
        }
        for index, panel in enumerate(self._panels):
            if index == self._sel:
                continue
            settings = replace(panel.settings, **changed)
            if limit_changes:
                settings = replace(
                    settings, limits=replace(settings.limits, **limit_changes)
                )
            self._panels[index] = replace(panel, settings=settings)

    def copy_to_all_panels(self) -> None:
        """Copy the selected panel's look to every panel (not its field or labels)."""
        try:
            self._store_panel()
        except Exception as exc:
            self._show_error("Could not copy settings", exc)
            return
        source = self._panels[self._sel].settings
        for index, panel in enumerate(self._panels):
            if index == self._sel:
                continue
            target = panel.settings
            self._panels[index] = replace(
                panel,
                settings=replace(
                    source,
                    hidden=target.hidden,
                    y_label=target.y_label,
                    limits=replace(
                        source.limits,
                        value_min=target.limits.value_min,
                        value_max=target.limits.value_max,
                    ),
                ),
            )
        if self.viewer.dataset is not None:
            self.plot()

    def add_line_panel(self) -> None:
        self._open_panel_dialog(None)

    def edit_line_panel(self, _event=None) -> None:
        if self._panels:
            self._open_panel_dialog(self._sel)

    def _open_panel_dialog(self, panel_index: int | None) -> None:
        """Add a panel or edit an existing panel's variable and selectors."""
        if self.viewer.dataset is None or not self._panels:
            return
        variables = list(self.variable_combo["values"])
        if not variables:
            return
        try:
            self._store_panel()
        except Exception as exc:
            self._show_error("Could not update panel", exc)
            return
        editing = panel_index is not None
        if editing:
            current = self._panels[panel_index].selection
            preferred = current.variable
            initial_indices = ",".join(str(index) for index in current.indices)
        else:
            preferred = next(
                (name for name in variables if name != self.variable_var.get()),
                variables[0],
            )
            initial_indices = ""
        dialog = tk.Toplevel(self)
        dialog.title("Edit panel" if editing else "Add panel")
        dialog.transient(self)
        dialog.resizable(False, False)
        frame = ttk.Frame(dialog, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        variable = tk.StringVar(value=preferred)
        indices = tk.StringVar(value=initial_indices)
        shape_text = tk.StringVar()
        ttk.Label(frame, text="Variable").grid(row=0, column=0, sticky="w")
        combo = ttk.Combobox(
            frame, textvariable=variable, values=variables, state="readonly", width=34
        )
        combo.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=2)
        ttk.Label(frame, text="Selector indices").grid(row=1, column=0, sticky="w")
        ttk.Entry(frame, textvariable=indices, width=20).grid(
            row=1, column=1, sticky="ew", padx=(8, 0), pady=2
        )
        ttk.Label(frame, textvariable=shape_text).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(2, 6)
        )

        def update_shape(_event=None, reset_indices=True) -> None:
            try:
                info = self.session.dataset.variable_info(variable.get())
                leading_shape = info.selectable_shape
                shape_text.set(
                    f"Shape: {info.shape}; selectable axes: {leading_shape or 'none'}"
                )
                if reset_indices:
                    indices.set(",".join("0" for _ in leading_shape))
            except Exception as exc:
                shape_text.set(f"Could not inspect variable: {exc}")

        def accept() -> None:
            try:
                info = self.session.dataset.variable_info(variable.get())
                selector_count = len(info.selectable_shape)
                updated = FieldSelection(
                    variable.get(), parse_indices(indices.get(), selector_count)
                )
                if editing:
                    self._panels[panel_index] = replace(
                        self._panels[panel_index], selection=updated
                    )
                    target = panel_index
                else:
                    template = replace(self._panels[self._sel].settings, hidden=False)
                    self._panels.append(PanelSpec(updated, template))
                    target = len(self._panels) - 1
                self._sel = target
                self._refresh_panel_list()
                self._load_panel(target)
                dialog.destroy()
                self.auto_ranges(redraw=False)
                self.plot()
            except Exception as exc:
                action = "edit" if editing else "add"
                messagebox.showerror(
                    f"Could not {action} panel", str(exc), parent=dialog
                )

        combo.bind("<<ComboboxSelected>>", lambda event: update_shape(event, True))
        buttons = ttk.Frame(frame)
        buttons.grid(row=3, column=0, columnspan=2, sticky="e")
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Button(buttons, text="Save" if editing else "Add", command=accept).pack(
            side=tk.LEFT
        )
        update_shape(reset_indices=not editing)
        dialog.bind("<Return>", lambda _event: accept())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grab_set()
        combo.focus_set()

    def remove_line_panel(self) -> None:
        if len(self._panels) < 2:
            return
        del self._panels[self._sel]
        self._sel = min(self._sel, len(self._panels) - 1)
        self._refresh_panel_list()
        self._load_panel(self._sel)
        if self.viewer.dataset is not None:
            self.plot()

    def _panel_layout_changed(self, _event=None) -> None:
        if self.viewer.dataset is not None:
            self.plot()

    def _log_toggled(self) -> None:
        """Apply log color scaling in 2-D or a log y axis in 1-D."""
        if self.viewer.dataset is not None and self.variable_var.get():
            self.viewer.clear_locked_ranges()
            self.auto_ranges(
                redraw=True,
                preserve_spatial=True,
                all_panels=self.apply_all_var.get(),
            )

    def _colormap_changed(self, _event=None) -> None:
        if not is_valid_colormap(colormap_name(self.cmap_var.get(), False)):
            self.status_var.set(f"Error: unknown colormap '{self.cmap_var.get()}'")
            return
        if self.session.dataset is not None and self.variable_var.get():
            self.plot()

    def _text_rendering_id(self) -> str:
        labels = {label: key for key, label in TEXT_RENDERING_MODES}
        return normalize_text_rendering(labels.get(self.text_rendering_var.get(), ""))

    def _text_rendering_changed(self, _event=None) -> None:
        self._activate_text_rendering()
        if self.session.dataset is not None:
            self._replot_fresh()

    def _activate_text_rendering(self) -> str:
        """Apply the selected mode, reverting the control if it cannot be used."""
        requested = self._text_rendering_id()
        effective, warning = activate_text_rendering(requested)
        if effective != requested:
            self.text_rendering_var.set(dict(TEXT_RENDERING_MODES)[effective])
            self.status_var.set(warning)
            messagebox.showwarning("Text rendering", warning, parent=self)
        return effective

    def _theme_id(self) -> str:
        labels = {label: key for key, label in THEMES}
        return normalize_theme(labels.get(self.theme_var.get(), DEFAULT_THEME))

    def _theme_changed(self, _event=None) -> None:
        self._apply_canvas_theme()
        if self.session.dataset is not None:
            self.plot()

    def _apply_canvas_theme(self) -> None:
        background = theme_background(self._theme_id())
        self.figure.set_facecolor(background)
        self.canvas_widget.configure(background=background)

    def _customize_render(self, artifacts, _request) -> None:
        customize_render(
            self._rshow,
            artifacts,
            self._theme_id(),
            [],
        )

    def _reset_scene_camera(self) -> None:
        self.viewer.reset_camera()
        self._replot_fresh()

    # -- persistent preferences -------------------------------------------------

    def _pref(self, name: str, default):
        return self.prefs.value(f"{SETTINGS_PREFIX}/{name}", default)

    @staticmethod
    def _as_bool(value) -> bool:
        return str(value).lower() == "true"

    def _restore_preferences(self) -> None:
        self.cmap_var.set(restore_colormap_setting(self.prefs, SETTINGS_PREFIX))
        default_theme = (
            DEFAULT_THEME if supports_plot_appearance(self._rshow) else "classic"
        )
        theme = normalize_theme(str(self._pref("theme", default_theme)))
        if theme == "dark" and not supports_plot_appearance(self._rshow):
            theme = "classic"
        self.theme_var.set(dict(THEMES)[theme])
        self.cmap_reverse.set(self._as_bool(self._pref("reverseColormap", False)))
        self.fps_var.set(str(self._pref("fps", 5.0)))
        self.loop_var.set(self._as_bool(self._pref("loop", True)))
        layout = str(self._pref("layout", "auto"))
        self.panel_layout_var.set(dict(PANEL_LAYOUT_CHOICES).get(layout, "Auto"))
        self.font_size_var.set(str(self._pref("fontSize", 14.0)))
        self.font_scale_var.set(str(self._pref("fontScale", 100.0)))
        stored_text = normalize_text_rendering(
            str(self._pref("textRendering", DEFAULT_TEXT_RENDERING))
        )
        self.text_rendering_var.set(dict(TEXT_RENDERING_MODES)[stored_text])
        self.floor_var.set(str(self._pref("logFloor", "1e-30")))
        self.mesh_var.set(self._as_bool(self._pref("blockOutlines", False)))
        self.equal_aspect_var.set(self._as_bool(self._pref("equalAspect", True)))
        self.auto_style_var.set(self._as_bool(self._pref("autoStyle", True)))
        self.fast_render_var.set(self._as_bool(self._pref("fastRender", True)))
        self.figure_title_var.set(self._as_bool(self._pref("figureTitle", False)))
        self.lock_colorscale_var.set(self._as_bool(self._pref("lockValueScale", False)))
        mode = str(self._pref("comparisonMode", "time"))
        self.comparison_mode_var.set(
            dict(COMPARISON_MODE_LABELS).get(mode, COMPARISON_MODE_LABELS[0][1])
        )
        self._apply_canvas_theme()

    def _save_preferences(self) -> None:
        layouts = {label: key for key, label in PANEL_LAYOUT_CHOICES}
        modes = {label: key for key, label in COMPARISON_MODE_LABELS}
        values = {
            "fps": self.fps_var.get(),
            "loop": self.loop_var.get(),
            "colormap": self.cmap_var.get(),
            "reverseColormap": self.cmap_reverse.get(),
            "theme": self._theme_id(),
            "layout": layouts.get(self.panel_layout_var.get(), "auto"),
            "fontSize": self.font_size_var.get(),
            "fontScale": self.font_scale_var.get(),
            "textRendering": self._text_rendering_id(),
            "logFloor": self.floor_var.get().strip(),
            "blockOutlines": self.mesh_var.get(),
            "equalAspect": self.equal_aspect_var.get(),
            "autoStyle": self.auto_style_var.get(),
            "fastRender": self.fast_render_var.get(),
            "figureTitle": self.figure_title_var.get(),
            "lockValueScale": self.lock_colorscale_var.get(),
            "comparisonMode": modes.get(self.comparison_mode_var.get(), "time"),
        }
        for key, value in values.items():
            self.prefs.setValue(f"{SETTINGS_PREFIX}/{key}", value)
        self.prefs.sync()

    def load_variable(self) -> None:
        if self.session.dataset is None or not self.variable_var.get():
            return
        variable = self.session.dataset.variable_info(self.variable_var.get())
        spatial_dimension = self.session.dataset.info.dimension.value
        leading_shape = variable.selectable_shape
        self.shape_var.set(
            f"Shape: {variable.shape}; {spatial_dimension}-D plot; "
            f"selectable axes: {leading_shape or 'none'}"
        )
        count = len(leading_shape)
        try:
            parse_indices(self.indices_var.get(), count)
        except Exception:
            self.indices_var.set(",".join("0" for _ in range(count)))

    def auto_ranges(
        self, redraw=True, preserve_spatial=False, all_panels=False
    ) -> None:
        """Fill in automatic ranges for the selected panel (or every panel)."""
        try:
            self._sync_viewer()
            indices = range(len(self._panels)) if all_panels else (self._sel,)
            for index in indices:
                panel = self._panels[index]
                ranges = self.viewer.suggested_ranges(
                    panel.selection,
                    preserve_spatial_limits=preserve_spatial,
                    panel=index,
                )
                if index == self._sel:
                    self._apply_suggested_ranges(ranges)
                    self._store_panel()
                else:
                    self._panels[index] = replace(
                        panel, settings=replace(panel.settings, limits=ranges.limits)
                    )
            if redraw:
                self.plot()
        except Exception as exc:
            self._show_error("Could not determine ranges", exc)

    def _field_selection(self, variable: str, indices_text: str) -> FieldSelection:
        info = self.session.dataset.variable_info(variable)
        return FieldSelection(
            variable,
            parse_indices(indices_text, len(info.selectable_shape)),
        )

    def _sync_viewer(self) -> None:
        """Store the controls and hand the viewer every panel and global option."""
        layout = {
            "Auto": PanelLayout.AUTO,
            "Left–right": PanelLayout.HORIZONTAL,
            "Top–bottom": PanelLayout.VERTICAL,
        }[self.panel_layout_var.get()]
        self.viewer.set_slice(
            SlicePlane(self.slice_plane_var.get()),
            float(self.slice_position_var.get()),
            self.slice_swap_var.get(),
        )
        if self.viewer.lineout_state_for(LineoutSpec()) is None:
            self.viewer.set_render_mode(
                RenderMode.SCENE_3D
                if self.scene_mode_var.get()
                else RenderMode.SLICE_2D
            )
        self._store_panel()
        style = PlotStyle(
            log_floor=float(self.floor_var.get()),
            auto_scale_style=self.auto_style_var.get(),
            base_font_size=float(self.font_size_var.get()),
            font_scale=float(self.font_scale_var.get()) / 100.0,
            panel_layout=layout,
            appearance=build_plot_appearance(
                self._rshow, self._theme_id(), self._activate_text_rendering()
            ),
            fast_render=self.fast_render_var.get(),
            show_figure_title=self.figure_title_var.get(),
        )
        if style != self._pushed_style:
            self.viewer.set_style(style)
            self._pushed_style = style
        self.viewer.set_panels(self._panels)
        self.viewer.set_value_scale_locked(self.lock_colorscale_var.get())

    def _plot_request_from_controls(self):
        self._sync_viewer()
        return self.viewer.plot_request()

    def _find_series_ranges(self) -> None:
        if self.session.dataset is None:
            return
        self.pause_playback()
        try:
            self._sync_viewer()
            self.config(cursor="watch")

            def report(done, total):
                self.series_ranges_label.configure(
                    text="Scanning the series… {}/{}".format(done, total)
                )
                self.update()
                return True

            found = self.viewer.find_series_ranges(report)
        except Exception as exc:
            self.config(cursor="")
            self.series_ranges_label.configure(text="")
            self._show_error("Find series ranges", exc)
            return
        self.config(cursor="")
        self.lock_colorscale_var.set(True)
        lines = [
            "{}: {:.6g} … {:.6g}".format(
                panel.selection.variable, limits.value_min, limits.value_max
            )
            for panel, limits in zip(self._panels, found)
            if limits.value_min is not None
        ]
        self.series_ranges_label.configure(
            text="Range over {} dumps (locked)\n{}".format(
                len(self.dump_paths) or 1, "\n".join(lines)
            )
        )
        self.auto_ranges(redraw=True, all_panels=True)

    def _lock_toggled(self) -> None:
        if not self.lock_colorscale_var.get():
            self.series_ranges_label.configure(text="")
        self.viewer.set_value_scale_locked(self.lock_colorscale_var.get())
        if self.session.dataset is not None:
            self.auto_ranges(redraw=True, all_panels=True)

    def _view_changed(self, _event=None) -> None:
        if self.viewer.render_mode is RenderMode.SCENE_3D and self.figure.axes:
            axis = self.figure.axes[0]
            if getattr(axis, "name", None) == "3d":
                self.viewer.set_camera(
                    CameraState(
                        float(axis.elev),
                        float(axis.azim),
                        float(getattr(axis, "roll", 0.0)),
                        tuple(float(value) for value in axis.get_xlim3d()),
                        tuple(float(value) for value in axis.get_ylim3d()),
                        tuple(float(value) for value in axis.get_zlim3d()),
                    )
                )
                return
        if self.fast_render_var.get():
            self.renderer.refresh_rasters(self.figure)
            self.canvas.draw_idle()

    def _view_scrolled(self, event) -> None:
        if (
            self.viewer.render_mode is RenderMode.SCENE_3D
            and self.renderer.zoom_3d_axis(event.inaxes, float(event.step))
        ):
            self._view_changed(event)
            self.toolbar.push_current()
            self.canvas.draw_idle()
            return
        self._view_changed(event)

    def _view_touchpad_scrolled(self, event):
        if self.viewer.render_mode is not RenderMode.SCENE_3D:
            return None
        _delta_x, delta_y = self.tk.splitlist(
            self.tk.call("tk::PreciseScrollDeltas", event.delta)
        )
        if not self.figure.axes:
            return None
        axis = self.figure.axes[0]
        if self.renderer.zoom_3d_axis(axis, -float(delta_y) / 10.0):
            self._view_changed(event)
            self.toolbar.push_current()
            self.canvas.draw_idle()
            return "break"
        return None

    def _replot_fresh(self) -> None:
        self.renderer.reset_layout(self.figure)
        self.plot()

    def _apply_suggested_ranges(self, ranges) -> None:
        limits = ranges.limits
        for variable, value in (
            (self.xmin_var, limits.x_min),
            (self.xmax_var, limits.x_max),
            (self.ymin_var, limits.y_min),
            (self.ymax_var, limits.y_max),
            (self.vmin_var, limits.value_min),
            (self.vmax_var, limits.value_max),
        ):
            variable.set("" if value is None else f"{value:.8g}")

    def plot(self) -> None:
        try:
            if self.session.dataset is None:
                return
            self._plot_request_from_controls()
            result = self.viewer.render(
                self.renderer,
                self.figure,
                (self.canvas_widget.winfo_width(), self.canvas_widget.winfo_height()),
            )
            self.toolbar.update()
            self.toolbar.push_current()
            self.canvas.draw_idle()
            kind = (
                "line panel"
                if result.dimension is PlotDimension.ONE_D
                else (
                    "3-D scene"
                    if self.viewer.render_mode is RenderMode.SCENE_3D
                    else (
                        "slice panel"
                        if result.dimension is PlotDimension.THREE_D
                        else "2-D panel"
                    )
                )
            )
            self.info_var.set(brief(result.title, 400))
            self.status_var.set(
                f"{result.panel_count} {kind}{'s' if result.panel_count != 1 else ''}"
            )
        except Exception as exc:
            self._show_error("Could not plot field", exc)

    def save_figure(self) -> None:
        if self.dump_path is None:
            return
        suggested = (
            f"{self.dump_path.stem}_{self.variable_var.get().replace('.', '_')}.pdf"
        )
        filename = filedialog.asksaveasfilename(
            title="Save figure or movie",
            initialfile=suggested,
            defaultextension=".pdf",
            filetypes=(
                ("PDF vector figure", "*.pdf"),
                ("SVG vector figure", "*.svg"),
                ("PNG image", "*.png"),
                ("MP4 movie", "*.mp4"),
                ("Animated GIF", "*.gif"),
                ("All files", "*"),
            ),
        )
        if filename:
            if Path(filename).suffix.lower() in {".mp4", ".gif"}:
                self.export_movie(filename)
                return
            try:
                self.renderer.refresh_rasters(self.figure, dpi=PUBLICATION_SAVE_DPI)
                save_figure_file(self.figure, Path(filename), dpi=PUBLICATION_SAVE_DPI)
                self.status_var.set(f"Saved {filename}")
            except Exception as exc:
                self._show_error("Could not save figure", exc)

    def export_movie(self, filename: str | None = None) -> None:
        """Render all dumps in the selected directory to MP4 or animated GIF."""
        if self.dump_path is None:
            return
        self.pause_playback()
        try:
            fps = self._fps()
            if len(self.dump_paths) < 2:
                raise ValueError("Open a directory containing at least two PHDF dumps")
        except Exception as exc:
            self._show_error("Could not export movie", exc)
            return

        variable_slug = self.variable_var.get().replace(".", "_")
        if filename is None:
            filename = filedialog.asksaveasfilename(
                title="Export all dumps as a movie",
                initialfile=f"{variable_slug}.mp4",
                defaultextension=".mp4",
                filetypes=(("MP4 movie", "*.mp4"), ("Animated GIF", "*.gif")),
            )
        if not filename:
            return

        self.exporting = True
        self._export_cancelled = False
        self._export_dialog = self._open_export_dialog()
        try:
            comparison_paths = self.viewer.comparison_paths_for(self.dump_paths)
            export_movie_file(
                self.dump_paths,
                Path(filename),
                fps,
                self.figure,
                self._plot_request_from_controls(),
                self.renderer,
                on_progress=self._movie_progress,
                comparison_paths=comparison_paths,
                is_cancelled=lambda: self._export_cancelled,
            )
            self.status_var.set(f"Saved movie: {filename}")
            self.plot()
        except ExportCancelled:
            self.status_var.set("Movie export cancelled")
            self.plot()
        except Exception as exc:
            self._show_error("Could not export movie", exc)
        finally:
            self.exporting = False
            self._export_dialog.destroy()

    def _open_export_dialog(self) -> tk.Toplevel:
        dialog = tk.Toplevel(self)
        dialog.title("Exporting movie")
        dialog.transient(self)
        dialog.resizable(False, False)
        frame = ttk.Frame(dialog, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        self._export_label = tk.StringVar(value="Exporting movie…")
        ttk.Label(frame, textvariable=self._export_label, width=48).pack(anchor="w")
        self._export_bar = ttk.Progressbar(frame, maximum=1, length=320)
        self._export_bar.pack(fill=tk.X, pady=6)
        ttk.Button(frame, text="Cancel", command=self._cancel_export).pack(anchor="e")
        dialog.protocol("WM_DELETE_WINDOW", self._cancel_export)
        return dialog

    def _cancel_export(self) -> None:
        self._export_cancelled = True
        self._export_label.set("Cancelling…")

    def _movie_progress(self, frame_number: int, frame_count: int, path: Path) -> None:
        message = f"Exporting frame {frame_number}/{frame_count}: {path.name}"
        self.status_var.set(message)
        if getattr(self, "_export_dialog", None) is not None:
            if not self._export_cancelled:
                self._export_label.set(message)
            self._export_bar.configure(maximum=max(1, frame_count), value=frame_number)
        self.update()

    def _show_error(self, heading: str, exc: Exception) -> None:
        self.status_var.set(f"Error: {brief(exc, 300)}")
        messagebox.showerror(heading, brief(exc, 1500), parent=self)

    def close(self) -> None:
        self.pause_playback()
        self._save_preferences()
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
            self._resize_job = None
        self.viewer.close()
        self.destroy()


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Interactive PHDF plot viewer")
    parser.add_argument("phdf", nargs="?")
    parser.add_argument("comparison_phdf", nargs="?")
    args = parser.parse_args(argv)
    app = PhdfPlotGui(args.phdf, args.comparison_phdf)
    app.mainloop()
    return 0


if __name__ == "__main__":
    main()
