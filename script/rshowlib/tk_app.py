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

"""Interactive PHDF viewer for 2-D Matplotlib plots.

Run with

    python phdf_plot_gui.py
    python phdf_plot_gui.py path/to/dump.phdf

The PHDF reader must be importable as either ``phdf`` or
``parthenon_tools.phdf``. Tkinter is included with most python.org and Conda
Python installations on macOS.
"""

from __future__ import annotations

import sys
import math
from dataclasses import replace
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")

import matplotlib as mpl
import matplotlib.animation as animation
import matplotlib.colors as mcolors
import numpy as np
from cycler import cycler
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .errors import RshowError
from .exporting import (
    export_movie as export_movie_file,
    save_figure as save_figure_file,
)
from .models import (
    AxisLimits,
    FieldSelection,
    PanelLayout,
    PlotDimension,
    PlotRequest,
    PlotStyle,
    SlicePlane,
    SliceSpec,
)
from .phdf_source import dump_time
from .ranges import coordinate_edges, finite_range, parse_indices, suggest_ranges
from .rendering import COLORS, RshowRenderer
from .session import RshowSession


def configure_publication_style() -> None:
    """Apply compact, vector-output-friendly plotting defaults."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "font.size": 14,
            "mathtext.fontset": "stix",
            "axes.labelsize": 14,
            "axes.titlesize": 14,
            "axes.linewidth": 1.0,
            "axes.prop_cycle": cycler(color=COLORS),
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.formatter.use_mathtext": True,
            "axes.formatter.limits": (-3, 4),
        }
    )


def optional_float(text: str) -> float | None:
    text = text.strip()
    return None if text == "" else float(text)


class PhdfPlotGui(tk.Tk):
    def __init__(
        self, initial_file: str | None = None, compare_file: str | None = None
    ) -> None:
        super().__init__()
        self.title("PHDF Plot Viewer")
        self.geometry("1100x920")
        self.minsize(850, 600)

        self.session = RshowSession()
        self.comparison_session = RshowSession()
        self.renderer = RshowRenderer()
        self.dump = None
        self.dump_path: Path | None = None
        self.dump_paths: list[Path] = []
        self.field_data: np.ndarray | None = None
        self.colorbar = None
        self.colorbars = []
        self.main_axes = None
        self.mesh_lines = []
        self.data_lines = []
        self.line_panels: list[dict[str, str]] = []
        self.line_panel_axes = []
        self.figure_title = None
        self._resize_job = None
        self._last_panel_grid_shape = None
        self._play_job = None
        self.playing = False
        self.exporting = False
        self.comparison_paths: list[Path] = []
        self._comparison_times: dict[Path, float | None] = {}
        self._locked_ranges = {}

        self.dump_var = tk.StringVar()
        self.variable_var = tk.StringVar()
        self.indices_var = tk.StringVar(value="0")
        self.shape_var = tk.StringVar(value="No field loaded")
        self.cmap_var = tk.StringVar(value="viridis")
        self.font_size_var = tk.StringVar(value="14")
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
        self.sync_time_var = tk.BooleanVar(value=True)
        self.comparison_label_var = tk.StringVar(value="Run B: (none)")
        self.slice_plane_var = tk.StringVar(value="xy")
        self.slice_swap_var = tk.BooleanVar(value=False)
        self.slice_position_var = tk.DoubleVar(value=0.0)
        self.slice_position_text = tk.StringVar()
        self.slice_axis_label = tk.StringVar(value="Position")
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

        self._build_controls()
        self._build_figure()

        self.protocol("WM_DELETE_WINDOW", self.close)
        if initial_file:
            self.after(50, lambda: self._startup(initial_file, compare_file))

    def _startup(self, initial_file: str, compare_file: str | None) -> None:
        if compare_file:
            self._open_comparison(Path(compare_file), replot=False)
        self.load_dump(Path(initial_file))

    def _build_controls(self) -> None:
        panel = ttk.Frame(self, padding=6)
        panel.pack(side=tk.LEFT, fill=tk.Y)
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

        comparison = ttk.LabelFrame(panel, text="Comparison run (B)", padding=4)
        comparison.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        comparison.columnconfigure((0, 1), weight=1)
        ttk.Button(
            comparison, text="Open second run…", command=self.choose_comparison
        ).grid(row=0, column=0, sticky="ew", padx=(0, 2))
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
        ttk.Checkbutton(
            comparison,
            text="Match B to A by time (else by index)",
            variable=self.sync_time_var,
            command=self._comparison_toggled,
        ).grid(row=3, column=0, columnspan=2, sticky="w")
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
        self._slice_widgets = (
            self.slice_plane_combo,
            self.slice_swap_check,
            self.slice_scale,
            self.slice_previous_button,
            self.slice_position_entry,
            self.slice_next_button,
        )
        row += 1

        line_panels = ttk.LabelFrame(panel, text="Additional panels", padding=4)
        line_panels.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        line_panels.columnconfigure((0, 1, 2), weight=1)
        ttk.Label(line_panels, text="Layout").grid(row=0, column=0, sticky="w")
        panel_layout = ttk.Combobox(
            line_panels,
            textvariable=self.panel_layout_var,
            values=("Auto", "Left–right", "Top–bottom"),
            state="readonly",
            width=15,
        )
        panel_layout.grid(
            row=0, column=1, columnspan=2, sticky="ew", padx=(5, 0), pady=(0, 3)
        )
        panel_layout.bind("<<ComboboxSelected>>", self._panel_layout_changed)
        self.line_panel_list = tk.Listbox(
            line_panels, height=2, exportselection=False, activestyle="dotbox"
        )
        self.line_panel_list.grid(row=1, column=0, columnspan=3, sticky="ew")
        self.line_panel_list.bind("<Double-Button-1>", self.edit_line_panel)
        ttk.Button(line_panels, text="Add…", command=self.add_line_panel).grid(
            row=2, column=0, sticky="ew", padx=(0, 2), pady=(3, 0)
        )
        ttk.Button(line_panels, text="Edit…", command=self.edit_line_panel).grid(
            row=2, column=1, sticky="ew", padx=2, pady=(3, 0)
        )
        ttk.Button(line_panels, text="Remove", command=self.remove_line_panel).grid(
            row=2, column=2, sticky="ew", padx=(2, 0), pady=(3, 0)
        )
        row += 1

        ttk.Separator(panel).grid(row=row, column=0, columnspan=2, sticky="ew", pady=8)
        row += 1
        ttk.Label(panel, text="Color map").grid(row=row, column=0, sticky="w")
        self.cmap_combo = ttk.Combobox(
            panel,
            textvariable=self.cmap_var,
            values=(
                "viridis",
                "plasma",
                "inferno",
                "magma",
                "cividis",
                "RdBu_r",
                "coolwarm",
            ),
            width=16,
        )
        self.cmap_combo.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
        self.cmap_combo.bind("<<ComboboxSelected>>", self._colormap_changed)
        row += 1
        self._entry_row(panel, row, "Base font size", self.font_size_var)
        row += 1
        self._entry_row(panel, row, "Color min", self.vmin_var)
        row += 1
        self._entry_row(panel, row, "Color max", self.vmax_var)
        row += 1
        self._entry_row(panel, row, "Log floor", self.floor_var)
        row += 1

        checks = ttk.Frame(panel)
        checks.grid(row=row, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Checkbutton(
            checks,
            text="Auto-scale plot styling",
            variable=self.auto_style_var,
            command=self._apply_plot_style,
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Log scale",
            variable=self.log_var,
            command=self._log_toggled,
        ).pack(anchor="w")
        ttk.Checkbutton(checks, text="Block outlines", variable=self.mesh_var).pack(
            anchor="w"
        )
        ttk.Checkbutton(
            checks, text="Equal aspect", variable=self.equal_aspect_var
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Lock value scale across dumps",
            variable=self.lock_colorscale_var,
            command=self._lock_toggled,
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Fast rendering (one image per panel)",
            variable=self.fast_render_var,
            command=self.plot,
        ).pack(anchor="w")
        row += 1

        ttk.Separator(panel).grid(row=row, column=0, columnspan=2, sticky="ew", pady=8)
        row += 1
        for label, variable in (
            ("x min", self.xmin_var),
            ("x max", self.xmax_var),
            ("y min", self.ymin_var),
            ("y max", self.ymax_var),
        ):
            self._entry_row(panel, row, label, variable)
            row += 1

        buttons = ttk.Frame(panel)
        buttons.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(10, 2))
        buttons.columnconfigure((0, 1), weight=1)
        ttk.Button(buttons, text="Plot", command=self._replot_fresh).grid(
            row=0, column=0, sticky="ew", padx=(0, 2)
        )
        ttk.Button(buttons, text="Auto ranges", command=self.auto_ranges).grid(
            row=0, column=1, sticky="ew", padx=(2, 0)
        )
        row += 1
        ttk.Button(panel, text="Save figure…", command=self.save_figure).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=2, pady=2
        )
        row += 1
        ttk.Button(panel, text="Export movie…", command=self.export_movie).grid(
            row=row, column=0, columnspan=2, sticky="ew", padx=2, pady=2
        )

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
        # Axes positions are managed explicitly below so changing colorbar tick
        # label widths cannot shift the data axes during playback.
        self.figure = Figure(figsize=(6, 5), dpi=100, constrained_layout=False)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)
        # ``add='+'`` is essential: FigureCanvasTkAgg already owns a Configure
        # binding that resizes the Matplotlib figure with the Tk widget.
        # Replacing that binding leaves a fixed 600x500 figure in a large canvas.
        self.canvas_widget.bind("<Configure>", self._canvas_resized, add="+")
        self.canvas.mpl_connect("button_release_event", self._view_changed)
        self.canvas.mpl_connect("scroll_event", self._view_changed)
        toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=tk.X)
        ttk.Label(right, textvariable=self.status_var, anchor="w").pack(
            fill=tk.X, padx=5
        )

    def _style_metrics(self) -> tuple[float, float]:
        """Return responsive font and line sizes for the current canvas."""
        base_font = float(self.font_size_var.get())
        if base_font <= 0:
            raise ValueError("Base font size must be positive")
        scale = 1.0
        if self.auto_style_var.get():
            width = max(self.canvas_widget.winfo_width(), 1)
            height = max(self.canvas_widget.winfo_height(), 1)
            # 700 x 650 is approximately the plotting area in the default window.
            scale = float(
                np.clip(np.sqrt((width * height) / (700.0 * 650.0)), 0.85, 1.6)
            )
        font_size = base_font * scale
        line_width = 1.1 * scale
        return font_size, line_width

    def _canvas_resized(self, _event=None) -> None:
        """Debounce resize events so styling follows the window smoothly."""
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(120, self._finish_canvas_resize)

    def _finish_canvas_resize(self) -> None:
        self._resize_job = None
        if self.session.dataset is not None and (
            self.auto_style_var.get() or self.panel_layout_var.get() == "Auto"
        ):
            self.plot()

    def _apply_plot_style(self, draw=True) -> None:
        """Scale plot text, ticks, spines, and outlines as one visual system."""
        self._resize_job = None
        if self.main_axes is None or self.main_axes not in self.figure.axes:
            return
        try:
            font_size, line_width = self._style_metrics()
        except (TypeError, ValueError):
            return
        tick_font = max(font_size - 1.0, 1.0)
        major_length = 0.42 * font_size
        minor_length = 0.25 * font_size

        for axes in self.figure.axes:
            axes.tick_params(
                axis="both",
                which="major",
                labelsize=tick_font,
                length=major_length,
                width=line_width,
            )
            axes.tick_params(
                axis="both",
                which="minor",
                length=minor_length,
                width=0.72 * line_width,
            )
            for spine in axes.spines.values():
                spine.set_linewidth(line_width)
            axes.xaxis.label.set_fontsize(font_size)
            axes.yaxis.label.set_fontsize(font_size)
            axes.title.set_fontsize(font_size)

        for colorbar in self.colorbars:
            colorbar.ax.yaxis.label.set_fontsize(font_size)
            colorbar.outline.set_linewidth(line_width)
        if self.figure_title is not None:
            self.figure_title.set_fontsize(font_size)
        for line in self.mesh_lines:
            line.set_linewidth(max(0.45, 0.45 * line_width))
        for line in self.data_lines:
            line.set_linewidth(max(1.4, 1.4 * line_width))

        if draw:
            self.canvas.draw_idle()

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
        if not self.dump_paths:
            return
        try:
            index = self.dump_paths.index(self.dump_path)
        except ValueError:
            index = 0
        index = min(max(index + amount, 0), len(self.dump_paths) - 1)
        self.load_dump(self.dump_paths[index])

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
            self.play_button.configure(text="⏸ Pause")
            self._schedule_next_frame()
        except Exception as exc:
            self._show_error("Could not start playback", exc)

    def pause_playback(self) -> None:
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
        if not self.playing or not self.dump_paths:
            return
        try:
            try:
                index = self.dump_paths.index(self.dump_path)
            except ValueError:
                index = -1
            next_index = index + 1
            if next_index >= len(self.dump_paths):
                if self.loop_var.get():
                    next_index = 0
                else:
                    self.pause_playback()
                    return
            self.load_dump(self.dump_paths[next_index])
            self._schedule_next_frame()
        except Exception as exc:
            self.pause_playback()
            self._show_error("Playback stopped", exc)

    def reload_dump(self) -> None:
        self.pause_playback()
        if self.dump_path:
            self.load_dump(self.dump_path)

    def choose_comparison(self) -> None:
        self.pause_playback()
        filename = filedialog.askopenfilename(
            title="Open comparison PHDF dump (run B)",
            filetypes=(("PHDF dumps", "*.phdf"), ("All files", "*")),
        )
        if filename:
            self._open_comparison(Path(filename), replot=True)

    def _open_comparison(self, path: Path, replot: bool) -> None:
        try:
            info = self.comparison_session.open(path)
            self.comparison_paths = list(info.neighboring_dumps)
            self._comparison_times.clear()
            self.compare_var.set(True)
            self.comparison_label_var.set(f"Run B: {info.path.name}")
            if self.session.dataset is not None:
                self._sync_comparison(initial=info.path)
                if replot:
                    self.auto_ranges(redraw=False)
                    self.plot()
        except Exception as exc:
            self._show_error("Could not open comparison run", exc)

    def clear_comparison(self) -> None:
        self.pause_playback()
        self.comparison_session.close()
        self.comparison_paths = []
        self._comparison_times.clear()
        self.compare_var.set(False)
        self.comparison_label_var.set("Run B: (none)")
        if self.session.dataset is not None:
            self.auto_ranges(redraw=False)
            self.plot()

    def _comparison_active(self) -> bool:
        return self.compare_var.get() and self.comparison_session.dataset is not None

    def _comparison_toggled(self) -> None:
        if self.session.dataset is None:
            return
        try:
            self._locked_ranges.clear()
            self._sync_comparison()
            self.auto_ranges(redraw=False)
            self.plot()
        except Exception as exc:
            self._show_error("Could not update comparison", exc)

    def _comparison_time(self, path: Path) -> float | None:
        if path not in self._comparison_times:
            self._comparison_times[path] = dump_time(path)
        return self._comparison_times[path]

    def _comparison_path_for(self, primary_path: Path, primary_time=None) -> Path:
        if not self.comparison_paths:
            raise ValueError("No comparison dump series is open")
        if self.sync_time_var.get():
            target_time = (
                dump_time(primary_path) if primary_time is None else primary_time
            )
            timed = [
                (path, self._comparison_time(path)) for path in self.comparison_paths
            ]
            timed = [(path, time) for path, time in timed if time is not None]
            if target_time is not None and timed:
                return min(timed, key=lambda item: abs(item[1] - target_time))[0]
        try:
            index = self.dump_paths.index(primary_path)
        except ValueError:
            index = 0
        return self.comparison_paths[min(index, len(self.comparison_paths) - 1)]

    def _sync_comparison(self, initial: Path | None = None) -> None:
        if not self.compare_var.get() or not self.comparison_paths:
            return
        target = initial or self._comparison_path_for(
            self.dump_path, self.session.dump_info.time
        )
        candidates = [target] + [
            path for path in self.comparison_paths if path != target
        ]
        problems = []
        for candidate in candidates:
            try:
                info = self.comparison_session.open(candidate)
                if info.dimension is not self.session.dump_info.dimension:
                    raise ValueError("run B has a different dimensionality")
                self.comparison_label_var.set(f"Run B: {info.path.name}")
                return
            except Exception as exc:
                problems.append(f"{candidate.name}: {exc}")
        raise ValueError("No readable comparison dump: " + "; ".join(problems))

    def load_dump(self, path: Path) -> None:
        try:
            path = Path(path).expanduser().resolve()
            self.status_var.set(f"Loading {path.name}…")
            self.update_idletasks()
            info = self.session.open(path)
            self.dump = self.session.dataset
            self.dump_path = info.path
            self.dump_paths = list(info.neighboring_dumps)
            self.dump_combo["values"] = [p.name for p in self.dump_paths]
            self.dump_var.set(path.name)
            variables = [variable.name for variable in info.variables]
            self.variable_combo["values"] = variables
            old_variable = self.variable_var.get()
            self.variable_var.set(
                old_variable
                if old_variable in variables
                else (variables[0] if variables else "")
            )
            self.field_data = None
            self.load_variable()
            self._update_slice_range(reset=not self._slice_initialized)
            if self.compare_var.get() and self.comparison_paths:
                self._sync_comparison()
            self.auto_ranges(redraw=False)
            self.plot()
        except Exception as exc:
            self._show_error("Could not load dump", exc)

    def _variable_selected(self, _event=None) -> None:
        self.load_variable()
        self.auto_ranges(redraw=False)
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
            self.slice_axis_label.set("Position")
            self.slice_position_text.set("")
            self._slice_initialized = False
            return
        self._set_slice_controls_enabled(True)
        plane = SlicePlane(self.slice_plane_var.get())
        low, high, self._slice_step_size = dataset.slice_bounds(plane)
        self.slice_scale.configure(from_=low, to=high)
        position = float(self.slice_position_var.get())
        if reset or not low <= position <= high:
            position = 0.5 * (low + high)
        self._slice_initialized = True
        self.slice_position_var.set(position)
        normal = {"xy": "z", "xz": "y", "yz": "x"}[plane.value]
        self.slice_axis_label.set(f"{normal} =")
        self.slice_position_text.set(f"{position:.8g}")

    def _slice_plane_changed(self, _event=None) -> None:
        self._update_slice_range(reset=True)
        self._slice_changed()

    def _slice_changed(self) -> None:
        self._slice_job = None
        if self.session.dataset is None:
            return
        try:
            self._locked_ranges.clear()
            self.auto_ranges(redraw=False)
            self.plot()
        except Exception as exc:
            self._show_error("Could not update slice", exc)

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
        low = float(self.slice_scale.cget("from"))
        high = float(self.slice_scale.cget("to"))
        position = float(self.slice_position_var.get()) + cells * self._slice_step_size
        self.slice_position_var.set(min(max(position, low), high))
        self.slice_position_text.set(f"{self.slice_position_var.get():.8g}")
        self._slice_changed()

    def add_line_panel(self) -> None:
        self._open_panel_dialog(None)

    def edit_line_panel(self, _event=None) -> None:
        selection = self.line_panel_list.curselection()
        if not selection:
            return
        self._open_panel_dialog(selection[0])

    def _open_panel_dialog(self, panel_index: int | None) -> None:
        """Add a panel or edit an existing panel's variable and selectors."""
        if self.dump is None:
            return

        variables = list(self.variable_combo["values"])
        if not variables:
            return
        editing = panel_index is not None
        if editing:
            current = self.line_panels[panel_index]
            preferred = current["variable"]
            initial_indices = current["indices"]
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
                parse_indices(indices.get(), selector_count)
                updated = {
                    "variable": variable.get(),
                    "indices": indices.get().strip(),
                }
                if editing:
                    self.line_panels[panel_index] = updated
                else:
                    self.line_panels.append(updated)
                self._refresh_line_panel_list()
                dialog.destroy()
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
        selection = self.line_panel_list.curselection()
        if not selection:
            return
        del self.line_panels[selection[0]]
        self._refresh_line_panel_list()
        if self.dump is not None:
            self.plot()

    def _refresh_line_panel_list(self) -> None:
        self.line_panel_list.delete(0, tk.END)
        for panel in self.line_panels:
            suffix = f" [{panel['indices']}]" if panel["indices"] else ""
            self.line_panel_list.insert(tk.END, f"{panel['variable']}{suffix}")

    def _panel_layout_changed(self, _event=None) -> None:
        if self.dump is not None:
            self.plot()

    def _panel_grid_shape(self, panel_count: int) -> tuple[int, int]:
        """Choose rows and columns from the explicit or automatic layout setting."""
        if panel_count <= 1:
            return 1, 1
        layout = self.panel_layout_var.get()
        if layout == "Left–right":
            return 1, panel_count
        if layout == "Top–bottom":
            return panel_count, 1

        width = max(self.canvas_widget.winfo_width(), 1)
        height = max(self.canvas_widget.winfo_height(), 1)
        aspect = width / height
        if panel_count == 2:
            return (1, 2) if aspect >= 1.0 else (2, 1)
        columns = max(1, min(panel_count, math.ceil(math.sqrt(panel_count * aspect))))
        rows = math.ceil(panel_count / columns)
        return rows, columns

    def _log_toggled(self) -> None:
        """Apply log color scaling in 2-D or a log y axis in 1-D."""
        if self.dump is not None and self.variable_var.get():
            self._locked_ranges.clear()
            self.auto_ranges(redraw=True)

    def _colormap_changed(self, _event=None) -> None:
        if self.session.dataset is not None and self.variable_var.get():
            self.plot()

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

    def _plot_dimension(self) -> int:
        """Infer whether the current mesh should be plotted as 1-D or 2-D."""
        if self.session.dataset is None:
            return 2
        return self.session.dataset.info.dimension.value

    def _selected_blocks(self) -> list[np.ndarray]:
        request = self._plot_request_from_controls()
        return list(self.session.dataset.select_blocks(request.primary))

    def _blocks_from_field_data(
        self, field_data: np.ndarray, indices_text: str
    ) -> list[np.ndarray]:
        """Select component/slice indices and return one spatial array per block."""
        spatial_dimension = self._plot_dimension()
        selector_count = field_data.ndim - 1 - spatial_dimension
        indices = parse_indices(indices_text, selector_count)
        spatial_slices = (slice(None),) * spatial_dimension
        blocks = []
        for block in range(field_data.shape[0]):
            array = np.asarray(field_data[(block,) + indices + spatial_slices])
            if array.ndim != spatial_dimension:
                raise ValueError(
                    f"Selected data is not {spatial_dimension}-D; resulting shape is "
                    f"{array.shape}"
                )
            blocks.append(array)
        return blocks

    def _finite_range(
        self, blocks: list[np.ndarray], positive=False
    ) -> tuple[float, float]:
        values = np.concatenate([np.asarray(a).ravel() for a in blocks])
        values = values[np.isfinite(values)]
        if positive:
            floor = float(self.floor_var.get())
            values = values[values > max(floor, 0.0)]
        if values.size == 0:
            qualifier = "positive " if positive else "finite "
            raise ValueError(f"The selected field contains no {qualifier}values")
        lo, hi = float(values.min()), float(values.max())
        if lo == hi:
            if positive:
                lo, hi = lo / 1.1, hi * 1.1
            else:
                # Give a constant linear field a visible, nonzero color span.
                # The absolute floor is useful for fields that are identically
                # zero or very close to it.
                delta = max(abs(lo) * 1.0e-6, 1.0e-6)
                lo, hi = lo - delta, hi + delta
        return lo, hi

    def auto_ranges(self, redraw=True) -> None:
        try:
            selection = self._field_selection(
                self.variable_var.get(), self.indices_var.get()
            )
            comparison = (
                (self.comparison_session.dataset,) if self._comparison_active() else ()
            )
            ranges = suggest_ranges(
                self.session.dataset,
                selection,
                self.log_var.get(),
                float(self.floor_var.get()),
                comparison,
            )
            if self.lock_colorscale_var.get():
                key = (selection, self.log_var.get())
                locked = self._locked_ranges.setdefault(
                    key, (ranges.limits.value_min, ranges.limits.value_max)
                )
                ranges = replace(
                    ranges,
                    limits=replace(
                        ranges.limits, value_min=locked[0], value_max=locked[1]
                    ),
                )
            self._apply_suggested_ranges(ranges)
            if redraw:
                self.plot()
        except Exception as exc:
            self._show_error("Could not determine ranges", exc)

    def _field_selection(self, variable: str, indices_text: str) -> FieldSelection:
        info = self.session.dataset.variable_info(variable)
        slice_spec = None
        if self.session.dataset.info.dimension is PlotDimension.THREE_D:
            slice_spec = SliceSpec(
                SlicePlane(self.slice_plane_var.get()),
                float(self.slice_position_var.get()),
                self.slice_swap_var.get(),
            )
        return FieldSelection(
            variable,
            parse_indices(indices_text, len(info.selectable_shape)),
            slice_spec,
        )

    def _plot_request_from_controls(self) -> PlotRequest:
        layout = {
            "Auto": PanelLayout.AUTO,
            "Left–right": PanelLayout.HORIZONTAL,
            "Top–bottom": PanelLayout.VERTICAL,
        }[self.panel_layout_var.get()]
        primary = self._field_selection(self.variable_var.get(), self.indices_var.get())
        additional = tuple(
            self._field_selection(panel["variable"], panel["indices"])
            for panel in self.line_panels
        )
        value_ranges = []
        if self.lock_colorscale_var.get():
            datasets = [self.session.dataset]
            if self._comparison_active():
                datasets.append(self.comparison_session.dataset)
            for selection in (primary, *additional):
                key = (selection, self.log_var.get())
                if key not in self._locked_ranges:
                    blocks = tuple(
                        block
                        for dataset in datasets
                        for block in dataset.select_blocks(selection)
                    )
                    self._locked_ranges[key] = finite_range(
                        blocks,
                        self.log_var.get(),
                        float(self.floor_var.get()),
                    )
                low, high = self._locked_ranges[key]
                value_ranges.append((selection, low, high))
        return PlotRequest(
            primary=primary,
            additional_panels=additional,
            limits=AxisLimits(
                optional_float(self.xmin_var.get()),
                optional_float(self.xmax_var.get()),
                optional_float(self.ymin_var.get()),
                optional_float(self.ymax_var.get()),
                optional_float(self.vmin_var.get()),
                optional_float(self.vmax_var.get()),
            ),
            style=PlotStyle(
                colormap=self.cmap_var.get(),
                logarithmic=self.log_var.get(),
                log_floor=float(self.floor_var.get()),
                show_block_outlines=self.mesh_var.get(),
                equal_aspect=self.equal_aspect_var.get(),
                auto_scale_style=self.auto_style_var.get(),
                base_font_size=float(self.font_size_var.get()),
                panel_layout=layout,
                fast_render=self.fast_render_var.get(),
            ),
            value_ranges=tuple(value_ranges),
        )

    def _lock_toggled(self) -> None:
        self._locked_ranges.clear()
        if self.session.dataset is not None:
            self.auto_ranges(redraw=True)

    def _view_changed(self, _event=None) -> None:
        if self.fast_render_var.get():
            self.renderer.refresh_rasters(self.figure)
            self.canvas.draw_idle()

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

    def _line_y_limits(
        self, blocks: list[np.ndarray], positive: bool
    ) -> tuple[float, float]:
        lo, hi = self._finite_range(blocks, positive=positive)
        if positive:
            padding_factor = (hi / lo) ** 0.03
            return lo / padding_factor, hi * padding_factor
        padding = 0.03 * (hi - lo)
        return lo - padding, hi + padding

    def _panel_specs(self, main_blocks: list[np.ndarray]) -> list[dict]:
        """Load the primary and additional variables for the current dump."""
        specs = [
            {
                "variable": self.variable_var.get(),
                "indices": self.indices_var.get(),
                "blocks": main_blocks,
                "primary": True,
            }
        ]
        available = set(self.variable_combo["values"])
        for panel in self.line_panels:
            variable = panel["variable"]
            if variable not in available:
                raise ValueError(
                    f"Additional panel variable '{variable}' is absent from "
                    f"{self.dump_path.name}"
                )
            field_data = np.asarray(self.dump.Get(variable, flatten=False))
            specs.append(
                {
                    "variable": variable,
                    "indices": panel["indices"],
                    "blocks": self._blocks_from_field_data(
                        field_data, panel["indices"]
                    ),
                    "primary": False,
                }
            )
        return specs

    def _plot_1d_panels(
        self,
        main_blocks: list[np.ndarray],
        positive: bool,
        line_width: float,
        title: str,
    ) -> None:
        """Draw the primary field and all requested extra fields as stacked panels."""
        specs = self._panel_specs(main_blocks)

        rows, columns = self._panel_grid_shape(len(specs))
        self._last_panel_grid_shape = (rows, columns)
        grid = self.figure.add_gridspec(
            rows,
            columns,
            left=0.11,
            right=0.96,
            bottom=0.08,
            top=0.91,
            hspace=0.14,
            wspace=0.28,
        )
        axes = []
        self.data_lines = []
        self.mesh_lines = []
        self.colorbar = None
        self.colorbars = []
        for panel_index, spec in enumerate(specs):
            row, column = divmod(panel_index, columns)
            axes_object = self.figure.add_subplot(
                grid[row, column], sharex=axes[0] if axes else None
            )
            axes.append(axes_object)
            panel_blocks = spec["blocks"]
            for block, data in enumerate(panel_blocks):
                x = np.asarray(self.dump.x[block, :])
                if data.shape != x.shape:
                    raise ValueError(
                        f"{spec['variable']}, block {block}: data shape {data.shape} "
                        f"does not match x-coordinate shape {x.shape}"
                    )
                (data_line,) = axes_object.plot(
                    x,
                    data,
                    color=COLORS[0],
                    linewidth=max(1.4, 1.4 * line_width),
                )
                self.data_lines.append(data_line)
                if self.mesh_var.get():
                    xedges = coordinate_edges(x)
                    for edge in (xedges[0], xedges[-1]):
                        mesh_line = axes_object.axvline(
                            edge,
                            color="black",
                            linewidth=max(0.45, 0.45 * line_width),
                        )
                        self.mesh_lines.append(mesh_line)

            axes_object.set_ylabel(spec["variable"])
            axes_object.set_yscale("log" if positive else "linear")
            if spec["primary"]:
                ymin = optional_float(self.ymin_var.get())
                ymax = optional_float(self.ymax_var.get())
                auto_ymin, auto_ymax = self._line_y_limits(panel_blocks, positive)
                ymin = auto_ymin if ymin is None else ymin
                ymax = auto_ymax if ymax is None else ymax
            else:
                ymin, ymax = self._line_y_limits(panel_blocks, positive)
            if positive and ymin <= 0:
                raise ValueError(
                    f"Log y scaling requires a positive y minimum for {spec['variable']}"
                )
            axes_object.set_ylim(ymin, ymax)
            if row < rows - 1:
                axes_object.tick_params(labelbottom=False)

        self.line_panel_axes = axes
        self.main_axes = axes[0]
        xmin = optional_float(self.xmin_var.get())
        xmax = optional_float(self.xmax_var.get())
        if xmin is not None or xmax is not None:
            axes[0].set_xlim(left=xmin, right=xmax)
        for panel_index, axes_object in enumerate(axes):
            row, _ = divmod(panel_index, columns)
            if row == rows - 1:
                axes_object.set_xlabel("x")
        self.figure_title = self.figure.suptitle(title, y=0.985)
        self._apply_plot_style(draw=False)
        self.canvas.draw_idle()
        self.status_var.set(
            f"{len(specs)} line panel{'s' if len(specs) != 1 else ''}  |  "
            f"{self.dump_path.name}"
        )

    def _color_norm(
        self,
        blocks: list[np.ndarray],
        positive: bool,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> tuple[mcolors.Normalize, float, float]:
        auto_lo, auto_hi = self._finite_range(blocks, positive=positive)
        vmin = auto_lo if vmin is None else vmin
        vmax = auto_hi if vmax is None else vmax
        if positive:
            vmin = max(vmin, float(self.floor_var.get()))
            if vmin <= 0:
                raise ValueError("Log color scaling requires a positive color minimum")
        if vmin == vmax:
            # Equal explicit limits (or values rounded equal in the GUI) are
            # harmless: expand them here so Normalize never sees a zero-width
            # interval. Keep logarithmic limits strictly positive.
            if positive:
                vmin, vmax = vmin / 1.1, vmax * 1.1
            else:
                delta = max(abs(vmin) * 1.0e-6, 1.0e-6)
                vmin, vmax = vmin - delta, vmax + delta
        elif vmin > vmax:
            raise ValueError("Color min must be smaller than color max")
        norm = (
            mcolors.LogNorm(vmin=vmin, vmax=vmax)
            if positive
            else mcolors.Normalize(vmin=vmin, vmax=vmax)
        )
        return norm, vmin, vmax

    def _plot_2d_panels(
        self,
        main_blocks: list[np.ndarray],
        positive: bool,
        line_width: float,
        title: str,
    ) -> None:
        """Draw primary and additional 2-D fields with independent colorbars."""
        specs = self._panel_specs(main_blocks)
        rows, columns = self._panel_grid_shape(len(specs))
        self._last_panel_grid_shape = (rows, columns)
        grid = self.figure.add_gridspec(
            rows,
            columns,
            left=0.09,
            # Leave a fixed outer gutter for the last colorbar's tick labels
            # and rotated variable label. AxesDivider keeps this stable even
            # when scientific-notation widths change between frames.
            right=0.87,
            bottom=0.07,
            top=0.91,
            hspace=0.16,
            wspace=0.40,
        )
        axes = []
        self.mesh_lines = []
        self.data_lines = []
        self.colorbars = []
        for panel_index, spec in enumerate(specs):
            row, column = divmod(panel_index, columns)
            axes_object = self.figure.add_subplot(
                grid[row, column],
                sharex=axes[0] if axes else None,
                sharey=axes[0] if axes else None,
            )
            axes.append(axes_object)
            panel_blocks = spec["blocks"]
            requested_vmin = (
                optional_float(self.vmin_var.get()) if spec["primary"] else None
            )
            requested_vmax = (
                optional_float(self.vmax_var.get()) if spec["primary"] else None
            )
            norm, _, _ = self._color_norm(
                panel_blocks, positive, requested_vmin, requested_vmax
            )
            pcol = None
            for block, data in enumerate(panel_blocks):
                xedges = coordinate_edges(self.dump.x[block, :])
                yedges = coordinate_edges(self.dump.y[block, :])
                expected_shape = (len(yedges) - 1, len(xedges) - 1)
                if data.shape != expected_shape:
                    raise ValueError(
                        f"{spec['variable']}, block {block}: data shape {data.shape} "
                        f"does not match coordinate shape {expected_shape}"
                    )
                pcol = axes_object.pcolormesh(
                    xedges,
                    yedges,
                    data,
                    norm=norm,
                    cmap=self.cmap_var.get(),
                    shading="flat",
                    rasterized=True,
                )
                if self.mesh_var.get():
                    (mesh_line,) = axes_object.plot(
                        [xedges[0], xedges[-1], xedges[-1], xedges[0], xedges[0]],
                        [yedges[0], yedges[0], yedges[-1], yedges[-1], yedges[0]],
                        color="black",
                        linewidth=max(0.45, 0.45 * line_width),
                    )
                    self.mesh_lines.append(mesh_line)

            assert pcol is not None
            divider = make_axes_locatable(axes_object)
            colorbar_axes = divider.append_axes("right", size="4%", pad="3%")
            colorbar = self.figure.colorbar(pcol, cax=colorbar_axes)
            colorbar.set_label(spec["variable"])
            self.colorbars.append(colorbar)
            if column == 0:
                axes_object.set_ylabel("y")
            else:
                axes_object.tick_params(labelleft=False)
            axes_object.set_aspect("equal" if self.equal_aspect_var.get() else "auto")
            if row < rows - 1:
                axes_object.tick_params(labelbottom=False)

        self.colorbar = self.colorbars[0]
        self.line_panel_axes = axes
        self.main_axes = axes[0]
        xmin = optional_float(self.xmin_var.get())
        xmax = optional_float(self.xmax_var.get())
        ymin = optional_float(self.ymin_var.get())
        ymax = optional_float(self.ymax_var.get())
        if xmin is not None or xmax is not None:
            axes[0].set_xlim(left=xmin, right=xmax)
        if ymin is not None or ymax is not None:
            axes[0].set_ylim(bottom=ymin, top=ymax)
        for panel_index, axes_object in enumerate(axes):
            row, _ = divmod(panel_index, columns)
            if row == rows - 1:
                axes_object.set_xlabel("x")
        self.figure_title = self.figure.suptitle(title, y=0.985)
        self._apply_plot_style(draw=False)
        self.canvas.draw_idle()
        self.status_var.set(
            f"{len(specs)} 2-D panel{'s' if len(specs) != 1 else ''}  |  "
            f"{self.dump_path.name}"
        )

    def plot(self) -> None:
        try:
            if self.session.dataset is None:
                return
            result = self.renderer.render(
                self.figure,
                self.session.dataset,
                self._plot_request_from_controls(),
                (self.canvas_widget.winfo_width(), self.canvas_widget.winfo_height()),
                comparison_dataset=(
                    self.comparison_session.dataset
                    if self._comparison_active()
                    else None
                ),
            )
            self.canvas.draw_idle()
            kind = (
                "line panel"
                if result.dimension is PlotDimension.ONE_D
                else (
                    "slice panel"
                    if result.dimension is PlotDimension.THREE_D
                    else "2-D panel"
                )
            )
            self.status_var.set(
                f"{result.panel_count} {kind}{'s' if result.panel_count != 1 else ''}  |  {self.dump_path.name}"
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
                self.renderer.refresh_rasters(
                    self.figure, dpi=float(mpl.rcParams["savefig.dpi"])
                )
                save_figure_file(self.figure, Path(filename))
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
        try:
            comparison_paths = None
            if self._comparison_active():
                comparison_paths = tuple(
                    self._comparison_path_for(path) for path in self.dump_paths
                )
            export_movie_file(
                self.dump_paths,
                Path(filename),
                fps,
                self.figure,
                self._plot_request_from_controls(),
                self.renderer,
                on_progress=self._movie_progress,
                comparison_paths=comparison_paths,
            )
            self.status_var.set(f"Saved movie: {filename}")
            self.plot()
        except Exception as exc:
            self._show_error("Could not export movie", exc)
        finally:
            self.exporting = False

    def _movie_progress(self, frame_number: int, frame_count: int, path: Path) -> None:
        self.status_var.set(
            f"Exporting frame {frame_number}/{frame_count}: {path.name}"
        )
        self.update_idletasks()

    def _show_error(self, heading: str, exc: Exception) -> None:
        self.status_var.set(f"Error: {exc}")
        messagebox.showerror(heading, str(exc), parent=self)

    def close(self) -> None:
        self.pause_playback()
        self.session.close()
        self.comparison_session.close()
        self.destroy()


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Interactive PHDF plot viewer")
    parser.add_argument("phdf", nargs="?")
    parser.add_argument("comparison_phdf", nargs="?")
    args = parser.parse_args(argv)
    configure_publication_style()
    app = PhdfPlotGui(args.phdf, args.comparison_phdf)
    app.mainloop()
    return 0


if __name__ == "__main__":
    main()
