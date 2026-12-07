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

import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .exporting import (
    export_movie as export_movie_file,
    save_figure as save_figure_file,
)
from .models import (
    AxisLimits,
    CameraState,
    ComparisonMode,
    FieldSelection,
    PanelLayout,
    PlotDimension,
    PlotStyle,
    RenderMode,
    ResultTransition,
    SlicePlane,
    publication_appearance,
)
from .ranges import parse_indices
from .rendering import RshowRenderer
from .viewer import RshowViewer

PUBLICATION_SAVE_DPI = 600.0

CMAP_LIST = [
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "RdBu",
    "coolwarm",
]

try:
    import cmasher as cmr

    CMAP_LIST.extend(f"cmr.{c}" for c in cmr.get_cmap_list() if "_r" not in c)
except ImportError:
    pass


def optional_float(text: str) -> float | None:
    text = text.strip()
    return None if text == "" else float(text)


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

        self.viewer = RshowViewer()
        self.session = self.viewer.session
        self.renderer = RshowRenderer()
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
        self.cmap_var = tk.StringVar(value="viridis")
        self.cmap_reverse = tk.BooleanVar(value=False)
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

        self._build_controls()
        self._build_figure()
        self._install_controls_scroll_tag(self)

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

        slicing = ttk.LabelFrame(panel, text="3-D slices", padding=4)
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
            values=CMAP_LIST,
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
            command=self._replot_fresh,
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Log scale",
            variable=self.log_var,
            command=self._log_toggled,
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Reverse color map",
            variable=self.cmap_reverse,
            command=self._colormap_changed,
        ).pack(anchor="w")
        ttk.Checkbutton(
            checks,
            text="Block outlines",
            variable=self.mesh_var,
            command=self.plot,
        ).pack(anchor="w")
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
        ttk.Label(right, textvariable=self.status_var, anchor="w").pack(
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
        if not self.playing or self.viewer.dump_info is None:
            return
        try:
            path = self.viewer.next_path(loop=self.loop_var.get())
            if path is None:
                self.pause_playback()
                return
            info = self.viewer.open(path)
            self._display_open_dump(info)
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

    def _open_comparison(self, path: Path, replot: bool) -> None:
        try:
            self.viewer.set_comparison_mode(
                ComparisonMode.TIME
                if self.sync_time_var.get()
                else ComparisonMode.INDEX
            )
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

    def _comparison_toggled(self) -> None:
        if self.session.dataset is None:
            return
        try:
            self.viewer.set_comparison_mode(
                ComparisonMode.TIME
                if self.sync_time_var.get()
                else ComparisonMode.INDEX
            )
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
            self.update_idletasks()
            info = self.viewer.open(path)
            self._display_open_dump(info)
        except Exception as exc:
            self._show_error("Could not load dump", exc)

    def _display_open_dump(self, info) -> None:
        self.dump_path = info.path
        self.dump_paths = list(info.neighboring_dumps)
        self.dump_combo["values"] = [path.name for path in self.dump_paths]
        self.dump_var.set(info.path.name)
        variables = [variable.name for variable in info.variables]
        self.variable_combo["values"] = variables
        primary = self.viewer.primary_selection
        self.variable_var.set(primary.variable)
        self.indices_var.set(",".join(str(index) for index in primary.indices))
        self._refresh_line_panel_list()
        self._refresh_scene_slice_list()
        self.load_variable()
        same_series = self.viewer.last_result_transition is ResultTransition.SAME_SERIES
        self._update_slice_range(reset=not same_series or not self._slice_initialized)
        if self.viewer.comparison_info is not None:
            self.comparison_label_var.set(
                f"Run B: {self.viewer.comparison_info.path.name}"
            )
        self.auto_ranges(redraw=False, preserve_spatial=same_series)
        self.plot()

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
            self.scene_mode_var.set(False)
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

    def _scene_slice_add(self) -> None:
        state = self.viewer.set_slice(
            SlicePlane(self.slice_plane_var.get()),
            float(self.slice_position_var.get()),
            self.slice_swap_var.get(),
        )
        self.viewer.add_scene_slice(state.spec)
        self._refresh_scene_slice_list(len(self.viewer.scene_slices) - 1)
        self.auto_ranges(redraw=True)

    def _scene_slice_update(self) -> None:
        selected = self.scene_slice_list.curselection()
        if not selected:
            return
        state = self.viewer.set_slice(
            SlicePlane(self.slice_plane_var.get()),
            float(self.slice_position_var.get()),
            self.slice_swap_var.get(),
        )
        self.viewer.update_scene_slice(selected[0], state.spec)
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

    def add_line_panel(self) -> None:
        self._open_panel_dialog(None)

    def edit_line_panel(self, _event=None) -> None:
        selection = self.line_panel_list.curselection()
        if not selection:
            return
        self._open_panel_dialog(selection[0])

    def _open_panel_dialog(self, panel_index: int | None) -> None:
        """Add a panel or edit an existing panel's variable and selectors."""
        if self.viewer.dataset is None:
            return

        variables = list(self.variable_combo["values"])
        if not variables:
            return
        editing = panel_index is not None
        panels = list(self.viewer.additional_panels)
        if editing:
            current = panels[panel_index]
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
                    panels[panel_index] = updated
                else:
                    panels.append(updated)
                self.viewer.set_additional_panels(panels)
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
        panels = list(self.viewer.additional_panels)
        del panels[selection[0]]
        self.viewer.set_additional_panels(panels)
        self._refresh_line_panel_list()
        if self.viewer.dataset is not None:
            self.plot()

    def _refresh_line_panel_list(self) -> None:
        self.line_panel_list.delete(0, tk.END)
        for panel in self.viewer.additional_panels:
            indices = ",".join(str(index) for index in panel.indices)
            suffix = f" [{indices}]" if indices else ""
            self.line_panel_list.insert(tk.END, f"{panel.variable}{suffix}")

    def _panel_layout_changed(self, _event=None) -> None:
        if self.viewer.dataset is not None:
            self.plot()

    def _log_toggled(self) -> None:
        """Apply log color scaling in 2-D or a log y axis in 1-D."""
        if self.viewer.dataset is not None and self.variable_var.get():
            self.viewer.clear_locked_ranges()
            self.auto_ranges(redraw=True, preserve_spatial=True)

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

    def auto_ranges(self, redraw=True, preserve_spatial=False) -> None:
        try:
            request = self._plot_request_from_controls()
            ranges = self.viewer.suggested_ranges(
                request.primary, preserve_spatial_limits=preserve_spatial
            )
            self._apply_suggested_ranges(ranges)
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

    def _plot_request_from_controls(self):
        layout = {
            "Auto": PanelLayout.AUTO,
            "Left–right": PanelLayout.HORIZONTAL,
            "Top–bottom": PanelLayout.VERTICAL,
        }[self.panel_layout_var.get()]
        primary = self._field_selection(self.variable_var.get(), self.indices_var.get())
        self.viewer.set_slice(
            SlicePlane(self.slice_plane_var.get()),
            float(self.slice_position_var.get()),
            self.slice_swap_var.get(),
        )
        self.viewer.set_render_mode(
            RenderMode.SCENE_3D if self.scene_mode_var.get() else RenderMode.SLICE_2D
        )
        self.viewer.configure(
            primary=primary,
            limits=AxisLimits(
                optional_float(self.xmin_var.get()),
                optional_float(self.xmax_var.get()),
                optional_float(self.ymin_var.get()),
                optional_float(self.ymax_var.get()),
                optional_float(self.vmin_var.get()),
                optional_float(self.vmax_var.get()),
            ),
            style=PlotStyle(
                colormap=(
                    self.cmap_var.get() + "_r"
                    if self.cmap_reverse.get()
                    else self.cmap_var.get()
                ),
                logarithmic=self.log_var.get(),
                log_floor=float(self.floor_var.get()),
                show_block_outlines=self.mesh_var.get(),
                equal_aspect=self.equal_aspect_var.get(),
                auto_scale_style=self.auto_style_var.get(),
                base_font_size=float(self.font_size_var.get()),
                panel_layout=layout,
                appearance=publication_appearance(),
                fast_render=self.fast_render_var.get(),
            ),
        )
        self.viewer.set_value_scale_locked(self.lock_colorscale_var.get())
        return self.viewer.plot_request()

    def _lock_toggled(self) -> None:
        self.viewer.set_value_scale_locked(self.lock_colorscale_var.get())
        if self.session.dataset is not None:
            self.auto_ranges(redraw=True)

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
