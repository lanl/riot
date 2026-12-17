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

"""Toolkit-independent appearance helpers shared by the Qt and Tk front ends."""

from __future__ import annotations

from types import ModuleType
from typing import Any, List, Optional, Sequence

from .texfonts import style_appearance

DARK_PLOT_BACKGROUND = "#091321"
DARK_AXES_BACKGROUND = DARK_PLOT_BACKGROUND
LIGHT_PLOT_BACKGROUND = "white"
LEGACY_THEME_IDS = {"riotui-dark": "dark"}
THEMES = (("dark", "Dark"), ("classic", "Classic Light"))
DEFAULT_THEME = "dark"
DEFAULT_COLORMAP = "inferno"
COLORMAP_DEFAULT_VERSION = 5


def normalize_theme(theme: str) -> str:
    theme = LEGACY_THEME_IDS.get(str(theme), str(theme))
    return theme if theme in dict(THEMES) else DEFAULT_THEME


def theme_background(theme: str) -> str:
    return DARK_PLOT_BACKGROUND if theme == "dark" else LIGHT_PLOT_BACKGROUND


def available_colormaps() -> tuple[str, ...]:
    """Every registered Matplotlib colormap (plus cmasher's, when installed)."""
    try:
        import cmasher  # noqa: F401  (registers its colormaps with Matplotlib)
    except ImportError:
        pass
    from matplotlib import colormaps

    preferred = (
        DEFAULT_COLORMAP,
        "viridis",
        "plasma",
        "magma",
        "cividis",
        "gist_earth",
    )
    registered = set(colormaps)
    leading = tuple(name for name in preferred if name in registered)
    remaining = tuple(sorted(registered - set(leading), key=str.casefold))
    return leading + remaining


def is_valid_colormap(name: str) -> bool:
    from matplotlib import colormaps

    return name in colormaps


def colormap_name(name: str, reverse: bool) -> str:
    """Return the Matplotlib name for ``name``, reversed (``_r``) when requested."""
    name = name.strip()
    if not reverse:
        return name
    return name[:-2] if name.endswith("_r") else name + "_r"


def restore_colormap_setting(settings: Any, prefix: str) -> str:
    colormap_key = "{}/colormap".format(prefix)
    version_key = "{}/colormapDefaultVersion".format(prefix)
    colormap = str(settings.value(colormap_key, DEFAULT_COLORMAP))
    version = int(settings.value(version_key, 1))
    if version < COLORMAP_DEFAULT_VERSION or not is_valid_colormap(colormap):
        colormap = DEFAULT_COLORMAP
        version = 0
    if version < COLORMAP_DEFAULT_VERSION:
        colormap = DEFAULT_COLORMAP
        settings.setValue(colormap_key, colormap)
    settings.setValue(version_key, COLORMAP_DEFAULT_VERSION)
    return colormap


def supports_plot_appearance(rshow: ModuleType) -> bool:
    return "plot_appearance_v1" in getattr(rshow, "RSHOW_CAPABILITIES", ())


def supports_render_customizer(rshow: ModuleType) -> bool:
    return "render_customizer_v1" in getattr(rshow, "RSHOW_CAPABILITIES", ())


def parse_y_axis_labels(text: str) -> List[str]:
    text = text.strip()
    return [] if not text else [label.strip() for label in text.split("|")]


def customize_render(
    rshow: ModuleType, artifacts: Any, theme: str, y_axis_labels: Sequence[str]
) -> None:
    """Render customizer shared by the front ends (grid, labels, theme details)."""
    for axis in artifacts.data_axes:
        axis.set_axisbelow(True)
    for axis, label in zip(artifacts.data_axes, y_axis_labels):
        if label:
            axis.set_ylabel(label)
    plotted_images = {
        rshow.PlotDimension.TWO_D,
        getattr(rshow.PlotDimension, "THREE_D", None),
    }
    if theme == "dark" and artifacts.dimension in plotted_images:
        for axis in artifacts.data_axes:
            axis.grid(False, axis="both", which="both")


def build_plot_appearance(
    rshow: ModuleType, theme: str, text_rendering: str = "standard"
) -> Optional[Any]:
    if not supports_plot_appearance(rshow):
        return None
    publication_factory = getattr(rshow, "publication_appearance", None)
    publication = publication_factory() if callable(publication_factory) else None
    if theme != "dark":
        return style_appearance(publication, text_rendering)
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
    return style_appearance(rshow.PlotAppearance(**appearance_values), text_rendering)
