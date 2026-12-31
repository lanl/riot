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

"""Themes and colormaps shared by the front ends."""

from dataclasses import replace

from .models import (
    GridStyle,
    PanelMargins,
    PlotAppearance,
    PlotColors,
    PlotLayoutStyle,
    PlotStrokes,
    PlotTypography,
    publication_appearance,
)
from .texfonts import style_appearance

DARK_BACKGROUND = "#091321"
LEGACY_THEME_IDS = {"riotui-dark": "dark"}
THEMES = (("dark", "Dark"), ("classic", "Classic Light"))
DEFAULT_THEME = "dark"
DEFAULT_COLORMAP = "inferno"


def normalize_theme(theme: str) -> str:
    theme = LEGACY_THEME_IDS.get(str(theme), str(theme))
    return theme if theme in dict(THEMES) else DEFAULT_THEME


def theme_background(theme: str) -> str:
    return DARK_BACKGROUND if theme == "dark" else "white"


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


def _dark_appearance() -> PlotAppearance:
    return replace(
        publication_appearance(),
        colors=PlotColors(
            figure_background=DARK_BACKGROUND,
            axes_background=DARK_BACKGROUND,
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
            colormap_bad=DARK_BACKGROUND,
            colormap_under="#17263a",
            colormap_over="#f4d35e",
        ),
        typography=PlotTypography(font_family=("DejaVu Sans",), title_weight="bold"),
        strokes=PlotStrokes(
            data_line_width=1.8,
            block_outline_width=0.65,
            spine_width=0.8,
            colorbar_outline_width=0.8,
            major_tick_width=0.8,
            minor_tick_width=0.6,
            major_tick_length=4.5,
            minor_tick_length=2.5,
        ),
        grid=GridStyle(
            visible=True, line_style="--", line_width=0.65, alpha=0.38, on_images=False
        ),
        layout=PlotLayoutStyle(
            one_dimensional=PanelMargins(0.105, 0.965, 0.14, 0.90, 0.30, 0.19),
            two_dimensional=PanelMargins(0.08, 0.875, 0.12, 0.90, 0.38, 0.18),
            title_y=0.975,
            colorbar_size=0.035,
            colorbar_padding=0.025,
        ),
    )


def build_plot_appearance(
    theme: str, text_rendering: str = "standard"
) -> PlotAppearance:
    """The complete plot appearance of a theme."""
    base = _dark_appearance() if theme == "dark" else publication_appearance()
    return style_appearance(base, text_rendering)
