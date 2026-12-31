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

"""Validation of a plot style and its sizes resolved for one canvas."""

from dataclasses import dataclass, fields
from functools import lru_cache
import math

import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from .errors import InvalidStyleError
from .models import PlotAppearance, PlotStyle
from .ranges import panel_grid


@dataclass(frozen=True)
class RenderContext:
    """A validated appearance plus the sizes it resolves to on the canvas (points)."""

    appearance: PlotAppearance
    font_size: float
    title_size: float
    axis_label_size: float
    tick_label_size: float
    colorbar_label_size: float
    colorbar_tick_size: float
    data_line_width: float
    block_outline_width: float
    spine_width: float
    colorbar_outline_width: float
    major_tick_width: float
    minor_tick_width: float
    major_tick_length: float
    minor_tick_length: float
    grid_line_width: float
    three_dimensional_zoom: float


def _finite(name, value):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidStyleError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise InvalidStyleError(f"{name} must be a finite number")
    return result


def _positive(name, value):
    result = _finite(name, value)
    if result <= 0:
        raise InvalidStyleError(f"{name} must be positive")
    return result


def _nonnegative(name, value):
    result = _finite(name, value)
    if result < 0:
        raise InvalidStyleError(f"{name} must be nonnegative")
    return result


def _check_choice(name, value, choices):
    if value not in choices:
        listed = ", ".join(repr(choice) for choice in choices[:-1])
        raise InvalidStyleError(f"{name} must be {listed}, or {choices[-1]!r}")


def _check_accepted(name, value, accept):
    """Raise unless Matplotlib's own constructor accepts ``value``."""
    try:
        accept(value)
    except Exception as exc:
        raise InvalidStyleError(f"{name} is invalid: {value!r}") from exc


def _check_margins(name, margins):
    for side in ("left", "right", "bottom", "top"):
        _finite(f"{name}.{side}", getattr(margins, side))
    for space in ("horizontal_space", "vertical_space"):
        _nonnegative(f"{name}.{space}", getattr(margins, space))
    if not 0 <= margins.left < margins.right <= 1:
        raise InvalidStyleError(f"{name} requires 0 <= left < right <= 1")
    if not 0 <= margins.bottom < margins.top <= 1:
        raise InvalidStyleError(f"{name} requires 0 <= bottom < top <= 1")


@lru_cache(maxsize=16)
def _validate(appearance: PlotAppearance) -> None:
    """Raise :class:`InvalidStyleError` for the first unusable value."""
    colors = appearance.colors
    if not colors.line_palette:
        raise InvalidStyleError("colors.line_palette must not be empty")
    for item in fields(colors):
        value = getattr(colors, item.name)
        if item.name == "line_palette":
            named = [(f"line_palette[{i}]", color) for i, color in enumerate(value)]
        elif item.name.startswith("colormap_") and value is None:
            continue
        else:
            named = [(item.name, value)]
        for name, color in named:
            if not mcolors.is_color_like(color):
                raise InvalidStyleError(
                    f"colors.{name} is not a valid color: {color!r}"
                )

    layout = appearance.layout
    for name in ("one_dimensional", "two_dimensional", "three_dimensional"):
        _check_margins(f"layout.{name}", getattr(layout, name))
    _finite("layout.title_y", layout.title_y)
    for name in (
        "colorbar_size",
        "three_dimensional_zoom",
        "three_dimensional_max_zoom",
        "three_dimensional_colorbar_size",
    ):
        _positive(f"layout.{name}", getattr(layout, name))
    for name in ("colorbar_padding", "three_dimensional_colorbar_padding"):
        _nonnegative(f"layout.{name}", getattr(layout, name))
    if layout.three_dimensional_max_zoom < layout.three_dimensional_zoom:
        raise InvalidStyleError(
            "layout.three_dimensional_max_zoom must be at least three_dimensional_zoom"
        )
    ticks = layout.three_dimensional_max_ticks
    if not isinstance(ticks, int) or ticks < 2:
        raise InvalidStyleError(
            "layout.three_dimensional_max_ticks must be an integer of at least 2"
        )

    lighting = appearance.lighting
    if len(lighting.direction) != 3:
        raise InvalidStyleError("lighting.direction must contain three finite numbers")
    if not any(_finite("lighting.direction", part) for part in lighting.direction):
        raise InvalidStyleError("lighting.direction must not be zero")
    ambient = _nonnegative("lighting.ambient", lighting.ambient)
    if ambient + _nonnegative("lighting.diffuse", lighting.diffuse) > 1.0:
        raise InvalidStyleError("lighting.ambient + lighting.diffuse must not exceed 1")

    grid = appearance.grid
    _check_choice("grid.axis", grid.axis, ("x", "y", "both"))
    _check_choice("grid.which", grid.which, ("major", "minor", "both"))
    _positive("grid.line_width", grid.line_width)
    if not 0.0 <= _finite("grid.alpha", grid.alpha) <= 1.0:
        raise InvalidStyleError("grid.alpha must be between 0 and 1")
    _check_accepted(
        "grid.line_style",
        grid.line_style,
        lambda style: Line2D([], [], linestyle=style),
    )
    _check_choice("ticks.direction", appearance.ticks.direction, ("in", "out", "inout"))
    limits = appearance.numbers.scientific_limits
    if (
        len(limits) != 2
        or not all(isinstance(value, int) for value in limits)
        or limits[0] >= limits[1]
    ):
        raise InvalidStyleError(
            "numbers.scientific_limits must be two increasing integers"
        )

    typography = appearance.typography
    for name in ("title_weight", "axis_label_weight"):
        _check_accepted(
            f"typography.{name}",
            getattr(typography, name),
            lambda weight: FontProperties(weight=weight),
        )
    if any(
        not isinstance(family, str) or not family for family in typography.font_family
    ):
        raise InvalidStyleError(
            "typography.font_family entries must be nonempty strings"
        )


def resolve_context(
    style: PlotStyle, canvas_size=None, panel_count=1, panel_aspect=None
) -> RenderContext:
    """Validate ``style`` and scale its fonts and strokes for the canvas and panels."""
    appearance = style.appearance
    _validate(appearance)
    base_font = _positive("base_font_size", style.base_font_size)
    font_scale = _positive("font_scale", style.font_scale)
    layout = appearance.layout
    zoom = layout.three_dimensional_zoom
    scale = 1.0
    if canvas_size:
        width, height = (max(float(length), 1.0) for length in canvas_size[:2])
        if style.auto_scale_style:
            area = width * height / (700.0 * 650.0)
            scale = float(np.clip(np.sqrt(area), 0.85, 1.6))
            grid = panel_grid(
                panel_count, style.panel_layout, width / height, panel_aspect
            )
            scale *= max(0.66, 1.0 - 0.12 * (max(grid) - 1))
        if layout.three_dimensional_auto_zoom:
            zoom = min(
                layout.three_dimensional_max_zoom,
                zoom * max(1.0, width / height / 1.35),
            )
    font_size = base_font * scale * font_scale
    line_width = 1.1 * scale

    def font(name, default):
        # User font scaling applies to every text size, including explicit ones.
        value = getattr(appearance.typography, name)
        if value is None:
            return default
        return _positive(f"typography.{name}", value) * scale * font_scale

    def stroke(name, default):
        value = getattr(appearance.strokes, name)
        return default if value is None else _positive(f"strokes.{name}", value) * scale

    small = max(font_size - 1.0, 1.0)
    return RenderContext(
        appearance=appearance,
        font_size=font_size,
        title_size=font("title_size", font_size),
        axis_label_size=font("axis_label_size", font_size),
        tick_label_size=font("tick_label_size", small),
        colorbar_label_size=font("colorbar_label_size", font_size),
        colorbar_tick_size=font("colorbar_tick_size", small),
        data_line_width=stroke("data_line_width", max(1.4, 1.4 * line_width)),
        block_outline_width=stroke("block_outline_width", max(0.45, 0.45 * line_width)),
        spine_width=stroke("spine_width", line_width),
        colorbar_outline_width=stroke("colorbar_outline_width", line_width),
        major_tick_width=stroke("major_tick_width", line_width),
        minor_tick_width=stroke("minor_tick_width", 0.72 * line_width),
        major_tick_length=stroke("major_tick_length", 0.42 * font_size),
        minor_tick_length=stroke("minor_tick_length", 0.25 * font_size),
        grid_line_width=appearance.grid.line_width * scale,
        three_dimensional_zoom=zoom,
    )


def build_colormap(name, colors):
    """The named colormap with the appearance's bad/under/over colors."""
    try:
        colormap = mpl.colormaps.get_cmap(name).copy()
    except Exception as exc:
        raise InvalidStyleError(f"colormap is invalid: {name!r}") from exc
    extremes = {
        key: getattr(colors, "colormap_" + key)
        for key in ("bad", "under", "over")
        if getattr(colors, "colormap_" + key) is not None
    }
    return colormap.with_extremes(**extremes) if extremes else colormap
