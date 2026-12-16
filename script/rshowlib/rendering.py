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

"""Matplotlib rendering onto a caller-owned figure."""

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
import warnings

import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.font_manager import FontProperties
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from cycler import cycler

from .errors import InvalidStyleError, RenderError
from .lineout import LineoutView, reflect_blocks
from .texfonts import typeset_text
from .models import (
    DEFAULT_LINE_COLORS,
    PanelMargins,
    PlotDimension,
    PlotRequest,
    RenderMode,
    RenderResult,
    SceneSlice,
    SliceSpec,
)
from .ranges import (
    coordinate_edges,
    finite_range,
    line_y_limits,
    panel_grid,
    validate_limits,
)

COLORS = DEFAULT_LINE_COLORS
MAX_RASTER_PIXELS = 8192


def rasterize_blocks(blocks, edges, x_limits, y_limits, max_shape):
    if not blocks:
        return None
    x_low, x_high = sorted(float(value) for value in x_limits)
    y_low, y_high = sorted(float(value) for value in y_limits)
    block_x_low = np.array([pair[0][0] for pair in edges])
    block_x_high = np.array([pair[0][-1] for pair in edges])
    block_y_low = np.array([pair[1][0] for pair in edges])
    block_y_high = np.array([pair[1][-1] for pair in edges])
    visible = np.flatnonzero(
        (block_x_high > x_low)
        & (block_x_low < x_high)
        & (block_y_high > y_low)
        & (block_y_low < y_high)
    )
    if not visible.size:
        return None
    x_low = max(x_low, float(block_x_low[visible].min()))
    x_high = min(x_high, float(block_x_high[visible].max()))
    y_low = max(y_low, float(block_y_low[visible].min()))
    y_high = min(y_high, float(block_y_high[visible].max()))
    if x_high <= x_low or y_high <= y_low:
        return None
    dx = min(
        (edges[index][0][-1] - edges[index][0][0]) / (len(edges[index][0]) - 1)
        for index in visible
    )
    dy = min(
        (edges[index][1][-1] - edges[index][1][0]) / (len(edges[index][1]) - 1)
        for index in visible
    )

    def pixel_centers(low, high, spacing, origin, cap):
        count = math.ceil((high - low) / spacing - 1.0e-6)
        if count <= cap:
            first = math.floor((low - origin) / spacing + 1.0e-6)
            last = math.ceil((high - origin) / spacing - 1.0e-6)
            low = origin + first * spacing
            high = origin + last * spacing
            count = max(last - first, 1)
        else:
            count = cap
        return low, high, low + (np.arange(count) + 0.5) * ((high - low) / count)

    x_low, x_high, x_centers = pixel_centers(
        x_low, x_high, dx, float(block_x_low.min()), max_shape[0]
    )
    y_low, y_high, y_centers = pixel_centers(
        y_low, y_high, dy, float(block_y_low.min()), max_shape[1]
    )
    image = np.full((y_centers.size, x_centers.size), np.nan)
    for index in visible:
        x_edges, y_edges = edges[index]
        i0, i1 = np.searchsorted(x_centers, (x_edges[0], x_edges[-1]))
        j0, j1 = np.searchsorted(y_centers, (y_edges[0], y_edges[-1]))
        if i0 >= i1 or j0 >= j1:
            continue
        ii = np.clip(
            np.searchsorted(x_edges, x_centers[i0:i1], side="right") - 1,
            0,
            x_edges.size - 2,
        )
        jj = np.clip(
            np.searchsorted(y_edges, y_centers[j0:j1], side="right") - 1,
            0,
            y_edges.size - 2,
        )
        image[j0:j1, i0:i1] = blocks[index][np.ix_(jj, ii)]
    return image, (x_low, x_high, y_low, y_high)


@dataclass(frozen=True)
class RenderArtifacts:
    figure: object
    data_axes: tuple[object, ...]
    colorbars: tuple[object, ...]
    title_artist: object
    dimension: PlotDimension


RenderCustomizer = Callable[[RenderArtifacts, PlotRequest], None]


class _DepthSortedSceneCollection(Poly3DCollection):
    def __init__(self, vertices, sort_parents, **kwargs):
        super().__init__(vertices, **kwargs)
        self._sort_parents = np.asarray(sort_parents, dtype=int)
        self._zsortfunc = self._sort_with_parent_faces

    def do_3d_projection(self):
        depth = super().do_3d_projection()
        self._antialiaseds = np.asarray(self._edgecolors2d)[:, 3] > 0.0
        return depth

    def _sort_with_parent_faces(self, projected_depths, axis=-1):
        depths = np.asarray(
            np.ma.filled(np.ma.mean(projected_depths, axis=axis), np.nan),
            dtype=float,
        )
        finite = depths[np.isfinite(depths)]
        scale = max(float(np.ptp(finite)) if finite.size else 0.0, 1.0)
        epsilon = 1.0e-7 * scale
        for index, parent in enumerate(self._sort_parents):
            if parent >= 0:
                depths[index] = depths[parent] - epsilon
        return depths


@dataclass(frozen=True)
class _Context:
    font_size: float
    title_size: float
    axis_label_size: float
    tick_label_size: float
    colorbar_label_size: float
    colorbar_tick_size: float
    font_family: tuple[str, ...]
    title_weight: str
    axis_label_weight: str
    data_line_width: float
    block_outline_width: float
    spine_width: float
    colorbar_outline_width: float
    major_tick_width: float
    minor_tick_width: float
    major_tick_length: float
    minor_tick_length: float
    figure_background: str
    axes_background: str
    text_color: str
    title_color: str
    axis_label_color: str
    tick_color: str
    spine_color: str
    grid_color: str
    block_outline_color: str
    colorbar_outline_color: str
    line_palette: tuple[str, ...]
    colormap: object
    grid_visible: bool
    grid_axis: str
    grid_which: str
    grid_line_style: object
    grid_line_width: float
    grid_alpha: float
    one_dimensional_margins: PanelMargins
    two_dimensional_margins: PanelMargins
    three_dimensional_margins: PanelMargins
    title_y: float
    colorbar_size: float
    colorbar_padding: float
    three_dimensional_zoom: float
    three_dimensional_colorbar_size: float
    three_dimensional_colorbar_padding: float
    three_dimensional_max_ticks: int
    rasterize_mesh: bool
    tick_direction: str
    show_top_ticks: bool
    show_right_ticks: bool
    show_minor_ticks: bool
    use_math_text: bool
    scientific_limits: tuple[int, int]
    lighting_enabled: bool
    light_direction: tuple[float, float, float]
    light_ambient: float
    light_diffuse: float


class RshowRenderer:
    """Render a request onto a supplied Matplotlib figure.

    Explicit metrics participate in responsive scaling when
    ``auto_scale_style`` is enabled. Disable it to use fixed metrics.
    """

    def __init__(self, customizer: RenderCustomizer | None = None):
        self._customizer = customizer
        self._layout_memory = {}
        self._layout_seen = {}

    @staticmethod
    def zoom_3d_axis(axis, steps: float) -> bool:
        """Zoom a Matplotlib 3-D axis by signed wheel/gesture steps."""
        if getattr(axis, "name", None) != "3d" or not np.isfinite(steps):
            return False
        steps = float(np.clip(steps, -8.0, 8.0))
        if steps == 0.0:
            return False
        scale = 0.85**steps
        axis._zoom_data_limits(scale, scale, scale)
        axis.stale = True
        return True

    @staticmethod
    def zoom_3d_axis_to_rectangle(axis, bounds, direction="in", mode=None) -> bool:
        """Apply rectangle zoom without moving scene slices out of view depth."""
        if getattr(axis, "name", None) != "3d":
            return False
        axis._set_view_from_bbox(bounds, direction, mode)
        positions = getattr(axis, "_rshow_slice_positions", ((), (), ()))
        for get_limits, set_limits, values in zip(
            (axis.get_xlim3d, axis.get_ylim3d, axis.get_zlim3d),
            (axis.set_xlim3d, axis.set_ylim3d, axis.set_zlim3d),
            positions,
        ):
            if not values:
                continue
            lower, upper = sorted(float(value) for value in get_limits())
            span = upper - lower
            minimum, maximum = min(values), max(values)
            margin = max(span, maximum - minimum, 1.0) * 1.0e-9
            if span < maximum - minimum + 2.0 * margin:
                padding = max(maximum - minimum, 1.0) * 1.0e-9
                lower, upper = minimum - padding, maximum + padding
            elif lower + margin > minimum or upper - margin < maximum:
                half_span = span / 2.0
                center = (minimum + maximum) / 2.0
                lower, upper = center - half_span, center + half_span
            set_limits(lower, upper)
        axis.stale = True
        return True

    def render(
        self,
        figure,
        dataset,
        request: PlotRequest,
        canvas_size=None,
        comparison_dataset=None,
    ) -> RenderResult:
        try:
            datasets = (
                (dataset,)
                if comparison_dataset is None
                else (dataset, comparison_dataset)
            )
            if (
                request.render_mode is RenderMode.LINEOUT_1D
                and request.lineout is not None
                and dataset.info.dimension is PlotDimension.TWO_D
            ):
                # A lineout is a 1-D dataset view of the 2-D dump(s).
                datasets = tuple(
                    LineoutView(item, request.lineout, request.reflection)
                    for item in datasets
                )
                dataset = datasets[0]
            if any(
                item.info.dimension is not dataset.info.dimension for item in datasets
            ):
                raise RenderError("Compared dumps must have the same dimensionality")
            selections = (request.primary, *request.additional_panels)
            panel_runs = (
                1 if dataset.info.dimension is PlotDimension.ONE_D else len(datasets)
            )
            context = self._context(request, canvas_size, panel_runs * len(selections))
            scene_mode = (
                dataset.info.dimension is PlotDimension.THREE_D
                and request.render_mode is RenderMode.SCENE_3D
            )
            specs = [
                {
                    "selection": selection,
                    "dataset": selected_dataset,
                    "blocks": (
                        () if scene_mode else selected_dataset.select_blocks(selection)
                    ),
                    "primary": selection is request.primary,
                    "run": run,
                }
                for selection in selections
                for run, selected_dataset in enumerate(datasets)
            ]
            figure.clear()
            figure.patch.set_facecolor(context.figure_background)
            title = self._title(datasets, request)
            if scene_mode:
                axes, colorbars = self._render_3d(
                    figure, request, specs, context, len(datasets) == 2
                )
            elif dataset.info.dimension is PlotDimension.ONE_D:
                axes, colorbars = self._render_1d(
                    figure, request, specs, context, len(datasets) == 2
                )
            else:
                axes, colorbars = self._render_2d(
                    figure, request, specs, context, len(datasets) == 2
                )
            title_artist = self._finish(figure, axes, colorbars, title, context)
            if request.style.fast_render:
                self.refresh_rasters(figure)
            artifacts = RenderArtifacts(
                figure,
                tuple(axes),
                tuple(colorbars),
                title_artist,
                dataset.info.dimension,
            )
            if self._customizer is not None:
                try:
                    self._customizer(artifacts, request)
                except Exception as exc:
                    raise RenderError(f"Render customizer failed: {exc}") from exc
            return RenderResult(len(axes), dataset.info.dimension, title)
        except InvalidStyleError:
            raise
        except RenderError:
            raise
        except Exception as exc:
            raise RenderError(str(exc)) from exc

    def _context(self, request, canvas_size, panel_count=1):
        style = request.style
        appearance = style.appearance
        base_font = self._positive("base_font_size", style.base_font_size)
        scale = 1.0
        if style.auto_scale_style and canvas_size:
            scale = float(
                np.clip(
                    np.sqrt(
                        max(canvas_size[0], 1)
                        * max(canvas_size[1], 1)
                        / (700.0 * 650.0)
                    ),
                    0.85,
                    1.6,
                )
            )
            rows, columns = panel_grid(
                panel_count,
                style.panel_layout,
                max(canvas_size[0], 1) / max(canvas_size[1], 1),
            )
            scale *= max(0.66, 1.0 - 0.12 * (max(rows, columns) - 1))
        font_scale = self._positive("font_scale", style.font_scale)
        font_size = base_font * scale * font_scale
        line_width = 1.1 * scale
        typography = appearance.typography
        strokes = appearance.strokes
        colors = appearance.colors
        grid = appearance.grid
        layout = appearance.layout
        ticks = appearance.ticks
        numbers = appearance.numbers
        lighting = appearance.lighting

        if not colors.line_palette:
            raise InvalidStyleError("colors.line_palette must not be empty")
        color_fields = {
            "colors.figure_background": colors.figure_background,
            "colors.axes_background": colors.axes_background,
            "colors.text": colors.text,
            "colors.title": colors.title,
            "colors.axis_label": colors.axis_label,
            "colors.tick": colors.tick,
            "colors.spine": colors.spine,
            "colors.grid": colors.grid,
            "colors.block_outline": colors.block_outline,
            "colors.colorbar_outline": colors.colorbar_outline,
            **{
                f"colors.line_palette[{i}]": color
                for i, color in enumerate(colors.line_palette)
            },
        }
        for name, color in (
            ("colors.colormap_bad", colors.colormap_bad),
            ("colors.colormap_under", colors.colormap_under),
            ("colors.colormap_over", colors.colormap_over),
        ):
            if color is not None:
                color_fields[name] = color
        for name, color in color_fields.items():
            self._validate_color(name, color)

        one_dimensional_margins = self._validate_margins(
            "layout.one_dimensional", layout.one_dimensional
        )
        two_dimensional_margins = self._validate_margins(
            "layout.two_dimensional", layout.two_dimensional
        )
        three_dimensional_margins = self._validate_margins(
            "layout.three_dimensional", layout.three_dimensional
        )
        title_y = self._finite("layout.title_y", layout.title_y)
        colorbar_size = self._positive("layout.colorbar_size", layout.colorbar_size)
        colorbar_padding = self._nonnegative(
            "layout.colorbar_padding", layout.colorbar_padding
        )
        three_dimensional_zoom = self._positive(
            "layout.three_dimensional_zoom", layout.three_dimensional_zoom
        )
        three_dimensional_max_zoom = self._positive(
            "layout.three_dimensional_max_zoom",
            layout.three_dimensional_max_zoom,
        )
        if three_dimensional_max_zoom < three_dimensional_zoom:
            raise InvalidStyleError(
                "layout.three_dimensional_max_zoom must be at least three_dimensional_zoom"
            )
        if layout.three_dimensional_auto_zoom and canvas_size:
            canvas_aspect = max(float(canvas_size[0]), 1.0) / max(
                float(canvas_size[1]), 1.0
            )
            three_dimensional_zoom = min(
                three_dimensional_max_zoom,
                three_dimensional_zoom * max(1.0, canvas_aspect / 1.35),
            )
        three_dimensional_colorbar_size = self._positive(
            "layout.three_dimensional_colorbar_size",
            layout.three_dimensional_colorbar_size,
        )
        three_dimensional_colorbar_padding = self._nonnegative(
            "layout.three_dimensional_colorbar_padding",
            layout.three_dimensional_colorbar_padding,
        )
        if (
            not isinstance(layout.three_dimensional_max_ticks, int)
            or layout.three_dimensional_max_ticks < 2
        ):
            raise InvalidStyleError(
                "layout.three_dimensional_max_ticks must be an integer of at least 2"
            )
        try:
            light_direction = np.asarray(lighting.direction, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InvalidStyleError(
                "lighting.direction must contain three finite numbers"
            ) from exc
        if light_direction.shape != (3,) or not np.isfinite(light_direction).all():
            raise InvalidStyleError(
                "lighting.direction must contain three finite numbers"
            )
        light_norm = float(np.linalg.norm(light_direction))
        if light_norm == 0.0:
            raise InvalidStyleError("lighting.direction must not be zero")
        light_direction = tuple(light_direction / light_norm)
        light_ambient = self._nonnegative("lighting.ambient", lighting.ambient)
        light_diffuse = self._nonnegative("lighting.diffuse", lighting.diffuse)
        if light_ambient + light_diffuse > 1.0:
            raise InvalidStyleError(
                "lighting.ambient + lighting.diffuse must not exceed 1"
            )

        if grid.axis not in {"x", "y", "both"}:
            raise InvalidStyleError("grid.axis must be 'x', 'y', or 'both'")
        if grid.which not in {"major", "minor", "both"}:
            raise InvalidStyleError("grid.which must be 'major', 'minor', or 'both'")
        if ticks.direction not in {"in", "out", "inout"}:
            raise InvalidStyleError("ticks.direction must be 'in', 'out', or 'inout'")
        if (
            len(numbers.scientific_limits) != 2
            or not all(isinstance(value, int) for value in numbers.scientific_limits)
            or numbers.scientific_limits[0] >= numbers.scientific_limits[1]
        ):
            raise InvalidStyleError(
                "numbers.scientific_limits must be two increasing integers"
            )
        grid_line_width = self._positive("grid.line_width", grid.line_width) * scale
        grid_alpha = self._finite("grid.alpha", grid.alpha)
        if not 0.0 <= grid_alpha <= 1.0:
            raise InvalidStyleError("grid.alpha must be between 0 and 1")
        try:
            Line2D([], [], linestyle=grid.line_style)
        except Exception as exc:
            raise InvalidStyleError(
                f"grid.line_style is invalid: {grid.line_style!r}"
            ) from exc
        for name, weight in (
            ("typography.title_weight", typography.title_weight),
            ("typography.axis_label_weight", typography.axis_label_weight),
        ):
            try:
                FontProperties(weight=weight)
            except Exception as exc:
                raise InvalidStyleError(f"{name} is invalid: {weight!r}") from exc
        if any(
            not isinstance(family, str) or not family
            for family in typography.font_family
        ):
            raise InvalidStyleError(
                "typography.font_family entries must be nonempty strings"
            )
        try:
            colormap = mpl.colormaps.get_cmap(style.colormap).copy()
        except Exception as exc:
            raise InvalidStyleError(f"colormap is invalid: {style.colormap!r}") from exc
        extremes = {
            key: value
            for key, value in (
                ("bad", colors.colormap_bad),
                ("under", colors.colormap_under),
                ("over", colors.colormap_over),
            )
            if value is not None
        }
        if extremes:
            colormap = colormap.with_extremes(**extremes)

        def metric(name, value, default):
            return default if value is None else self._positive(name, value) * scale

        def font_metric(name, value, default):
            # User font scaling applies to every text size, including explicit ones.
            return (
                default
                if value is None
                else self._positive(name, value) * scale * font_scale
            )

        return _Context(
            font_size,
            font_metric("typography.title_size", typography.title_size, font_size),
            font_metric(
                "typography.axis_label_size", typography.axis_label_size, font_size
            ),
            font_metric(
                "typography.tick_label_size",
                typography.tick_label_size,
                max(font_size - 1.0, 1.0),
            ),
            font_metric(
                "typography.colorbar_label_size",
                typography.colorbar_label_size,
                font_size,
            ),
            font_metric(
                "typography.colorbar_tick_size",
                typography.colorbar_tick_size,
                max(font_size - 1.0, 1.0),
            ),
            tuple(typography.font_family),
            typography.title_weight,
            typography.axis_label_weight,
            metric(
                "strokes.data_line_width",
                strokes.data_line_width,
                max(1.4, 1.4 * line_width),
            ),
            metric(
                "strokes.block_outline_width",
                strokes.block_outline_width,
                max(0.45, 0.45 * line_width),
            ),
            metric("strokes.spine_width", strokes.spine_width, line_width),
            metric(
                "strokes.colorbar_outline_width",
                strokes.colorbar_outline_width,
                line_width,
            ),
            metric("strokes.major_tick_width", strokes.major_tick_width, line_width),
            metric(
                "strokes.minor_tick_width", strokes.minor_tick_width, 0.72 * line_width
            ),
            metric(
                "strokes.major_tick_length", strokes.major_tick_length, 0.42 * font_size
            ),
            metric(
                "strokes.minor_tick_length", strokes.minor_tick_length, 0.25 * font_size
            ),
            colors.figure_background,
            colors.axes_background,
            colors.text,
            colors.title,
            colors.axis_label,
            colors.tick,
            colors.spine,
            colors.grid,
            colors.block_outline,
            colors.colorbar_outline,
            tuple(colors.line_palette),
            colormap,
            bool(grid.visible),
            grid.axis,
            grid.which,
            grid.line_style,
            grid_line_width,
            grid_alpha,
            one_dimensional_margins,
            two_dimensional_margins,
            three_dimensional_margins,
            title_y,
            colorbar_size,
            colorbar_padding,
            three_dimensional_zoom,
            three_dimensional_colorbar_size,
            three_dimensional_colorbar_padding,
            layout.three_dimensional_max_ticks,
            bool(appearance.rasterize_mesh),
            ticks.direction,
            bool(ticks.show_top),
            bool(ticks.show_right),
            bool(ticks.show_minor),
            bool(numbers.use_math_text),
            tuple(numbers.scientific_limits),
            bool(lighting.enabled),
            light_direction,
            light_ambient,
            light_diffuse,
        )

    def _validate_color(self, name, color):
        try:
            mcolors.to_rgba(color)
        except (TypeError, ValueError) as exc:
            raise InvalidStyleError(f"{name} is not a valid color: {color!r}") from exc

    def _finite(self, name, value):
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise InvalidStyleError(f"{name} must be a finite number") from exc
        if not math.isfinite(result):
            raise InvalidStyleError(f"{name} must be a finite number")
        return result

    def _positive(self, name, value):
        result = self._finite(name, value)
        if result <= 0:
            raise InvalidStyleError(f"{name} must be positive")
        return result

    def _nonnegative(self, name, value):
        result = self._finite(name, value)
        if result < 0:
            raise InvalidStyleError(f"{name} must be nonnegative")
        return result

    def _validate_margins(self, name, margins):
        left = self._finite(f"{name}.left", margins.left)
        right = self._finite(f"{name}.right", margins.right)
        bottom = self._finite(f"{name}.bottom", margins.bottom)
        top = self._finite(f"{name}.top", margins.top)
        self._nonnegative(f"{name}.horizontal_space", margins.horizontal_space)
        self._nonnegative(f"{name}.vertical_space", margins.vertical_space)
        if not 0 <= left < right <= 1:
            raise InvalidStyleError(f"{name} requires 0 <= left < right <= 1")
        if not 0 <= bottom < top <= 1:
            raise InvalidStyleError(f"{name} requires 0 <= bottom < top <= 1")
        return PanelMargins(
            left,
            right,
            bottom,
            top,
            float(margins.horizontal_space),
            float(margins.vertical_space),
        )

    def _grid(self, figure, count, request, dimension, context, comparing=False):
        width, height = figure.get_size_inches()
        if comparing:
            rows, columns = count // 2, 2
        else:
            rows, columns = panel_grid(
                count, request.style.panel_layout, width / max(height, 0.1)
            )
        if dimension is PlotDimension.ONE_D:
            margins = context.one_dimensional_margins
        elif dimension is PlotDimension.THREE_D:
            margins = context.three_dimensional_margins
        else:
            margins = context.two_dimensional_margins
        return (
            rows,
            columns,
            figure.add_gridspec(
                rows,
                columns,
                left=margins.left,
                right=margins.right,
                bottom=margins.bottom,
                top=margins.top,
                hspace=margins.vertical_space,
                wspace=margins.horizontal_space,
            ),
        )

    def _new_axis(self, figure, subplot_spec, context, **kwargs):
        axis = figure.add_subplot(subplot_spec, **kwargs)
        axis.set_facecolor(context.axes_background)
        axis.set_prop_cycle(cycler(color=context.line_palette))
        return axis

    def _render_1d(self, figure, request, specs, context, comparing):
        # With two runs, run B's line is drawn on run A's axis for each selection
        # (one-dimensional data overlays cleanly) instead of getting its own panel.
        overlay = comparing
        panel_count = len(specs) // 2 if overlay else len(specs)
        rows, columns, grid = self._grid(
            figure, panel_count, request, PlotDimension.ONE_D, context, False
        )
        axes = []
        for spec_index, spec in enumerate(specs):
            selection = spec["selection"]
            blocks = spec["blocks"]
            dataset = spec["dataset"]
            second_run = overlay and spec["run"] == 1
            panel_index = spec_index // 2 if overlay else spec_index
            row, column = divmod(panel_index, columns)
            if second_run:
                axis = axes[panel_index]
            else:
                axis = self._new_axis(
                    figure,
                    grid[row, column],
                    context,
                    sharex=axes[0] if axes else None,
                )
                axes.append(axis)
            block_series = []
            for block_index, data in enumerate(blocks):
                x = np.asarray(dataset.x_coordinates[block_index, :])
                if data.shape != x.shape:
                    raise RenderError(
                        f"{selection.variable}, block {block_index}: data shape {data.shape} does not match x-coordinate shape {x.shape}"
                    )
                edges = coordinate_edges(x)
                block_series.append(
                    (
                        edges[0],
                        edges[-1],
                        edges[1] - edges[0],
                        edges[-1] - edges[-2],
                        x,
                        data,
                    )
                )
                if not request.style.fast_render:
                    axis.plot(
                        x,
                        data,
                        color=context.line_palette[spec["run"]],
                        linewidth=context.data_line_width,
                    )
                if (
                    request.style.show_block_outlines
                    and not request.style.fast_render
                    and not second_run
                ):
                    for edge in (edges[0], edges[-1]):
                        axis.axvline(
                            edge,
                            color=context.block_outline_color,
                            linewidth=context.block_outline_width,
                        )
            block_series.sort(key=lambda series: series[0])
            if request.style.fast_render:
                x_values, y_values = [], []
                for index, series in enumerate(block_series):
                    if index:
                        left = block_series[index - 1]
                        scale = max(abs(left[1]), abs(series[0]), 1.0)
                        tolerance = max(
                            32.0 * np.finfo(float).eps * scale,
                            0.05 * min(abs(left[3]), abs(series[2])),
                        )
                        if abs(left[1] - series[0]) > tolerance:
                            x_values.append(np.array([np.nan]))
                            y_values.append(np.array([np.nan]))
                    x_values.append(series[4])
                    y_values.append(series[5])
                axis.plot(
                    np.concatenate(x_values),
                    np.concatenate(y_values),
                    color=context.line_palette[spec["run"]],
                    linewidth=context.data_line_width,
                )
                if request.style.show_block_outlines and not second_run:
                    boundaries = np.unique(
                        [value for series in block_series for value in series[:2]]
                    )
                    axis.vlines(
                        boundaries,
                        0.0,
                        1.0,
                        transform=axis.get_xaxis_transform(),
                        color=context.block_outline_color,
                        linewidth=context.block_outline_width,
                    )
            else:
                for left, right in zip(block_series, block_series[1:]):
                    scale = max(abs(left[1]), abs(right[0]), 1.0)
                    tolerance = max(
                        32.0 * np.finfo(float).eps * scale,
                        0.05 * min(abs(left[3]), abs(right[2])),
                    )
                    if abs(left[1] - right[0]) <= tolerance:
                        axis.plot(
                            [left[4][-1], right[4][0]],
                            [left[5][-1], right[5][0]],
                            color=context.line_palette[spec["run"]],
                            linewidth=context.data_line_width,
                        )
            if second_run:
                continue
            axis.set_ylabel(typeset_text(selection.variable))
            axis.set_yscale("log" if request.style.logarithmic else "linear")
            group_blocks = tuple(
                block
                for candidate in specs
                if candidate["selection"] == selection
                for block in candidate["blocks"]
            )
            if spec["primary"] and (
                request.limits.y_min is not None or request.limits.y_max is not None
            ):
                auto_low, auto_high = line_y_limits(
                    group_blocks, request.style.logarithmic, request.style.log_floor
                )
                low = auto_low if request.limits.y_min is None else request.limits.y_min
                high = (
                    auto_high if request.limits.y_max is None else request.limits.y_max
                )
            else:
                low, high = line_y_limits(
                    group_blocks, request.style.logarithmic, request.style.log_floor
                )
            validate_limits(low, high, request.style.logarithmic)
            axis.set_ylim(low, high)
            if row < rows - 1:
                axis.tick_params(labelbottom=False)
        if overlay:
            runs = {spec["run"]: spec["dataset"] for spec in specs}
            labels = []
            for run in (0, 1):
                label = f"{'AB'[run]}: {runs[run].path.stem}"
                if runs[run].info.time is not None:
                    label += f" (t={runs[run].info.time:.3g})"
                labels.append(typeset_text(label))
            handles = [
                Line2D(
                    [0],
                    [0],
                    color=context.line_palette[run],
                    linewidth=context.data_line_width,
                )
                for run in (0, 1)
            ]
            # One legend (on the first panel) identifies the runs for every panel.
            legend = axes[0].legend(
                handles,
                labels,
                loc="best",
                frameon=False,
                fontsize=max(context.tick_label_size * 0.85, 1.0),
                labelcolor=context.text_color,
            )
            for text in legend.get_texts():
                self._set_font_family(text, context.font_family)
        self._apply_shared_limits(axes[0], request, False)
        self._set_x_labels(
            axes, rows, columns, getattr(specs[0]["dataset"], "axis_label", "x")
        )
        return axes, []

    def _norm(self, blocks, request, primary, selection=None):
        low, high = finite_range(
            blocks, request.style.logarithmic, request.style.log_floor
        )
        locked = next(
            (
                (locked_low, locked_high)
                for locked_selection, locked_low, locked_high in request.value_ranges
                if locked_selection == selection
            ),
            None,
        )
        if locked is not None:
            low, high = locked
        elif primary:
            low = low if request.limits.value_min is None else request.limits.value_min
            high = (
                high if request.limits.value_max is None else request.limits.value_max
            )
        if low == high:
            if request.style.logarithmic:
                low, high = low / 1.1, high * 1.1
            else:
                delta = max(abs(low) * 1.0e-6, 1.0e-6)
                low, high = low - delta, high + delta
        low = max(low, request.style.log_floor) if request.style.logarithmic else low
        validate_limits(low, high, request.style.logarithmic)
        return (mcolors.LogNorm if request.style.logarithmic else mcolors.Normalize)(
            vmin=low, vmax=high
        )

    def _render_2d(self, figure, request, specs, context, comparing):
        rows, columns, grid = self._grid(
            figure, len(specs), request, PlotDimension.TWO_D, context, comparing
        )
        axes, colorbars = [], []
        for panel_index, spec in enumerate(specs):
            selection = spec["selection"]
            blocks = spec["blocks"]
            dataset = spec["dataset"]
            row, column = divmod(panel_index, columns)
            axis = self._new_axis(
                figure,
                grid[row, column],
                context,
                sharex=axes[0] if axes else None,
                sharey=axes[0] if axes else None,
            )
            axes.append(axis)
            group_blocks = tuple(
                block
                for candidate in specs
                if candidate["selection"] == selection
                for block in candidate["blocks"]
            )
            norm = self._norm(group_blocks, request, spec["primary"], selection)
            mesh = None
            edges = self._plane_edges(dataset, selection)
            if request.reflection.any and dataset.info.dimension is PlotDimension.TWO_D:
                blocks, edges = reflect_blocks(blocks, edges, request.reflection)
            for block_index, (data, (x_edges, y_edges)) in enumerate(
                zip(blocks, edges)
            ):
                expected = (len(y_edges) - 1, len(x_edges) - 1)
                if data.shape != expected:
                    raise RenderError(
                        f"{selection.variable}, block {block_index}: data shape {data.shape} does not match coordinate shape {expected}"
                    )
                if not request.style.fast_render:
                    mesh = axis.pcolormesh(
                        x_edges,
                        y_edges,
                        data,
                        norm=norm,
                        cmap=context.colormap,
                        shading="flat",
                        rasterized=context.rasterize_mesh,
                    )
            x_limits = (
                min(float(pair[0][0]) for pair in edges),
                max(float(pair[0][-1]) for pair in edges),
            )
            y_limits = (
                min(float(pair[1][0]) for pair in edges),
                max(float(pair[1][-1]) for pair in edges),
            )
            if request.style.fast_render:
                mesh = mpl.cm.ScalarMappable(norm=norm, cmap=context.colormap)
                axis._rshow_raster = {
                    "blocks": blocks,
                    "edges": edges,
                    "norm": norm,
                    "cmap": context.colormap,
                    "image": None,
                }
                axis.set_xlim(*x_limits)
                axis.set_ylim(*y_limits)
            if request.style.show_block_outlines and edges:
                outlines = np.array(
                    [
                        [
                            [x_edges[0], y_edges[0]],
                            [x_edges[-1], y_edges[0]],
                            [x_edges[-1], y_edges[-1]],
                            [x_edges[0], y_edges[-1]],
                            [x_edges[0], y_edges[0]],
                        ]
                        for x_edges, y_edges in edges
                    ]
                )
                axis.add_collection(
                    LineCollection(
                        outlines,
                        colors=context.block_outline_color,
                        linewidths=context.block_outline_width,
                    ),
                    autolim=False,
                )
            if not comparing or spec["run"] == 1:
                colorbar_axis = axis.inset_axes(
                    [
                        1.0 + context.colorbar_padding,
                        0.0,
                        context.colorbar_size,
                        1.0,
                    ]
                )
                colorbar_axis.set_facecolor(context.axes_background)
                colorbar = figure.colorbar(mesh, cax=colorbar_axis)
                colorbar.set_label(typeset_text(selection.variable))
                colorbars.append(colorbar)
            x_label, y_label = self._axis_labels(dataset, selection)
            if column == 0:
                axis.set_ylabel(y_label)
            else:
                axis.tick_params(labelleft=False)
            axis.set_aspect("equal" if request.style.equal_aspect else "auto")
            if comparing and row == 0:
                axis.set_title(typeset_text(self._run_header(dataset, spec["run"])))
            if row < rows - 1:
                axis.tick_params(labelbottom=False)
        self._apply_shared_limits(axes[0], request, True)
        self._set_x_labels(
            axes,
            rows,
            columns,
            self._axis_labels(specs[0]["dataset"], specs[0]["selection"])[0],
        )
        if request.style.fast_render:
            self.refresh_rasters(figure)
        return axes, colorbars

    def _render_3d(self, figure, request, specs, context, comparing):
        rows, columns, grid = self._grid(
            figure, len(specs), request, PlotDimension.THREE_D, context, comparing
        )
        scene_slices = tuple(item for item in request.scene_slices if item.visible)
        if not scene_slices:
            scene_slices = (SceneSlice(request.primary.slice_spec or SliceSpec()),)
        prepared = []
        for spec in specs:
            slice_groups = []
            for scene_slice in scene_slices:
                selection = replace(spec["selection"], slice_spec=scene_slice.spec)
                if hasattr(spec["dataset"], "slice_data"):
                    blocks = spec["dataset"].slice_data(selection)
                else:
                    raise RenderError("Dataset does not provide 3-D slice geometry")
                slice_groups.append((scene_slice, selection, blocks))
            prepared.append((spec, tuple(slice_groups)))

        axes, colorbars = [], []
        for panel_index, (spec, slice_groups) in enumerate(prepared):
            row, column = divmod(panel_index, columns)
            axis = self._new_axis(figure, grid[row, column], context, projection="3d")
            axes.append(axis)
            selection = spec["selection"]
            group_blocks = tuple(
                block.values
                for candidate, candidate_groups in prepared
                if candidate["selection"] == selection
                for _scene_slice, _slice_selection, blocks in candidate_groups
                for block in blocks
            )
            norm = self._norm(group_blocks, request, spec["primary"], selection)
            mappable = mpl.cm.ScalarMappable(norm=norm, cmap=context.colormap)
            scene_vertices = []
            scene_colors = []
            scene_edgecolors = []
            scene_sort_parents = []
            scene_antialiased = []
            slice_positions = [set(), set(), set()]
            for scene_slice, _slice_selection, blocks in slice_groups:
                for block in blocks:
                    slice_positions[block.normal_axis].add(float(block.position))
                    horizontal, vertical = np.meshgrid(
                        block.horizontal_edges,
                        block.vertical_edges,
                    )
                    coordinates = [
                        np.full(horizontal.shape, block.position, dtype=float)
                        for _ in range(3)
                    ]
                    coordinates[block.horizontal_axis] = horizontal
                    coordinates[block.vertical_axis] = vertical
                    colors = context.colormap(norm(block.values))
                    colors[..., 3] *= scene_slice.opacity
                    colors = self._light_3d_colors(colors, block.normal_axis, context)
                    vertices, facecolors = self._surface_faces(coordinates, colors)
                    face_offset = len(scene_vertices)
                    scene_vertices.extend(vertices)
                    scene_colors.extend(facecolors)
                    scene_edgecolors.extend(np.zeros((len(vertices), 4), dtype=float))
                    scene_sort_parents.extend((-1,) * len(vertices))
                    scene_antialiased.extend((False,) * len(vertices))
                    if request.style.show_block_outlines:
                        outline_segments, outline_parents = self._outline_segments(
                            coordinates
                        )
                        outline_color = np.asarray(
                            mcolors.to_rgba(context.block_outline_color), dtype=float
                        )
                        outline_color[3] *= scene_slice.opacity
                        scene_vertices.extend(outline_segments)
                        scene_colors.extend(
                            np.zeros((len(outline_segments), 4), dtype=float)
                        )
                        scene_edgecolors.extend(
                            np.repeat(
                                outline_color[None, :], len(outline_segments), axis=0
                            )
                        )
                        scene_sort_parents.extend(
                            face_offset + parent for parent in outline_parents
                        )
                        scene_antialiased.extend((True,) * len(outline_segments))
            if scene_vertices:
                surfaces = _DepthSortedSceneCollection(
                    scene_vertices,
                    scene_sort_parents,
                    facecolors=np.asarray(scene_colors),
                    edgecolors=np.asarray(scene_edgecolors),
                    linewidths=context.block_outline_width,
                    antialiaseds=np.asarray(scene_antialiased),
                    shade=False,
                    zsort="average",
                    axlim_clip=True,
                )
                surfaces.set_clip_on(False)
                surfaces.set_rasterized(context.rasterize_mesh)
                axis.add_collection3d(surfaces)
            axis._rshow_slice_positions = tuple(
                tuple(sorted(values)) for values in slice_positions
            )
            self._set_3d_bounds(axis, spec["dataset"], request)
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            axis.set_zlabel("z")
            axis.locator_params(axis="both", nbins=context.three_dimensional_max_ticks)
            axis.zaxis.set_major_locator(
                mpl.ticker.MaxNLocator(context.three_dimensional_max_ticks)
            )
            if request.style.equal_aspect:
                extents = tuple(
                    limits[1] - limits[0]
                    for limits in (
                        axis.get_xlim3d(),
                        axis.get_ylim3d(),
                        axis.get_zlim3d(),
                    )
                )
                axis.set_box_aspect(extents, zoom=context.three_dimensional_zoom)
            camera = request.camera
            try:
                axis.view_init(camera.elevation, camera.azimuth, camera.roll)
            except TypeError:
                axis.view_init(camera.elevation, camera.azimuth)
            if comparing and row == 0:
                axis.set_title(
                    typeset_text(self._run_header(spec["dataset"], spec["run"]))
                )
            if not comparing or spec["run"] == 1:
                colorbar = figure.colorbar(
                    mappable,
                    ax=axis,
                    fraction=context.three_dimensional_colorbar_size,
                    pad=context.three_dimensional_colorbar_padding,
                )
                colorbar.set_label(typeset_text(selection.variable))
                colorbars.append(colorbar)
        return axes, colorbars

    @staticmethod
    def _surface_faces(coordinates, colors):
        x, y, z = (np.asarray(values) for values in coordinates)
        vertices = np.stack(
            (
                np.stack((x[:-1, :-1], y[:-1, :-1], z[:-1, :-1]), axis=-1),
                np.stack((x[:-1, 1:], y[:-1, 1:], z[:-1, 1:]), axis=-1),
                np.stack((x[1:, 1:], y[1:, 1:], z[1:, 1:]), axis=-1),
                np.stack((x[1:, :-1], y[1:, :-1], z[1:, :-1]), axis=-1),
            ),
            axis=-2,
        )
        expected = vertices.shape[:2]
        if colors.shape[:2] != expected:
            raise RenderError(
                f"3-D surface colors have shape {colors.shape[:2]}; expected {expected}"
            )
        return vertices.reshape(-1, 4, 3), colors.reshape(-1, 4)

    @staticmethod
    def _light_3d_colors(colors, normal_axis, context):
        if not context.lighting_enabled:
            return colors
        intensity = context.light_ambient + context.light_diffuse * abs(
            context.light_direction[normal_axis]
        )
        lit = np.array(colors, copy=True)
        lit[..., :3] *= intensity
        return lit

    @staticmethod
    def _outline_segments(coordinates):
        x, y, z = coordinates
        rows, columns = x.shape[0] - 1, x.shape[1] - 1
        paths = (
            (
                np.column_stack((x[0, :], y[0, :], z[0, :])),
                tuple(range(columns)),
            ),
            (
                np.column_stack((x[-1, :], y[-1, :], z[-1, :])),
                tuple((rows - 1) * columns + column for column in range(columns)),
            ),
            (
                np.column_stack((x[:, 0], y[:, 0], z[:, 0])),
                tuple(row * columns for row in range(rows)),
            ),
            (
                np.column_stack((x[:, -1], y[:, -1], z[:, -1])),
                tuple(row * columns + columns - 1 for row in range(rows)),
            ),
        )
        return (
            tuple(
                path[index : index + 2]
                for path, _parents in paths
                for index in range(len(path) - 1)
            ),
            tuple(parent for _path, parents in paths for parent in parents),
        )

    @staticmethod
    def _set_3d_bounds(axis, dataset, request):
        bounds = []
        for coordinate_axis in range(3):
            edges = dataset.coordinate_edges(coordinate_axis)
            bounds.append((float(np.nanmin(edges)), float(np.nanmax(edges))))
        camera = request.camera
        for setter, automatic, selected in (
            (axis.set_xlim3d, bounds[0], camera.x_limits),
            (axis.set_ylim3d, bounds[1], camera.y_limits),
            (axis.set_zlim3d, bounds[2], camera.z_limits),
        ):
            setter(*(automatic if selected is None else selected))

    @staticmethod
    def _plane_edges(dataset, selection):
        if hasattr(dataset, "plane_edges"):
            return dataset.plane_edges(selection)
        return tuple(
            (
                coordinate_edges(dataset.x_coordinates[index, :]),
                coordinate_edges(dataset.y_coordinates[index, :]),
            )
            for index in range(len(dataset.x_coordinates))
        )

    @staticmethod
    def _axis_labels(dataset, selection):
        if hasattr(dataset, "axis_labels"):
            return dataset.axis_labels(selection)
        return "x", "y"

    @staticmethod
    def _run_header(dataset, run):
        header = f"Run {'AB'[run]}: {dataset.path.name}"
        if dataset.info.time is not None:
            header += f"  (t={dataset.info.time:.3e} s)"
        return header

    @staticmethod
    def _title(datasets, request):
        if len(datasets) > 1:
            title = "Run comparison"
        else:
            title = datasets[0].path.name
            if datasets[0].info.time is not None:
                title += f"    t = {datasets[0].info.time:.3e} s"
        if (
            datasets[0].info.dimension is PlotDimension.THREE_D
            and request.render_mode is RenderMode.SCENE_3D
        ):
            count = max(
                1, len(tuple(item for item in request.scene_slices if item.visible))
            )
            title += f"    {count} slice{'s' if count != 1 else ''}"
        elif datasets[0].info.dimension is PlotDimension.THREE_D:
            slice_spec = request.primary.slice_spec
            if slice_spec is not None and slice_spec.position is not None:
                title += f"    {slice_spec.plane.value} @ {slice_spec.position:.6g}"
        suffix = getattr(datasets[0], "title_suffix", "")
        return title + suffix

    def reset_layout(self, figure=None):
        if figure is None:
            self._layout_memory.clear()
            self._layout_seen.clear()
            return
        figure_id = id(figure)
        self._layout_memory = {
            key: value
            for key, value in self._layout_memory.items()
            if key[0] != figure_id
        }
        self._layout_seen = {
            key: value
            for key, value in self._layout_seen.items()
            if key[0] != figure_id
        }

    def refresh_rasters(self, figure, dpi=None):
        for axis in figure.axes:
            raster = getattr(axis, "_rshow_raster", None)
            if raster is None:
                continue
            bounds = axis.get_window_extent()
            scale = (dpi or figure.dpi) / figure.dpi
            shape = (
                int(np.clip(bounds.width * scale + 1, 16, MAX_RASTER_PIXELS)),
                int(np.clip(bounds.height * scale + 1, 16, MAX_RASTER_PIXELS)),
            )
            result = rasterize_blocks(
                raster["blocks"],
                raster["edges"],
                axis.get_xlim(),
                axis.get_ylim(),
                shape,
            )
            if result is None:
                continue
            data, extent = result
            if raster["image"] is None:
                raster["image"] = axis.imshow(
                    data,
                    origin="lower",
                    extent=extent,
                    norm=raster["norm"],
                    cmap=raster["cmap"],
                    interpolation="nearest",
                    aspect=axis.get_aspect(),
                    zorder=0,
                )
            else:
                raster["image"].set_data(data)
                raster["image"].set_extent(extent)

    def _apply_shared_limits(self, axis, request, include_y):
        limits = request.limits
        if limits.x_min is not None or limits.x_max is not None:
            axis.set_xlim(left=limits.x_min, right=limits.x_max)
        if include_y and (limits.y_min is not None or limits.y_max is not None):
            axis.set_ylim(bottom=limits.y_min, top=limits.y_max)

    def _set_x_labels(self, axes, rows, columns, label):
        for index, axis in enumerate(axes):
            row, _ = divmod(index, columns)
            if row == rows - 1:
                axis.set_xlabel(label)

    def _finish(self, figure, axes, colorbars, title, context):
        for axis in axes:
            self._style_data_axis(axis, context)
        for colorbar in colorbars:
            self._style_colorbar(colorbar, context)
        title_artist = figure.suptitle(
            typeset_text(title),
            y=context.title_y,
            fontsize=context.title_size,
            fontweight=context.title_weight,
            color=context.title_color,
        )
        self._set_font_family(title_artist, context.font_family)
        if figure.canvas is not None:
            # Text extents need only a renderer, not a rasterized frame.
            renderer = figure.canvas.get_renderer()
            for _ in range(6):
                if (
                    title_artist.get_window_extent(renderer).width
                    <= 0.96 * figure.bbox.width
                ):
                    break
                title_artist.set_fontsize(title_artist.get_fontsize() * 0.9)
            size = tuple(round(value, 3) for value in figure.get_size_inches())
            projections = tuple(getattr(axis, "name", None) for axis in axes)
            axis_layout = tuple((axis.get_xlabel(), axis.get_ylabel()) for axis in axes)
            structure = (
                id(figure),
                projections,
                axis_layout,
                len(colorbars),
                size,
            )
            is_3d = any(projection == "3d" for projection in projections)
            remembered = self._layout_memory.get(structure)
            signature = (
                None
                if is_3d
                else self._layout_signature(figure, axes, colorbars, context)
            )
            if (
                signature is not None
                and remembered is not None
                and len(remembered) == len(axes)
                and signature in self._layout_seen.get(structure, ())
            ):
                # Everything that determines the layout (label strings, limits that
                # affect aspect, fonts, canvas size) matches a frame laid out
                # earlier, so tight_layout would reproduce the remembered
                # positions. Reuse them and skip the expensive measuring passes.
                for axis, position in zip(axes, remembered):
                    axis.set_position(position)
                return title_artist
            if not is_3d:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    figure.tight_layout(
                        rect=(0.02, 0.02, 0.98, context.title_y - 0.03), pad=0.6
                    )
                self._fit_inset_colorbars(figure, axes, colorbars)
            positions = [axis.get_position().frozen() for axis in axes]
            if remembered is not None:
                stable = []
                for current, previous in zip(positions, remembered):
                    left = max(current.x0, previous.x0)
                    bottom = max(current.y0, previous.y0)
                    right = min(current.x1, previous.x1)
                    top = min(current.y1, previous.y1)
                    stable.append(
                        Bbox.from_extents(left, bottom, right, top)
                        if right > left and top > bottom
                        else current
                    )
                positions = stable
            self._layout_memory[structure] = positions
            if signature is not None:
                self._layout_seen.setdefault(structure, set()).add(signature)
            for axis, position in zip(axes, positions):
                axis.set_position(position)
        return title_artist

    @staticmethod
    def _axis_label_text(axis):
        """Tick label strings (and offset text) an axis would draw, without drawing."""
        parts = []
        for locator, formatter in (
            (axis.get_major_locator(), axis.get_major_formatter()),
            (axis.get_minor_locator(), axis.get_minor_formatter()),
        ):
            if isinstance(formatter, NullFormatter):
                parts.append(None)
                continue
            locations = locator()
            parts.append(
                (tuple(formatter.format_ticks(locations)), formatter.get_offset())
            )
        return tuple(parts)

    @staticmethod
    def _layout_signature(figure, axes, colorbars, context):
        """Hashable summary of everything that determines the tight layout.

        Layout depends on text extents, so the signature holds the strings that will
        be drawn (axis labels, tick labels, offset text), the fonts (via ``context``),
        the canvas geometry, and the view limits whenever an equal aspect ratio makes
        the axes box depend on them. Returns ``None`` if it cannot be computed, which
        simply disables reuse.
        """
        try:
            # The colormap object never affects text extents (and its repr embeds an
            # address that changes every frame), so leave it out of the key.
            parts = [
                figure.dpi,
                mpl.rcParams["text.usetex"],
                mpl.rcParams["mathtext.fontset"],
                tuple(figure.get_size_inches()),
                repr(replace(context, colormap=None)),
            ]
            for axis in (*axes, *(colorbar.ax for colorbar in colorbars)):
                aspect = axis.get_aspect()
                parts.append(
                    (
                        axis.get_xlabel(),
                        axis.get_ylabel(),
                        axis.get_title(),
                        aspect,
                        (
                            None
                            if aspect == "auto"
                            else (tuple(axis.get_xlim()), tuple(axis.get_ylim()))
                        ),
                        RshowRenderer._axis_label_text(axis.xaxis),
                        RshowRenderer._axis_label_text(axis.yaxis),
                    )
                )
            hash(tuple(parts))
            return tuple(parts)
        except Exception:
            return None

    @staticmethod
    def _layout_pass(figure):
        """Update artist geometry for measuring without rasterizing the figure.

        ``Figure.draw_without_rendering`` (Matplotlib >= 3.5) runs the same layout
        and tick updates as a draw but skips the pixel work, which dominates the
        cost of a full ``canvas.draw()``.
        """
        layout = getattr(figure, "draw_without_rendering", None)
        if callable(layout):
            layout()
        else:
            figure.canvas.draw()
        return figure.canvas.get_renderer()

    @staticmethod
    def _fit_inset_colorbars(figure, axes, colorbars):
        if not colorbars:
            return
        for _ in range(3):
            renderer = RshowRenderer._layout_pass(figure)
            target_right = figure.bbox.x1 - max(6.0, 0.01 * figure.bbox.width)
            adjusted = False
            for colorbar in colorbars:
                overflow = colorbar.ax.get_tightbbox(renderer).x1 - target_right
                if overflow <= 0.5:
                    continue
                parent = next(
                    (axis for axis in axes if colorbar.ax in axis.child_axes),
                    None,
                )
                if parent is None:
                    continue
                position = parent.get_position().frozen()
                reduction = overflow / figure.bbox.width
                width = position.width - reduction
                if width <= 0.05:
                    continue
                parent.set_position(
                    Bbox.from_bounds(position.x0, position.y0, width, position.height)
                )
                adjusted = True
            if not adjusted:
                break

    def _style_data_axis(self, axis, context):
        axis.set_facecolor(context.axes_background)
        axis.set_prop_cycle(cycler(color=context.line_palette))
        if context.show_minor_ticks:
            axis.minorticks_on()
        else:
            axis.minorticks_off()
        axis.tick_params(
            axis="both",
            which="major",
            colors=context.tick_color,
            labelcolor=context.tick_color,
            labelsize=context.tick_label_size,
            length=context.major_tick_length,
            width=context.major_tick_width,
            direction=context.tick_direction,
            top=context.show_top_ticks,
            right=context.show_right_ticks,
        )
        axis.tick_params(
            axis="both",
            which="minor",
            colors=context.tick_color,
            labelcolor=context.tick_color,
            length=context.minor_tick_length,
            width=context.minor_tick_width,
            direction=context.tick_direction,
            top=context.show_top_ticks,
            right=context.show_right_ticks,
        )
        axis_objects = [axis.xaxis, axis.yaxis]
        if hasattr(axis, "zaxis"):
            axis_objects.append(axis.zaxis)
        for axis_object in axis_objects:
            formatter = axis_object.get_major_formatter()
            if hasattr(formatter, "set_useMathText"):
                formatter.set_useMathText(context.use_math_text)
            if hasattr(formatter, "set_powerlimits"):
                formatter.set_powerlimits(context.scientific_limits)
        for spine in axis.spines.values():
            spine.set_color(context.spine_color)
            spine.set_linewidth(context.spine_width)
        for label in (axis.xaxis.label, axis.yaxis.label):
            self._style_text(
                label,
                context.axis_label_color,
                context.axis_label_size,
                context.font_family,
                context.axis_label_weight,
            )
        self._style_text(
            axis.title,
            context.text_color,
            context.title_size,
            context.font_family,
            context.title_weight,
        )
        for label in axis.get_xticklabels() + axis.get_yticklabels():
            self._style_text(
                label, context.tick_color, context.tick_label_size, context.font_family
            )
        for offset in (axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text()):
            self._style_text(
                offset, context.tick_color, context.tick_label_size, context.font_family
            )
        if context.grid_visible:
            axis.grid(
                True,
                axis=context.grid_axis,
                which=context.grid_which,
                color=context.grid_color,
                linestyle=context.grid_line_style,
                linewidth=context.grid_line_width,
                alpha=context.grid_alpha,
            )
        else:
            axis.grid(False, axis="both", which="both")

    def _style_colorbar(self, colorbar, context):
        axis = colorbar.ax
        axis.set_facecolor(context.axes_background)
        colorbar.outline.set_edgecolor(context.colorbar_outline_color)
        colorbar.outline.set_linewidth(context.colorbar_outline_width)
        axis.tick_params(
            axis="both",
            which="major",
            colors=context.tick_color,
            labelcolor=context.tick_color,
            labelsize=context.colorbar_tick_size,
            length=context.major_tick_length,
            width=context.major_tick_width,
        )
        axis.tick_params(
            axis="both",
            which="minor",
            colors=context.tick_color,
            labelcolor=context.tick_color,
            length=context.minor_tick_length,
            width=context.minor_tick_width,
        )
        for spine in axis.spines.values():
            spine.set_color(context.colorbar_outline_color)
            spine.set_linewidth(context.colorbar_outline_width)
        for label in (axis.xaxis.label, axis.yaxis.label):
            self._style_text(
                label,
                context.axis_label_color,
                context.colorbar_label_size,
                context.font_family,
                context.axis_label_weight,
            )
        for label in axis.get_xticklabels() + axis.get_yticklabels():
            self._style_text(
                label,
                context.tick_color,
                context.colorbar_tick_size,
                context.font_family,
            )
        for offset in (axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text()):
            self._style_text(
                offset,
                context.tick_color,
                context.colorbar_tick_size,
                context.font_family,
            )

    def _style_text(self, artist, color, size, family, weight=None):
        artist.set_color(color)
        artist.set_fontsize(size)
        if family:
            artist.set_fontfamily(family)
        if weight is not None:
            artist.set_fontweight(weight)

    def _set_font_family(self, artist, family):
        if family:
            artist.set_fontfamily(family)
