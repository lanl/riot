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
from .numberformat import bounded_formatter_like
from .lineout import LineoutView, reflect_blocks, reflected_extent
from .texfonts import custom_text, typeset_text
from .models import (
    DEFAULT_LINE_COLORS,
    LineoutSpec,
    PanelLayout,
    PanelMargins,
    PanelSettings,
    PanelSpec,
    PlotDimension,
    PlotRequest,
    RenderMode,
    RenderResult,
    SceneSlice,
    SliceSpec,
)
from .ranges import (
    widen_degenerate_range,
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


class _FigureTitle:
    """Stands in for the figure's suptitle when checking text for overlaps."""

    def __init__(self, text):
        self.text = text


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
        self._manual_layouts = {}
        self._applied_layouts = {}
        self._layout_key = None
        self._run_labels = ()
        self._auto_layout = None
        self._text_fit = {}
        self._hold_text = False
        self._held_scales = {}
        self._text_groups = []
        self._edge_start = 1 << 30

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
        extra_datasets=(),
        run_labels=(),
    ) -> RenderResult:
        """Draw ``dataset`` (and any ``extra_datasets``) for ``request``.

        Several datasets share every panel: images get one axis per dataset, line
        plots overlay them with a legend. ``run_labels`` name them (default A, B,
        ...). ``comparison_dataset`` is a single extra dataset, kept for older callers.
        """
        try:
            self._detect_manual_layout(figure)
            extras = tuple(extra_datasets)
            if comparison_dataset is not None:
                extras += (comparison_dataset,)
            base_datasets = (dataset, *extras)
            self._run_labels = tuple(run_labels) + tuple(
                self._default_run_label(index)
                for index in range(len(run_labels), len(base_datasets))
            )
            dimension = dataset.info.dimension
            if any(item.info.dimension is not dimension for item in base_datasets):
                raise RenderError("Compared dumps must have the same dimensionality")
            scene_mode = (
                dimension is PlotDimension.THREE_D
                and request.render_mode is RenderMode.SCENE_3D
            )
            panels = self._panels(request, dimension)
            visible = [panel for panel in panels if not panel.settings.hidden]
            runs = len(base_datasets)
            comparing = runs > 1
            title = self._title(base_datasets, request)
            if not visible:
                return self._render_nothing(
                    figure, request, canvas_size, dimension, title
                )
            panel_datasets = []
            for panel in visible:
                settings = panel.settings
                if (
                    settings.as_lineout
                    and dimension is PlotDimension.TWO_D
                    and not scene_mode
                ):
                    # A lineout is a 1-D dataset view of the 2-D dump(s).
                    panel_datasets.append(
                        tuple(
                            LineoutView(item, settings.lineout, settings.reflection)
                            for item in base_datasets
                        )
                    )
                else:
                    panel_datasets.append(base_datasets)
            suffixes = []
            for datasets in panel_datasets:
                suffix = getattr(datasets[0], "title_suffix", "").strip()
                if suffix and suffix not in suffixes:
                    suffixes.append(suffix)
            if suffixes:
                title = "   ·   ".join([title, *suffixes])
            kinds = [
                "line" if datasets[0].info.dimension is PlotDimension.ONE_D else "image"
                for datasets in panel_datasets
            ]
            first_image = next(
                (
                    index
                    for index, kind in enumerate(kinds)
                    if kind == "image" and not scene_mode
                ),
                None,
            )
            self._grid_panel_aspect = (
                1.0
                if scene_mode
                else (
                    None
                    if first_image is None
                    else self._panel_aspect(
                        panel_datasets[first_image][0], visible[first_image]
                    )
                )
            )
            axis_count = sum(
                runs if comparing and kind == "image" else 1 for kind in kinds
            )
            context = self._context(
                request,
                canvas_size,
                axis_count,
                self._grid_panel_aspect,
            )
            specs = []
            for index, (panel, datasets, kind) in enumerate(
                zip(visible, panel_datasets, kinds)
            ):
                colormap = self._build_colormap(
                    panel.settings.colormap, request.style.appearance.colors
                )
                for run, selected_dataset in enumerate(datasets):
                    specs.append(
                        {
                            "selection": panel.selection,
                            "settings": panel.settings,
                            "locked": panel.locked_range,
                            "colormap": colormap,
                            "kind": kind,
                            "dataset": selected_dataset,
                            "blocks": (
                                ()
                                if scene_mode
                                else selected_dataset.select_blocks(panel.selection)
                            ),
                            "panel": index,
                            "primary": index == 0,
                            "run": run,
                        }
                    )
            figure.clear()
            figure.patch.set_facecolor(context.figure_background)
            if scene_mode:
                first = visible[0].settings
                scene_request = replace(
                    request,
                    style=replace(
                        request.style,
                        show_block_outlines=first.show_block_outlines,
                        equal_aspect=first.equal_aspect,
                        logarithmic=first.logarithmic,
                    ),
                )
                context = replace(context, colormap=specs[0]["colormap"])
                axes, colorbars = self._render_3d(
                    figure, scene_request, specs, context, runs
                )
            else:
                axes, colorbars = self._render_panels(
                    figure, request, specs, context, runs
                )
            title_artist = self._finish(
                figure,
                axes,
                colorbars,
                title,
                context,
                request.style.show_figure_title,
            )
            if request.style.fast_render:
                self.refresh_rasters(figure)
            artifacts = RenderArtifacts(
                figure,
                tuple(axes),
                tuple(colorbars),
                title_artist,
                (
                    dimension
                    if first_image is not None or scene_mode
                    else PlotDimension.ONE_D
                ),
            )
            if self._customizer is not None:
                try:
                    self._customizer(artifacts, request)
                except Exception as exc:
                    raise RenderError(f"Render customizer failed: {exc}") from exc
            self._applied_layouts[id(figure)] = (
                self._layout_key,
                self._layout_params(figure),
                self._auto_layout,
            )
            return RenderResult(len(axes), artifacts.dimension, title)
        except InvalidStyleError:
            raise
        except RenderError:
            raise
        except Exception as exc:
            raise RenderError(str(exc)) from exc

    @staticmethod
    def _panels(request: PlotRequest, dimension) -> tuple[PanelSpec, ...]:
        """Return the request's panels, deriving them from request-wide fields if needed."""
        if request.panels:
            return tuple(request.panels)
        style = request.style
        lineout = (
            request.render_mode is RenderMode.LINEOUT_1D
            and request.lineout is not None
            and dimension is PlotDimension.TWO_D
        )
        base = PanelSettings(
            colormap=style.colormap,
            logarithmic=style.logarithmic,
            show_block_outlines=style.show_block_outlines,
            equal_aspect=style.equal_aspect,
            as_lineout=lineout,
            lineout=request.lineout if request.lineout is not None else LineoutSpec(),
            reflection=request.reflection,
        )
        line = lineout or dimension is PlotDimension.ONE_D
        panels = []
        for index, selection in enumerate(
            (request.primary, *request.additional_panels)
        ):
            limits = request.limits
            if index:
                # Value limits belong to the primary panel; a line's y range is its own.
                limits = replace(
                    limits,
                    y_min=None if line else limits.y_min,
                    y_max=None if line else limits.y_max,
                    value_min=None,
                    value_max=None,
                )
            locked = next(
                (
                    (low, high)
                    for locked_selection, low, high in request.value_ranges
                    if locked_selection == selection
                ),
                None,
            )
            panels.append(PanelSpec(selection, replace(base, limits=limits), locked))
        return tuple(panels)

    def _render_nothing(self, figure, request, canvas_size, dimension, title):
        context = self._context(request, canvas_size, 1, None)
        figure.clear()
        figure.patch.set_facecolor(context.figure_background)
        text = figure.text(
            0.5,
            0.5,
            "All panels are hidden",
            ha="center",
            va="center",
            color=context.text_color,
            fontsize=context.tick_label_size,
        )
        self._set_font_family(text, context.font_family)
        return RenderResult(0, dimension, title)

    @staticmethod
    def _build_colormap(name, colors):
        try:
            colormap = mpl.colormaps.get_cmap(name).copy()
        except Exception as exc:
            raise InvalidStyleError(f"colormap is invalid: {name!r}") from exc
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
        return colormap

    def _context(self, request, canvas_size, panel_count=1, panel_aspect=None):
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
                panel_aspect,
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
        colormap = self._build_colormap(style.colormap, colors)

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

    def _grid(self, figure, count, request, dimension, context, runs=1):
        comparing = runs > 1
        width, height = figure.get_size_inches()
        if dimension is PlotDimension.ONE_D:
            margins = context.one_dimensional_margins
        elif dimension is PlotDimension.THREE_D:
            margins = context.three_dimensional_margins
        else:
            margins = context.two_dimensional_margins
        window_aspect = width / max(height, 0.1)
        grid_margins = (
            margins.right - margins.left,
            margins.top - margins.bottom,
            margins.horizontal_space,
            margins.vertical_space,
        )
        panel_aspect = getattr(self, "_grid_panel_aspect", None)
        # Without a figure title the band above the panels is free for the plots; a
        # little less when panels carry their own run headers.
        top = margins.top
        if not request.style.show_figure_title:
            boost = 0.03 if comparing and dimension is not PlotDimension.ONE_D else 0.05
            # Leave room above the plot for half of the top tick label (and run headers).
            top = max(top, min(top + boost, 0.95 if boost == 0.03 else 0.965))
        if comparing:
            # ``count`` panels come in A/B pairs (selection-major). The layout
            # selector arranges them like any other panels. Automatic layout picks
            # the grid with the largest plots whose rows hold whole A/B pairs.
            layout = request.style.panel_layout
            if layout is PanelLayout.HORIZONTAL:
                rows, columns = 1, count
            elif layout is PanelLayout.VERTICAL:
                rows, columns = count, 1
            else:
                rows, columns = panel_grid(
                    count,
                    layout,
                    window_aspect,
                    panel_aspect,
                    grid_margins,
                    allow_column_counts=lambda columns: columns == 1
                    or columns % runs == 0,
                )
        else:
            rows, columns = panel_grid(
                count,
                request.style.panel_layout,
                window_aspect,
                panel_aspect,
                grid_margins,
            )
        # The margins go on the figure rather than on the gridspec: Matplotlib's
        # tight layout ignores gridspecs with their own parameters, and tight layout
        # is what lets panels grow into space that labels, ticks, or colorbars that
        # are switched off no longer need.
        self._layout_key = dimension.name
        figure.subplots_adjust(
            left=margins.left,
            right=margins.right,
            bottom=margins.bottom,
            top=top,
            hspace=margins.vertical_space,
            wspace=margins.horizontal_space,
        )
        return rows, columns, figure.add_gridspec(rows, columns)

    def _new_axis(self, figure, subplot_spec, context, **kwargs):
        axis = figure.add_subplot(subplot_spec, **kwargs)
        axis.set_facecolor(context.axes_background)
        axis.set_prop_cycle(cycler(color=context.line_palette))
        return axis

    def _norm(self, blocks, request, settings, locked=None):
        logarithmic = settings.logarithmic
        low, high = finite_range(blocks, logarithmic, request.style.log_floor)
        if locked is not None:
            low, high = locked
        else:
            limits = settings.limits
            low = low if limits.value_min is None else limits.value_min
            high = high if limits.value_max is None else limits.value_max
        low, high = widen_degenerate_range(low, high, logarithmic)
        low = max(low, request.style.log_floor) if logarithmic else low
        validate_limits(low, high, logarithmic)
        return (mcolors.LogNorm if logarithmic else mcolors.Normalize)(
            vmin=low, vmax=high
        )

    @staticmethod
    def _share_keys(spec):
        """Return keys deciding which panels link their x and y axes.

        Panels share an axis only when they show the same coordinate with the same
        limits (and, for images, the same reflection and aspect), so panning one
        moves the others that are comparable but never forces unlike panels together.
        """
        settings = spec["settings"]
        limits = settings.limits
        if spec["kind"] == "line":
            label = getattr(spec["dataset"], "axis_label", "x")
            return ("line", label, limits.x_min, limits.x_max), None
        shape = (settings.reflection, settings.equal_aspect)
        return (
            ("image", shape, limits.x_min, limits.x_max),
            ("image", shape, limits.y_min, limits.y_max),
        )

    def _render_panels(self, figure, request, specs, context, runs):
        """Draw every visible panel; images and line plots may be mixed.

        With several datasets (``runs``) an image panel takes one axis per dataset,
        while a line panel overlays them all on one axis.
        """
        comparing = runs > 1
        kinds = {spec["kind"] for spec in specs}
        all_images = kinds == {"image"}
        dimension = PlotDimension.TWO_D if "image" in kinds else PlotDimension.ONE_D
        axis_total = sum(
            1 for spec in specs if not (spec["kind"] == "line" and spec["run"] > 0)
        )
        pairs = comparing and all_images
        rows, columns, grid = self._grid(
            figure, axis_total, request, dimension, context, runs if pairs else 1
        )
        paired_rows = bool(pairs and columns == runs and rows * runs == axis_total)
        axes, colorbars, placed = [], [], {}
        leaders = {}
        panel_axes = {}
        for spec in specs:
            settings = spec["settings"]
            selection = spec["selection"]
            blocks = spec["blocks"]
            dataset = spec["dataset"]
            line = spec["kind"] == "line"
            second_run = line and spec["run"] > 0
            if second_run:
                axis = panel_axes[spec["panel"]]
            else:
                index = len(axes)
                row, column = divmod(index, columns)
                x_key, y_key = self._share_keys(spec)
                axis = self._new_axis(
                    figure,
                    grid[row, column],
                    context,
                    sharex=leaders.get(("x", x_key)),
                    sharey=None if y_key is None else leaders.get(("y", y_key)),
                )
                leaders.setdefault(("x", x_key), axis)
                if y_key is not None:
                    leaders.setdefault(("y", y_key), axis)
                axes.append(axis)
                axis._rshow_decor = settings
                panel_axes[spec["panel"]] = axis
                placed[index] = (row, column, x_key, y_key, spec)
            group_blocks = tuple(
                block
                for candidate in specs
                if candidate["panel"] == spec["panel"]
                for block in candidate["blocks"]
            )
            if line:
                self._draw_line(axis, request, spec, group_blocks, context, second_run)
            else:
                row, column = divmod(len(axes) - 1, columns)
                colorbar = self._draw_image(
                    figure, axis, request, spec, group_blocks, context, runs
                )
                if colorbar is not None:
                    colorbars.append(colorbar)
                if comparing and (not paired_rows or row == 0):
                    self._set_header(
                        figure, axis, self._run_header(dataset, spec["run"]), context
                    )
        if comparing and "line" in kinds:
            first_line = next(
                axis
                for axis, spec in zip(
                    axes, (placed[index][4] for index in range(len(axes)))
                )
                if spec["kind"] == "line"
            )
            labels = [typeset_text(self._run_labels[run]) for run in range(runs)]
            handles = [
                Line2D(
                    [0],
                    [0],
                    color=self._run_color(context, run),
                    linewidth=context.data_line_width,
                )
                for run in range(runs)
            ]
            # One legend (on the first line panel) identifies the runs for every panel.
            legend = first_line.legend(
                handles,
                labels,
                loc="best",
                frameon=False,
                fontsize=max(context.tick_label_size * 0.85, 1.0),
                labelcolor=context.text_color,
            )
            for text in legend.get_texts():
                self._set_font_family(text, context.font_family)
        self._finish_panel_axes(axes, placed, rows, columns)
        if request.style.fast_render:
            self.refresh_rasters(figure)
        return axes, colorbars

    def _finish_panel_axes(self, axes, placed, rows, columns):
        """Apply each panel's own limits and place shared tick and axis labels."""
        total = len(axes)
        for index, axis in enumerate(axes):
            row, column, x_key, y_key, spec = placed[index]
            limits = spec["settings"].limits
            line = spec["kind"] == "line"
            if limits.x_min is not None or limits.x_max is not None:
                axis.set_xlim(left=limits.x_min, right=limits.x_max)
            if not line and (limits.y_min is not None or limits.y_max is not None):
                axis.set_ylim(bottom=limits.y_min, top=limits.y_max)
            below = index + columns
            shares_below = below < total and placed[below][2] == x_key
            labels = spec["settings"].show_axis_labels
            if shares_below:
                axis.tick_params(labelbottom=False)
            elif labels:
                axis.set_xlabel(
                    getattr(spec["dataset"], "axis_label", "x")
                    if line
                    else self._axis_labels(spec["dataset"], spec["selection"])[0]
                )
            custom = spec["settings"].y_label.strip()
            shares_left = (
                not line
                and column > 0
                and placed[index - 1][3] == y_key
                and placed[index - 1][4]["kind"] == "image"
            )
            if shares_left:
                axis.tick_params(labelleft=False)
            elif labels:
                if line:
                    text = custom_text(custom) if custom else self._field_label(spec)
                elif custom:
                    text = custom_text(custom)
                else:
                    text = self._axis_labels(spec["dataset"], spec["selection"])[1]
                axis.set_ylabel(text)

    @staticmethod
    def _apply_decor(axis):
        """Hide tick labels and/or tick marks as the axes' panel settings ask."""
        settings = getattr(axis, "_rshow_decor", None)
        if settings is None:
            return
        if not settings.show_tick_labels:
            axis.tick_params(
                axis="both",
                which="both",
                labelbottom=False,
                labeltop=False,
                labelleft=False,
                labelright=False,
            )
            for offset in (axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text()):
                offset.set_visible(False)
        if not settings.show_ticks:
            axis.minorticks_off()
            axis.tick_params(
                axis="both",
                which="both",
                length=0,
                top=False,
                bottom=False,
                left=False,
                right=False,
            )

    @staticmethod
    def _field_label(spec):
        """Label of a panel's field: its custom name if set, else the variable."""
        name = spec["settings"].name.strip()
        return custom_text(name) if name else typeset_text(spec["selection"].variable)

    def _draw_line(self, axis, request, spec, group_blocks, context, second_run):
        settings = spec["settings"]
        selection = spec["selection"]
        blocks = spec["blocks"]
        dataset = spec["dataset"]
        style = request.style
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
            if not style.fast_render:
                axis.plot(
                    x,
                    data,
                    color=self._run_color(context, spec["run"]),
                    linewidth=context.data_line_width,
                )
            if (
                settings.show_block_outlines
                and not style.fast_render
                and not second_run
            ):
                for edge in (edges[0], edges[-1]):
                    axis.axvline(
                        edge,
                        color=context.block_outline_color,
                        linewidth=context.block_outline_width,
                    )
        block_series.sort(key=lambda series: series[0])
        if style.fast_render:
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
                color=self._run_color(context, spec["run"]),
                linewidth=context.data_line_width,
            )
            if settings.show_block_outlines and not second_run:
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
                        color=self._run_color(context, spec["run"]),
                        linewidth=context.data_line_width,
                    )
        if second_run:
            return
        logarithmic = settings.logarithmic
        axis.set_yscale("log" if logarithmic else "linear")
        low, high = line_y_limits(group_blocks, logarithmic, style.log_floor)
        limits = settings.limits
        if limits.y_min is not None or limits.y_max is not None:
            low = low if limits.y_min is None else limits.y_min
            high = high if limits.y_max is None else limits.y_max
        validate_limits(low, high, logarithmic)
        axis.set_ylim(low, high)

    def _draw_image(self, figure, axis, request, spec, group_blocks, context, runs):
        settings = spec["settings"]
        selection = spec["selection"]
        blocks = spec["blocks"]
        dataset = spec["dataset"]
        style = request.style
        colormap = spec["colormap"]
        norm = self._norm(group_blocks, request, settings, spec["locked"])
        mesh = None
        edges = self._plane_edges(dataset, selection)
        if settings.reflection.any and dataset.info.dimension is PlotDimension.TWO_D:
            blocks, edges = reflect_blocks(blocks, edges, settings.reflection)
        for block_index, (data, (x_edges, y_edges)) in enumerate(zip(blocks, edges)):
            expected = (len(y_edges) - 1, len(x_edges) - 1)
            if data.shape != expected:
                raise RenderError(
                    f"{selection.variable}, block {block_index}: data shape {data.shape} does not match coordinate shape {expected}"
                )
            if not style.fast_render:
                mesh = axis.pcolormesh(
                    x_edges,
                    y_edges,
                    data,
                    norm=norm,
                    cmap=colormap,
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
        if style.fast_render:
            mesh = mpl.cm.ScalarMappable(norm=norm, cmap=colormap)
            axis._rshow_raster = {
                "blocks": blocks,
                "edges": edges,
                "norm": norm,
                "cmap": colormap,
                "image": None,
            }
            axis.set_xlim(*x_limits)
            axis.set_ylim(*y_limits)
        if settings.show_block_outlines and edges:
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
        colorbar = None
        if settings.show_colorbar and spec["run"] == runs - 1:
            colorbar_axis = axis.inset_axes(
                [1.0 + context.colorbar_padding, 0.0, context.colorbar_size, 1.0]
            )
            colorbar_axis.set_facecolor(context.axes_background)
            colorbar = figure.colorbar(mesh, cax=colorbar_axis)
            colorbar.set_label(self._field_label(spec))
            colorbar.ax._rshow_decor = settings
        axis.set_aspect("equal" if settings.equal_aspect else "auto")
        return colorbar

    def _render_3d(self, figure, request, specs, context, runs):
        comparing = runs > 1
        rows, columns, grid = self._grid(
            figure, len(specs), request, PlotDimension.THREE_D, context, runs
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
            norm = self._norm(group_blocks, request, spec["settings"], spec["locked"])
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
            if comparing and (
                row == 0 or not (columns == runs and rows * runs == len(specs))
            ):
                self._set_header(
                    figure,
                    axis,
                    self._run_header(spec["dataset"], spec["run"]),
                    context,
                )
            if spec["run"] == runs - 1:
                colorbar = figure.colorbar(
                    mappable,
                    ax=axis,
                    fraction=context.three_dimensional_colorbar_size,
                    pad=context.three_dimensional_colorbar_padding,
                )
                colorbar.set_label(self._field_label(spec))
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

    def _panel_aspect(self, dataset, panel):
        """Width/height an image panel needs to show its data undistorted, or ``None``.

        Automatic panel layout uses this to pick the grid with the largest plots:
        equal-aspect images want the domain's shape, a 3-D scene a roughly cubic
        box, and line plots can take any shape.
        """
        settings = panel.settings
        if dataset.info.dimension is PlotDimension.ONE_D or not settings.equal_aspect:
            return None
        try:
            edges = self._plane_edges(dataset, panel.selection)
            x_min = min(float(pair[0][0]) for pair in edges)
            x_max = max(float(pair[0][-1]) for pair in edges)
            y_min = min(float(pair[1][0]) for pair in edges)
            y_max = max(float(pair[1][-1]) for pair in edges)
            if (
                dataset.info.dimension is PlotDimension.TWO_D
                and settings.reflection.any
            ):
                x_min, x_max, y_min, y_max = reflected_extent(
                    (x_min, x_max, y_min, y_max), settings.reflection
                )
            limits = settings.limits
            if limits.x_min is not None and limits.x_max is not None:
                x_min, x_max = limits.x_min, limits.x_max
            if limits.y_min is not None and limits.y_max is not None:
                y_min, y_max = limits.y_min, limits.y_max
            width, height = abs(x_max - x_min), abs(y_max - y_min)
            if not (np.isfinite(width) and np.isfinite(height)):
                return None
            if height <= 0 or width <= 0:
                return None
            return width / height
        except Exception:
            return None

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

    def _set_header(self, figure, axis, raw, context):
        """Title a panel with its run header (a single short line)."""
        axis.set_title(typeset_text(raw))

    @staticmethod
    def _default_run_label(index: int) -> str:
        return f"Run {chr(ord('A') + index % 26)}"

    def _run_header(self, dataset, run):
        # Panels carry only the dataset's short name; the dump names, times and
        # positions are shown by the front end (and by the figure title when it is
        # switched on).
        return self._wrap_label(self._run_labels[run])

    @staticmethod
    def _wrap_label(label: str, width: int = 24, longest: int = 30) -> str:
        """Fit a dataset name in a panel header without cutting names apart.

        A name made of several directories is wrapped onto lines at the ``/``
        separators instead of being truncated. Only a single path component longer
        than ``longest`` characters is shortened, in the middle.
        """
        parts = [
            (
                part
                if len(part) <= longest
                else part[: longest // 2 - 1] + "…" + part[-(longest // 2 - 1) :]
            )
            for part in label.split("/")
        ]
        lines, current = [], ""
        for index, part in enumerate(parts):
            piece = part + ("/" if index < len(parts) - 1 else "")
            if current and len(current) + len(piece) > width:
                lines.append(current)
                current = piece
            else:
                current += piece
        lines.append(current)
        return "\n".join(lines)

    @staticmethod
    def _run_color(context, run):
        palette = context.line_palette
        return palette[run % len(palette)]

    def render_message(self, figure, text: str) -> RenderResult:
        """Replace the figure's content with a centred message."""
        figure.clear()
        figure.text(0.5, 0.5, text, ha="center", va="center")
        return RenderResult(0, PlotDimension.TWO_D, text)

    def _title(self, datasets, request):
        """Describe what is plotted: dump names and times, slice or lineout position."""

        def describe(dataset):
            text = dataset.path.name
            if dataset.info.time is not None:
                text += f", t = {dataset.info.time:.3e} s"
            return text

        if len(datasets) > 1:
            parts = [
                f"{self._run_labels[index]}: {describe(dataset)}"
                for index, dataset in enumerate(datasets)
            ]
        else:
            parts = [describe(datasets[0])]
        if (
            datasets[0].info.dimension is PlotDimension.THREE_D
            and request.render_mode is RenderMode.SCENE_3D
        ):
            count = max(
                1, len(tuple(item for item in request.scene_slices if item.visible))
            )
            parts.append(f"{count} slice{'s' if count != 1 else ''}")
        elif datasets[0].info.dimension is PlotDimension.THREE_D:
            slice_spec = request.primary.slice_spec
            if slice_spec is not None and slice_spec.position is not None:
                parts.append(f"{slice_spec.plane.value} @ {slice_spec.position:.6g}")
        suffix = getattr(datasets[0], "title_suffix", "").strip()
        if suffix:
            parts.append(suffix)
        return "   ·   ".join(parts)

    def hold_text_scales(self, enabled: bool) -> None:
        """Keep text sizes steady between frames (for playback and movies).

        While enabled, the shrink applied to a figure's text to avoid overlaps is
        remembered per layout and never relaxed, so fonts do not jump as tick
        labels change from frame to frame. Disabling forgets it.
        """
        self._hold_text = bool(enabled)
        self._held_scales.clear()

    def reset_layout(self, figure=None):
        if figure is None:
            self._layout_memory.clear()
            self._layout_seen.clear()
            self._held_scales.clear()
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

    def _finish(self, figure, axes, colorbars, title, context, show_title=False):
        for axis in axes:
            self._style_data_axis(axis, context)
        for colorbar in colorbars:
            self._style_colorbar(colorbar, context)
        title_artist = None
        if show_title:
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
                if title_artist is None or (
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
                self._grid_geometry(axes),
                title_artist is not None,
            )
            is_3d = any(projection == "3d" for projection in projections)
            remembered = self._layout_memory.get(structure)
            signature = (
                None
                if is_3d
                else self._layout_signature(figure, axes, colorbars, context)
            )
            reused = (
                signature is not None
                and remembered is not None
                and signature in self._layout_seen.get(structure, ())
            )
            if reused:
                # Everything that determines the layout (label strings, limits that
                # affect aspect, fonts, decorations, canvas size) matches a frame
                # laid out earlier, so tight_layout would reproduce the remembered
                # margins. Reuse them and skip the expensive measuring passes.
                auto = remembered
            else:
                if not is_3d:
                    # Without any labels, ticks, colorbars or headers there is
                    # nothing to leave room for: the plots go edge to edge.
                    bare = self._is_bare(axes, colorbars)
                    edge = 0.0 if bare else 0.02
                    top_edge = (
                        context.title_y - 0.03
                        if title_artist is not None
                        else 1.0 - edge
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        figure.tight_layout(
                            rect=(edge, edge, 1.0 - edge, top_edge),
                            pad=0.0 if bare else 0.6,
                            h_pad=0.3 if bare else None,
                            w_pad=0.3 if bare else None,
                        )
                    self._fit_inset_colorbars(figure, axes, colorbars)
                auto = self._layout_params(figure)
                if remembered is not None:
                    # Frames of one series must not make the panels jump: keep the
                    # smallest panel area (and widest spacing) seen so far.
                    merged = {
                        "left": max(auto["left"], remembered["left"]),
                        "right": min(auto["right"], remembered["right"]),
                        "bottom": max(auto["bottom"], remembered["bottom"]),
                        "top": min(auto["top"], remembered["top"]),
                        "wspace": max(auto["wspace"], remembered["wspace"]),
                        "hspace": max(auto["hspace"], remembered["hspace"]),
                    }
                    if (
                        merged["right"] > merged["left"]
                        and merged["top"] > merged["bottom"]
                    ):
                        auto = merged
                self._layout_memory[structure] = auto
                if signature is not None:
                    self._layout_seen.setdefault(structure, set()).add(signature)
            # The user's Configure-subplots changes are kept as adjustments to the
            # automatic borders, so they follow when decorations come and go.
            self._auto_layout = auto
            figure._rshow_bare = bool(not is_3d and self._is_bare(axes, colorbars))
            figure.subplots_adjust(
                **self._adjusted_layout(
                    auto, self._manual_layouts.get(self._layout_key)
                )
            )
            self._fit_text(
                figure,
                axes,
                colorbars,
                (
                    None
                    if signature is None
                    else self._fit_key(structure, signature, axes)
                ),
                structure,
            )
        return title_artist

    @staticmethod
    def _layout_params(figure) -> dict:
        parameters = figure.subplotpars
        return {
            name: round(float(getattr(parameters, name)), 6)
            for name in ("left", "right", "bottom", "top", "wspace", "hspace")
        }

    @staticmethod
    def _is_bare(axes, colorbars) -> bool:
        """True when no panel draws a colorbar, label, tick, tick label or header."""
        if colorbars:
            return False
        for axis in axes:
            decor = getattr(axis, "_rshow_decor", None)
            if (
                decor is None
                or decor.show_axis_labels
                or decor.show_tick_labels
                or decor.show_ticks
                or axis.get_title()
                or axis.get_legend() is not None
            ):
                return False
        return True

    @classmethod
    def _adjusted_layout(cls, auto: dict, adjustment) -> dict:
        """The automatic borders moved by the user's adjustment (kept valid)."""
        if not adjustment:
            return auto
        result = {
            name: auto[name] + float(adjustment.get(name, 0.0))
            for name in cls._LAYOUT_NAMES
        }
        for name in ("left", "right", "bottom", "top"):
            result[name] = min(max(result[name], 0.0), 1.0)
        for name in ("wspace", "hspace"):
            result[name] = max(result[name], 0.0)
        if result["right"] <= result["left"] + 0.05:
            result["left"], result["right"] = auto["left"], auto["right"]
        if result["top"] <= result["bottom"] + 0.05:
            result["bottom"], result["top"] = auto["bottom"], auto["top"]
        return result

    def _detect_manual_layout(self, figure) -> None:
        """Adopt borders the user changed through the toolbar's Configure subplots.

        The previous render recorded the parameters it left on the figure; if they
        differ now, someone moved a slider.
        """
        applied = self._applied_layouts.get(id(figure))
        if applied is None:
            return
        key, parameters, automatic = applied
        current = self._layout_params(figure)
        if current != parameters:
            self._manual_layouts[key] = {
                name: round(current[name] - automatic[name], 6)
                for name in self._LAYOUT_NAMES
            }

    @property
    def manual_layouts(self) -> dict:
        """Border adjustments made by the user, per plot dimension (a copy).

        Each is the change from the automatic border, so it keeps its meaning when
        colorbars or labels come and go. They last for this renderer's lifetime.
        """
        return {key: dict(value) for key, value in self._manual_layouts.items()}

    def set_manual_layouts(self, layouts) -> None:
        """Install border adjustments (``{}`` for automatic)."""
        self._manual_layouts = {
            str(key): {name: float(value[name]) for name in self._LAYOUT_NAMES}
            for key, value in dict(layouts or {}).items()
        }

    def reset_manual_layout(self) -> None:
        """Return to automatic borders."""
        self._manual_layouts.clear()
        self._applied_layouts.clear()
        self._layout_memory.clear()
        self._layout_seen.clear()

    _LAYOUT_NAMES = ("left", "right", "bottom", "top", "wspace", "hspace")

    @staticmethod
    def _grid_geometry(axes):
        try:
            return tuple(axes[0].get_subplotspec().get_gridspec().get_geometry())
        except Exception:
            return None

    @staticmethod
    def _fit_key(structure, signature, axes):
        return (
            structure,
            signature,
            tuple(
                tuple(round(value, 5) for value in axis.get_position().bounds)
                for axis in axes
            ),
        )

    # -- keeping text from different panels from overlapping ----------------------

    _TEXT_SHRINK = 0.9
    _TEXT_MIN_SCALE = 0.6
    _TEXT_FIT_ROUNDS = 4

    @staticmethod
    def _drawn_tick_labels(axis):
        """Tick labels Matplotlib will actually draw.

        ``get_ticklabels`` also returns labels of ticks outside the view interval
        (for example the wide ``10^n`` labels a logarithmic colorbar keeps around
        for ticks it does not draw). Those never appear, so they must not take part
        in overlap tests or they force every panel's tick text to shrink.
        """
        try:
            ticks = axis._update_ticks()
        except Exception:
            return [
                text
                for minor in (False, True)
                for text in axis.get_ticklabels(minor=minor)
            ]
        return [label for tick in ticks for label in (tick.label1, tick.label2)]

    @staticmethod
    def _owner_texts(owner):
        """Return ``{category: [Text, ...]}`` for the visible text of one axes."""
        groups = {"title": [], "label": [], "tick": []}
        if isinstance(owner, _FigureTitle):
            if owner.text.get_text():
                groups["title"].append(owner.text)
            return groups
        if owner.title.get_visible() and owner.title.get_text():
            groups["title"].append(owner.title)
        for axis in (owner.xaxis, owner.yaxis):
            if axis.label.get_visible() and axis.label.get_text():
                groups["label"].append(axis.label)
            for text in RshowRenderer._drawn_tick_labels(axis):
                if text.get_visible() and text.get_text():
                    groups["tick"].append(text)
            offset = axis.get_offset_text()
            if offset.get_visible() and offset.get_text():
                groups["tick"].append(offset)
        return groups

    def _fit_text(self, figure, axes, colorbars, key, structure=None):
        """Shrink text until no text of one panel overlaps text of another.

        Panels keep their size; only fonts shrink. Titles of side-by-side panels
        are the usual offenders, but tick labels, axis labels and colorbar labels
        are checked too. The shrink factors found for a layout are cached so
        repeated frames with the same text do not re-measure.
        """
        owners = [*axes, *(colorbar.ax for colorbar in colorbars)]
        if len(owners) < 2 or figure.canvas is None:
            return
        # A colorbar belongs to the panel it annotates: text may sit beside its own
        # panel's plot but never over (or under) another panel's.
        groups = list(range(len(owners)))
        for index, colorbar in enumerate(colorbars, start=len(axes)):
            parent = next(
                (i for i, axis in enumerate(axes) if colorbar.ax in axis.child_axes),
                None,
            )
            if parent is None:
                parent = next(
                    (
                        i
                        for i, axis in enumerate(axes)
                        if getattr(colorbar.mappable, "axes", None) is axis
                    ),
                    None,
                )
            if parent is not None:
                groups[index] = parent
        if getattr(figure, "_suptitle", None) is not None:
            owners.append(_FigureTitle(figure._suptitle))
            groups.append(len(groups))
        self._text_groups = groups
        scales = self._text_fit.get(key) if key is not None else None
        base = self._base_sizes(owners) if self._hold_text else None
        try:
            if scales is None:
                self._text_fit_cacheable = True
                scales = self._solve_text_overlaps(figure, owners)
                if key is not None and self._text_fit_cacheable:
                    if len(self._text_fit) > 256:
                        self._text_fit.clear()
                    self._text_fit[key] = scales
            else:
                self._apply_text_scales(owners, scales, self._base_sizes(owners))
            if self._hold_text and structure is not None:
                # Keep type sizes steady across frames: a layout only ever gets
                # smaller text than an earlier frame needed, never larger again.
                held = self._held_scales.setdefault(structure, {})
                for tag, factor in scales.items():
                    held[tag] = min(held.get(tag, 1.0), factor)
                if any(held.get(tag, 1.0) < scales.get(tag, 1.0) for tag in held):
                    self._apply_text_scales(owners, held, base)
        except Exception:
            # Fitting is a refinement; never let it fail a render.
            pass

    @staticmethod
    def _base_sizes(owners):
        sizes = {}
        for index, owner in enumerate(owners):
            groups = RshowRenderer._owner_texts(owner)
            for category, texts in groups.items():
                if texts:
                    sizes[(index, category)] = texts[0].get_fontsize()
        return sizes

    @staticmethod
    def _apply_text_scales(owners, scales, base):
        for (index, category), factor in scales.items():
            owner = owners[index]
            size = base.get((index, category))
            if size is None:
                continue
            size = max(size * factor, 1.0)
            if isinstance(owner, _FigureTitle):
                owner.text.set_fontsize(size)
            elif category == "title":
                owner.title.set_fontsize(size)
            elif category == "label":
                owner.xaxis.label.set_fontsize(size)
                owner.yaxis.label.set_fontsize(size)
            else:
                owner.tick_params(axis="both", which="both", labelsize=size)
                owner.xaxis.get_offset_text().set_fontsize(size)
                owner.yaxis.get_offset_text().set_fontsize(size)

    def _measure_text(self, figure, owners):
        """Window extents ``(x0, y0, x1, y1)`` of every visible text, with tags."""
        renderer = self._layout_pass(figure)
        boxes, tags, items = [], [], []
        for index, owner in enumerate(owners):
            for category, texts in self._owner_texts(owner).items():
                for text in texts:
                    extent = text.get_window_extent(renderer)
                    if extent.width > 0 and extent.height > 0:
                        boxes.append((extent.x0, extent.y0, extent.x1, extent.y1))
                        tags.append((index, category))
                        items.append(text)
            if not isinstance(owner, _FigureTitle):
                # The plot area itself is an obstacle for other panels' text.
                extent = owner.get_window_extent(renderer)
                boxes.append((extent.x0, extent.y0, extent.x1, extent.y1))
                tags.append((index, "area"))
                items.append(None)
        # Text must also stay on the canvas: the four strips outside the figure act as
        # obstacles belonging to no panel.
        width, height = figure.bbox.width, figure.bbox.height
        huge = 1.0e6
        for offset, strip in enumerate(
            (
                (-huge, -huge, 0.0, huge),
                (width, -huge, huge, huge),
                (-huge, -huge, huge, 0.0),
                (-huge, height, huge, huge),
            )
        ):
            boxes.append(strip)
            tags.append((len(owners) + offset, "area"))
            items.append(None)
        self._edge_start = len(owners)
        self._measured_texts = items
        return np.asarray(boxes, dtype=float).reshape(-1, 4), tags

    def _group_of(self, index):
        groups = self._text_groups
        return groups[index] if index < len(groups) else index

    def _conflicting_pairs(self, boxes, tags):
        """Index pairs where text overlaps text or a plot area of another panel."""
        if len(boxes) < 2:
            return []
        overlap_x = np.minimum(boxes[:, None, 2], boxes[None, :, 2]) - np.maximum(
            boxes[:, None, 0], boxes[None, :, 0]
        )
        overlap_y = np.minimum(boxes[:, None, 3], boxes[None, :, 3]) - np.maximum(
            boxes[:, None, 1], boxes[None, :, 1]
        )
        clash = np.triu((overlap_x > 1.0) & (overlap_y > 1.0), k=1)
        return [
            (int(first), int(second))
            for first, second in zip(*np.nonzero(clash))
            if self._group_of(tags[first][0]) != self._group_of(tags[second][0])
            and not (tags[first][1] == "area" and tags[second][1] == "area")
        ]

    def _conflicting_tags(self, boxes, tags):
        """Tags of shrinkable text that overlaps another panel's text or plot."""
        conflicts = set()
        for first, second in self._conflicting_pairs(boxes, tags):
            pair = (tags[first], tags[second])
            # An end tick label poking past the canvas is dropped (below) rather than
            # shrinking every tick label in the figure to make it fit.
            if any(
                tag[1] == "area" and tag[0] >= self._edge_start for tag in pair
            ) and any(tag[1] == "tick" for tag in pair):
                continue
            for tag in pair:
                if tag[1] != "area":
                    conflicts.add(tag)
        return conflicts

    def _solve_text_overlaps(self, figure, owners):
        base = self._base_sizes(owners)
        boxes, tags = self._measure_text(figure, owners)
        scales = {}
        # Predict the shrink analytically (boxes scale about their centers), which
        # avoids re-laying-out the figure for every candidate font size...
        predicted = boxes.copy()
        for _ in range(60):
            shrinkable = {
                tag
                for tag in self._conflicting_tags(predicted, tags)
                if scales.get(tag, 1.0) > self._TEXT_MIN_SCALE
            }
            if not shrinkable:
                break
            for tag in shrinkable:
                scales[tag] = max(
                    scales.get(tag, 1.0) * self._TEXT_SHRINK, self._TEXT_MIN_SCALE
                )
            predicted = self._scaled_boxes(boxes, tags, scales)
        if not scales:
            self._hide_unavoidable_tick_overlaps(boxes, tags)
            return scales
        # ...then confirm with real measurements and tighten if anchors made the
        # prediction optimistic.
        self._apply_text_scales(owners, scales, base)
        for _ in range(self._TEXT_FIT_ROUNDS):
            boxes, tags = self._measure_text(figure, owners)
            shrinkable = {
                tag
                for tag in self._conflicting_tags(boxes, tags)
                if scales.get(tag, 1.0) > self._TEXT_MIN_SCALE
            }
            if not shrinkable:
                break
            for tag in shrinkable:
                scales[tag] = max(
                    scales.get(tag, 1.0) * self._TEXT_SHRINK, self._TEXT_MIN_SCALE
                )
            self._apply_text_scales(owners, scales, base)
        else:
            boxes, tags = self._measure_text(figure, owners)
        if self._harmonize_text_scales(owners, scales):
            # Panels end up with one consistent type size per kind of text; smaller
            # text only ever shrinks inside its old box, so no new clash can appear.
            self._apply_text_scales(owners, scales, base)
            boxes, tags = self._measure_text(figure, owners)
        self._hide_unavoidable_tick_overlaps(boxes, tags)
        return scales

    @staticmethod
    def _harmonize_text_scales(owners, scales):
        """Give every panel the smallest factor any panel needed, per text kind."""
        changed = False
        panels = [
            i for i, owner in enumerate(owners) if not isinstance(owner, _FigureTitle)
        ]
        for category in ("title", "label", "tick"):
            having = [
                i for i in panels if RshowRenderer._owner_texts(owners[i])[category]
            ]
            if len(having) < 2:
                continue
            smallest = min(scales.get((i, category), 1.0) for i in having)
            if smallest >= 1.0:
                continue
            for i in having:
                if scales.get((i, category), 1.0) != smallest:
                    scales[(i, category)] = smallest
                    changed = True
        return changed

    def _hide_unavoidable_tick_overlaps(self, boxes, tags):
        """Last resort once fonts are at their minimum: drop clashing tick/axis labels.

        Titles are kept (they are already the smallest text and identify the panel).
        """
        for first, second in self._conflicting_pairs(boxes, tags):
            for index in (first, second):
                item = self._measured_texts[index]
                if item is not None and tags[index][1] in ("tick", "label"):
                    item.set_visible(False)
                    self._text_fit_cacheable = False

    @staticmethod
    def _scaled_boxes(boxes, tags, scales):
        factors = np.array([scales.get(tag, 1.0) for tag in tags])[:, None]
        centers = np.column_stack(
            ((boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0)
        )
        half = np.column_stack(
            ((boxes[:, 2] - boxes[:, 0]) / 2.0, (boxes[:, 3] - boxes[:, 1]) / 2.0)
        )
        half = half * factors
        return np.column_stack((centers - half, centers + half))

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
                        # Titles (which usually embed a changing time) do not move the
                        # axes; their length is enough to tell layouts apart.
                        len(axis.get_title()),
                        aspect,
                        (
                            None
                            if aspect == "auto"
                            else (tuple(axis.get_xlim()), tuple(axis.get_ylim()))
                        ),
                        tuple(
                            getattr(getattr(axis, "_rshow_decor", None), name, True)
                            for name in (
                                "show_axis_labels",
                                "show_tick_labels",
                                "show_ticks",
                            )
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
        """Pull the right border in until every colorbar fits on the canvas."""
        if not colorbars:
            return
        for _ in range(4):
            renderer = RshowRenderer._layout_pass(figure)
            target_right = figure.bbox.x1 - max(6.0, 0.01 * figure.bbox.width)
            overflow = max(
                colorbar.ax.get_tightbbox(renderer).x1 - target_right
                for colorbar in colorbars
            )
            if overflow <= 0.5:
                break
            parameters = figure.subplotpars
            right = parameters.right - overflow / figure.bbox.width
            if right <= parameters.left + 0.05:
                break
            figure.subplots_adjust(right=right)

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
            replacement = bounded_formatter_like(axis_object.get_major_formatter())
            if replacement is not None:
                axis_object.set_major_formatter(replacement)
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
        self._apply_decor(axis)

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
        replacement = bounded_formatter_like(colorbar.formatter)
        if replacement is not None:
            replacement.set_useMathText(context.use_math_text)
            replacement.set_powerlimits(context.scientific_limits)
            colorbar.formatter = replacement
            colorbar.update_ticks()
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
        self._apply_decor(axis)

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
