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

"""Matplotlib rendering onto a caller-owned figure.

A figure is drawn in two steps: its axes, colorbars and labels are *built*, then the
data is *filled* in. Building costs far more than filling, so a figure that already has
the right structure (the usual case while playing or stepping through a series, or
dragging a slice) is only filled again.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import groupby
from weakref import WeakKeyDictionary

import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from .context import build_colormap, resolve_context
from .errors import InvalidStyleError, RenderError
from .layout import Drawn, FigureLayout
from .lineout import LineoutView, reflect_blocks
from .models import (
    AxisLimits,
    PanelLayout,
    PanelSettings,
    PanelSpec,
    PlotDimension,
    PlotRequest,
    RenderMode,
    RenderResult,
    SceneSlice,
    SliceSpec,
)
from .numberformat import bounded_formatter_like
from .ranges import (
    block_edges,
    finite_range,
    line_y_limits,
    panel_grid,
    validate_limits,
    widen_degenerate_range,
)
from .raster import MAX_RASTER_PIXELS, rasterize_blocks
from .texfonts import custom_text, typeset_text

# ``tick_params`` accepts a font family since Matplotlib 3.8.
_TICK_FONT_FAMILY = mpl.__version_info__ >= (3, 8)


@dataclass(frozen=True)
class RenderArtifacts:
    figure: object
    data_axes: tuple[object, ...]
    colorbars: tuple[object, ...]
    title_artist: object
    dimension: PlotDimension


# Called after every render with the figure's artists. The same artists are passed again
# when only the data changed, so a customizer must be repeatable: set properties rather
# than add artists.
RenderCustomizer = Callable[[RenderArtifacts, PlotRequest], None]


class _DepthSortedSceneCollection(Poly3DCollection):
    """Slice planes with block outlines drawn just in front of the face they edge."""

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
        outlines = self._sort_parents >= 0
        depths[outlines] = depths[self._sort_parents[outlines]] - 1.0e-7 * scale
        return depths


@dataclass
class _Panel:
    """One visible panel: its spec and the data every dataset contributes to it."""

    spec: PanelSpec
    line: bool
    datasets: tuple
    blocks: tuple = ()  # one tuple of blocks per dataset
    value_range: tuple | None = None  # color range, or y range of a line plot

    @property
    def settings(self) -> PanelSettings:
        return self.spec.settings


@dataclass
class _Plan:
    """Everything needed to draw a request, worked out before touching the figure."""

    request: PlotRequest
    datasets: tuple
    labels: tuple
    dimension: PlotDimension
    scene: bool
    panels: list
    title: str = ""
    panel_aspect: float | None = None
    places: list = field(default_factory=list)  # (panel index, dataset index) per axes
    kind: PlotDimension = PlotDimension.ONE_D  # which margins apply
    grouped: bool = False  # axes come in side-by-side groups, one per dataset
    grid: tuple = (1, 1)
    context: object = None

    @property
    def runs(self) -> int:
        return len(self.datasets)


@dataclass
class _Raster:
    """An image panel's blocks, resampled to one image at the current view."""

    axis: object
    norm: object
    colormap: object
    blocks: tuple = ()
    edges: tuple = ()
    image: object = None
    _shown: tuple | None = None

    def set_data(self, blocks, edges) -> None:
        self.blocks, self.edges, self._shown = blocks, edges, None

    def refresh(self, dpi_scale: float) -> bool:
        """Resample for the current view; False when the image is already right."""
        axis = self.axis
        bounds = axis.get_window_extent()
        shape = tuple(
            int(np.clip(length * dpi_scale + 1, 16, MAX_RASTER_PIXELS))
            for length in (bounds.width, bounds.height)
        )
        view = (axis.get_xlim(), axis.get_ylim(), shape)
        if view == self._shown:
            return False
        self._shown = view
        result = rasterize_blocks(self.blocks, self.edges, *view)
        if result is None:
            if self.image is not None:
                self.image.set_visible(False)
            return True
        data, extent = result
        if self.image is None:
            self.image = axis.imshow(
                data,
                origin="lower",
                extent=extent,
                norm=self.norm,
                cmap=self.colormap,
                interpolation="nearest",
                aspect=axis.get_aspect(),
                zorder=0,
            )
        else:
            self.image.set_data(data)
            self.image.set_extent(extent)
            self.image.set_visible(True)
        return True


@dataclass
class _Frame:
    """The artists of a built figure and how they relate to the plan's panels."""

    key: tuple
    context: object
    kind: str
    margins: dict
    axes: list = field(default_factory=list)
    colorbars: dict = field(default_factory=dict)  # panel index -> colorbar
    norms: dict = field(default_factory=dict)  # panel index -> shared color norm
    lines: dict = field(default_factory=dict)  # (panel, dataset) -> line
    rasters: list = field(default_factory=list)  # one per axes in fast mode
    data_artists: list = field(default_factory=list)  # replaced at every fill
    title: object = None
    figure_axes: tuple = ()

    def drawn(self) -> Drawn:
        images = (r.image for r in self.rasters if r is not None and r.image)
        return Drawn(
            tuple(self.axes),
            tuple(self.colorbars.values()),
            self.title,
            self.context,
            self.kind,
            self.margins,
            (*self.data_artists, *images),
        )


class RshowRenderer:
    """Render a request onto a supplied Matplotlib figure.

    Explicit metrics participate in responsive scaling when ``auto_scale_style`` is
    enabled. Disable it to use fixed metrics.
    """

    def __init__(self, customizer: RenderCustomizer | None = None):
        self._customizer = customizer
        self._layout = FigureLayout()
        self._frames: WeakKeyDictionary = WeakKeyDictionary()

    # -- interaction helpers ---------------------------------------------------------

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

    def refresh_rasters(self, figure, dpi=None) -> bool:
        """Resample fast-rendered images for the current view (or for saving at ``dpi``).

        Returns whether anything changed, so an unchanged view need not be redrawn.
        """
        frame = self._frames.get(figure)
        rasters = [] if frame is None else [item for item in frame.rasters if item]
        scale = (dpi or figure.dpi) / figure.dpi
        return any([raster.refresh(scale) for raster in rasters])

    # -- layout ----------------------------------------------------------------------

    def hold_text_scales(self, enabled: bool) -> None:
        """Keep text sizes steady between frames (for playback and movies).

        While enabled, the shrink applied to a figure's text to avoid overlaps is
        remembered per layout and never relaxed, so fonts do not jump as tick
        labels change from frame to frame. Disabling forgets it.
        """
        self._layout.hold_text(enabled)

    def reset_layout(self, figure=None) -> None:
        """Fit the figure's borders afresh instead of keeping them steady."""
        self._layout.reset(figure)

    @property
    def manual_layouts(self) -> dict:
        """Border adjustments made by the user, per plot dimension (a copy).

        Each is the change from the automatic border, so it keeps its meaning when
        colorbars or labels come and go. They last for this renderer's lifetime.
        """
        return self._layout.manual

    def set_manual_layouts(self, layouts) -> None:
        """Install border adjustments (``{}`` for automatic)."""
        self._layout.manual = layouts

    def reset_manual_layout(self) -> None:
        """Return to automatic borders."""
        self._layout.forget_manual()

    # -- rendering -------------------------------------------------------------------

    def render(
        self,
        figure,
        dataset,
        request: PlotRequest,
        canvas_size=None,
        extra_datasets=(),
        run_labels=(),
    ) -> RenderResult:
        """Draw ``dataset`` (and any ``extra_datasets``) for ``request``.

        Several datasets share every panel: images get one axis per dataset, line
        plots overlay them with a legend. ``run_labels`` name them (default A, B,
        ...).
        """
        try:
            frame = self._frames.get(figure)
            if frame is not None:
                if frame.figure_axes == tuple(figure.axes):
                    self._layout.detect_manual(figure)
                else:  # someone else cleared or changed the figure
                    frame = None
            plan = self._plan((dataset, *extra_datasets), request, tuple(run_labels))
            if not plan.panels:
                return self._render_nothing(figure, plan, canvas_size)
            self._arrange(figure, plan, canvas_size)
            key = self._structure(figure, plan)
            if frame is None or frame.key != key:
                frame = self._build(figure, plan, key)
            self._fill(figure, frame, plan)
            self._layout.apply(figure, frame.drawn())
            self.refresh_rasters(figure)
            artifacts = RenderArtifacts(
                figure,
                tuple(frame.axes),
                tuple(frame.colorbars.values()),
                frame.title,
                (
                    PlotDimension.ONE_D
                    if all(panel.line for panel in plan.panels)
                    else plan.dimension
                ),
            )
            if self._customizer is not None:
                try:
                    self._customizer(artifacts, request)
                except Exception as exc:
                    raise RenderError(f"Render customizer failed: {exc}") from exc
            return RenderResult(len(frame.axes), artifacts.dimension, plan.title)
        except Exception as exc:
            # The figure may be half drawn: start over next time.
            self._frames.pop(figure, None)
            if isinstance(exc, (InvalidStyleError, RenderError)):
                raise
            raise RenderError(str(exc)) from exc

    def render_message(self, figure, text: str) -> RenderResult:
        """Replace the figure's content with a centred message."""
        self._frames.pop(figure, None)
        figure.clear()
        figure.text(0.5, 0.5, text, ha="center", va="center")
        return RenderResult(0, PlotDimension.TWO_D, text)

    def _render_nothing(self, figure, plan, canvas_size):
        context = resolve_context(plan.request.style, canvas_size)
        colors = context.appearance.colors
        self.render_message(figure, "All panels are hidden")
        figure.patch.set_facecolor(colors.figure_background)
        self._style_text(
            figure.texts[0],
            colors.text,
            context.tick_label_size,
            context.appearance.typography.font_family,
        )
        return RenderResult(0, plan.dimension, plan.title)

    # -- planning: decide what to draw -------------------------------------------------

    def _plan(self, datasets, request, labels) -> _Plan:
        dimension = datasets[0].info.dimension
        if any(item.info.dimension is not dimension for item in datasets):
            raise RenderError("Compared dumps must have the same dimensionality")
        labels += tuple(
            f"Run {chr(ord('A') + index % 26)}"
            for index in range(len(labels), len(datasets))
        )
        scene = (
            dimension is PlotDimension.THREE_D
            and request.render_mode is RenderMode.SCENE_3D
        )
        if scene and not any(item.visible for item in request.scene_slices):
            fallback = SceneSlice(request.primary.slice_spec or SliceSpec())
            request = replace(request, scene_slices=(fallback,))
        panels = []
        for spec in self._panel_specs(request, dimension):
            if spec.settings.hidden:
                continue
            shown = datasets
            if spec.settings.as_lineout and dimension is PlotDimension.TWO_D:
                # A lineout is a 1-D dataset view of the 2-D dump(s).
                shown = tuple(
                    LineoutView(item, spec.settings.lineout, spec.settings.reflection)
                    for item in datasets
                )
            line = shown[0].info.dimension is PlotDimension.ONE_D
            panel = _Panel(spec, line, shown)
            if scene:
                panel.blocks = tuple(
                    tuple(
                        (item, block)
                        for item in request.scene_slices
                        if item.visible
                        for block in dataset.slice_data(
                            replace(spec.selection, slice_spec=item.spec)
                        )
                    )
                    for dataset in shown
                )
                values = [block.values for run in panel.blocks for _item, block in run]
            else:
                panel.blocks = tuple(
                    dataset.select_blocks(spec.selection) for dataset in shown
                )
                values = [block for run in panel.blocks for block in run]
            panel.value_range = (self._line_range if line else self._color_range)(
                values, request.style.log_floor, spec
            )
            panels.append(panel)
        plan = _Plan(request, datasets, labels, dimension, scene, panels)
        plan.title = self._title(plan)
        if scene:
            plan.panel_aspect = 1.0
        else:
            image = next((panel for panel in panels if not panel.line), None)
            plan.panel_aspect = None if image is None else self._panel_aspect(image)
        return plan

    @staticmethod
    def _panel_specs(request: PlotRequest, dimension) -> tuple[PanelSpec, ...]:
        """Return the request's panels, deriving them from request-wide fields if needed."""
        if request.panels:
            return tuple(request.panels)
        style = request.style
        base = PanelSettings(
            colormap=style.colormap,
            logarithmic=style.logarithmic,
            show_block_outlines=style.show_block_outlines,
            equal_aspect=style.equal_aspect,
            limits=request.limits,
        )
        # Value limits belong to the primary panel; a line's y range is its own.
        others = replace(request.limits, value_min=None, value_max=None)
        if dimension is PlotDimension.ONE_D:
            others = replace(others, y_min=None, y_max=None)
        return (
            PanelSpec(request.primary, base),
            *(
                PanelSpec(selection, replace(base, limits=others))
                for selection in request.additional_panels
            ),
        )

    @staticmethod
    def _color_range(blocks, floor, spec):
        settings = spec.settings
        low, high = spec.locked_range or (
            settings.limits.value_min,
            settings.limits.value_max,
        )
        if low is None or high is None:
            found = finite_range(blocks, settings.logarithmic, floor)
            low = found[0] if low is None else low
            high = found[1] if high is None else high
        low, high = widen_degenerate_range(low, high, settings.logarithmic)
        if settings.logarithmic:
            low = max(low, floor)
        return validate_limits(low, high, settings.logarithmic)

    @staticmethod
    def _line_range(blocks, floor, spec):
        limits, logarithmic = spec.settings.limits, spec.settings.logarithmic
        low, high = limits.y_min, limits.y_max
        if low is None or high is None:
            found = line_y_limits(blocks, logarithmic, floor)
            low = found[0] if low is None else low
            high = found[1] if high is None else high
        return validate_limits(low, high, logarithmic)

    def _panel_aspect(self, panel):
        """Width/height an image panel needs to show its data undistorted, or ``None``.

        Automatic panel layout uses this to pick the grid with the largest plots.
        """
        if not panel.settings.equal_aspect:
            return None
        _blocks, edges = self._image_blocks(panel, 0)
        x_limits, y_limits = self._image_limits(panel.settings.limits, [edges])
        width, height = abs(x_limits[1] - x_limits[0]), abs(y_limits[1] - y_limits[0])
        if not (np.isfinite(width) and np.isfinite(height) and width * height > 0):
            return None
        return width / height

    @staticmethod
    def _image_blocks(panel, run):
        """A panel's blocks of one dataset with their edges, mirrored as asked."""
        dataset, blocks = panel.datasets[run], panel.blocks[run]
        if hasattr(dataset, "plane_edges"):
            edges = dataset.plane_edges(panel.spec.selection)
        else:
            edges = tuple(
                zip(
                    block_edges(dataset.x_coordinates),
                    block_edges(dataset.y_coordinates),
                )
            )
        reflection = panel.settings.reflection
        if reflection.any and dataset.info.dimension is PlotDimension.TWO_D:
            return reflect_blocks(blocks, edges, reflection)
        return blocks, edges

    @staticmethod
    def _image_limits(limits: AxisLimits, edge_sets):
        """The view of an image: the panel's limits, else the extent of its data."""

        def resolve(axis, low, high):
            pairs = [pair[axis] for edges in edge_sets for pair in edges]
            if low is None:
                low = min(float(edges[0]) for edges in pairs)
            if high is None:
                high = max(float(edges[-1]) for edges in pairs)
            return low, high

        return (
            resolve(0, limits.x_min, limits.x_max),
            resolve(1, limits.y_min, limits.y_max),
        )

    @staticmethod
    def _title(plan) -> str:
        """Describe what is plotted: dump names and times, slice or lineout position."""

        def describe(dataset):
            text = dataset.path.name
            if dataset.info.time is not None:
                text += f", t = {dataset.info.time:.3e} s"
            return text

        parts = [describe(dataset) for dataset in plan.datasets]
        if plan.runs > 1:
            parts = [f"{label}: {text}" for label, text in zip(plan.labels, parts)]
        if plan.scene:
            count = sum(item.visible for item in plan.request.scene_slices)
            parts.append(f"{count} slice{'s' if count != 1 else ''}")
        elif plan.dimension is PlotDimension.THREE_D:
            slice_spec = plan.request.primary.slice_spec
            if slice_spec is not None and slice_spec.position is not None:
                parts.append(f"{slice_spec.plane.value} @ {slice_spec.position:.6g}")
        for panel in plan.panels:
            suffix = getattr(panel.datasets[0], "title_suffix", None)
            if suffix and suffix not in parts:
                parts.append(suffix)
        return "   ·   ".join(parts)

    @staticmethod
    def _links(plan):
        """For each panel, the first one whose x (and y) axis it moves together with.

        Panels link an axis only when they show the same coordinate with the same
        limits (and, for images, the same reflection and aspect), so panning one moves
        the others that are comparable but never forces unlike panels together. A
        line's y axis is its own (``None``).
        """
        first, links = {}, []
        for index, panel in enumerate(plan.panels):
            settings, limits = panel.settings, panel.settings.limits
            if panel.line:
                label = getattr(panel.datasets[0], "axis_label", "x")
                x_key, y_key = ("x", label, limits.x_min, limits.x_max), None
            else:
                shape = (settings.reflection, settings.equal_aspect)
                x_key = ("x", shape, limits.x_min, limits.x_max)
                y_key = ("y", shape, limits.y_min, limits.y_max)
            links.append(
                (
                    first.setdefault(x_key, index),
                    None if y_key is None else first.setdefault(y_key, index),
                )
            )
        return tuple(links)

    @staticmethod
    def _arrange(figure, plan, canvas_size) -> None:
        """Choose the grid of axes, and the text and stroke sizes that suit it."""
        style, runs = plan.request.style, plan.runs
        plan.places = [
            (index, run)
            for index, panel in enumerate(plan.panels)
            for run in range(1 if panel.line else runs)
        ]
        if not all(panel.line for panel in plan.panels):
            plan.kind = PlotDimension.THREE_D if plan.scene else PlotDimension.TWO_D
        plan.grouped = runs > 1 and not any(panel.line for panel in plan.panels)
        plan.context = resolve_context(
            style, canvas_size, len(plan.places), plan.panel_aspect
        )
        margins = _margins(plan)
        whole_groups = None
        if plan.grouped and style.panel_layout is PanelLayout.AUTO:
            whole_groups = lambda columns: (  # noqa: E731
                columns == 1 or columns % runs == 0
            )
        width, height = figure.get_size_inches()
        plan.grid = panel_grid(
            len(plan.places),
            style.panel_layout,
            width / max(height, 0.1),
            plan.panel_aspect,
            (
                margins.right - margins.left,
                margins.top - margins.bottom,
                margins.horizontal_space,
                margins.vertical_space,
            ),
            whole_groups,
        )

    def _structure(self, figure, plan) -> tuple:
        """Everything that decides which artists the figure has and how they look.

        Whatever :meth:`_fill` sets (data, ranges, limits, slice and lineout positions,
        the camera) is left out, so figures differing only in those are not rebuilt.
        """
        panels = []
        for panel in plan.panels:
            selection, settings = panel.spec.selection, panel.settings
            plane = selection.slice_spec and (
                selection.slice_spec.plane,
                selection.slice_spec.swap_axes,
            )
            panels.append(
                (
                    selection.variable,
                    plane,
                    panel.line,
                    replace(
                        settings,
                        limits=AxisLimits(),
                        lineout=replace(settings.lineout, position=None),
                    ),
                )
            )
        rc = mpl.rcParams
        return (
            plan.request.style,
            plan.context,
            plan.grid,
            plan.dimension,
            plan.scene,
            plan.labels,
            tuple(panels),
            self._links(plan),
            tuple(figure.get_size_inches()),
            figure.dpi,
            (rc["text.usetex"], rc["mathtext.fontset"], rc["axes.unicode_minus"]),
        )

    # -- building: axes, colorbars, labels ---------------------------------------------

    def _build(self, figure, plan, key) -> _Frame:
        runs, context = plan.runs, plan.context
        appearance = context.appearance
        rows, columns = plan.grid
        # Everything that can be rejected is checked before the old figure is cleared.
        colormaps = [
            build_colormap(panel.settings.colormap, appearance.colors)
            for panel in plan.panels
        ]
        margins = self._border_margins(plan)
        figure.clear()
        figure.patch.set_facecolor(appearance.colors.figure_background)
        # The margins go on the figure rather than on the gridspec: Matplotlib's tight
        # layout ignores gridspecs with their own parameters, and tight layout is what
        # lets panels grow into space that labels, ticks, or colorbars that are switched
        # off no longer need.
        figure.subplots_adjust(**margins)
        grid = figure.add_gridspec(rows, columns)
        frame = _Frame(key, context, plan.kind.name, margins)
        links = self._links(plan)
        first_axes = {}
        for number, (index, run) in enumerate(plan.places):
            panel = plan.panels[index]
            if plan.scene:
                options = {"projection": "3d"}
            else:
                x_link, y_link = links[index]
                options = {
                    "sharex": first_axes.get(x_link),
                    "sharey": None if y_link is None else first_axes.get(y_link),
                }
            axis = figure.add_subplot(grid[divmod(number, columns)], **options)
            first_axes.setdefault(index, axis)
            frame.axes.append(axis)
            if panel.line:
                self._build_line(axis, frame, index, panel, runs)
                frame.rasters.append(None)
                continue
            axis._rshow_decor = None if plan.scene else panel.settings
            norm = frame.norms.get(index)
            if norm is None:
                kind_of_norm = (
                    mcolors.LogNorm if panel.settings.logarithmic else mcolors.Normalize
                )
                low, high = panel.value_range
                norm = frame.norms[index] = kind_of_norm(vmin=low, vmax=high)
            frame.rasters.append(
                None if plan.scene else _Raster(axis, norm, colormaps[index])
            )
            if run == runs - 1 and (plan.scene or panel.settings.show_colorbar):
                frame.colorbars[index] = self._build_colorbar(
                    figure, axis, panel, norm, colormaps[index], plan.scene, context
                )
            # Rows holding exactly one group each need headers only above the first.
            if runs > 1 and not (
                plan.grouped and columns == runs and number >= columns
            ):
                axis.set_title(typeset_text(self._wrap_label(plan.labels[run])))
        if plan.scene:
            for axis in frame.axes:
                axis.set(xlabel="x", ylabel="y", zlabel="z")
        else:
            self._label_axes(frame, plan, links, columns)
        for axis, (index, _run) in zip(frame.axes, plan.places):
            self._style_data_axis(axis, context, plan.panels[index].line)
        for colorbar in frame.colorbars.values():
            self._style_colorbar(colorbar, context)
        if runs > 1:
            self._build_legend(frame, plan)
        if plan.request.style.show_figure_title:
            frame.title = figure.suptitle("", y=appearance.layout.title_y)
            self._style_text(
                frame.title,
                appearance.colors.title,
                context.title_size,
                appearance.typography.font_family,
                appearance.typography.title_weight,
            )
        frame.figure_axes = tuple(figure.axes)
        self._frames[figure] = frame
        self._layout.figure_replaced(figure)
        return frame

    @staticmethod
    def _border_margins(plan) -> dict:
        """The figure borders that fitting starts from."""
        margins, top = _margins(plan), _margins(plan).top
        if not plan.request.style.show_figure_title:
            # The band above the panels is free for the plots, except for half of the
            # top tick label and the dataset headers.
            boost, limit = (0.03, 0.95) if plan.grouped else (0.05, 0.965)
            top = max(top, min(top + boost, limit))
        return {
            "left": margins.left,
            "right": margins.right,
            "bottom": margins.bottom,
            "top": top,
            "wspace": margins.horizontal_space,
            "hspace": margins.vertical_space,
        }

    def _build_line(self, axis, frame, index, panel, runs):
        axis._rshow_decor = panel.settings
        axis.set_yscale("log" if panel.settings.logarithmic else "linear")
        for run in range(runs):
            (frame.lines[index, run],) = axis.plot(
                [],
                [],
                color=self._run_color(frame.context, run),
                linewidth=frame.context.data_line_width,
            )

    def _build_colorbar(self, figure, axis, panel, norm, colormap, scene, context):
        layout = context.appearance.layout
        mappable = mpl.cm.ScalarMappable(norm=norm, cmap=colormap)
        if scene:
            colorbar = figure.colorbar(
                mappable,
                ax=axis,
                fraction=layout.three_dimensional_colorbar_size,
                pad=layout.three_dimensional_colorbar_padding,
            )
        else:
            beside = axis.inset_axes(
                [1.0 + layout.colorbar_padding, 0.0, layout.colorbar_size, 1.0]
            )
            colorbar = figure.colorbar(mappable, cax=beside)
            colorbar.ax._rshow_decor = panel.settings
        colorbar.set_label(self._field_label(panel))
        return colorbar

    def _build_legend(self, frame, plan):
        """Name the datasets on the first line panel; it identifies them for all."""
        axis = next(
            (
                axis
                for axis, (index, _run) in zip(frame.axes, plan.places)
                if plan.panels[index].line
            ),
            None,
        )
        if axis is None:
            return
        context = frame.context
        appearance = context.appearance
        handles = [
            Line2D(
                [0],
                [0],
                color=self._run_color(context, run),
                linewidth=context.data_line_width,
            )
            for run in range(plan.runs)
        ]
        legend = axis.legend(
            handles,
            [typeset_text(label) for label in plan.labels],
            loc="best",
            frameon=False,
            fontsize=max(context.tick_label_size * 0.85, 1.0),
            labelcolor=appearance.colors.text,
        )
        if appearance.typography.font_family:
            for text in legend.get_texts():
                text.set_fontfamily(appearance.typography.font_family)

    def _label_axes(self, frame, plan, links, columns):
        """Label each panel, leaving out what the neighbor it is linked to shows."""
        places = plan.places
        for number, axis in enumerate(frame.axes):
            index = places[number][0]
            panel, (x_link, y_link) = plan.panels[index], links[index]
            settings, dataset = panel.settings, panel.datasets[0]
            if panel.line:
                names = getattr(dataset, "axis_label", "x"), self._field_label(panel)
            elif hasattr(dataset, "axis_labels"):
                names = dataset.axis_labels(panel.spec.selection)
            else:
                names = "x", "y"
            below = number + columns
            if below < len(places) and links[places[below][0]][0] == x_link:
                axis.tick_params(labelbottom=False)
            elif settings.show_axis_labels:
                axis.set_xlabel(names[0])
            beside = number - 1 if number % columns else None
            if (
                y_link is not None
                and beside is not None
                and links[places[beside][0]][1] == y_link
            ):
                axis.tick_params(labelleft=False)
            elif settings.show_axis_labels:
                custom = settings.y_label.strip()
                axis.set_ylabel(custom_text(custom) if custom else names[1])

    @staticmethod
    def _field_label(panel):
        """Label of a panel's field: its custom name if set, else the variable."""
        name = panel.settings.name.strip()
        return (
            custom_text(name) if name else typeset_text(panel.spec.selection.variable)
        )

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
        palette = context.appearance.colors.line_palette
        return palette[run % len(palette)]

    # -- filling: everything that depends on the data ------------------------------------

    def _fill(self, figure, frame, plan) -> None:
        for artist in frame.data_artists:
            artist.remove()
        frame.data_artists = []
        for index, norm in frame.norms.items():
            low, high = plan.panels[index].value_range
            if (norm.vmin, norm.vmax) != (low, high):
                with norm.callbacks.blocked():
                    norm.vmin, norm.vmax = low, high
                colorbar = frame.colorbars.get(index)
                if colorbar is not None:
                    colorbar.update_normal(colorbar.mappable)
                    self._apply_decor(colorbar.ax)
        if frame.title is not None:
            frame.title.set_text(typeset_text(plan.title))
        if plan.scene:
            for number, axis in enumerate(frame.axes):
                self._fill_scene(axis, frame, plan, *plan.places[number])
            return
        links, views = self._links(plan), {}
        for number, axis in enumerate(frame.axes):
            index = plan.places[number][0]
            panel = plan.panels[index]
            if panel.line:
                self._fill_line(axis, frame, plan, index)
            else:
                edges = self._fill_image(axis, frame, plan, number)
                views.setdefault(links[index], []).append(
                    (axis, panel.settings.limits, edges)
                )
        # Linked images share one view: the extent of all their data unless limited.
        for linked in views.values():
            for axis, limits, _edges in linked:
                x_limits, y_limits = self._image_limits(
                    limits, [edges for _axis, _limits, edges in linked]
                )
                axis.set_xlim(*x_limits)
                axis.set_ylim(*y_limits)

    def _fill_image(self, axis, frame, plan, number):
        index, run = plan.places[number]
        panel, context = plan.panels[index], frame.context
        blocks, edges = self._image_blocks(panel, run)
        for block, (data, (x_edges, y_edges)) in enumerate(zip(blocks, edges)):
            expected = (len(y_edges) - 1, len(x_edges) - 1)
            if data.shape != expected:
                raise RenderError(
                    f"{panel.spec.selection.variable}, block {block}: data shape "
                    f"{data.shape} does not match coordinate shape {expected}"
                )
        raster = frame.rasters[number]
        if plan.request.style.fast_render:
            raster.set_data(blocks, edges)
        else:
            frame.data_artists.extend(
                axis.pcolormesh(
                    x_edges,
                    y_edges,
                    data,
                    norm=raster.norm,
                    cmap=raster.colormap,
                    shading="flat",
                    rasterized=context.appearance.rasterize_mesh,
                )
                for data, (x_edges, y_edges) in zip(blocks, edges)
            )
        if panel.settings.show_block_outlines and edges:
            corners = np.array([(x[0], x[-1], y[0], y[-1]) for x, y in edges])
            outlines = corners[:, [[0, 2], [1, 2], [1, 3], [0, 3], [0, 2]]]
            collection = LineCollection(
                outlines,
                colors=context.appearance.colors.block_outline,
                linewidths=context.block_outline_width,
            )
            axis.add_collection(collection, autolim=False)
            frame.data_artists.append(collection)
        axis.set_aspect("equal" if panel.settings.equal_aspect else "auto")
        return edges

    def _fill_line(self, axis, frame, plan, index):
        panel, context = plan.panels[index], frame.context
        for run, dataset in enumerate(panel.datasets):
            x_values = np.asarray(dataset.x_coordinates, dtype=float)
            for block, data in enumerate(panel.blocks[run]):
                if data.shape != x_values[block].shape:
                    raise RenderError(
                        f"{panel.spec.selection.variable}, block {block}: data shape "
                        f"{data.shape} does not match x-coordinate shape "
                        f"{x_values[block].shape}"
                    )
            edges = (
                dataset.coordinate_edges(0)
                if hasattr(dataset, "coordinate_edges")
                else block_edges(x_values)
            )
            frame.lines[index, run].set_data(
                *_joined_line(x_values, panel.blocks[run], edges)
            )
            if run == 0 and panel.settings.show_block_outlines:
                outlines = axis.vlines(
                    np.unique(edges[:, [0, -1]]),
                    0.0,
                    1.0,
                    transform=axis.get_xaxis_transform(),
                    color=context.appearance.colors.block_outline,
                    linewidth=context.block_outline_width,
                )
                frame.data_artists.append(outlines)
        limits = panel.settings.limits
        if limits.x_min is None or limits.x_max is None:
            axis.relim()
            axis.autoscale(axis="x")
        if limits.x_min is not None or limits.x_max is not None:
            axis.set_xlim(left=limits.x_min, right=limits.x_max)
        axis.set_ylim(*panel.value_range)

    def _fill_scene(self, axis, frame, plan, index, run):
        panel, context = plan.panels[index], frame.context
        appearance = context.appearance
        norm = frame.norms[index]
        colormap = build_colormap(panel.settings.colormap, appearance.colors)
        faces, face_colors, outlines, outline_colors, parents = [], [], [], [], []
        positions = [set(), set(), set()]
        offset = 0
        for (_slice, axes, _shape), group in groupby(
            panel.blocks[run],
            lambda item: (
                item[0],
                (item[1].horizontal_axis, item[1].vertical_axis, item[1].normal_axis),
                np.shape(item[1].values),
            ),
        ):
            # All blocks of one slice are colored and placed together.
            slices, blocks = zip(*group)
            opacity, normal_axis = slices[0].opacity, axes[2]
            positions[normal_axis].update(float(block.position) for block in blocks)
            vertices = _plane_vertices(blocks, axes)
            values = np.array([block.values for block in blocks])
            cells = tuple(length - 1 for length in vertices.shape[1:3])
            if values.shape[1:] != cells:
                raise RenderError(
                    f"3-D surface values have shape {values.shape[1:]}; expected {cells}"
                )
            corners = (
                vertices[:, :-1, :-1],
                vertices[:, :-1, 1:],
                vertices[:, 1:, 1:],
                vertices[:, 1:, :-1],
            )
            faces.append(np.stack(corners, axis=3).reshape(-1, 4, 3))
            colors = colormap(norm(values.ravel()))
            colors[:, 3] *= opacity
            face_colors.append(_light_colors(colors, normal_axis, appearance.lighting))
            if panel.settings.show_block_outlines:
                segments, owners = _outline_segments(vertices)
                outlines.append(segments)
                parents.append(offset + owners)
                color = np.array(mcolors.to_rgba(appearance.colors.block_outline))
                color[3] *= opacity
                outline_colors.append(np.tile(color, (len(segments), 1)))
            offset += values.size
        if faces:
            lines = sum(len(segments) for segments in outlines)
            invisible = np.zeros((1, 4))
            surfaces = _DepthSortedSceneCollection(
                np.concatenate(faces + outlines),
                np.concatenate([np.full(offset, -1)] + parents),
                facecolors=np.concatenate(face_colors + [invisible.repeat(lines, 0)]),
                edgecolors=np.concatenate(
                    [invisible.repeat(offset, 0)] + outline_colors
                ),
                linewidths=context.block_outline_width,
                antialiaseds=np.arange(offset + lines) >= offset,
                shade=False,
                zsort="average",
                axlim_clip=True,
            )
            surfaces.set_clip_on(False)
            surfaces.set_rasterized(appearance.rasterize_mesh)
            axis.add_collection3d(surfaces)
            frame.data_artists.append(surfaces)
        axis._rshow_slice_positions = tuple(tuple(sorted(v)) for v in positions)
        camera = plan.request.camera
        extents = []
        for number, (setter, limits) in enumerate(
            (
                (axis.set_xlim3d, camera.x_limits),
                (axis.set_ylim3d, camera.y_limits),
                (axis.set_zlim3d, camera.z_limits),
            )
        ):
            if limits is None:
                edges = panel.datasets[run].coordinate_edges(number)
                limits = float(np.nanmin(edges)), float(np.nanmax(edges))
            setter(*limits)
            extents.append(limits[1] - limits[0])
        if panel.settings.equal_aspect:
            axis.set_box_aspect(extents, zoom=context.three_dimensional_zoom)
        axis.view_init(camera.elevation, camera.azimuth, camera.roll)

    # -- styling -------------------------------------------------------------------------

    @staticmethod
    def _apply_decor(axis):
        """Hide tick labels and/or tick marks as the axes' panel settings ask."""
        settings = getattr(axis, "_rshow_decor", None)
        if settings is None:
            return
        sides = ("bottom", "top", "left", "right")
        if not settings.show_tick_labels:
            axis.tick_params(which="both", **{"label" + side: False for side in sides})
            for scale in (axis.xaxis, axis.yaxis):
                scale.get_offset_text().set_visible(False)
        if not settings.show_ticks:
            axis.minorticks_off()
            axis.tick_params(which="both", length=0, **dict.fromkeys(sides, False))

    def _style_ticks(self, axis, context, label_size, **options):
        """Set tick marks and tick labels, including those of ticks added later."""
        appearance = context.appearance
        color = appearance.colors.tick
        family = appearance.typography.font_family
        if family and _TICK_FONT_FAMILY:
            options["labelfontfamily"] = family
        axis.tick_params(which="both", colors=color, labelcolor=color, **options)
        axis.tick_params(
            which="major",
            labelsize=label_size,
            length=context.major_tick_length,
            width=context.major_tick_width,
        )
        axis.tick_params(
            which="minor",
            length=context.minor_tick_length,
            width=context.minor_tick_width,
        )
        for scale in (axis.xaxis, axis.yaxis):
            self._style_text(scale.get_offset_text(), color, label_size, family)
        if family and not _TICK_FONT_FAMILY:
            for label in axis.get_xticklabels() + axis.get_yticklabels():
                label.set_fontfamily(family)

    def _style_axis_labels(self, axis, context, size):
        appearance = context.appearance
        for scale in (axis.xaxis, axis.yaxis):
            self._style_text(
                scale.label,
                appearance.colors.axis_label,
                size,
                appearance.typography.font_family,
                appearance.typography.axis_label_weight,
            )

    def _style_data_axis(self, axis, context, line):
        appearance = context.appearance
        colors, ticks, grid = appearance.colors, appearance.ticks, appearance.grid
        axis.set_facecolor(colors.axes_background)
        if hasattr(axis, "zaxis"):
            count = appearance.layout.three_dimensional_max_ticks
            axis.locator_params(axis="both", nbins=count)
            axis.zaxis.set_major_locator(mpl.ticker.MaxNLocator(count))
        if ticks.show_minor:
            axis.minorticks_on()
        else:
            axis.minorticks_off()
        self._style_ticks(
            axis,
            context,
            context.tick_label_size,
            direction=ticks.direction,
            top=ticks.show_top,
            right=ticks.show_right,
        )
        for scale in (axis.xaxis, axis.yaxis, getattr(axis, "zaxis", None)):
            if scale is None:
                continue
            replacement = bounded_formatter_like(scale.get_major_formatter())
            if replacement is not None:
                scale.set_major_formatter(replacement)
            formatter = scale.get_major_formatter()
            if hasattr(formatter, "set_useMathText"):
                formatter.set_useMathText(appearance.numbers.use_math_text)
            if hasattr(formatter, "set_powerlimits"):
                formatter.set_powerlimits(appearance.numbers.scientific_limits)
        for spine in axis.spines.values():
            spine.set_color(colors.spine)
            spine.set_linewidth(context.spine_width)
        self._style_axis_labels(axis, context, context.axis_label_size)
        self._style_text(
            axis.title,
            colors.text,
            context.title_size,
            appearance.typography.font_family,
            appearance.typography.title_weight,
        )
        over_image = grid.visible and grid.on_images and not line
        axis.set_axisbelow("line" if over_image else True)
        if over_image or (grid.visible and line):
            axis.grid(
                True,
                axis=grid.axis,
                which=grid.which,
                color=colors.grid,
                linestyle=grid.line_style,
                linewidth=context.grid_line_width,
                alpha=grid.alpha,
            )
        else:
            axis.grid(False, axis="both", which="both")
        self._apply_decor(axis)

    def _style_colorbar(self, colorbar, context):
        axis, appearance = colorbar.ax, context.appearance
        axis.set_facecolor(appearance.colors.axes_background)
        self._style_ticks(axis, context, context.colorbar_tick_size)
        replacement = bounded_formatter_like(colorbar.formatter)
        if replacement is not None:
            replacement.set_useMathText(appearance.numbers.use_math_text)
            replacement.set_powerlimits(appearance.numbers.scientific_limits)
            colorbar.formatter = replacement
            colorbar.update_ticks()
        for spine in (colorbar.outline, *axis.spines.values()):
            spine.set_edgecolor(appearance.colors.colorbar_outline)
            spine.set_linewidth(context.colorbar_outline_width)
        self._style_axis_labels(axis, context, context.colorbar_label_size)
        self._apply_decor(axis)

    @staticmethod
    def _style_text(artist, color, size, family, weight=None):
        artist.set_color(color)
        artist.set_fontsize(size)
        if family:
            artist.set_fontfamily(family)
        if weight is not None:
            artist.set_fontweight(weight)


def _margins(plan):
    layout = plan.context.appearance.layout
    return {
        PlotDimension.ONE_D: layout.one_dimensional,
        PlotDimension.TWO_D: layout.two_dimensional,
        PlotDimension.THREE_D: layout.three_dimensional,
    }[plan.kind]


# -- geometry ----------------------------------------------------------------------------


def _joined_line(x_values, blocks, edges):
    """One polyline through all blocks, broken where the mesh has a gap."""
    order = np.argsort(edges[:, 0], kind="stable")
    x_parts, y_parts = [], []
    previous = None
    for block in order:
        faces = edges[block]
        if previous is not None:
            scale = max(abs(previous[-1]), abs(faces[0]), 1.0)
            tolerance = max(
                32.0 * np.finfo(float).eps * scale,
                0.05 * min(previous[-1] - previous[-2], faces[1] - faces[0]),
            )
            if abs(previous[-1] - faces[0]) > tolerance:
                x_parts.append([np.nan])
                y_parts.append([np.nan])
        x_parts.append(x_values[block])
        y_parts.append(blocks[block])
        previous = faces
    return np.concatenate(x_parts), np.concatenate(y_parts)


def _plane_vertices(blocks, axes):
    """Corners ``(blocks, rows, columns, 3)`` of the cells of one plane, in space."""
    horizontal = np.array([block.horizontal_edges for block in blocks])
    vertical = np.array([block.vertical_edges for block in blocks])
    count, columns, rows = *horizontal.shape, vertical.shape[1]
    vertices = np.empty((count, rows, columns, 3))
    vertices[..., axes[0]] = horizontal[:, None, :]
    vertices[..., axes[1]] = vertical[:, :, None]
    vertices[..., axes[2]] = blocks[0].position
    return vertices


def _outline_segments(vertices):
    """Block boundaries as segments, with the face each one belongs to.

    Segments are padded to four corners (going forth and back) so that they fit in one
    array with the faces.
    """
    count, rows, columns = (n - k for n, k in zip(vertices.shape, (0, 1, 1)))
    faces = np.arange(count * rows * columns).reshape(count, rows, columns)
    segments = [
        np.stack((edge[:, :-1], edge[:, 1:], edge[:, 1:], edge[:, :-1]), axis=2)
        for edge in (
            vertices[:, 0],
            vertices[:, -1],
            vertices[:, :, 0],
            vertices[:, :, -1],
        )
    ]
    owners = (faces[:, 0], faces[:, -1], faces[:, :, 0], faces[:, :, -1])
    return (
        np.concatenate([edge.reshape(-1, 4, 3) for edge in segments]),
        np.concatenate([face.ravel() for face in owners]),
    )


def _light_colors(colors, normal_axis, lighting):
    """Two-sided lighting of a plane: one brightness for the whole plane."""
    if not lighting.enabled:
        return colors
    direction = np.asarray(lighting.direction, dtype=float)
    facing = abs(direction[normal_axis]) / np.linalg.norm(direction)
    lit = np.array(colors, copy=True)
    lit[..., :3] *= lighting.ambient + lighting.diffuse * facing
    return lit
