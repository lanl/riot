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

"""Backend-neutral request and result models for rshow."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

DEFAULT_LINE_COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
)


class PlotDimension(Enum):
    ONE_D = 1
    TWO_D = 2
    THREE_D = 3


class SlicePlane(Enum):
    XY = "xy"
    XZ = "xz"
    YZ = "yz"


class RenderMode(Enum):
    SLICE_2D = "slice_2d"
    SCENE_3D = "scene_3d"


class LineoutDirection(Enum):
    """Coordinate axis a 2-D lineout runs along (the other axis is held fixed)."""

    X = "x"
    Y = "y"


class PanelLayout(Enum):
    AUTO = "auto"
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class MatchMode(Enum):
    """How open dump series that move together are matched to one another."""

    TIME = "time"
    INDEX = "index"


class ResultTransition(Enum):
    NEW_RESULT = "new_result"
    SAME_SERIES = "same_series"


@dataclass(frozen=True)
class SliceSpec:
    plane: SlicePlane = SlicePlane.XY
    position: float | None = None
    swap_axes: bool = False


@dataclass(frozen=True)
class LineoutSpec:
    """A 1-D cut through a 2-D dump.

    ``position`` is the coordinate on the axis perpendicular to ``direction`` (for
    example ``y`` for a lineout along ``x``); ``None`` selects the domain center.
    """

    direction: LineoutDirection = LineoutDirection.X
    position: float | None = None


@dataclass(frozen=True)
class LineoutState:
    spec: LineoutSpec
    minimum: float
    maximum: float
    step: float


@dataclass(frozen=True)
class Reflection:
    """Mirror a 2-D plot across the named domain boundaries.

    The axes are the simulation ``x`` and ``y`` coordinates. For example,
    ``x_min=True`` on an ``(r, z)`` cylindrical dump mirrors the domain across
    ``r = r_min`` to show both sides of the axis.
    """

    x_min: bool = False
    x_max: bool = False
    y_min: bool = False
    y_max: bool = False

    @property
    def any(self) -> bool:
        return self.x_min or self.x_max or self.y_min or self.y_max


@dataclass(frozen=True)
class SliceState:
    spec: SliceSpec
    minimum: float
    maximum: float
    step: float


@dataclass(frozen=True)
class SceneSlice:
    spec: SliceSpec
    opacity: float = 1.0
    visible: bool = True


@dataclass(frozen=True)
class CameraState:
    elevation: float = 30.0
    azimuth: float = -60.0
    roll: float = 0.0
    x_limits: tuple[float, float] | None = None
    y_limits: tuple[float, float] | None = None
    z_limits: tuple[float, float] | None = None


@dataclass(frozen=True)
class FieldSelection:
    variable: str
    indices: tuple[int, ...] = ()
    slice_spec: SliceSpec | None = None


@dataclass(frozen=True)
class AxisLimits:
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    value_min: float | None = None
    value_max: float | None = None


@dataclass(frozen=True)
class PlotColors:
    """Colors used for figure, axes, data, grids, and colorbars."""

    figure_background: str = "white"
    axes_background: str = "white"
    text: str = "black"
    title: str = "black"
    axis_label: str = "black"
    tick: str = "black"
    spine: str = "black"
    grid: str = "#b0b0b0"
    block_outline: str = "black"
    colorbar_outline: str = "black"
    line_palette: tuple[str, ...] = DEFAULT_LINE_COLORS
    colormap_bad: str | None = None
    colormap_under: str | None = None
    colormap_over: str | None = None


@dataclass(frozen=True)
class PlotTypography:
    """Font families, sizes, and weights for renderer-created text."""

    font_family: tuple[str, ...] = ()
    title_size: float | None = None
    axis_label_size: float | None = None
    tick_label_size: float | None = None
    colorbar_label_size: float | None = None
    colorbar_tick_size: float | None = None
    title_weight: str = "normal"
    axis_label_weight: str = "normal"


@dataclass(frozen=True)
class PlotStrokes:
    """Line widths and tick metrics; ``None`` retains legacy formulas."""

    data_line_width: float | None = None
    block_outline_width: float | None = None
    spine_width: float | None = None
    colorbar_outline_width: float | None = None
    major_tick_width: float | None = None
    minor_tick_width: float | None = None
    major_tick_length: float | None = None
    minor_tick_length: float | None = None


@dataclass(frozen=True)
class GridStyle:
    """Grid visibility and line presentation (``on_images``: also over images)."""

    visible: bool = False
    axis: str = "both"
    which: str = "major"
    line_style: str = "-"
    line_width: float = 0.8
    alpha: float = 1.0
    on_images: bool = True


@dataclass(frozen=True)
class PanelMargins:
    """Normalized subplot margins and inter-panel spacing."""

    left: float
    right: float
    bottom: float
    top: float
    horizontal_space: float
    vertical_space: float


@dataclass(frozen=True)
class PlotLayoutStyle:
    """Dimension-specific subplot, title, and colorbar layout."""

    one_dimensional: PanelMargins = field(
        default_factory=lambda: PanelMargins(0.11, 0.96, 0.08, 0.91, 0.28, 0.14)
    )
    two_dimensional: PanelMargins = field(
        default_factory=lambda: PanelMargins(0.09, 0.87, 0.07, 0.91, 0.40, 0.16)
    )
    title_y: float = 0.985
    colorbar_size: float = 0.04
    colorbar_padding: float = 0.03
    three_dimensional: PanelMargins = field(
        default_factory=lambda: PanelMargins(0.04, 0.88, 0.04, 0.93, 0.32, 0.14)
    )
    three_dimensional_zoom: float = 1.0
    three_dimensional_auto_zoom: bool = True
    three_dimensional_max_zoom: float = 1.25
    three_dimensional_colorbar_size: float = 0.025
    three_dimensional_colorbar_padding: float = 0.22
    three_dimensional_max_ticks: int = 4


@dataclass(frozen=True)
class TickStyle:
    """Tick direction, placement, and minor-tick visibility."""

    direction: str = "out"
    show_top: bool = False
    show_right: bool = False
    show_minor: bool = False


@dataclass(frozen=True)
class NumberFormatStyle:
    """Axis-number formatting independent of a frontend toolkit."""

    use_math_text: bool = False
    scientific_limits: tuple[int, int] = (-5, 6)


@dataclass(frozen=True)
class PlotLightingStyle:
    """Cheap world-space lighting for three-dimensional slice planes."""

    enabled: bool = True
    direction: tuple[float, float, float] = (1.0, -1.5, 2.0)
    ambient: float = 0.6
    diffuse: float = 0.4


@dataclass(frozen=True)
class PlotAppearance:
    """Complete backend-neutral declarative plot appearance."""

    colors: PlotColors = field(default_factory=PlotColors)
    typography: PlotTypography = field(default_factory=PlotTypography)
    strokes: PlotStrokes = field(default_factory=PlotStrokes)
    grid: GridStyle = field(default_factory=GridStyle)
    layout: PlotLayoutStyle = field(default_factory=PlotLayoutStyle)
    rasterize_mesh: bool = True
    ticks: TickStyle = field(default_factory=TickStyle)
    numbers: NumberFormatStyle = field(default_factory=NumberFormatStyle)
    lighting: PlotLightingStyle = field(default_factory=PlotLightingStyle)


def publication_appearance() -> PlotAppearance:
    """Return the backend-neutral publication appearance used by rshow."""

    return PlotAppearance(
        typography=PlotTypography(
            font_family=("STIXGeneral", "Times New Roman", "DejaVu Serif"),
            title_size=14.0,
            axis_label_size=14.0,
            tick_label_size=13.0,
            colorbar_label_size=14.0,
            colorbar_tick_size=13.0,
        ),
        ticks=TickStyle(
            direction="in", show_top=True, show_right=True, show_minor=True
        ),
        numbers=NumberFormatStyle(use_math_text=True, scientific_limits=(-3, 4)),
    )


@dataclass(frozen=True)
class PlotStyle:
    colormap: str = "inferno"
    logarithmic: bool = False
    log_floor: float = 1.0e-30
    show_block_outlines: bool = False
    equal_aspect: bool = True
    auto_scale_style: bool = True
    base_font_size: float = 14.0
    font_scale: float = 1.0
    panel_layout: PanelLayout = PanelLayout.AUTO
    appearance: PlotAppearance = field(default_factory=PlotAppearance)
    fast_render: bool = False
    show_figure_title: bool = False


@dataclass(frozen=True)
class PanelSettings:
    """Presentation settings owned by one panel.

    Everything a panel can set independently of the others lives here; options that
    apply to the whole figure (theme, fonts, layout, log floor, fast rendering, ...)
    stay in :class:`PlotStyle`. ``colormap`` is a matplotlib name (``_r`` reverses).
    ``name`` replaces the variable name in the colorbar or line-plot label when
    nonempty (LaTeX-style math allowed, see ``texfonts.custom_text``).
    ``y_label`` overrides the automatic y-axis label when nonempty. The ``show_*``
    flags switch off the colorbar, the x/y axis labels, the tick labels (also the
    colorbar's), and the tick marks of this panel. ``lineout`` only
    matters for 2-D dumps and only when ``as_lineout`` is set.
    """

    hidden: bool = False
    colormap: str = "inferno"
    logarithmic: bool = False
    show_block_outlines: bool = False
    equal_aspect: bool = True
    as_lineout: bool = False
    lineout: LineoutSpec = field(default_factory=LineoutSpec)
    reflection: Reflection = field(default_factory=Reflection)
    limits: AxisLimits = field(default_factory=AxisLimits)
    y_label: str = ""
    name: str = ""
    show_colorbar: bool = True
    show_axis_labels: bool = True
    show_tick_labels: bool = True
    show_ticks: bool = True


@dataclass(frozen=True)
class PanelSpec:
    """One panel: the field it shows, how it looks, and an optional locked range."""

    selection: FieldSelection
    settings: PanelSettings = field(default_factory=PanelSettings)
    locked_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class PlotRequest:
    """What to draw.

    ``panels`` (when nonempty) is authoritative: the first entry is the primary panel
    and each carries its own :class:`PanelSettings`, so the request's ``limits`` and the
    per-panel fields of ``style`` are ignored. When ``panels`` is empty the renderer
    derives the panels from ``primary``, ``additional_panels``, ``limits`` and ``style``.
    """

    primary: FieldSelection
    additional_panels: tuple[FieldSelection, ...] = ()
    limits: AxisLimits = field(default_factory=AxisLimits)
    style: PlotStyle = field(default_factory=PlotStyle)
    render_mode: RenderMode = RenderMode.SLICE_2D
    scene_slices: tuple[SceneSlice, ...] = ()
    camera: CameraState = field(default_factory=CameraState)
    panels: tuple[PanelSpec, ...] = ()


@dataclass(frozen=True)
class VariableInfo:
    """A plottable field.

    ``location`` is where its values live on the mesh: ``Cell``, ``Face``, ``Edge`` or
    ``Node``. The first selectable axis of face and edge fields is the direction (x, y
    or z) of the face normal or of the edge.
    """

    name: str
    shape: tuple[int, ...]
    selectable_shape: tuple[int, ...]
    location: str = "Cell"


@dataclass(frozen=True)
class DatasetEntry:
    """One open dataset (dump series) as the viewer presents it.

    ``label`` is the name shown for the series: the one the user gave it, else the
    shortest name that tells the open series apart (usually the series name, with
    enough of its directory to be unambiguous; see ``default_label``). ``linked``
    series move together under the previous/next/play controls; ``hidden`` ones
    stay open but are not drawn.
    """

    index: int
    label: str
    path: Path
    paths: tuple[Path, ...]
    dump_index: int
    time: float | None
    hidden: bool
    linked: bool
    default_label: str = ""
    """The automatic name; ``label`` is this unless the user renamed the dataset."""


@dataclass(frozen=True)
class DumpInfo:
    path: Path
    neighboring_dumps: tuple[Path, ...]
    variables: tuple[VariableInfo, ...]
    dimension: PlotDimension
    time: float | None


@dataclass(frozen=True)
class SuggestedRanges:
    limits: AxisLimits


@dataclass(frozen=True)
class RenderResult:
    panel_count: int
    dimension: PlotDimension
    title: str
