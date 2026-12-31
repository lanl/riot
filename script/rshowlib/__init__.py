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

"""Reusable, backend-neutral implementation of the rshow PHDF viewer."""

RSHOW_API_VERSION = 1
RSHOW_CAPABILITIES = frozenset(
    {
        "datasets_v1",
        "viewer_orchestration_v1",
        "fast_amr_rendering_v1",
        "plot_appearance_v1",
        "three_dimensional_lighting_v1",
        "render_customizer_v1",
        "three_dimensional_scene_v1",
        "three_dimensional_slices_v1",
        "qt_viewer_v1",
        "lineout_v1",
        "reflection_v1",
        "font_scale_v1",
        "figure_title_v1",
        "per_panel_settings_v1",
    }
)

from .errors import (
    DumpOpenError,
    ExportCancelled,
    ExportDependencyError,
    InvalidRangeError,
    InvalidSelectionError,
    InvalidStyleError,
    NoPlottableVariablesError,
    PhdfDependencyError,
    RenderError,
    RshowError,
    UnknownVariableError,
)
from .exporting import export_movie, save_figure
from .models import (
    DEFAULT_LINE_COLORS,
    AxisLimits,
    CameraState,
    DatasetEntry,
    MatchMode,
    DumpInfo,
    FieldSelection,
    GridStyle,
    NumberFormatStyle,
    LineoutDirection,
    LineoutSpec,
    LineoutState,
    PanelLayout,
    PanelMargins,
    PanelSettings,
    PanelSpec,
    PlotAppearance,
    PlotColors,
    PlotDimension,
    PlotLayoutStyle,
    PlotLightingStyle,
    PlotRequest,
    PlotStrokes,
    PlotStyle,
    PlotTypography,
    RenderMode,
    RenderResult,
    Reflection,
    ResultTransition,
    SceneSlice,
    SlicePlane,
    SliceSpec,
    SliceState,
    SuggestedRanges,
    TickStyle,
    VariableInfo,
    publication_appearance,
)
from .phdf_source import (
    DumpDataset,
    SliceBlockData,
    default_reader_factory,
    dump_time,
    neighboring_dumps,
    phdf_series_key,
)
from .lineout import LineoutView, reflect_blocks, reflected_extent
from .ranges import (
    coordinate_edges,
    finite_range,
    format_indices,
    panel_grid,
    parse_indices,
    suggest_ranges,
)
from .rendering import RenderArtifacts, RshowRenderer
from .session import RshowSession
from .viewer import RshowViewer

__all__ = [
    "RSHOW_API_VERSION",
    "RSHOW_CAPABILITIES",
    "DEFAULT_LINE_COLORS",
    "AxisLimits",
    "CameraState",
    "DatasetEntry",
    "MatchMode",
    "DumpDataset",
    "DumpInfo",
    "FieldSelection",
    "GridStyle",
    "NumberFormatStyle",
    "DumpOpenError",
    "ExportCancelled",
    "ExportDependencyError",
    "InvalidRangeError",
    "InvalidSelectionError",
    "InvalidStyleError",
    "NoPlottableVariablesError",
    "PhdfDependencyError",
    "LineoutDirection",
    "LineoutSpec",
    "LineoutState",
    "LineoutView",
    "PanelLayout",
    "PanelMargins",
    "PanelSettings",
    "PanelSpec",
    "PlotAppearance",
    "PlotColors",
    "PlotDimension",
    "PlotLayoutStyle",
    "PlotLightingStyle",
    "PlotRequest",
    "PlotStrokes",
    "PlotStyle",
    "PlotTypography",
    "RenderArtifacts",
    "RenderResult",
    "RenderMode",
    "Reflection",
    "ResultTransition",
    "SceneSlice",
    "RenderError",
    "RshowError",
    "RshowRenderer",
    "RshowSession",
    "RshowViewer",
    "SuggestedRanges",
    "TickStyle",
    "SlicePlane",
    "SliceBlockData",
    "SliceSpec",
    "SliceState",
    "UnknownVariableError",
    "VariableInfo",
    "coordinate_edges",
    "default_reader_factory",
    "dump_time",
    "export_movie",
    "finite_range",
    "format_indices",
    "neighboring_dumps",
    "panel_grid",
    "parse_indices",
    "phdf_series_key",
    "publication_appearance",
    "reflect_blocks",
    "reflected_extent",
    "save_figure",
    "suggest_ranges",
]
