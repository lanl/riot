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

"""Toolkit-independent viewer state and orchestration."""

from dataclasses import replace
from pathlib import Path

from .errors import DumpOpenError, brief, InvalidSelectionError, UnknownVariableError
from .models import (
    AxisLimits,
    CameraState,
    ComparisonMode,
    LineoutDirection,
    LineoutSpec,
    LineoutState,
    Reflection,
    FieldSelection,
    PanelSettings,
    PanelSpec,
    PlotDimension,
    PlotRequest,
    PlotStyle,
    RenderMode,
    ResultTransition,
    SceneSlice,
    SlicePlane,
    SliceSpec,
    SliceState,
)
from .phdf_source import (
    PhdfReaderFactory,
    default_reader_factory,
    dump_time,
    phdf_series_key,
)
from .lineout import LineoutView, lineout_bounds, reflected_extent
from .prefetch import DumpPrefetcher
from .ranges import finite_range, suggest_ranges
from .session import RshowSession


class RshowViewer:
    """Own reusable viewer state without depending on Tk, Qt, or Matplotlib widgets."""

    def __init__(
        self,
        reader_factory: PhdfReaderFactory = default_reader_factory,
        time_reader=dump_time,
    ):
        self._reader_factory = reader_factory
        self.session = RshowSession(reader_factory)
        self.comparison_session = RshowSession(reader_factory)
        self._prefetcher = DumpPrefetcher(reader_factory)
        self._time_reader = time_reader
        self._comparison_paths = ()
        self._comparison_times = {}
        self._comparison_enabled = False
        self._comparison_mode = ComparisonMode.TIME
        self._primary = None
        self._additional_panels = ()
        self._panel_settings = (PanelSettings(),)
        self._slice_spec = SliceSpec()
        self._lineout_spec = LineoutSpec()
        self._notices = []
        self._reflection = Reflection()
        self._limits = AxisLimits()
        self._style = PlotStyle()
        self._value_scale_locked = False
        self._locked_ranges = {}
        self._series_ranges = {}
        self._last_result_transition = ResultTransition.NEW_RESULT
        self._render_mode = RenderMode.SLICE_2D
        self._scene_slices = ()
        self._camera = CameraState()

    @property
    def dataset(self):
        return self.session.dataset

    @property
    def dump_info(self):
        return self.session.dump_info

    @property
    def comparison_dataset(self):
        return self.comparison_session.dataset if self.comparison_active else None

    @property
    def comparison_info(self):
        return self.comparison_session.dump_info

    @property
    def comparison_active(self) -> bool:
        return self._comparison_enabled and self.comparison_session.dataset is not None

    @property
    def comparison_enabled(self) -> bool:
        return self._comparison_enabled

    @property
    def comparison_mode(self) -> ComparisonMode:
        return self._comparison_mode

    @property
    def primary_selection(self) -> FieldSelection | None:
        return (
            None if self._primary is None else self._resolved_selection(self._primary)
        )

    @property
    def additional_panels(self) -> tuple[FieldSelection, ...]:
        return tuple(
            self._resolved_selection(panel) for panel in self._additional_panels
        )

    @property
    def panels(self) -> tuple[PanelSpec, ...]:
        """All panels, primary first, with resolved selections and their settings."""
        if self._primary is None:
            return ()
        selections = (self.primary_selection, *self.additional_panels)
        return tuple(
            PanelSpec(selection, settings)
            for selection, settings in zip(selections, self._panel_settings)
        )

    @property
    def slice_state(self) -> SliceState | None:
        if (
            self.dataset is None
            or self.dump_info.dimension is not PlotDimension.THREE_D
        ):
            return None
        low, high, step = self.dataset.slice_bounds(self._slice_spec.plane)
        position = self._slice_spec.position
        if position is None:
            position = 0.5 * (low + high)
        else:
            position = min(max(position, low), high)
        return SliceState(replace(self._slice_spec, position=position), low, high, step)

    @property
    def lineout_state(self) -> LineoutState | None:
        """Lineout position limits for a 2-D dump, or ``None`` for other dumps."""
        if self.dataset is None or self.dump_info.dimension is not PlotDimension.TWO_D:
            return None
        low, high, step = lineout_bounds(self.dataset, self._lineout_spec.direction)
        position = self._lineout_spec.position
        if position is None:
            position = 0.5 * (low + high)
        else:
            position = min(max(position, low), high)
        return LineoutState(
            replace(self._lineout_spec, position=position), low, high, step
        )

    def lineout_state_for(self, spec: LineoutSpec) -> LineoutState | None:
        """Position limits for ``spec`` on the open 2-D dump (``None`` otherwise).

        The returned state's spec has its position clamped into the domain.
        """
        if self.dataset is None or self.dump_info.dimension is not PlotDimension.TWO_D:
            return None
        low, high, step = lineout_bounds(self.dataset, spec.direction)
        position = spec.position
        position = (
            0.5 * (low + high) if position is None else min(max(position, low), high)
        )
        return LineoutState(replace(spec, position=position), low, high, step)

    @property
    def reflection(self) -> Reflection:
        return self._reflection

    @property
    def lineout_active(self) -> bool:
        """True when the primary panel of a 2-D dump is shown as a 1-D lineout."""
        return self._panel_lineout(self._panel_settings[0])

    def _panel_lineout(self, settings: PanelSettings) -> bool:
        return (
            settings.as_lineout
            and self._render_mode is not RenderMode.SCENE_3D
            and self.dataset is not None
            and self.dump_info.dimension is PlotDimension.TWO_D
        )

    @property
    def value_scale_locked(self) -> bool:
        return self._value_scale_locked

    @property
    def last_result_transition(self) -> ResultTransition:
        return self._last_result_transition

    @property
    def render_mode(self) -> RenderMode:
        return self._render_mode

    @property
    def scene_slices(self) -> tuple[SceneSlice, ...]:
        return self._scene_slices

    @property
    def camera(self) -> CameraState:
        return self._camera

    def open(self, path: Path):
        previous_path = None if self.dump_info is None else self.dump_info.path
        prefetched = self._prefetcher.take(path)
        info = (
            self.session.open(path)
            if prefetched is None
            else self.session.adopt(prefetched)
        )
        self._last_result_transition = (
            ResultTransition.SAME_SERIES
            if previous_path is not None
            and self._same_result_series(previous_path, info.path)
            else ResultTransition.NEW_RESULT
        )
        if self._last_result_transition is ResultTransition.NEW_RESULT:
            self.clear_series_ranges()
            self._camera = replace(
                self._camera,
                x_limits=None,
                y_limits=None,
                z_limits=None,
            )
        self._normalize_selections()
        self._normalize_slice()
        self._normalize_lineout()
        self._normalize_scene_slices()
        self._reconcile_comparison()
        return info

    def consume_notices(self) -> list[str]:
        """Return and clear messages about state changed automatically (not errors)."""
        notices, self._notices = self._notices, []
        return notices

    def _reconcile_comparison(self) -> None:
        """Keep run B only while it still matches the freshly opened run A.

        Opening a different result can leave run B with another dimensionality or
        without the plotted variables. Rather than failing the open (which would
        leave the user with a half-updated viewer) run B is closed and a notice is
        recorded for the front end to display.
        """
        if not (self._comparison_enabled and self._comparison_paths):
            return
        try:
            self.sync_comparison()
            for selection in (self._primary, *self._additional_panels):
                if selection is not None:
                    self.comparison_dataset.variable_info(selection.variable)
        except Exception as exc:
            self.clear_comparison()
            self._notices.append(
                f"Run B was closed because it does not match: {brief(exc, 300)}"
            )

    def prefetch(self, path: Path | None) -> None:
        """Start loading ``path`` (typically the next frame) in the background.

        The dump and the currently selected fields are read on a worker thread so
        the next :meth:`open` of the same path is nearly instant. Call it right
        after opening a frame, before rendering it, so loading overlaps drawing.
        It is a hint: any failure is ignored and :meth:`open` loads normally.
        """
        if path is None or self.dataset is None or self._primary is None:
            return
        path = Path(path)
        if path == self.dump_info.path:
            return
        try:
            selections = tuple(
                self._resolved_selection(selection)
                for selection in (self._primary, *self._additional_panels)
            )
            self._prefetcher.request(path, selections)
        except Exception:
            pass

    def reload(self):
        if self.dump_info is None:
            raise DumpOpenError("No dump is open")
        return self.open(self.dump_info.path)

    def step(self, amount: int):
        if self.dump_info is None:
            raise DumpOpenError("No dump is open")
        paths = self.dump_info.neighboring_dumps
        try:
            current = paths.index(self.dump_info.path)
        except ValueError:
            current = 0
        target = paths[max(0, min(len(paths) - 1, current + amount))]
        return self.open(target)

    def next_path(self, loop: bool = False) -> Path | None:
        if self.dump_info is None:
            return None
        paths = self.dump_info.neighboring_dumps
        try:
            index = paths.index(self.dump_info.path) + 1
        except ValueError:
            index = 0
        if index < len(paths):
            return paths[index]
        return paths[0] if loop and paths else None

    def select_primary(self, variable: str, indices=()) -> FieldSelection:
        selection = self._validate_selection(FieldSelection(variable, tuple(indices)))
        if selection != self._primary:
            self.clear_locked_ranges()
        self._primary = selection
        return self._resolved_selection(selection)

    def set_additional_panels(self, panels) -> tuple[FieldSelection, ...]:
        normalized = tuple(
            self._validate_selection(
                FieldSelection(panel.variable, tuple(panel.indices))
            )
            for panel in panels
        )
        if normalized != self._additional_panels:
            self.clear_locked_ranges()
        self._additional_panels = normalized
        self._panel_settings = self._fit_settings(
            self._panel_settings, len(normalized) + 1
        )
        return self.additional_panels

    @staticmethod
    def _fit_settings(settings, count):
        """Resize ``settings`` to ``count`` entries; new panels copy the primary's."""
        template = replace(settings[0], hidden=False)
        return tuple(
            settings[index] if index < len(settings) else template
            for index in range(count)
        )

    def set_panels(self, panels) -> tuple[PanelSpec, ...]:
        """Replace every panel (primary first) together with its settings."""
        panels = tuple(panels)
        if not panels:
            raise InvalidSelectionError("At least one panel is required")
        selections = tuple(
            self._validate_selection(
                FieldSelection(panel.selection.variable, tuple(panel.selection.indices))
            )
            for panel in panels
        )
        settings = tuple(self._validated_settings(panel.settings) for panel in panels)
        if selections != (self._primary, *self._additional_panels):
            self.clear_locked_ranges()
        self._primary = selections[0]
        self._additional_panels = selections[1:]
        self._panel_settings = settings
        return self.panels

    def set_panel_settings(self, index: int, settings: PanelSettings) -> PanelSettings:
        if not 0 <= index < len(self._panel_settings):
            raise InvalidSelectionError(f"There is no panel {index}")
        settings = self._validated_settings(settings)
        updated = list(self._panel_settings)
        updated[index] = settings
        self._panel_settings = tuple(updated)
        return settings

    @staticmethod
    def _validated_settings(settings: PanelSettings) -> PanelSettings:
        if not isinstance(settings, PanelSettings):
            raise InvalidSelectionError("Panel settings are required")
        return settings

    def _apply_to_all_panels(self, **fields) -> None:
        self._panel_settings = tuple(
            replace(settings, **fields) for settings in self._panel_settings
        )

    def set_slice(
        self,
        plane: SlicePlane | str | None = None,
        position: float | None = None,
        swap_axes: bool | None = None,
        reset_position: bool = False,
    ) -> SliceState | None:
        selected_plane = self._slice_spec.plane if plane is None else SlicePlane(plane)
        selected_swap = (
            self._slice_spec.swap_axes if swap_axes is None else bool(swap_axes)
        )
        selected_position = None if reset_position else position
        if (
            position is None
            and not reset_position
            and selected_plane is self._slice_spec.plane
        ):
            selected_position = self._slice_spec.position
        previous = self._slice_spec
        self._slice_spec = SliceSpec(selected_plane, selected_position, selected_swap)
        self._normalize_slice()
        if self._slice_spec != previous:
            self.clear_locked_ranges()
        return self.slice_state

    def set_lineout(
        self,
        direction: LineoutDirection | str | None = None,
        position: float | None = None,
        reset_position: bool = False,
    ) -> LineoutState | None:
        selected = (
            self._lineout_spec.direction
            if direction is None
            else LineoutDirection(direction)
        )
        selected_position = None if reset_position else position
        if (
            position is None
            and not reset_position
            and selected is self._lineout_spec.direction
        ):
            selected_position = self._lineout_spec.position
        previous = self._lineout_spec
        self._lineout_spec = LineoutSpec(selected, selected_position)
        state = self.lineout_state
        if state is not None:
            self._lineout_spec = state.spec
        if self._lineout_spec != previous:
            self.clear_locked_ranges()
        self._apply_to_all_panels(lineout=self._lineout_spec)
        return state

    def step_lineout(self, cells: int) -> LineoutState | None:
        state = self.lineout_state
        if state is None:
            return None
        position = min(
            max(state.spec.position + cells * state.step, state.minimum), state.maximum
        )
        return self.set_lineout(position=position)

    def set_reflection(
        self, reflection: Reflection | None = None, **flags
    ) -> Reflection:
        """Set which domain boundaries a 2-D plot or lineout is mirrored across."""
        selected = (
            reflection if reflection is not None else replace(self._reflection, **flags)
        )
        if selected != self._reflection:
            self.clear_locked_ranges()
        self._reflection = selected
        self._apply_to_all_panels(reflection=selected)
        return selected

    def step_slice(self, cells: int) -> SliceState | None:
        state = self.slice_state
        if state is None:
            return None
        position = min(
            max(state.spec.position + cells * state.step, state.minimum), state.maximum
        )
        return self.set_slice(position=position)

    def set_render_mode(self, mode: RenderMode | str) -> RenderMode:
        selected = RenderMode(mode)
        if selected is not self._render_mode:
            self.clear_locked_ranges()
        if selected is RenderMode.SCENE_3D and not self._scene_slices:
            state = self.slice_state
            if state is not None:
                self._scene_slices = (SceneSlice(state.spec),)
        was_lineout = self._render_mode is RenderMode.LINEOUT_1D
        self._render_mode = selected
        if selected is RenderMode.LINEOUT_1D:
            self._apply_to_all_panels(as_lineout=True)
        elif was_lineout:
            self._apply_to_all_panels(as_lineout=False)
        return selected

    def set_scene_slices(self, slices) -> tuple[SceneSlice, ...]:
        self._scene_slices = tuple(self._validate_scene_slice(item) for item in slices)
        self._normalize_scene_slices()
        self.clear_locked_ranges()
        return self._scene_slices

    def add_scene_slice(
        self, spec: SliceSpec | None = None, opacity: float = 1.0
    ) -> SceneSlice:
        state = self.slice_state
        selected = spec if spec is not None else (None if state is None else state.spec)
        if selected is None:
            raise InvalidSelectionError(
                "3-D scene slices require a three-dimensional dump"
            )
        item = self._validate_scene_slice(SceneSlice(selected, opacity))
        self.set_scene_slices((*self._scene_slices, item))
        return self._scene_slices[-1]

    def update_scene_slice(
        self, index: int, spec: SliceSpec | None = None, opacity: float | None = None
    ) -> SceneSlice:
        current = self._scene_slices[index]
        replacement = SceneSlice(
            current.spec if spec is None else spec,
            current.opacity if opacity is None else opacity,
            current.visible,
        )
        items = list(self._scene_slices)
        items[index] = replacement
        self.set_scene_slices(items)
        return self._scene_slices[index]

    def remove_scene_slice(self, index: int) -> tuple[SceneSlice, ...]:
        items = list(self._scene_slices)
        del items[index]
        return self.set_scene_slices(items)

    def activate_scene_slice(self, index: int) -> SliceState:
        """Use a stored scene slice as the active two-dimensional slice."""
        item = self._scene_slices[index]
        return self.set_slice(
            item.spec.plane,
            item.spec.position,
            item.spec.swap_axes,
        )

    def set_camera(self, camera: CameraState) -> CameraState:
        self._camera = camera
        return camera

    def reset_camera(self) -> CameraState:
        self._camera = CameraState()
        return self._camera

    def configure(
        self,
        primary: FieldSelection | None = None,
        additional_panels=None,
        limits: AxisLimits | None = None,
        style: PlotStyle | None = None,
    ) -> None:
        if primary is not None:
            self.select_primary(primary.variable, primary.indices)
            if primary.slice_spec is not None:
                self.set_slice(
                    primary.slice_spec.plane,
                    primary.slice_spec.position,
                    primary.slice_spec.swap_axes,
                )
        if additional_panels is not None:
            self.set_additional_panels(additional_panels)
        if limits is not None:
            self._limits = limits
            self._panel_settings = tuple(
                replace(
                    settings,
                    limits=(
                        limits
                        if index == 0
                        else replace(limits, value_min=None, value_max=None)
                    ),
                )
                for index, settings in enumerate(self._panel_settings)
            )
        if style is not None:
            self._style = style
            self._apply_to_all_panels(
                colormap=style.colormap,
                logarithmic=style.logarithmic,
                show_block_outlines=style.show_block_outlines,
                equal_aspect=style.equal_aspect,
            )

    def set_style(self, style: PlotStyle) -> None:
        """Set the figure-wide style without touching any panel's own settings."""
        self._style = style

    def clear_series_ranges(self) -> None:
        self._series_ranges.clear()

    @property
    def series_ranges_active(self) -> bool:
        return bool(self._series_ranges) and self._value_scale_locked

    def find_series_ranges(self, progress=None) -> list[AxisLimits] | None:
        """Find every panel's value range over the whole output series and lock to it.

        Each dump of the open series (and run B's matching dumps while a comparison
        is shown) is read once. The union of the panels' value ranges, plus the
        y range of line plots, is remembered and the value scale is locked, so the
        ranges stay fixed while stepping or playing through the series. Dumps that
        cannot be read or lack a panel's variable are skipped. ``progress(done,
        total)`` may return ``False`` to cancel, in which case nothing changes and
        ``None`` is returned. The result has one :class:`AxisLimits` per panel
        (hidden ones included) holding the ``value_*`` range and, for line plots,
        ``y_*``.
        """
        if self.dataset is None or self._primary is None:
            raise DumpOpenError("No dump is open")
        panels = self.panels
        paths = tuple(self.dump_info.neighboring_dumps) or (self.dump_info.path,)
        partners = self.comparison_paths_for(paths) if self.comparison_active else None
        found = [None] * len(panels)
        reader = RshowSession(self._reader_factory)
        partner_reader = RshowSession(self._reader_factory)
        try:
            for done, path in enumerate(paths):
                if progress is not None and progress(done, len(paths)) is False:
                    return None
                try:
                    reader.open(path)
                    extra = ()
                    if partners is not None:
                        partner_reader.open(partners[done])
                        extra = (partner_reader.dataset,)
                except Exception:
                    continue
                for index, panel in enumerate(panels):
                    try:
                        limits = self._series_limits(reader.dataset, extra, panel)
                    except Exception:
                        continue
                    found[index] = (
                        limits
                        if found[index] is None
                        else self._union_limits(found[index], limits)
                    )
            if progress is not None:
                progress(len(paths), len(paths))
        finally:
            reader.close()
            partner_reader.close()
        if all(item is None for item in found):
            raise InvalidSelectionError("No dump in the series could be read")
        self.set_value_scale_locked(True)
        results = []
        for panel, limits in zip(panels, found):
            results.append(limits if limits is not None else AxisLimits())
            if limits is not None:
                self._series_ranges[
                    self._range_key(panel.selection, panel.settings)
                ] = limits
        return results

    def _series_limits(self, dataset, extra, panel) -> AxisLimits:
        settings = panel.settings
        selection = replace(
            panel.selection,
            slice_spec=(
                self.slice_state.spec
                if self.dump_info.dimension is PlotDimension.THREE_D
                else None
            ),
        )
        datasets = (dataset, *extra)
        if self._panel_lineout(settings):
            datasets = tuple(
                LineoutView(item, settings.lineout, settings.reflection)
                for item in datasets
            )
        limits = suggest_ranges(
            datasets[0],
            selection,
            settings.logarithmic,
            self._style.log_floor,
            datasets[1:],
        ).limits
        return AxisLimits(
            y_min=limits.y_min,
            y_max=limits.y_max,
            value_min=limits.value_min,
            value_max=limits.value_max,
        )

    @staticmethod
    def _union_limits(first: AxisLimits, second: AxisLimits) -> AxisLimits:
        return AxisLimits(
            y_min=min(first.y_min, second.y_min),
            y_max=max(first.y_max, second.y_max),
            value_min=min(first.value_min, second.value_min),
            value_max=max(first.value_max, second.value_max),
        )

    def set_value_scale_locked(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled != self._value_scale_locked:
            self.clear_locked_ranges()
        self._value_scale_locked = enabled

    def clear_locked_ranges(self) -> None:
        self._locked_ranges.clear()

    def suggested_ranges(
        self,
        selection: FieldSelection | None = None,
        preserve_spatial_limits: bool = False,
        panel: int = 0,
    ):
        """Automatic ranges for ``selection`` as shown by panel ``panel``."""
        selected = self._require_selection(selection)
        settings = self._panel_settings[
            min(max(panel, 0), len(self._panel_settings) - 1)
        ]
        lineout = self._panel_lineout(settings)
        ranges = suggest_ranges(
            self._view(self.dataset, settings),
            selected,
            settings.logarithmic,
            self._style.log_floor,
            (
                (self._view(self.comparison_dataset, settings),)
                if self.comparison_active
                else ()
            ),
        )
        limits = ranges.limits
        if (
            settings.reflection.any
            and not lineout
            and self.dump_info.dimension is PlotDimension.TWO_D
        ):
            x_min, x_max, y_min, y_max = reflected_extent(
                (limits.x_min, limits.x_max, limits.y_min, limits.y_max),
                settings.reflection,
            )
            limits = replace(limits, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)
        if (
            self._render_mode is RenderMode.SCENE_3D
            and self.dump_info.dimension is PlotDimension.THREE_D
            and self._scene_slices
        ):
            datasets = (self.dataset,) + (
                (self.comparison_dataset,) if self.comparison_active else ()
            )
            blocks = tuple(
                block
                for dataset in datasets
                for scene_slice in self._scene_slices
                if scene_slice.visible
                for block in dataset.select_blocks(
                    replace(selected, slice_spec=scene_slice.spec)
                )
            )
            low, high = finite_range(
                blocks, settings.logarithmic, self._style.log_floor
            )
            limits = replace(limits, value_min=low, value_max=high)
        if self._value_scale_locked:
            low, high = self._range_for(
                selected, limits.value_min, limits.value_max, settings
            )
            limits = replace(limits, value_min=low, value_max=high)
            series = self._series_ranges.get(self._range_key(selected, settings))
            if series is not None and (
                lineout or self.dump_info.dimension is PlotDimension.ONE_D
            ):
                limits = replace(limits, y_min=series.y_min, y_max=series.y_max)
        if preserve_spatial_limits:
            current = settings.limits
            if self.dump_info.dimension is PlotDimension.ONE_D or lineout:
                limits = replace(limits, x_min=current.x_min, x_max=current.x_max)
            else:
                limits = replace(
                    limits,
                    x_min=current.x_min,
                    x_max=current.x_max,
                    y_min=current.y_min,
                    y_max=current.y_max,
                )
        return replace(ranges, limits=limits)

    def plot_request(self) -> PlotRequest:
        primary = self._require_selection()
        additional = self.additional_panels
        dimension = self.dump_info.dimension
        panels = []
        for selection, settings in zip((primary, *additional), self._panel_settings):
            if dimension is PlotDimension.TWO_D and settings.as_lineout:
                settings = replace(
                    settings, lineout=self.lineout_state_for(settings.lineout).spec
                )
            locked = (
                self._range_for(selection, settings=settings)
                if self._value_scale_locked
                else None
            )
            panels.append(PanelSpec(selection, settings, locked))
        value_ranges = tuple(
            (panel.selection, *panel.locked_range)
            for panel in panels
            if panel.locked_range is not None
        )
        first = panels[0].settings
        lineout_panel = next(
            (
                panel.settings
                for panel in panels
                if dimension is PlotDimension.TWO_D and panel.settings.as_lineout
            ),
            None,
        )
        if dimension is PlotDimension.THREE_D:
            mode = (
                self._render_mode
                if self._render_mode is not RenderMode.LINEOUT_1D
                else RenderMode.SLICE_2D
            )
        elif lineout_panel is not None:
            mode = RenderMode.LINEOUT_1D
        else:
            mode = RenderMode.SLICE_2D
        return PlotRequest(
            primary,
            additional,
            first.limits,
            self._style,
            value_ranges,
            mode,
            self._scene_slices,
            self._camera,
            None if lineout_panel is None else lineout_panel.lineout,
            first.reflection,
            tuple(panels),
        )

    def render(self, renderer, figure, canvas_size=None):
        return renderer.render(
            figure,
            self.dataset,
            self.plot_request(),
            canvas_size,
            comparison_dataset=self.comparison_dataset,
        )

    def open_comparison(self, path: Path):
        staged = RshowSession(self._reader_factory)
        try:
            initial_info = staged.open(path)
            paths = initial_info.neighboring_dumps
            candidates = (initial_info.path,) + tuple(
                candidate for candidate in paths if candidate != initial_info.path
            )
            info = self._open_staged_comparison(staged, candidates, initial_info)
        except Exception:
            staged.close()
            raise
        self._commit_comparison(staged)
        self._comparison_paths = paths
        self._comparison_times.clear()
        self._comparison_enabled = True
        self.clear_locked_ranges()
        return info

    def clear_comparison(self) -> None:
        self.comparison_session.close()
        self._comparison_paths = ()
        self._comparison_times.clear()
        self._comparison_enabled = False
        self.clear_locked_ranges()

    def set_comparison_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        previous = self._comparison_enabled
        self._comparison_enabled = enabled
        try:
            if enabled and self.dataset is not None and self._comparison_paths:
                self.sync_comparison()
        except Exception:
            self._comparison_enabled = previous
            raise
        self.clear_locked_ranges()

    def set_comparison_mode(self, mode: ComparisonMode | str) -> None:
        previous = self._comparison_mode
        self._comparison_mode = ComparisonMode(mode)
        try:
            if self.comparison_active and self.dataset is not None:
                self.sync_comparison()
        except Exception:
            self._comparison_mode = previous
            raise
        self.clear_locked_ranges()

    def comparison_path_for(
        self, primary_path: Path, primary_time: float | None = None
    ) -> Path:
        if not self._comparison_paths:
            raise DumpOpenError("No comparison dump series is open")
        primary_path = Path(primary_path).expanduser().resolve()
        if self._comparison_mode is ComparisonMode.TIME:
            target_time = (
                self._time_reader(primary_path)
                if primary_time is None
                else primary_time
            )
            timed = tuple(
                (path, self._comparison_time(path)) for path in self._comparison_paths
            )
            timed = tuple((path, time) for path, time in timed if time is not None)
            if target_time is not None and timed:
                return min(timed, key=lambda item: abs(item[1] - target_time))[0]
        paths = self.dump_info.neighboring_dumps if self.dump_info is not None else ()
        try:
            index = paths.index(primary_path)
        except ValueError:
            index = 0
        return self._comparison_paths[min(index, len(self._comparison_paths) - 1)]

    def comparison_paths_for(self, primary_paths) -> tuple[Path, ...] | None:
        if not self.comparison_active:
            return None
        return tuple(self.comparison_path_for(path) for path in primary_paths)

    def sync_comparison(self, initial: Path | None = None):
        if not self._comparison_enabled or not self._comparison_paths:
            return None
        if self.dump_info is None:
            return self.comparison_session.dump_info
        target = initial or self.comparison_path_for(
            self.dump_info.path, self.dump_info.time
        )
        candidates = (target,) + tuple(
            path for path in self._comparison_paths if path != target
        )
        staged = RshowSession(self._reader_factory)
        try:
            info = self._open_staged_comparison(staged, candidates)
        except Exception:
            staged.close()
            raise
        self._commit_comparison(staged)
        return info

    def close(self) -> None:
        self._prefetcher.close()
        self.session.close()
        self.comparison_session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def _comparison_time(self, path: Path) -> float | None:
        if path not in self._comparison_times:
            self._comparison_times[path] = self._time_reader(path)
        return self._comparison_times[path]

    @staticmethod
    def _same_result_series(first: Path, second: Path) -> bool:
        first = Path(first).expanduser().resolve()
        second = Path(second).expanduser().resolve()
        if first == second:
            return True
        first_key = phdf_series_key(first)
        return (
            first_key is not None
            and first.parent == second.parent
            and first_key == phdf_series_key(second)
        )

    def _open_staged_comparison(
        self,
        staged: RshowSession,
        candidates,
        initial_info=None,
    ):
        problems = []
        for candidate in candidates:
            try:
                if initial_info is not None and candidate == initial_info.path:
                    info = initial_info
                    initial_info = None
                else:
                    info = staged.open(candidate)
                if (
                    self.dump_info is not None
                    and info.dimension is not self.dump_info.dimension
                ):
                    raise InvalidSelectionError("run B has a different dimensionality")
                for selection in (self._primary, *self._additional_panels):
                    if selection is not None:
                        staged.dataset.variable_info(selection.variable)
                return info
            except Exception as exc:
                problems.append(f"{candidate.name}: {exc}")
        reasons = [problem.split(": ", 1)[-1] for problem in problems]
        if len(set(reasons)) == 1:
            detail = reasons[0]
        else:
            detail = "; ".join(problems[:2])
            if len(problems) > 2:
                detail += f"; and {len(problems) - 2} more"
        suffix = f" (tried {len(problems)} dumps)" if len(problems) > 1 else ""
        raise DumpOpenError(f"No readable comparison dump: {detail}{suffix}")

    def _commit_comparison(self, staged: RshowSession) -> None:
        previous, self.comparison_session = self.comparison_session, staged
        previous.close()

    def _validate_selection(self, selection: FieldSelection) -> FieldSelection:
        if self.dataset is None:
            raise DumpOpenError("No dump is open")
        info = self.dataset.variable_info(selection.variable)
        if len(selection.indices) != len(info.selectable_shape):
            raise InvalidSelectionError(
                f"{selection.variable} needs {len(info.selectable_shape)} selector index/indices; "
                f"received {len(selection.indices)}"
            )
        if self.comparison_active:
            self.comparison_dataset.variable_info(selection.variable)
        self.dataset.select_blocks(self._resolved_selection(selection))
        return FieldSelection(selection.variable, tuple(selection.indices))

    def _resolved_selection(self, selection: FieldSelection) -> FieldSelection:
        slice_spec = (
            self.slice_state.spec
            if self.dataset is not None
            and self.dump_info.dimension is PlotDimension.THREE_D
            else None
        )
        return replace(selection, slice_spec=slice_spec)

    def _require_selection(
        self, selection: FieldSelection | None = None
    ) -> FieldSelection:
        selected = self.primary_selection if selection is None else selection
        if self.dataset is None:
            raise DumpOpenError("No dump is open")
        if selected is None:
            raise InvalidSelectionError("No primary field is selected")
        return self._resolved_selection(selected)

    def _normalize_selections(self) -> None:
        if self._primary is None or not self._selection_fits_dump(self._primary):
            previous_name = None if self._primary is None else self._primary.variable
            matching = next(
                (
                    variable
                    for variable in self.dump_info.variables
                    if variable.name == previous_name
                ),
                self.dump_info.variables[0],
            )
            variable = matching
            self._primary = FieldSelection(
                variable.name, tuple(0 for _ in variable.selectable_shape)
            )
        keep = [
            index
            for index, panel in enumerate(self._additional_panels)
            if self._selection_fits_dump(panel)
        ]
        settings = self._fit_settings(
            self._panel_settings, len(self._additional_panels) + 1
        )
        self._additional_panels = tuple(self._additional_panels[i] for i in keep)
        self._panel_settings = (settings[0], *(settings[i + 1] for i in keep))

    def _selection_fits_dump(self, selection: FieldSelection) -> bool:
        try:
            variable = self.dataset.variable_info(selection.variable)
        except UnknownVariableError:
            return False
        return len(selection.indices) == len(variable.selectable_shape) and all(
            0 <= index < size
            for index, size in zip(selection.indices, variable.selectable_shape)
        )

    def _normalize_slice(self) -> None:
        state = self.slice_state
        if state is not None:
            self._slice_spec = state.spec

    def _normalize_lineout(self) -> None:
        state = self.lineout_state
        if state is not None:
            self._lineout_spec = state.spec
        # Each panel's lineout must stay inside the (possibly new) domain.
        self._panel_settings = tuple(
            (
                replace(settings, lineout=self.lineout_state_for(settings.lineout).spec)
                if self.lineout_state_for(settings.lineout) is not None
                else settings
            )
            for settings in self._panel_settings
        )

    def _view(self, dataset, settings: PanelSettings | None = None):
        """Return ``dataset`` or, for a lineout panel, its 1-D lineout view."""
        settings = self._panel_settings[0] if settings is None else settings
        if dataset is None or not self._panel_lineout(settings):
            return dataset
        return LineoutView(dataset, settings.lineout, settings.reflection)

    def _normalize_scene_slices(self) -> None:
        if (
            self.dataset is None
            or self.dump_info.dimension is not PlotDimension.THREE_D
        ):
            return
        if not self._scene_slices:
            self._scene_slices = (SceneSlice(self.slice_state.spec),)
        normalized = []
        for item in self._scene_slices:
            low, high, _ = self.dataset.slice_bounds(item.spec.plane)
            position = item.spec.position
            if position is None:
                position = 0.5 * (low + high)
            position = min(max(float(position), low), high)
            normalized.append(replace(item, spec=replace(item.spec, position=position)))
        self._scene_slices = tuple(normalized)

    @staticmethod
    def _validate_scene_slice(item: SceneSlice) -> SceneSlice:
        opacity = float(item.opacity)
        if not 0.0 <= opacity <= 1.0:
            raise InvalidSelectionError("Scene slice opacity must be between 0 and 1")
        return replace(item, opacity=opacity, visible=bool(item.visible))

    def _range_key(self, selection, settings):
        return (
            selection,
            settings.logarithmic,
            self._style.log_floor,
            settings.lineout if self._panel_lineout(settings) else None,
            settings.reflection,
        )

    def _range_for(
        self,
        selection: FieldSelection,
        suggested_low: float | None = None,
        suggested_high: float | None = None,
        settings: PanelSettings | None = None,
    ) -> tuple[float, float]:
        settings = self._panel_settings[0] if settings is None else settings
        key = self._range_key(selection, settings)
        series = self._series_ranges.get(key)
        if series is not None:
            return series.value_min, series.value_max
        if key not in self._locked_ranges:
            if suggested_low is None or suggested_high is None:
                datasets = (self.dataset,) + (
                    (self.comparison_dataset,) if self.comparison_active else ()
                )
                blocks = tuple(
                    block
                    for dataset in datasets
                    for block in self._view(dataset, settings).select_blocks(selection)
                )
                suggested_low, suggested_high = finite_range(
                    blocks, settings.logarithmic, self._style.log_floor
                )
            self._locked_ranges[key] = (suggested_low, suggested_high)
        return self._locked_ranges[key]
