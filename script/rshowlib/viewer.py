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

"""Toolkit-independent viewer state and orchestration."""

from dataclasses import dataclass, field, replace
from pathlib import Path

from .errors import DumpOpenError, brief, InvalidSelectionError, UnknownVariableError
from .models import (
    AxisLimits,
    CameraState,
    DatasetEntry,
    MatchMode,
    LineoutSpec,
    LineoutState,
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
from .datasets import unambiguous_names
from .lineout import LineoutView, lineout_bounds, reflected_extent
from .prefetch import DumpPrefetcher
from .ranges import finite_range, suggest_ranges
from .session import RshowSession

# Dumps that may be loading ahead at once (frames x datasets during playback).
PREFETCH_SLOTS = 6
# Dumps tried, nearest first, when a linked dataset's matching dump cannot be read.
SYNC_CANDIDATES = 8


@dataclass
class _Run:
    """An open dump series and how it takes part in stepping and drawing."""

    session: RshowSession
    hidden: bool = False
    linked: bool = True
    name: str = ""  # chosen by the user; blank means the automatic name
    times: dict = field(default_factory=dict)  # simulation time of each dump

    @property
    def info(self):
        return self.session.dump_info

    @property
    def position(self) -> int:
        """Index of the open dump in its series (0 if it is not listed)."""
        info = self.info
        try:
            return info.neighboring_dumps.index(info.path)
        except ValueError:
            return 0


def _placed(position: float | None, low: float, high: float) -> float:
    """``position`` moved into ``[low, high]``; the middle when it is ``None``."""
    if position is None:
        return 0.5 * (low + high)
    return min(max(float(position), low), high)


class RshowViewer:
    """Own reusable viewer state without depending on Tk, Qt, or Matplotlib widgets."""

    def __init__(
        self,
        reader_factory: PhdfReaderFactory = default_reader_factory,
        time_reader=dump_time,
    ):
        self.reader_factory = reader_factory
        self.session = RshowSession(reader_factory)
        self._prefetcher = DumpPrefetcher(reader_factory, slots=PREFETCH_SLOTS)
        self._time_reader = time_reader
        # Open dump series: ``self.session`` is the first (primary) one; the others
        # are in ``_extra_runs``.
        self._primary_run = _Run(self.session)
        self._extra_runs: list[_Run] = []
        self._match_mode = MatchMode.TIME
        self._primary = None
        self._additional_panels = ()
        self._panel_settings = (PanelSettings(),)
        self._slice_spec = SliceSpec()
        self._notices = []
        self._style = PlotStyle()
        self._value_scale_locked = False
        # Value (and, for lines, y) limits kept while the scale is locked, by panel
        # content: found when first shown, and found over a whole series.
        self._locked_ranges: dict[tuple, AxisLimits] = {}
        self._series_ranges: dict[tuple, AxisLimits] = {}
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

    # -- open datasets ---------------------------------------------------------------

    @property
    def match_mode(self) -> MatchMode:
        return self._match_mode

    def _runs(self) -> list["_Run"]:
        """Every open dataset, primary first (empty while nothing is open)."""
        if self.session.dataset is None:
            return []
        return [self._primary_run, *self._extra_runs]

    def _visible_runs(self) -> list["_Run"]:
        return [run for run in self._runs() if not run.hidden]

    def visible_datasets(self) -> tuple:
        """The datasets that are drawn (open and not hidden), primary first."""
        return tuple(run.session.dataset for run in self._visible_runs())

    @property
    def datasets(self) -> tuple[DatasetEntry, ...]:
        """Every open dataset with its short unambiguous name and state."""
        runs = self._runs()
        names = unambiguous_names([run.info.path for run in runs])
        return tuple(
            DatasetEntry(
                index,
                run.name or name,
                run.info.path,
                run.info.neighboring_dumps,
                run.position,
                run.info.time,
                run.hidden,
                run.linked,
                name,
            )
            for index, (run, name) in enumerate(zip(runs, names))
        )

    def visible_labels(self) -> tuple[str, ...]:
        return tuple(entry.label for entry in self.datasets if not entry.hidden)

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
        position = _placed(self._slice_spec.position, low, high)
        return SliceState(replace(self._slice_spec, position=position), low, high, step)

    def lineout_state_for(self, spec: LineoutSpec) -> LineoutState | None:
        """Position limits for ``spec`` on the open 2-D dump (``None`` otherwise).

        The returned state's spec has its position clamped into the domain.
        """
        if self.dataset is None or self.dump_info.dimension is not PlotDimension.TWO_D:
            return None
        low, high, step = lineout_bounds(self.dataset, spec.direction)
        position = _placed(spec.position, low, high)
        return LineoutState(replace(spec, position=position), low, high, step)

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
        self._normalize_for_result()
        self._primary_run.times[info.path] = info.time
        self._reconcile_runs()
        return info

    def _normalize_for_result(self) -> None:
        """Bring selections, positions and limits in line with the primary dataset."""
        if self._last_result_transition is ResultTransition.NEW_RESULT:
            self._primary_run.times.clear()
            self.clear_locked_ranges()
            self._series_ranges.clear()
            self._camera = replace(
                self._camera, x_limits=None, y_limits=None, z_limits=None
            )
        self._normalize_selections()
        state = self.slice_state
        if state is not None:
            self._slice_spec = state.spec
        self._normalize_lineouts()
        self._normalize_scene_slices()

    def consume_notices(self) -> list[str]:
        """Return and clear messages about state changed automatically (not errors)."""
        notices, self._notices = self._notices, []
        return notices

    def _reconcile_runs(self) -> None:
        """Bring the other open series in line with the freshly opened primary.

        Opening a different result can leave another series with a different
        dimensionality or without the plotted variables. Rather than failing the
        open (which would leave the user with a half-updated viewer) such a series
        is closed and a notice is recorded for the front end to display.
        """
        for run in list(self._extra_runs):
            try:
                for selection in self._shown_selections():
                    run.session.dataset.variable_info(selection.variable)
                if run.info.dimension is not self.dump_info.dimension:
                    raise InvalidSelectionError("it has a different dimensionality")
            except Exception as exc:
                self._drop_run(run, exc)
        if self._primary_run.linked:
            self._sync_runs(self._primary_run)

    def _drop_run(self, run: "_Run", reason) -> None:
        runs = self._runs()
        name = next(
            (entry.label for entry, other in zip(self.datasets, runs) if other is run),
            "A dataset",
        )
        run.session.close()
        if run in self._extra_runs:
            self._extra_runs.remove(run)
        self.clear_locked_ranges()
        self._notices.append(
            f"{name} was closed because it does not match: {brief(reason, 300)}"
        )

    def prefetch_next(
        self, loop: bool = False, index: int = 0, depth: int | None = None
    ) -> None:
        """Start loading the next frames of every dataset that will be shown.

        ``index`` is the dataset whose dump changes next (the one being played).
        The following ``depth`` dumps of its series are loaded, together with the
        dumps that every linked dataset will show for each of them, so playback
        finds all of them ready. By default the lookahead is as deep as the
        prefetch slots allow for the number of datasets (at most three frames). It
        is a hint: any failure is ignored.
        """
        runs = self._runs()
        if not runs or self._primary is None or not 0 <= index < len(runs):
            return
        try:
            driver = runs[index]
            paths, position = driver.info.neighboring_dumps, driver.position
            followers = (
                [run for run in runs if run is not driver and run.linked]
                if driver.linked
                else []
            )
            if depth is None:
                depth = max(1, min(3, PREFETCH_SLOTS // (1 + len(followers))))
            current = {run.info.path for run in runs}
            targets = []
            for step in range(1, depth + 1):
                target = position + step
                if target >= len(paths):
                    if not loop:
                        break
                    target %= len(paths)
                frame = paths[target]
                for run, path in [
                    (driver, frame),
                    *[(run, self._match_path(run, driver, frame)) for run in followers],
                ]:
                    if path not in current and path not in targets:
                        targets.append(path)
            self._prefetcher.want(targets, tuple(self._shown_selections()))
        except Exception:
            pass

    def reload(self, index: int | None = None):
        """Re-read dataset ``index`` from disk (every dataset when ``None``)."""
        if self.dump_info is None:
            raise DumpOpenError("No dump is open")
        chosen = range(len(self._runs())) if index is None else (index,)
        for position in chosen:  # the series may have been written again
            self._run_at(position).times.clear()
        for position in chosen:
            self.open_in(position, self._run_at(position).info.path)
        return self.dump_info

    def session_for(self, index: int) -> RshowSession:
        """The session holding dataset ``index`` (0 is :attr:`session`)."""
        return self._run_at(index).session

    def _run_at(self, index: int) -> "_Run":
        runs = self._runs()
        if not 0 <= index < len(runs):
            raise InvalidSelectionError(f"There is no dataset {index}")
        return runs[index]

    def open_in(self, index: int, path: Path):
        """Open ``path`` in dataset ``index``; linked datasets follow it."""
        if index == 0:
            return self.open(path)
        run = self._run_at(index)
        previous = run.info.path
        info = self._open_in_run(run, Path(path))
        run.times[info.path] = info.time
        if not self._same_result_series(previous, info.path):
            self.clear_locked_ranges()
        if run.linked:
            self._sync_runs(run)
        return info

    def _open_in_run(self, run: "_Run", path: Path):
        staged = RshowSession(self.reader_factory)
        try:
            info = self._open_staged(
                staged, (path,), self._adopt_prefetched(staged, path)
            )
        except Exception:
            staged.close()
            raise
        self._install_session(run, staged)
        return info

    def step(self, amount: int, index: int = 0):
        """Step dataset ``index`` by ``amount`` dumps (linked datasets follow).

        Stepping past either end stays on the last (or first) dump without reading it
        again. Returns the dump's information, or ``None`` if it did not change.
        """
        run = self._run_at(index)
        paths = run.info.neighboring_dumps
        target = paths[max(0, min(len(paths) - 1, run.position + amount))]
        return None if target == run.info.path else self.open_in(index, target)

    def next_path(self, loop: bool = False, index: int = 0) -> Path | None:
        """The dump after the current one (``None`` at the end unless looping)."""
        runs = self._runs()
        if not 0 <= index < len(runs):
            return None
        paths, position = runs[index].info.neighboring_dumps, runs[index].position + 1
        if position < len(paths):
            return paths[position]
        return paths[0] if loop else None

    def select_primary(self, variable: str, indices=()) -> FieldSelection:
        selection = self._validate_selection(FieldSelection(variable, tuple(indices)))
        self._primary = selection
        return self._resolved_selection(selection)

    def set_additional_panels(self, panels) -> tuple[FieldSelection, ...]:
        normalized = tuple(
            self._validate_selection(
                FieldSelection(panel.variable, tuple(panel.indices))
            )
            for panel in panels
        )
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
        settings = tuple(panel.settings for panel in panels)
        self._primary = selections[0]
        self._additional_panels = selections[1:]
        self._panel_settings = settings
        return self.panels

    def set_panel_settings(self, index: int, settings: PanelSettings) -> PanelSettings:
        if not 0 <= index < len(self._panel_settings):
            raise InvalidSelectionError(f"There is no panel {index}")
        updated = list(self._panel_settings)
        updated[index] = settings
        self._panel_settings = tuple(updated)
        return settings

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
        self._slice_spec = SliceSpec(selected_plane, selected_position, selected_swap)
        state = self.slice_state
        if state is not None:
            self._slice_spec = state.spec
        return state

    def step_slice(self, cells: int) -> SliceState | None:
        state = self.slice_state
        if state is None:
            return None
        return self.set_slice(position=state.spec.position + cells * state.step)

    def set_render_mode(self, mode: RenderMode | str) -> RenderMode:
        selected = RenderMode(mode)
        if selected is not self._render_mode:
            self.clear_locked_ranges()
        if selected is RenderMode.SCENE_3D and not self._scene_slices:
            state = self.slice_state
            if state is not None:
                self._scene_slices = (SceneSlice(state.spec),)
        self._render_mode = selected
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
            self._panel_settings = tuple(
                replace(
                    settings,
                    colormap=style.colormap,
                    logarithmic=style.logarithmic,
                    show_block_outlines=style.show_block_outlines,
                    equal_aspect=style.equal_aspect,
                )
                for settings in self._panel_settings
            )

    def set_style(self, style: PlotStyle) -> None:
        """Set the figure-wide style without touching any panel's own settings."""
        self._style = style

    def find_series_ranges(self, progress=None) -> list[AxisLimits] | None:
        """Find every panel's value range over all open series and lock to it.

        Each dump of every drawn dataset's series is read once. The union of the
        panels' value ranges, plus the y range of line plots, is remembered and the
        value scale is locked, so the ranges stay fixed while stepping or playing
        through the series. Dumps that cannot be read or lack a panel's variable
        are skipped. ``progress(done, total)`` may return ``False`` to cancel, in
        which case nothing changes and ``None`` is returned. The result has one
        :class:`AxisLimits` per panel (hidden ones included) holding the ``value_*``
        range and, for line plots, ``y_*``.
        """
        if self.dataset is None or self._primary is None:
            raise DumpOpenError("No dump is open")
        panels = self.panels
        series = [
            run.info.neighboring_dumps for run in (self._visible_runs() or self._runs())
        ]
        total = sum(len(paths) for paths in series)
        found = [None] * len(panels)
        reader = RshowSession(self.reader_factory)
        done = 0
        try:
            for paths in series:
                for path in paths:
                    if progress is not None and progress(done, total) is False:
                        return None
                    done += 1
                    try:
                        reader.open(path)
                    except Exception:
                        continue
                    for index, panel in enumerate(panels):
                        try:
                            limits = self._value_limits(reader.dataset, panel)
                        except Exception:
                            continue
                        found[index] = (
                            limits
                            if found[index] is None
                            else self._union_limits(found[index], limits)
                        )
            if progress is not None:
                progress(total, total)
        finally:
            reader.close()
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

    def _value_limits(self, dataset, panel) -> AxisLimits:
        settings = panel.settings
        limits = suggest_ranges(
            self._view(dataset, settings),
            panel.selection,
            settings.logarithmic,
            self._style.log_floor,
        ).limits
        return self._only_values(limits)

    @staticmethod
    def _only_values(limits: AxisLimits) -> AxisLimits:
        """The part of ``limits`` that depends on field values, not on the mesh."""
        return replace(limits, x_min=None, x_max=None)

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
        shown = self.visible_datasets() or (self.dataset,)
        ranges = suggest_ranges(
            self._view(shown[0], settings),
            selected,
            settings.logarithmic,
            self._style.log_floor,
            tuple(self._view(extra, settings) for extra in shown[1:]),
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
            blocks = tuple(
                block
                for dataset in shown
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
        line = lineout or self.dump_info.dimension is PlotDimension.ONE_D
        if self._value_scale_locked:
            locked = self._locked_limits(selected, settings)
            if locked is None:
                locked = self._only_values(limits)
                self._locked_ranges[self._range_key(selected, settings)] = locked
            limits = replace(
                limits, value_min=locked.value_min, value_max=locked.value_max
            )
            if line:
                limits = replace(limits, y_min=locked.y_min, y_max=locked.y_max)
        if preserve_spatial_limits:
            current = settings.limits
            if line:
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

    def lock_range(self, panel: int) -> None:
        """Lock panel ``panel`` to the value limits it is currently set to.

        Call it when the user types limits while the value scale is locked. Limits left
        blank stay as they were locked.
        """
        if not self._value_scale_locked:
            return
        spec = self.panels[panel]
        current = self.suggested_ranges(spec.selection, panel=panel).limits
        chosen = {
            name: value
            for name in ("y_min", "y_max", "value_min", "value_max")
            if (value := getattr(spec.settings.limits, name)) is not None
        }
        self._locked_ranges[self._range_key(spec.selection, spec.settings)] = (
            self._only_values(replace(current, **chosen))
        )

    def plot_request(self) -> PlotRequest:
        primary = self._require_selection()
        panels = []
        for index, panel in enumerate(self.panels):
            settings, locked = panel.settings, None
            if self._panel_lineout(settings):
                spec = self.lineout_state_for(settings.lineout).spec
                settings = replace(settings, lineout=spec)
            if self._value_scale_locked:
                limits = (
                    self._locked_limits(panel.selection, settings)
                    or self.suggested_ranges(panel.selection, panel=index).limits
                )
                locked = limits.value_min, limits.value_max
            panels.append(PanelSpec(panel.selection, settings, locked))
        return PlotRequest(
            primary,
            self.additional_panels,
            panels[0].settings.limits,
            self._style,
            self._render_mode,
            self._scene_slices,
            self._camera,
            tuple(panels),
        )

    def render(self, renderer, figure, canvas_size=None):
        shown = self.visible_datasets()
        if not shown:
            return renderer.render_message(figure, "All datasets are hidden")
        return renderer.render(
            figure,
            shown[0],
            self.plot_request(),
            canvas_size,
            extra_datasets=shown[1:],
            run_labels=self.visible_labels(),
        )

    def add_dataset(self, path: Path):
        """Open another dump series next to the ones already open.

        With nothing open yet this is the same as :meth:`open`. A linked series is
        matched to the dump the others currently show.
        """
        if self.dataset is None:
            return self.open(path)
        staged = RshowSession(self.reader_factory)
        try:
            initial = staged.open(Path(path))
            candidates = (initial.path,) + tuple(
                other for other in initial.neighboring_dumps if other != initial.path
            )
            self._open_staged(staged, candidates, initial)
        except Exception:
            staged.close()
            raise
        run = _Run(staged)
        self._extra_runs.append(run)
        self.clear_locked_ranges()
        if self._primary_run.linked:
            try:
                self._sync_one(run, self._primary_run)
            except Exception as exc:
                self._notices.append(
                    f"The new dataset stays at the dump you chose: {brief(exc, 300)}"
                )
        return run.info

    def close_dataset(self, index: int) -> None:
        """Close dataset ``index``; closing the primary promotes the next one."""
        run = self._run_at(index)
        self.clear_locked_ranges()
        if run is not self._primary_run:
            run.session.close()
            self._extra_runs.remove(run)
            return
        if not self._extra_runs:
            self.session.close()
            return
        successor = self._extra_runs.pop(0)
        # The primary slot keeps its session object; it takes over the dataset.
        self.session.adopt(successor.session.release())
        self._primary_run.hidden = successor.hidden
        self._primary_run.linked = successor.linked
        self._primary_run.name = successor.name
        self._primary_run.times = successor.times
        # What is shown first is now another result: limits chosen for the closed one
        # do not carry over.
        self._last_result_transition = ResultTransition.NEW_RESULT
        self._normalize_for_result()

    def set_dataset_name(self, index: int, name: str) -> None:
        """Give dataset ``index`` a name of your own (blank restores the automatic one).

        The name is used wherever the dataset is named: plot headers, legends, and
        the information line.
        """
        self._run_at(index).name = " ".join(str(name).split())

    def set_dataset_hidden(self, index: int, hidden: bool) -> None:
        self._run_at(index).hidden = bool(hidden)
        self.clear_locked_ranges()

    def set_dataset_linked(self, index: int, linked: bool) -> None:
        """Link or unlink a dataset from the common previous/next/play stepping.

        Linking snaps it to the dump the other linked datasets show.
        """
        run = self._run_at(index)
        run.linked = bool(linked)
        self.clear_locked_ranges()
        if run.linked:
            driver = next(
                (other for other in self._runs() if other is not run and other.linked),
                None,
            )
            if driver is not None:
                self._sync_one(run, driver)

    def set_match_mode(self, mode: MatchMode | str) -> None:
        """Match linked datasets by simulation time or by dump index."""
        self._match_mode = MatchMode(mode)
        driver = next((run for run in self._runs() if run.linked), None)
        if driver is not None:
            self._sync_runs(driver)
        self.clear_locked_ranges()

    def _run_time(self, run: "_Run", path: Path) -> float | None:
        path = Path(path)
        time = run.times.get(path)
        if time is None:  # unread, or unreadable so far (it may be being written)
            time = run.times[path] = self._time_reader(path)
        return time

    def _match_path(self, run: "_Run", driver: "_Run", driver_path: Path | None = None):
        """The dump of ``run`` that corresponds to the driver's dump."""
        driver_info = driver.info
        driver_path = driver_info.path if driver_path is None else Path(driver_path)
        paths = run.info.neighboring_dumps
        if self._match_mode is MatchMode.TIME:
            target = (
                driver_info.time
                if driver_path == driver_info.path
                else self._run_time(driver, driver_path)
            )
            timed = [(path, self._run_time(run, path)) for path in paths]
            timed = [(path, time) for path, time in timed if time is not None]
            if target is not None and timed:
                return min(timed, key=lambda item: abs(item[1] - target))[0]
        driver_paths = driver_info.neighboring_dumps
        try:
            position = driver_paths.index(driver_path)
        except ValueError:
            position = 0
        return paths[min(position, len(paths) - 1)]

    def _sync_one(self, run: "_Run", driver: "_Run") -> None:
        target = self._match_path(run, driver)
        if target == run.info.path:
            return
        # If that dump cannot be read (it may still be being written), show the
        # nearest one that can.
        paths = run.info.neighboring_dumps
        wanted = paths.index(target)
        nearest = sorted(range(len(paths)), key=lambda i: abs(i - wanted))
        candidates = [paths[i] for i in nearest[:SYNC_CANDIDATES]]
        staged = RshowSession(self.reader_factory)
        try:
            self._open_staged(
                staged, candidates, self._adopt_prefetched(staged, target)
            )
        except Exception:
            staged.close()
            raise
        self._install_session(run, staged)

    def _adopt_prefetched(self, staged: RshowSession, path: Path):
        """Install the prefetched dataset for ``path`` in ``staged`` (info, or ``None``)."""
        prefetched = self._prefetcher.take(path)
        return None if prefetched is None else staged.adopt(prefetched)

    def _install_session(self, run: "_Run", staged: RshowSession) -> None:
        """Make ``staged``'s dataset the one shown by ``run`` and close the old one.

        The primary run always keeps ``self.session`` (front ends hold on to it), so
        its dataset is adopted instead of swapping session objects.
        """
        if run is self._primary_run:
            self.session.adopt(staged.release())
            staged.close()
        else:
            previous, run.session = run.session, staged
            previous.close()

    def _sync_runs(self, driver: "_Run") -> None:
        """Move every other linked dataset to the dump matching ``driver``'s."""
        if not driver.linked:
            return
        for run in list(self._runs()):
            if run is driver or not run.linked:
                continue
            try:
                self._sync_one(run, driver)
            except Exception as exc:
                if run is self._primary_run:
                    self._notices.append(
                        f"Could not follow the linked dataset: {brief(exc, 300)}"
                    )
                else:
                    self._drop_run(run, exc)

    def movie_plan(self):
        """Frames for a movie: ``(paths, extra_paths, labels)``.

        The movie steps through the primary dataset's series; every linked dataset
        follows by the current matching mode and an unlinked one stays on its
        current dump. ``paths`` are the first drawn dataset's dumps (one per
        frame), ``extra_paths`` those of the other drawn datasets, and ``labels``
        name every drawn dataset.
        """
        runs = self._runs()
        if not runs:
            raise DumpOpenError("No dump is open")
        frames = runs[0].info.neighboring_dumps
        plans, labels = [], []
        for entry, run in zip(self.datasets, runs):
            if run.hidden:
                continue
            if run is runs[0]:
                per_frame = frames
            elif run.linked and runs[0].linked:
                per_frame = tuple(
                    self._match_path(run, runs[0], path) for path in frames
                )
            else:
                per_frame = (run.info.path,) * len(frames)
            plans.append(tuple(per_frame))
            labels.append(entry.label)
        if not plans:
            raise InvalidSelectionError("All datasets are hidden")
        return plans[0], tuple(plans[1:]), tuple(labels)

    def close(self) -> None:
        self._prefetcher.close()
        self.session.close()
        for run in self._extra_runs:
            run.session.close()
        self._extra_runs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    @staticmethod
    def _same_result_series(first: Path, second: Path) -> bool:
        if first == second:
            return True
        first_key = phdf_series_key(first)
        return (
            first_key is not None
            and first.parent == second.parent
            and first_key == phdf_series_key(second)
        )

    def _open_staged(self, staged: RshowSession, candidates, initial_info=None):
        """Open the first readable candidate in ``staged``, matching the primary.

        ``initial_info`` describes a candidate that ``staged`` already has open.
        """
        problems = []
        for candidate in candidates:
            try:
                if initial_info is not None and Path(candidate) == initial_info.path:
                    info, initial_info = initial_info, None
                else:
                    info = staged.open(candidate)
                if (
                    self.dump_info is not None
                    and info.dimension is not self.dump_info.dimension
                ):
                    raise InvalidSelectionError("it has a different dimensionality")
                for selection in self._shown_selections():
                    staged.dataset.variable_info(selection.variable)
                return info
            except Exception as exc:
                problems.append(f"{Path(candidate).name}: {exc}")
        reasons = [problem.split(": ", 1)[-1] for problem in problems]
        if len(set(reasons)) == 1:
            detail = reasons[0]
        else:
            detail = "; ".join(problems[:2])
            if len(problems) > 2:
                detail += f"; and {len(problems) - 2} more"
        suffix = f" (tried {len(problems)} dumps)" if len(problems) > 1 else ""
        raise DumpOpenError(f"No readable dump: {detail}{suffix}")

    def _validate_selection(self, selection: FieldSelection) -> FieldSelection:
        if self.dataset is None:
            raise DumpOpenError("No dump is open")
        info = self.dataset.variable_info(selection.variable)
        if len(selection.indices) != len(info.selectable_shape):
            raise InvalidSelectionError(
                f"{selection.variable} needs {len(info.selectable_shape)} selector index/indices; "
                f"received {len(selection.indices)}"
            )
        for run in self._extra_runs:
            run.session.dataset.variable_info(selection.variable)
        self.dataset.select_blocks(self._resolved_selection(selection))
        return FieldSelection(selection.variable, tuple(selection.indices))

    def _shown_selections(self) -> list[FieldSelection]:
        """The field of every panel (none before the first dump is open)."""
        if self._primary is None:
            return []
        return [self.primary_selection, *self.additional_panels]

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
            variables = self.dump_info.variables
            # Names of face fluxes may sort first; a cell field is a better first view.
            default = next((v for v in variables if v.location == "Cell"), variables[0])
            variable = next((v for v in variables if v.name == previous_name), default)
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

    def _normalize_lineouts(self) -> None:
        """Move each panel's lineout inside the (possibly new) domain."""
        if self.lineout_state_for(LineoutSpec()) is not None:
            self._panel_settings = tuple(
                replace(settings, lineout=self.lineout_state_for(settings.lineout).spec)
                for settings in self._panel_settings
            )

    def _view(self, dataset, settings: PanelSettings):
        """Return ``dataset`` or, for a lineout panel, its 1-D lineout view."""
        if not self._panel_lineout(settings):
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
            position = _placed(item.spec.position, low, high)
            normalized.append(replace(item, spec=replace(item.spec, position=position)))
        self._scene_slices = tuple(normalized)

    @staticmethod
    def _validate_scene_slice(item: SceneSlice) -> SceneSlice:
        opacity = float(item.opacity)
        if not 0.0 <= opacity <= 1.0:
            raise InvalidSelectionError("Scene slice opacity must be between 0 and 1")
        return replace(item, opacity=opacity, visible=bool(item.visible))

    def _locked_limits(self, selection, settings) -> AxisLimits | None:
        """The value limits this panel content is locked to, once they are known."""
        key = self._range_key(selection, settings)
        return self._locked_ranges.get(key) or self._series_ranges.get(key)

    def _range_key(self, selection, settings):
        return (
            selection,
            settings.logarithmic,
            self._style.log_floor,
            settings.lineout if self._panel_lineout(settings) else None,
            settings.reflection,
        )
