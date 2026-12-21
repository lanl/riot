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

from dataclasses import dataclass, field, replace
from pathlib import Path

from .errors import DumpOpenError, brief, InvalidSelectionError, UnknownVariableError
from .models import (
    AxisLimits,
    CameraState,
    DatasetEntry,
    MatchMode,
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
from .datasets import unambiguous_names
from .lineout import LineoutView, lineout_bounds, reflected_extent
from .prefetch import DumpPrefetcher
from .ranges import finite_range, suggest_ranges
from .session import RshowSession

# Dumps that may be loading ahead at once (frames x datasets during playback).
PREFETCH_SLOTS = 6


@dataclass
class _Run:
    """An open dump series and how it takes part in stepping and drawing."""

    session: RshowSession
    hidden: bool = False
    linked: bool = True
    name: str = ""  # chosen by the user; blank means the automatic name
    times: dict = field(default_factory=dict)


class RshowViewer:
    """Own reusable viewer state without depending on Tk, Qt, or Matplotlib widgets."""

    def __init__(
        self,
        reader_factory: PhdfReaderFactory = default_reader_factory,
        time_reader=dump_time,
    ):
        self._reader_factory = reader_factory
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
        names = unambiguous_names([run.session.dump_info.path for run in runs])
        entries = []
        for index, (run, name) in enumerate(zip(runs, names)):
            info = run.session.dump_info
            paths = info.neighboring_dumps
            try:
                position = paths.index(info.path)
            except ValueError:
                position = 0
            entries.append(
                DatasetEntry(
                    index,
                    run.name or name,
                    info.path,
                    paths,
                    position,
                    info.time,
                    run.hidden,
                    run.linked,
                    name,
                )
            )
        return tuple(entries)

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
        self._reconcile_runs()
        return info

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
                for selection in (self._primary, *self._additional_panels):
                    if selection is not None:
                        run.session.dataset.variable_info(selection.variable)
                if run.session.dump_info.dimension is not self.dump_info.dimension:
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
            self._prefetcher.want([path], selections)
        except Exception:
            pass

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
            info = driver.session.dump_info
            paths = info.neighboring_dumps
            try:
                position = paths.index(info.path)
            except ValueError:
                return
            followers = (
                [run for run in runs if run is not driver and run.linked]
                if driver.linked
                else []
            )
            if depth is None:
                depth = max(1, min(3, PREFETCH_SLOTS // (1 + len(followers))))
            current = {run.session.dump_info.path for run in runs}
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
            selections = tuple(
                self._resolved_selection(selection)
                for selection in (self._primary, *self._additional_panels)
            )
            self._prefetcher.want(targets, selections)
        except Exception:
            pass

    def reload(self, index: int | None = None):
        """Re-read dataset ``index`` from disk (every dataset when ``None``)."""
        if self.dump_info is None:
            raise DumpOpenError("No dump is open")
        if index is not None:
            return self.open_in(index, self._run_at(index).session.dump_info.path)
        info = self.open(self.dump_info.path)
        for position in range(1, len(self._runs())):
            self.open_in(position, self._runs()[position].session.dump_info.path)
        return info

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
        info = self._open_in_run(run, Path(path))
        if run.linked:
            self._sync_runs(run)
        self.clear_locked_ranges()
        return info

    def _open_in_run(self, run: "_Run", path: Path):
        staged = RshowSession(self._reader_factory)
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
        """Step dataset ``index`` by ``amount`` dumps (linked datasets follow)."""
        run = self._run_at(index)
        info = run.session.dump_info
        paths = info.neighboring_dumps
        try:
            current = paths.index(info.path)
        except ValueError:
            current = 0
        return self.open_in(index, paths[max(0, min(len(paths) - 1, current + amount))])

    def next_path(self, loop: bool = False, index: int = 0) -> Path | None:
        runs = self._runs()
        if not runs or not 0 <= index < len(runs):
            return None
        info = runs[index].session.dump_info
        paths = info.neighboring_dumps
        try:
            position = paths.index(info.path) + 1
        except ValueError:
            position = 0
        if position < len(paths):
            return paths[position]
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
            tuple(run.session.dump_info.neighboring_dumps)
            or (run.session.dump_info.path,)
            for run in (self._visible_runs() or self._runs())
        ]
        total = sum(len(paths) for paths in series)
        found = [None] * len(panels)
        reader = RshowSession(self._reader_factory)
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
                            limits = self._series_limits(reader.dataset, (), panel)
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
            datasets = self.visible_datasets() or (self.dataset,)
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
        staged = RshowSession(self._reader_factory)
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
        return run.session.dump_info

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
        successor.session.close()
        self._normalize_selections()
        self._normalize_slice()
        self._normalize_lineout()
        self._normalize_scene_slices()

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
        if path not in run.times:
            run.times[path] = self._time_reader(path)
        return run.times[path]

    def _match_path(self, run: "_Run", driver: "_Run", driver_path: Path | None = None):
        """The dump of ``run`` that corresponds to the driver's dump."""
        driver_info = driver.session.dump_info
        driver_path = driver_info.path if driver_path is None else Path(driver_path)
        paths = run.session.dump_info.neighboring_dumps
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
        if target == run.session.dump_info.path:
            return
        paths = run.session.dump_info.neighboring_dumps
        candidates = (target,) + tuple(path for path in paths if path != target)
        staged = RshowSession(self._reader_factory)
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
        frames = runs[0].session.dump_info.neighboring_dumps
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
                per_frame = (run.session.dump_info.path,) * len(frames)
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
                for selection in (self._primary, *self._additional_panels):
                    if selection is not None:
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
                datasets = self.visible_datasets() or (self.dataset,)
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
