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

from pathlib import Path
import tempfile
import unittest

import numpy as np

from rshowlib import (
    AxisLimits,
    CameraState,
    ComparisonMode,
    DumpOpenError,
    FieldSelection,
    PlotStyle,
    RenderMode,
    ResultTransition,
    RshowViewer,
    SlicePlane,
    SliceSpec,
)


class ArrayNode:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.attrs = {"TopologicalLocation": "Cell"}

    def __getitem__(self, key):
        return self.values[key]


class FileHandle(dict):
    def close(self):
        pass


class FakeReader:
    NumBlocks = 1
    IncludesGhost = 0
    x = np.array([[0.5, 1.5]])
    y = np.array([[0.5, 1.5]])
    z = np.array([[0.5, 1.5, 2.5]])

    def __init__(self, time, offset, variables=("rho", "velocity"), dimension=3):
        self.Time = time
        self.Variables = list(variables)
        if dimension == 1:
            self.y = np.array([[0.0]])
            self.z = np.array([[0.0]])
        rho = np.arange(12.0).reshape(1, 3, 2, 2) + offset
        velocity = np.stack((rho, rho + 100.0), axis=1)
        values = {"rho": rho, "velocity": velocity}
        self.fid = FileHandle(
            {name: ArrayNode(values[name]) for name in self.Variables}
        )

    def Get(self, name, flatten=False):
        return self.fid[name].values


class CapturingRenderer:
    def __init__(self):
        self.call = None

    def render(self, figure, dataset, request, canvas_size, comparison_dataset=None):
        self.call = (figure, dataset, request, canvas_size, comparison_dataset)
        return "rendered"


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name).resolve()
        self.times = {}
        self.offsets = {}
        self.variables = {}
        self.dimensions = {}

    def tearDown(self):
        self.temporary_directory.cleanup()

    def add_series(self, stem, times, offset=0.0):
        paths = []
        for index, time in enumerate(times):
            path = self.directory / f"{stem}.{index:05d}.phdf"
            path.touch()
            self.times[path] = time
            self.offsets[path] = offset + index
            self.variables[path] = ("rho", "velocity")
            self.dimensions[path] = 3
            paths.append(path)
        return paths

    def viewer(self):
        return RshowViewer(
            lambda path: FakeReader(
                self.times[path],
                self.offsets[path],
                self.variables[path],
                self.dimensions[path],
            ),
            lambda path: self.times[path],
        )

    def test_open_preserves_selection_and_centralizes_slice_state(self):
        primary = self.add_series("run.out0", (0.0, 1.0))
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.select_primary("velocity", (1,))
            state = viewer.set_slice(SlicePlane.XZ, 99.0, True)
            self.assertEqual(state.spec.position, state.maximum)
            self.assertEqual(
                viewer.step_slice(-1).spec.position, state.maximum - state.step
            )
            viewer.step(1)
            selection = viewer.primary_selection
            self.assertEqual(
                (selection.variable, selection.indices), ("velocity", (1,))
            )
            self.assertEqual(selection.slice_spec.plane, SlicePlane.XZ)
            self.assertTrue(selection.slice_spec.swap_axes)

    def test_series_ranges_cover_every_dump_and_lock_the_scale(self):
        paths = self.add_series("run.out0", (0.0, 1.0, 2.0))
        with self.viewer() as viewer:
            viewer.open(paths[0])
            viewer.select_primary("rho")
            current = viewer.suggested_ranges().limits
            calls = []
            found = viewer.find_series_ranges(lambda done, total: calls.append(done))
            self.assertEqual(calls, [0, 1, 2, 3])
            # offsets 0, 1, 2 shift rho by one per dump, so the span grows by two
            self.assertEqual(found[0].value_min, current.value_min)
            self.assertEqual(found[0].value_max, current.value_max + 2.0)
            self.assertTrue(viewer.value_scale_locked)
            viewer.step(1)
            later = viewer.suggested_ranges().limits
            self.assertEqual(
                (later.value_min, later.value_max),
                (found[0].value_min, found[0].value_max),
            )
            self.assertEqual(
                viewer.plot_request().panels[0].locked_range,
                (found[0].value_min, found[0].value_max),
            )

    def test_cancelled_series_search_changes_nothing(self):
        paths = self.add_series("run.out0", (0.0, 1.0))
        with self.viewer() as viewer:
            viewer.open(paths[0])
            viewer.select_primary("rho")
            self.assertIsNone(viewer.find_series_ranges(lambda done, total: False))
            self.assertFalse(viewer.value_scale_locked)

    def test_navigation_clamps_steps_and_only_loops_when_requested(self):
        primary = self.add_series("run.out0", (0.0, 1.0))
        with self.viewer() as viewer:
            viewer.open(primary[0])
            self.assertEqual(viewer.next_path(), primary[1])
            viewer.step(1)
            self.assertEqual(viewer.dump_info.path, primary[1])
            self.assertIsNone(viewer.next_path())
            self.assertEqual(viewer.next_path(loop=True), primary[0])
            viewer.step(1)
            self.assertEqual(viewer.dump_info.path, primary[1])

    def test_same_series_refresh_preserves_spatial_limits_only(self):
        primary = self.add_series("run.out0", (0.0, 1.0), offset=10.0)
        other = self.add_series("other.out0", (0.0,), offset=20.0)
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.configure(limits=AxisLimits(-8.0, 8.0, -4.0, 4.0, -1.0, 1.0))
            viewer.open(primary[1])
            self.assertIs(viewer.last_result_transition, ResultTransition.SAME_SERIES)
            limits = viewer.suggested_ranges(preserve_spatial_limits=True).limits
            self.assertEqual(
                (limits.x_min, limits.x_max, limits.y_min, limits.y_max),
                (-8.0, 8.0, -4.0, 4.0),
            )
            self.assertGreater(limits.value_min, 1.0)

            viewer.open(other[0])
            self.assertIs(viewer.last_result_transition, ResultTransition.NEW_RESULT)
            limits = viewer.suggested_ranges().limits
            self.assertNotEqual((limits.x_min, limits.x_max), (-8.0, 8.0))

    def test_same_one_dimensional_series_preserves_x_but_refreshes_y(self):
        primary = self.add_series("line.out0", (0.0, 1.0), offset=10.0)
        for path in primary:
            self.dimensions[path] = 1
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.configure(limits=AxisLimits(-8.0, 8.0, -1.0, 1.0))
            viewer.open(primary[1])
            limits = viewer.suggested_ranges(preserve_spatial_limits=True).limits
            self.assertEqual((limits.x_min, limits.x_max), (-8.0, 8.0))
            self.assertGreater(limits.y_min, 1.0)

    def test_scene_state_is_frontend_neutral_and_persists_across_frames(self):
        primary = self.add_series("run.out0", (0.0, 1.0))
        other = self.add_series("other.out0", (0.0,))
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.set_render_mode(RenderMode.SCENE_3D)
            viewer.add_scene_slice(SliceSpec(SlicePlane.YZ, 1.0), opacity=0.5)
            camera = CameraState(10.0, 20.0, 3.0, (0.1, 1.9))
            viewer.set_camera(camera)
            viewer.open(primary[1])
            request = viewer.plot_request()
            self.assertIs(request.render_mode, RenderMode.SCENE_3D)
            self.assertEqual(len(request.scene_slices), 2)
            self.assertEqual(request.scene_slices[1].opacity, 0.5)
            self.assertEqual(request.camera, camera)
            viewer.open(other[0])
            self.assertEqual(viewer.camera.elevation, camera.elevation)
            self.assertIsNone(viewer.camera.x_limits)

    def test_stored_scene_slice_can_be_activated_in_slice_mode(self):
        primary = self.add_series("run.out0", (0.0,))
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.set_render_mode(RenderMode.SCENE_3D)
            viewer.add_scene_slice(SliceSpec(SlicePlane.YZ, 1.0, True))
            viewer.set_render_mode(RenderMode.SLICE_2D)
            state = viewer.activate_scene_slice(1)
            request = viewer.plot_request()
            self.assertEqual(state.spec, SliceSpec(SlicePlane.YZ, 1.0, True))
            self.assertEqual(request.primary.slice_spec, state.spec)
            self.assertEqual(len(request.scene_slices), 2)

    def test_scene_mode_selected_before_open_creates_a_default_slice(self):
        primary = self.add_series("run.out0", (0.0,))
        with self.viewer() as viewer:
            viewer.set_render_mode(RenderMode.SCENE_3D)
            viewer.open(primary[0])
            self.assertEqual(len(viewer.scene_slices), 1)
            self.assertIsNotNone(viewer.scene_slices[0].spec.position)

    def test_opening_3d_dump_stores_default_slice_in_slice_mode(self):
        primary = self.add_series("run.out0", (0.0,))
        with self.viewer() as viewer:
            viewer.open(primary[0])
            self.assertIs(viewer.render_mode, RenderMode.SLICE_2D)
            self.assertEqual(len(viewer.scene_slices), 1)
            self.assertEqual(viewer.scene_slices[0].spec, viewer.slice_state.spec)

    def test_comparison_can_match_by_time_or_index(self):
        primary = self.add_series("run.out0", (0.0, 10.0, 20.0))
        comparison = self.add_series("other.out0", (0.0, 18.0))
        with self.viewer() as viewer:
            viewer.open(primary[1])
            viewer.open_comparison(comparison[0])
            viewer.sync_comparison()
            self.assertEqual(viewer.comparison_info.path, comparison[1])
            viewer.set_comparison_mode(ComparisonMode.INDEX)
            self.assertEqual(viewer.comparison_info.path, comparison[1])
            viewer.open(primary[0])
            self.assertEqual(viewer.comparison_info.path, comparison[0])
            self.assertEqual(
                viewer.comparison_paths_for(primary),
                (comparison[0], comparison[1], comparison[1]),
            )

    def test_open_drops_panels_missing_from_the_new_dump(self):
        primary = self.add_series("run.out0", (0.0, 1.0))
        self.variables[primary[1]] = ("rho",)
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.set_additional_panels((FieldSelection("velocity", (0,)),))
            viewer.open(primary[1])
            self.assertEqual(viewer.additional_panels, ())
            self.assertEqual(viewer.plot_request().additional_panels, ())

    def test_failed_comparison_open_preserves_previous_state(self):
        primary = self.add_series("run.out0", (0.0,))
        valid = self.add_series("valid.out0", (0.0,))
        incompatible = self.add_series("incompatible.out0", (0.0, 1.0))
        for path in incompatible:
            self.dimensions[path] = 1
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.open_comparison(valid[0])
            previous_dataset = viewer.comparison_dataset
            with self.assertRaises(DumpOpenError):
                viewer.open_comparison(incompatible[0])
            self.assertTrue(viewer.comparison_enabled)
            self.assertIs(viewer.comparison_dataset, previous_dataset)
            self.assertEqual(viewer.comparison_info.path, valid[0])

    def test_failed_initial_comparison_open_leaves_comparison_disabled(self):
        primary = self.add_series("run.out0", (0.0,))
        incompatible = self.add_series("incompatible.out0", (0.0,))
        self.dimensions[incompatible[0]] = 1
        with self.viewer() as viewer:
            viewer.open(primary[0])
            with self.assertRaises(DumpOpenError):
                viewer.open_comparison(incompatible[0])
            self.assertFalse(viewer.comparison_enabled)
            self.assertIsNone(viewer.comparison_info)

    def test_failed_comparison_sync_preserves_current_dataset(self):
        primary = self.add_series("run.out0", (0.0,))
        comparison = self.add_series("other.out0", (0.0, 1.0))
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.open_comparison(comparison[0])
            previous_dataset = viewer.comparison_dataset
            for path in comparison:
                self.dimensions[path] = 1
            with self.assertRaises(DumpOpenError):
                viewer.sync_comparison()
            self.assertTrue(viewer.comparison_active)
            self.assertIs(viewer.comparison_dataset, previous_dataset)
            self.assertEqual(viewer.comparison_info.path, comparison[0])

    def test_request_and_render_share_locked_ranges_across_runs(self):
        primary = self.add_series("run.out0", (0.0,))
        comparison = self.add_series("other.out0", (0.0,), 100.0)
        with self.viewer() as viewer:
            viewer.open(primary[0])
            viewer.open_comparison(comparison[0])
            viewer.select_primary("rho")
            viewer.configure(
                limits=AxisLimits(x_min=-1.0), style=PlotStyle(fast_render=True)
            )
            viewer.set_value_scale_locked(True)
            request = viewer.plot_request()
            self.assertEqual(request.limits.x_min, -1.0)
            self.assertTrue(request.style.fast_render)
            self.assertEqual(len(request.value_ranges), 1)
            self.assertGreater(request.value_ranges[0][2], 100.0)
            renderer = CapturingRenderer()
            self.assertEqual(viewer.render(renderer, object(), (640, 480)), "rendered")
            self.assertIs(renderer.call[4], viewer.comparison_dataset)


if __name__ == "__main__":
    unittest.main()
