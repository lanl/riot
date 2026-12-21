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
from types import SimpleNamespace
import unittest

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rshowlib import (
    CameraState,
    DumpDataset,
    FieldSelection,
    PlotDimension,
    PlotRequest,
    PlotStyle,
    RenderMode,
    RshowRenderer,
    SceneSlice,
    SlicePlane,
    SliceSpec,
    suggest_ranges,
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


class ThreeDimensionalReader:
    NumBlocks = 2
    IncludesGhost = 0
    Variables = ["rho"]
    Time = 1.0
    x = np.array([[0.5, 1.5], [0.5, 1.5]])
    y = np.array([[0.5, 1.5], [0.5, 1.5]])
    z = np.array([[0.5, 1.5], [2.5, 3.5]])

    def __init__(self, offset=0.0):
        values = np.arange(16.0).reshape(2, 2, 2, 2) + offset
        self.fid = FileHandle(rho=ArrayNode(values))

    def Get(self, name, flatten=False):
        return self.fid[name].values


def figure():
    result = Figure(figsize=(6, 4))
    FigureCanvasAgg(result)
    return result


class ThreeDimensionalComparisonTests(unittest.TestCase):
    def dataset(self, name="run.out0.00000.phdf", offset=0.0):
        return DumpDataset(Path(name), lambda _path: ThreeDimensionalReader(offset))

    def test_slice_selects_only_the_amr_block_on_one_side_of_boundary(self):
        with self.dataset() as dataset:
            self.assertIs(dataset.info.dimension, PlotDimension.THREE_D)
            selection = FieldSelection("rho", slice_spec=SliceSpec(SlicePlane.XY, 2.0))
            blocks = dataset.select_blocks(selection)
            self.assertEqual(len(blocks), 1)
            self.assertTrue(
                np.array_equal(blocks[0], np.array([[8.0, 9.0], [10.0, 11.0]]))
            )
            edges = dataset.plane_edges(selection)
            self.assertEqual(len(edges), 1)
            self.assertEqual(dataset.axis_labels(selection), ("x", "y"))

    def test_slice_axis_swap_transposes_data_and_labels(self):
        with self.dataset() as dataset:
            selection = FieldSelection(
                "rho", slice_spec=SliceSpec(SlicePlane.XZ, 0.5, True)
            )
            block = dataset.select_blocks(selection)[0]
            self.assertEqual(block.shape, (2, 2))
            self.assertEqual(dataset.axis_labels(selection), ("z", "x"))

    def test_ranges_use_cell_edges_for_a_three_dimensional_slice(self):
        with self.dataset() as dataset:
            selection = FieldSelection("rho", slice_spec=SliceSpec(SlicePlane.XY, 0.5))
            limits = suggest_ranges(dataset, selection, False, 0.0).limits
            self.assertEqual((limits.x_min, limits.x_max), (0.0, 2.0))
            self.assertEqual((limits.y_min, limits.y_max), (0.0, 2.0))

    def test_slice_bounds_use_normal_coordinate_edges(self):
        with self.dataset() as dataset:
            self.assertEqual(dataset.slice_bounds(SlicePlane.XY), (0.0, 4.0, 1.0))
            self.assertEqual(dataset.slice_bounds(SlicePlane.YZ), (0.0, 2.0, 1.0))

    def test_comparison_uses_one_shared_scale_and_one_raster_per_panel(self):
        captured = []
        renderer = RshowRenderer(lambda artifacts, _request: captured.append(artifacts))
        selection = FieldSelection("rho", slice_spec=SliceSpec(SlicePlane.XY, 0.5))
        request = PlotRequest(selection, style=PlotStyle(fast_render=True))
        with self.dataset(offset=0.0) as primary, self.dataset(
            "other.out0.00000.phdf", 100.0
        ) as comparison:
            plot = figure()
            result = renderer.render(
                plot, primary, request, comparison_dataset=comparison
            )
            self.assertEqual(result.panel_count, 2)
            self.assertEqual(len(captured[0].data_axes), 2)
            self.assertEqual(len(captured[0].colorbars), 1)
            first, second = captured[0].data_axes
            self.assertEqual(len(first.images), 1)
            self.assertEqual(len(second.images), 1)
            self.assertEqual(first.images[0].norm.vmin, second.images[0].norm.vmin)
            self.assertEqual(first.images[0].norm.vmax, second.images[0].norm.vmax)
            self.assertGreater(first.images[0].norm.vmax, 100.0)

    def test_scene_renders_multiple_physical_slices_and_camera(self):
        request = PlotRequest(
            FieldSelection("rho", slice_spec=SliceSpec(SlicePlane.XY, 0.5)),
            render_mode=RenderMode.SCENE_3D,
            scene_slices=(
                SceneSlice(SliceSpec(SlicePlane.XY, 0.5)),
                SceneSlice(SliceSpec(SlicePlane.YZ, 1.5), opacity=0.6),
            ),
            camera=CameraState(elevation=20.0, azimuth=35.0, roll=4.0),
        )
        with self.dataset() as dataset:
            plot = figure()
            result = RshowRenderer().render(plot, dataset, request)
            axis = plot.axes[0]
            self.assertEqual(result.panel_count, 1)
            self.assertEqual(axis.name, "3d")
            self.assertEqual(len(axis.collections), 1)
            self.assertEqual(len(axis.collections[0].get_facecolors()), 12)
            self.assertFalse(axis.collections[0].get_clip_on())
            self.assertTrue(axis.collections[0]._axlim_clip)
            self.assertAlmostEqual(axis.elev, 20.0)
            self.assertAlmostEqual(axis.azim, 35.0)
            self.assertEqual(axis.get_xlim3d(), (0.0, 2.0))
            self.assertEqual(axis.get_ylim3d(), (0.0, 2.0))
            self.assertEqual(axis.get_zlim3d(), (0.0, 4.0))
            data_box = axis.get_position()
            colorbar_box = plot.axes[1].get_position()
            self.assertLess(data_box.x1, colorbar_box.x0)
            renderer = plot.canvas.get_renderer()
            self.assertLess(
                axis.get_tightbbox(renderer).x1,
                plot.axes[1].get_tightbbox(renderer).x0,
            )

    def test_scene_outlines_clip_to_panned_3d_limits(self):
        request = PlotRequest(
            FieldSelection("rho", slice_spec=SliceSpec(SlicePlane.XY, 0.5)),
            render_mode=RenderMode.SCENE_3D,
            scene_slices=(SceneSlice(SliceSpec(SlicePlane.XY, 0.5)),),
            style=PlotStyle(show_block_outlines=True),
        )
        with self.dataset() as dataset:
            plot = figure()
            RshowRenderer().render(plot, dataset, request)
            plot.canvas.draw()
            self.assertFalse(plot.axes[0].lines)
            self.assertEqual(len(plot.axes[0].collections), 1)
            collection = plot.axes[0].collections[0]
            self.assertEqual(len(collection.get_facecolors()), 12)
            self.assertEqual(
                sum(color[3] > 0.0 for color in collection.get_edgecolors()), 8
            )
            self.assertAlmostEqual(collection.get_linewidths()[0], 0.495)
            self.assertEqual(sum(collection.get_antialiaseds()), 8)
            self.assertEqual(
                tuple(collection._sort_parents),
                (-1, -1, -1, -1, 0, 1, 2, 3, 0, 2, 1, 3),
            )

    def test_antialiased_scene_outlines_preserve_zoom_across_redraw(self):
        request = PlotRequest(
            FieldSelection("rho", slice_spec=SliceSpec(SlicePlane.XY, 0.5)),
            render_mode=RenderMode.SCENE_3D,
            scene_slices=(SceneSlice(SliceSpec(SlicePlane.XY, 0.5)),),
            style=PlotStyle(show_block_outlines=True),
        )
        with self.dataset() as dataset:
            plot = figure()
            RshowRenderer().render(plot, dataset, request)
            axis = plot.axes[0]
            original_spans = np.array(
                [
                    np.ptp(axis.get_xlim3d()),
                    np.ptp(axis.get_ylim3d()),
                    np.ptp(axis.get_zlim3d()),
                ]
            )
            steps = np.log(0.5) / np.log(0.85)
            self.assertTrue(RshowRenderer.zoom_3d_axis(axis, steps))
            plot.canvas.draw()
            zoomed_spans = np.array(
                [
                    np.ptp(axis.get_xlim3d()),
                    np.ptp(axis.get_ylim3d()),
                    np.ptp(axis.get_zlim3d()),
                ]
            )
            self.assertTrue(np.allclose(zoomed_spans, original_spans * 0.5))
            self.assertEqual(sum(axis.collections[0].get_antialiaseds()), 8)

    def test_rectangle_zoom_keeps_slice_planes_inside_depth_limits(self):
        selection = FieldSelection("rho", slice_spec=SliceSpec(SlicePlane.XY, 0.5))
        request = PlotRequest(
            selection,
            render_mode=RenderMode.SCENE_3D,
            scene_slices=(SceneSlice(selection.slice_spec),),
            style=PlotStyle(show_block_outlines=True),
        )
        with self.dataset() as dataset:
            plot = figure()
            RshowRenderer().render(plot, dataset, request)
            plot.canvas.draw()
            axis = plot.axes[0]
            left, bottom, width, height = axis.bbox.bounds
            bounds = (
                left + 0.1 * width,
                bottom + 0.2 * height,
                left + 0.45 * width,
                bottom + 0.65 * height,
            )
            self.assertTrue(RshowRenderer.zoom_3d_axis_to_rectangle(axis, bounds))
            plot.canvas.draw()
            lower, upper = axis.get_zlim3d()
            self.assertLess(lower, 0.5)
            self.assertGreater(upper, 0.5)
            self.assertAlmostEqual(upper - lower, 1.8)

    def test_switching_2d_slice_planes_refits_layout_and_colorbar(self):
        captured = []
        renderer = RshowRenderer(lambda artifacts, _request: captured.append(artifacts))
        plot = figure()
        positions = []
        with self.dataset() as dataset:
            for plane, position in (
                (SlicePlane.XY, 0.5),
                (SlicePlane.YZ, 1.5),
                (SlicePlane.XZ, 0.5),
                (SlicePlane.XY, 0.5),
            ):
                request = PlotRequest(
                    FieldSelection("rho", slice_spec=SliceSpec(plane, position)),
                    style=PlotStyle(fast_render=True),
                )
                renderer.render(plot, dataset, request, canvas_size=(600, 400))
                plot.canvas.draw()
                artifacts = captured[-1]
                positions.append(artifacts.data_axes[0].get_position().bounds)
                colorbar_box = artifacts.colorbars[0].ax.get_tightbbox(
                    plot.canvas.get_renderer()
                )
                self.assertLessEqual(colorbar_box.x1, 0.99 * plot.bbox.x1 + 0.5)
        self.assertFalse(np.allclose(positions[0], positions[1]))
        self.assertTrue(np.allclose(positions[0], positions[-1]))

    def test_switching_from_slice_to_scene_does_not_reuse_2d_axes_bounds(self):
        selection = FieldSelection("rho", slice_spec=SliceSpec(SlicePlane.XY, 0.5))
        scene_request = PlotRequest(
            selection,
            render_mode=RenderMode.SCENE_3D,
            scene_slices=(SceneSlice(selection.slice_spec),),
        )
        with self.dataset() as dataset:
            renderer = RshowRenderer()
            transitioned = figure()
            renderer.render(transitioned, dataset, PlotRequest(selection))
            renderer.render(transitioned, dataset, scene_request)

            fresh = figure()
            RshowRenderer().render(fresh, dataset, scene_request)

            self.assertTrue(
                np.allclose(
                    transitioned.axes[0].get_position().bounds,
                    fresh.axes[0].get_position().bounds,
                )
            )

    def test_plane_lighting_is_two_sided_and_preserves_alpha(self):
        colors = np.ones((2, 2, 4))
        colors[..., 3] = 0.4
        context = SimpleNamespace(
            lighting_enabled=True,
            light_direction=(0.2, -0.5, 0.8),
            light_ambient=0.6,
            light_diffuse=0.4,
        )
        x_lit = RshowRenderer._light_3d_colors(colors, 0, context)
        z_lit = RshowRenderer._light_3d_colors(colors, 2, context)
        self.assertTrue(np.allclose(x_lit[..., 3], 0.4))
        self.assertTrue(np.allclose(z_lit[..., 3], 0.4))
        self.assertGreater(z_lit[0, 0, 0], x_lit[0, 0, 0])
        self.assertTrue(np.all(colors[..., :3] == 1.0))


if __name__ == "__main__":
    unittest.main()
