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

from rshowlib import RshowViewer, neighboring_dumps, phdf_series_key


class Node:
    def __init__(self, shape):
        self.shape = shape


class FileHandle(dict):
    def close(self):
        pass


class FakeReader:
    NumBlocks = 1
    x = np.array([[0.5, 1.5]])
    y = np.array([[0.0]])
    Time = 0.0

    def __init__(self, variable):
        self.Variables = [variable]
        self._variable = variable
        self.fid = FileHandle({variable: Node((1, 1, 1, 2))})

    def Get(self, name, flatten=False):
        if name != self._variable:
            raise KeyError(name)
        return np.array([[1.0, 2.0]])


class DumpSeriesTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name).resolve()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def touch(self, *names):
        paths = []
        for name in names:
            path = self.directory / name
            path.touch()
            paths.append(path)
        return paths

    def test_series_discovery_is_cached_and_sees_new_frames(self):
        from unittest.mock import patch

        first, second = self.touch("run.out1.00000.phdf", "run.out1.00001.phdf")
        self.assertEqual(neighboring_dumps(first), (first, second))
        with patch.object(Path, "glob", side_effect=AssertionError("re-listed")):
            self.assertEqual(neighboring_dumps(second), (first, second))
        import os

        (third,) = self.touch("run.out1.00002.phdf")
        stat = self.directory.stat()
        os.utime(self.directory, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        self.assertEqual(neighboring_dumps(first), (first, second, third))

    def test_opening_a_dump_does_not_read_field_data_for_shapes(self):
        from rshowlib import DumpDataset

        (path,) = self.touch("run.out1.00000.phdf")

        class StrictReader(FakeReader):
            def Get(self, name, flatten=False):
                raise AssertionError("field data must not be read to learn shapes")

        dataset = DumpDataset(path, lambda _path: StrictReader("rho"))
        self.assertEqual(dataset.variable_info("rho").shape, (1, 1, 1, 2))

    def test_frames_beyond_five_digits_stay_in_numeric_order(self):
        names = ("99999", "100000", "100001", "final")
        paths = self.touch(*("run.out1.{}.phdf".format(name) for name in names))
        self.assertEqual(neighboring_dumps(paths[0]), tuple(paths))

    def test_true_cell_faces_are_preferred_to_midpoints(self):
        from rshowlib import DumpDataset

        (path,) = self.touch("run.out1.00000.phdf")

        class Cylindrical(FakeReader):  # x holds volume centroids of r in [0, 2]
            x = np.array([[2.0 / 3.0, 14.0 / 9.0]])
            xf = np.array([[0.0, 1.0, 2.0]])

        dataset = DumpDataset(path, lambda _path: Cylindrical("rho"))
        np.testing.assert_array_equal(dataset.coordinate_edges(0), [[0.0, 1.0, 2.0]])

    def test_dump_info_is_reused_until_the_series_changes(self):
        from rshowlib import DumpDataset

        (path,) = self.touch("run.out1.00000.phdf")
        dataset = DumpDataset(path, lambda _path: FakeReader("rho"))
        self.assertIs(dataset.info, dataset.info)

    def test_series_key_preserves_dotted_basename_and_special_frames(self):
        self.assertEqual(
            phdf_series_key(Path("my.problem.out1.00000.phdf")),
            "my.problem.out1",
        )
        self.assertEqual(
            phdf_series_key(Path("problem.out1.final.phdf")), "problem.out1"
        )
        self.assertEqual(phdf_series_key(Path("problem.out1.now.phdf")), "problem.out1")
        self.assertIsNone(phdf_series_key(Path("snapshot.phdf")))
        self.assertIsNone(phdf_series_key(Path("problem.out1.latest.phdf")))
        self.assertIsNone(phdf_series_key(Path("problem.out1.00000.hdf5")))

    def test_neighbors_include_only_same_series_and_are_sorted(self):
        current, next_frame, final_frame, now_frame, *_ = self.touch(
            "problem.out1.00000.phdf",
            "problem.out1.00001.phdf",
            "problem.out1.final.phdf",
            "problem.out1.now.phdf",
            "problem.out2.00000.phdf",
            "different.out1.00000.phdf",
        )
        expected = tuple(sorted((current, next_frame, final_frame, now_frame)))
        self.assertEqual(neighboring_dumps(current), expected)
        self.assertEqual(
            len(neighboring_dumps(current)), len(set(neighboring_dumps(current)))
        )

    def test_dotted_basename_groups_correctly(self):
        current, next_frame, unrelated = self.touch(
            "my.problem.out1.00000.phdf",
            "my.problem.out1.00001.phdf",
            "my.other.out1.00000.phdf",
        )
        self.assertEqual(neighboring_dumps(current), (current, next_frame))
        self.assertNotIn(unrelated, neighboring_dumps(current))

    def test_unrecognized_filename_returns_only_resolved_current_path(self):
        current, _other = self.touch("snapshot.phdf", "other.out1.00000.phdf")
        self.assertEqual(neighboring_dumps(current), (current,))

    def test_valid_current_path_is_included_even_if_not_yet_present(self):
        current = self.directory / "problem.out1.00002.phdf"
        self.touch("problem.out1.00000.phdf")
        self.assertIn(current, neighboring_dumps(current))

    def test_session_steps_only_within_opened_stream(self):
        out1_first, out1_second, out2_first = self.touch(
            "problem.out1.00000.phdf",
            "problem.out1.00001.phdf",
            "problem.out2.00000.phdf",
        )
        opened = []

        def reader_factory(path):
            opened.append(path)
            variable = "out1_field" if ".out1." in path.name else "out2_field"
            return FakeReader(variable)

        with RshowViewer(reader_factory) as viewer:
            info = viewer.open(out1_first)
            self.assertEqual(info.neighboring_dumps, (out1_first, out1_second))
            self.assertEqual(info.variables[0].name, "out1_field")
            viewer.step(1)
            self.assertEqual(viewer.dump_info.path, out1_second)
            viewer.step(1)
            self.assertEqual(viewer.dump_info.path, out1_second)
        self.assertEqual(opened, [out1_first, out1_second])
        self.assertNotIn(out2_first, opened)


if __name__ == "__main__":
    unittest.main()
