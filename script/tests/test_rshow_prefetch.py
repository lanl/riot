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
import threading
import unittest

import numpy as np

from rshowlib import FieldSelection, RshowViewer
from rshowlib.prefetch import DumpPrefetcher


class Node:
    def __init__(self, shape):
        self.shape = shape


class FileHandle(dict):
    def close(self):
        pass


class CountingReader:
    NumBlocks = 1
    x = np.array([[0.5, 1.5]])
    y = np.array([[0.0]])
    Time = 0.0

    def __init__(self, path, log):
        self.path = path
        self.Variables = ["rho"]
        self.fid = FileHandle({"rho": Node((1, 1, 2))})
        log.append((path.name, threading.current_thread().name))

    def Get(self, name, flatten=False):
        return np.array([[[1.0, 2.0]]])


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary_directory.name).resolve()
        self.paths = []
        for index in range(3):
            path = self.directory / f"run.out1.{index:05d}.phdf"
            path.write_bytes(b"x" * (index + 1))
            self.paths.append(path)
        self.log = []
        self.factory = lambda path: CountingReader(Path(path), self.log)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_take_returns_the_dataset_opened_on_a_worker_thread(self):
        prefetcher = DumpPrefetcher(self.factory)
        prefetcher.request(self.paths[1], (FieldSelection("rho", (0,)),))
        dataset = prefetcher.take(self.paths[1])
        self.assertEqual(dataset.path, self.paths[1])
        self.assertEqual(self.log, [("run.out1.00001.phdf", self.log[0][1])])
        self.assertTrue(self.log[0][1].startswith("rshow-prefetch"))
        dataset.close()
        prefetcher.close()

    def test_wrong_path_missing_request_and_changed_file_yield_nothing(self):
        prefetcher = DumpPrefetcher(self.factory)
        self.assertIsNone(prefetcher.take(self.paths[0]))
        prefetcher.request(self.paths[1])
        self.assertIsNone(prefetcher.take(self.paths[2]))
        prefetcher.request(self.paths[1])
        prefetcher._pending[1].result()
        self.paths[1].write_bytes(b"changed contents")
        self.assertIsNone(prefetcher.take(self.paths[1]))
        prefetcher.close()

    def test_worker_errors_are_swallowed(self):
        def failing(_path):
            raise RuntimeError("unreadable")

        prefetcher = DumpPrefetcher(failing)
        prefetcher.request(self.paths[1])
        self.assertIsNone(prefetcher.take(self.paths[1]))
        prefetcher.close()

    def test_viewer_open_adopts_the_prefetched_dump_without_reopening(self):
        viewer = RshowViewer(self.factory, time_reader=lambda _path: 0.0)
        viewer.open(self.paths[0])
        viewer.select_primary("rho", (0,))
        viewer.prefetch(self.paths[1])
        info = viewer.open(self.paths[1])
        self.assertEqual(info.path, self.paths[1])
        self.assertEqual(
            [name for name, _thread in self.log].count("run.out1.00001.phdf"), 1
        )
        self.assertEqual(viewer.dump_info.path, self.paths[1])
        viewer.close()

    def test_prefetch_without_selection_or_for_current_dump_is_a_no_op(self):
        viewer = RshowViewer(self.factory, time_reader=lambda _path: 0.0)
        viewer.prefetch(self.paths[1])
        viewer.open(self.paths[0])
        viewer.prefetch(self.paths[0])
        viewer.prefetch(None)
        self.assertEqual(len(self.log), 1)
        viewer.close()


if __name__ == "__main__":
    unittest.main()
