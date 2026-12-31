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

"""Direct chunk reads must return exactly what HDF5 returns."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rshowlib import chunks

HAVE_H5PY = importlib.util.find_spec("h5py") is not None
WHOLE = (slice(None),) * 2


@unittest.skipUnless(HAVE_H5PY, "h5py not installed")
class ReadCellsTests(unittest.TestCase):
    def setUp(self):
        import h5py

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = h5py.File(Path(directory.name) / "fields.h5", "w")
        self.addCleanup(self.file.close)
        self.values = np.random.default_rng(0).random((6, 3, 64, 64))

    def field(self, name, chunks=(1, 1, 64, 64), passes=1, **options):
        """Create a dataset whose chunks are deflated ``passes`` times."""
        import h5py

        settings = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        settings.set_chunk(chunks)
        if options.get("shuffle"):
            settings.set_shuffle()
        for _ in range(passes):
            settings.set_deflate(4)
        h5py.h5d.create(
            self.file.id,
            name.encode(),
            h5py.h5t.NATIVE_DOUBLE,
            h5py.h5s.create_simple(self.values.shape),
            settings,
        )
        if options.get("fill", True):
            self.file[name][...] = self.values
        return self.file[name]

    def check(self, field, cuts, indices=(1,), parallel=True):
        with (
            patch.object(chunks, "MIN_TOTAL_BYTES", 0),
            patch.object(chunks, "_read_parallel", wraps=chunks._read_parallel) as fast,
        ):
            blocks = chunks.read_cells(field, cuts, indices)
        self.assertEqual(fast.called, parallel)
        self.assertEqual(len(blocks), len(cuts))
        for (block, cut), found in zip(cuts, blocks):
            np.testing.assert_array_equal(found, field[(block, *indices, *cut)])

    def test_chunks_deflated_repeatedly_are_inflated_as_often(self):
        # Parthenon deflates the chunks of its n-th output variable n times.
        for passes in (1, 2, 5):
            field = self.field("deflate{}".format(passes), passes=passes)
            self.check(field, [(block, WHOLE) for block in range(6)])

    def test_planes_and_subsets_of_blocks(self):
        field = self.field("planes")
        self.check(field, [(4, (slice(None), 7)), (1, (3, slice(None)))])

    def test_other_storage_falls_back_to_hdf5(self):
        cuts = [(block, WHOLE) for block in range(6)]
        shuffled = self.field("shuffled", shuffle=True)
        split = self.field("split", chunks=(1, 1, 32, 64))
        grouped = self.field("grouped", chunks=(2, 1, 64, 64))
        for field in (shuffled, split, grouped):
            self.check(field, cuts, parallel=False)

    def test_blocks_never_written_have_the_fill_value(self):
        field = self.field("sparse", fill=False)
        field[0, 1] = self.values[0, 1]
        self.check(field, [(block, WHOLE) for block in range(6)])


if __name__ == "__main__":
    unittest.main()
