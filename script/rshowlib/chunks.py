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

"""Fast reads of block-structured HDF5 fields.

HDF5 inflates compressed chunks one at a time under a global lock, which dominates the
time to load a large dump. Parthenon stores one chunk per mesh block, so the raw chunks
can be fetched with HDF5 and inflated on several cores instead (``zlib`` releases the
interpreter lock).
"""

from concurrent.futures import ThreadPoolExecutor
import os
import zlib

import numpy as np

# Smaller reads finish sooner on one thread than it takes to hand them out.
MIN_CHUNK_BYTES = 16 * 1024
MIN_TOTAL_BYTES = 1024 * 1024
_DEFLATE = 1  # H5Z_FILTER_DEFLATE

_pool: ThreadPoolExecutor | None = None


def _executor() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(
            max_workers=min(8, os.cpu_count() or 1), thread_name_prefix="rshow-inflate"
        )
    return _pool


def _inflate_passes(field, indices, spatial_dimensions: int) -> int:
    """How often each chunk was deflated; 0 when the direct path does not apply.

    It applies when the only filter is deflate (Parthenon may apply it repeatedly) and
    a chunk holds whole blocks of single components.
    """
    chunks = getattr(field, "chunks", None)
    if chunks is None or not hasattr(field, "id"):
        return 0
    leading = 1 + len(indices)
    if (
        any(size != 1 for size in chunks[:leading])
        or chunks[leading:] != field.shape[leading:]
        or len(chunks) != leading + spatial_dimensions
        or field.dtype.kind != "f"
    ):
        return 0
    filters = field.id.get_create_plist()
    count = filters.get_nfilters()
    if any(filters.get_filter(index)[0] != _DEFLATE for index in range(count)):
        return 0
    return count


def read_cells(field, cuts, indices) -> tuple[np.ndarray, ...]:
    """Read ``field[(block, *indices, *cells)]`` for every ``(block, cells)`` in ``cuts``.

    ``field`` is an HDF5 dataset or any array-like indexed the same way.
    """
    indices = tuple(indices)
    if not cuts:
        return ()
    cells = len(cuts[0][1])
    passes = _inflate_passes(field, indices, cells)
    if passes:
        chunk_bytes = int(np.prod(field.chunks)) * field.dtype.itemsize
        if (
            chunk_bytes >= MIN_CHUNK_BYTES
            and chunk_bytes * len(cuts) >= MIN_TOTAL_BYTES
        ):
            blocks = _read_parallel(field, cuts, indices, passes)
            if blocks is not None:
                return blocks
    whole = (slice(None),) * cells
    if len(cuts) == field.shape[0] and all(cut == whole for _block, cut in cuts):
        # One request for every block is much cheaper than one request per block.
        return tuple(np.asarray(field[(slice(None),) + indices + whole]))
    return tuple(np.asarray(field[(block,) + indices + cut]) for block, cut in cuts)


def _read_parallel(field, cuts, indices, passes):
    """Inflate the chunks on several threads (``None`` if any is stored unusually)."""
    shape, dtype = field.shape[1 + len(indices) :], field.dtype
    origin = indices + (0,) * len(shape)
    raw = []
    for block, _cut in cuts:
        try:
            skipped, data = field.id.read_direct_chunk((block,) + origin)
        except Exception:  # never written: HDF5 supplies the fill value
            return None
        if skipped:
            return None
        raw.append(data)

    def inflate(item):
        data, (_block, cut) = item
        for _ in range(passes):
            data = zlib.decompress(data)
        values = np.frombuffer(data, dtype).reshape(shape)[cut]
        # A plane of a block is copied so that the block itself can be freed.
        return values.copy() if values.size < np.prod(shape) else values

    return tuple(_executor().map(inflate, zip(raw, cuts)))
