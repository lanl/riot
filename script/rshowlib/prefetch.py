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

"""Background loading of the next dump so file I/O overlaps with rendering."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Sequence

from .models import FieldSelection
from .phdf_source import DumpDataset, PhdfReaderFactory, default_reader_factory


def file_signature(path: Path) -> Optional[tuple[int, int]]:
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


class DumpPrefetcher:
    """Open dumps ahead on a worker thread and warm their field caches.

    A prefetched dataset is owned by the worker until :meth:`take` hands it to the
    caller, so no dataset is ever shared between threads. Results that are no longer
    wanted, or whose file changed on disk after the prefetch started, are closed and
    ignored; failures are swallowed because the caller simply opens the dump itself
    and reports the error in the normal way.

    With one slot (the default) a new request replaces the pending one. With several
    slots, :meth:`want` keeps a whole set of dumps loading in the order given, so
    playback of several datasets at once can have the next frames of all of them
    ready.
    """

    def __init__(
        self,
        reader_factory: PhdfReaderFactory = default_reader_factory,
        slots: int = 1,
    ):
        self._reader_factory = reader_factory
        self._slots = max(1, int(slots))
        self._executor: ThreadPoolExecutor | None = None
        self._pending: dict[Path, Future] = {}

    def _load(self, path: Path, selections: Sequence[FieldSelection]):
        signature = file_signature(path)
        dataset = DumpDataset(path, self._reader_factory)
        try:
            for selection in selections:
                try:
                    dataset.select_blocks(selection)
                except Exception:
                    pass  # absent in this dump; surfaced when the frame is shown
        except BaseException:
            dataset.close()
            raise
        return dataset, signature

    @staticmethod
    def _discard(future: Future) -> None:
        def close_result(done: Future) -> None:
            if done.cancelled() or done.exception() is not None:
                return
            done.result()[0].close()

        future.add_done_callback(close_result)

    def _drop(self, path: Path) -> None:
        future = self._pending.pop(path, None)
        if future is not None:
            future.cancel()
            self._discard(future)

    def _submit(self, path: Path, selections: Sequence[FieldSelection]) -> None:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rshow-prefetch"
            )
        self._pending[path] = self._executor.submit(self._load, path, tuple(selections))

    def request(self, path: Path, selections: Sequence[FieldSelection] = ()) -> None:
        """Also load ``path``; the oldest request is dropped when out of slots."""
        path = Path(path).expanduser().resolve()
        if path in self._pending:
            return
        while len(self._pending) >= self._slots:
            self._drop(next(iter(self._pending)))
        self._submit(path, selections)

    def want(self, paths, selections: Sequence[FieldSelection] = ()) -> None:
        """Make ``paths`` (nearest first, at most the slot count) the loading set.

        Loads already under way for wanted dumps are kept; any others are dropped.
        """
        wanted = []
        for path in paths:
            path = Path(path).expanduser().resolve()
            if path not in wanted:
                wanted.append(path)
        wanted = wanted[: self._slots]
        for path in [path for path in self._pending if path not in wanted]:
            self._drop(path)
        for path in wanted:
            if path not in self._pending:
                self._submit(path, selections)

    def take(self, path: Path) -> DumpDataset | None:
        """Return the prefetched dataset for ``path`` or ``None`` (never raises)."""
        path = Path(path).expanduser().resolve()
        future = self._pending.pop(path, None)
        if future is None:
            if self._slots == 1:  # a single-slot prefetch is useless once missed
                for other in list(self._pending):
                    self._drop(other)
            return None
        try:
            dataset, signature = future.result()
        except Exception:
            return None
        if file_signature(path) != signature:
            dataset.close()
            return None
        return dataset

    def close(self) -> None:
        for path in list(self._pending):
            self._drop(path)
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
