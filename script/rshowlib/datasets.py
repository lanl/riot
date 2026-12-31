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

"""Names for open dump series."""

from pathlib import Path

from .phdf_source import phdf_series_key


def series_components(path: Path) -> list[str]:
    """Series name followed by the enclosing directory names, innermost first."""
    path = Path(path).expanduser().resolve()
    name = phdf_series_key(path) or path.stem
    return [name, *(parent.name for parent in path.parents if parent.name)]


def unambiguous_names(paths) -> list[str]:
    """Shortest distinguishing name of each dump series, from its full path.

    A series is named by its output name (``triple.out1`` for
    ``triple.out1.00000.phdf``). When two open series share that name, directory
    names are added, innermost first, only as far as needed
    (``runA/triple.out1``). Series that are indistinguishable even by their whole
    path (the same series opened twice) get a ``(2)``, ``(3)`` suffix.
    """
    parts = [series_components(path) for path in paths]
    names = []
    for index, own in enumerate(parts):
        chosen = None
        for depth in range(1, len(own) + 1):
            candidate = tuple(own[:depth])
            # Series with exactly the same path are told apart by a number below,
            # so only genuinely different series constrain the name.
            if all(
                tuple(other[:depth]) != candidate for other in parts if other != own
            ):
                chosen = candidate
                break
        if chosen is None:
            chosen = tuple(own)
        names.append("/".join(reversed(chosen)))
    seen: dict[str, int] = {}
    unique = []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        unique.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return unique


def existing_directory(path) -> Path:
    """``path`` if it is a directory, else its nearest existing parent.

    A series whose files were deleted (and perhaps regenerated) may leave a
    remembered directory that no longer exists; file dialogs should open in the
    closest place that does.
    """
    candidate = Path(path).expanduser()
    while not candidate.is_dir():
        if candidate.parent == candidate:
            return Path.cwd()
        candidate = candidate.parent
    return candidate
