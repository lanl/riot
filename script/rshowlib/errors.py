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

"""Typed errors raised by the reusable rshow implementation."""


class RshowError(Exception):
    """Base class for errors suitable for presentation by a frontend."""


class PhdfDependencyError(RshowError):
    pass


class DumpOpenError(RshowError):
    pass


class NoPlottableVariablesError(RshowError):
    pass


class UnknownVariableError(RshowError):
    pass


class InvalidSelectionError(RshowError):
    pass


class InvalidRangeError(RshowError):
    pass


class InvalidStyleError(RshowError):
    pass


class RenderError(RshowError):
    pass


class ExportDependencyError(RshowError):
    pass


class ExportCancelled(RshowError):
    pass


def brief(text: object, limit: int = 600) -> str:
    """Shorten ``text`` for display in a status line or dialog.

    Messages can embed long lists (every candidate file that was tried, for
    example). Rendered verbatim, such a line makes a label request an enormous
    width, which can stretch the window off the screen.
    """
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: max(limit - 1, 1)].rstrip() + "…"
