#!/usr/bin/env python3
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

"""Backward-compatible entry point for the rshow PHDF viewer."""

import importlib
import os
import sys

FRONTENDS = {"qt": "rshowlib.qt_app", "tk": "rshowlib.tk_app"}


def display_available() -> bool:
    """False on a Linux machine without a display (for example over plain ``ssh``)."""
    variables = ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")
    return not sys.platform.startswith("linux") or any(map(os.environ.get, variables))


def main(argv=None) -> int:
    """Run the rshow GUI.

    Select the front end with ``--gui qt|tk|auto`` (or ``--qt`` / ``--tk``), or with the
    ``RSHOW_GUI`` environment variable. ``auto`` (the default) prefers Qt. If the
    requested front end cannot be imported (PySide6 or Tk missing), the other one is
    tried and a note is printed to stderr; an explicit choice falls back the same way.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    choice = os.environ.get("RSHOW_GUI", "auto").lower()
    remaining = []
    it = iter(args)
    for arg in it:
        if arg in ("--qt", "--tk"):
            choice = arg[2:]
        elif arg == "--gui":
            choice = next(it, "auto").lower()
        elif arg.startswith("--gui="):
            choice = arg.split("=", 1)[1].lower()
        else:
            remaining.append(arg)
    if choice not in ("auto", *FRONTENDS):
        print(
            "rshow: unknown GUI '{}' (use qt, tk or auto)".format(choice),
            file=sys.stderr,
        )
        return 2
    if not display_available() and not {"-h", "--help"} & set(remaining):
        # Qt would abort the process here without a word about the reason.
        print(
            "rshow: no display is available (over ssh, connect with 'ssh -X')",
            file=sys.stderr,
        )
        return 1
    order = (
        ["qt", "tk"] if choice == "auto" else [choice, "tk" if choice == "qt" else "qt"]
    )
    errors = []
    for name in order:
        try:
            module = importlib.import_module(FRONTENDS[name])
        except ImportError as exc:
            errors.append("{}: {}".format(name, exc))
            continue
        if errors:
            print(
                "rshow: falling back to {} front end ({})".format(
                    name, "; ".join(errors)
                ),
                file=sys.stderr,
            )
        return module.main(remaining)
    print("rshow: no usable GUI front end:\n  " + "\n  ".join(errors), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
