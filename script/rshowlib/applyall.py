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

"""What "Apply changes to all panels" and "Copy to all" carry between panels."""

from dataclasses import replace

from .models import PanelSettings


def _is_line(settings: PanelSettings, one_dimensional: bool) -> bool:
    return one_dimensional or settings.as_lineout


def shareable_limits(
    source: PanelSettings, target: PanelSettings, one_dimensional: bool = False
) -> tuple[str, ...]:
    """Limit fields of ``source`` that mean the same thing on ``target``.

    Spatial limits only carry over between panels showing the same coordinates: x
    limits between two images or two lines along the same axis, y limits between
    two images (a line's y limits are values of its own variable). Color ranges
    belong to a variable and are never shared.
    """
    source_line = _is_line(source, one_dimensional)
    target_line = _is_line(target, one_dimensional)
    if source_line != target_line:
        return ()
    if source_line:
        same_axis = one_dimensional or (
            source.lineout.direction is target.lineout.direction
        )
        return ("x_min", "x_max") if same_axis else ()
    return ("x_min", "x_max", "y_min", "y_max")


_PLAIN_FIELDS = (
    "colormap",
    "logarithmic",
    "show_block_outlines",
    "equal_aspect",
    "as_lineout",
    "show_colorbar",
    "show_axis_labels",
    "show_tick_labels",
    "show_ticks",
)


def propagate_changes(
    old: PanelSettings,
    new: PanelSettings,
    target: PanelSettings,
    one_dimensional: bool = False,
) -> PanelSettings:
    """Return ``target`` with exactly what changed from ``old`` to ``new`` applied.

    Used by "Apply changes to all panels": only the individual settings the user
    just changed are carried over, so everything else on the other panels (their
    other reflection flags, lineout mode, axis ranges, ...) stays as it was and
    unchecking the box leaves the panels as independent as they were. Hidden state,
    labels and names are never carried, nor are color ranges (see
    :func:`shareable_limits` for the spatial limits).
    """
    updates = {
        name: getattr(new, name)
        for name in _PLAIN_FIELDS
        if getattr(old, name) != getattr(new, name)
    }
    flags = {
        name: getattr(new.reflection, name)
        for name in ("x_min", "x_max", "y_min", "y_max")
        if getattr(old.reflection, name) != getattr(new.reflection, name)
    }
    if flags:
        updates["reflection"] = replace(target.reflection, **flags)
    if old.lineout.direction is not new.lineout.direction:
        updates["lineout"] = new.lineout
    elif (
        old.lineout.position != new.lineout.position
        and target.lineout.direction is new.lineout.direction
    ):
        updates["lineout"] = replace(target.lineout, position=new.lineout.position)
    result = replace(target, **updates)
    shared = shareable_limits(new, result, one_dimensional)
    limits = {
        name: getattr(new.limits, name)
        for name in shared
        if getattr(old.limits, name) != getattr(new.limits, name)
    }
    if limits:
        result = replace(result, limits=replace(result.limits, **limits))
    return result


def copy_settings(
    source: PanelSettings, target: PanelSettings, one_dimensional: bool = False
) -> PanelSettings:
    """Return ``target`` with the look of ``source`` ("Copy to all").

    Its variable's own settings stay: hidden state, labels, name, color range, and
    limits that mean something else on ``source``.
    """
    updates = {name: getattr(source, name) for name in _PLAIN_FIELDS}
    result = replace(
        target, lineout=source.lineout, reflection=source.reflection, **updates
    )
    shared = shareable_limits(source, result, one_dimensional)
    limits = {name: getattr(source.limits, name) for name in shared}
    return replace(result, limits=replace(result.limits, **limits))
