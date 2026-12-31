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

"""Bounded number formatting for tick labels."""

import re

from matplotlib.ticker import ScalarFormatter

# No tick label ever needs more digits than this after the decimal point; more only
# appear when a range is so narrow that Matplotlib's digit detection sees round-off.
MAX_DECIMALS = 6
MAX_SIGNIFICANT = 8

_FIXED = re.compile(r"%1\.(\d+)f")


class BoundedScalarFormatter(ScalarFormatter):
    """``ScalarFormatter`` whose labels never carry runaway digit counts."""

    def _set_format(self):
        super()._set_format()
        # ``_format`` since Matplotlib 3.11 (``format`` before; now deprecated).
        name = "_format" if hasattr(self, "_format") else "format"
        current = getattr(self, name)
        fixed = _FIXED.search(current)
        if fixed and int(fixed.group(1)) > MAX_DECIMALS:
            setattr(self, name, _FIXED.sub(f"%1.{MAX_DECIMALS}f", current))

    def format_data_short(self, value):
        return f"{float(value):.{MAX_SIGNIFICANT}g}"

    def pprint_val(self, x, d):
        text = super().pprint_val(x, d)
        # Last resort for any remaining label (for example one routed through the
        # general ``%g``-style paths): shorten it to a sane number of digits.
        digits = len(re.sub(r"[^0-9]", "", text.split("e")[0].split("×")[0]))
        if digits > MAX_SIGNIFICANT + 3:
            try:
                return f"{float(x):.{MAX_SIGNIFICANT}g}"
            except (TypeError, ValueError):
                return text
        return text


def bounded_formatter_like(formatter):
    """Return a bounded replacement for a plain ``ScalarFormatter`` (else ``None``)."""
    if type(formatter) is not ScalarFormatter:
        return None
    return BoundedScalarFormatter(
        useOffset=formatter.get_useOffset(), useMathText=formatter.get_useMathText()
    )
