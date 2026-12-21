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

"""Session-long mapping from variable names to display names."""

from dataclasses import replace


class DisplayNames:
    """Remember the display name chosen for each variable.

    A display name belongs to the variable, not to a panel: whichever panel shows the
    variable gets the same name. ``PanelSettings.name`` holds the name only when it
    differs from the variable (blank means "use the variable name").
    """

    def __init__(self):
        self._names = {}

    def get(self, variable: str) -> str:
        """The name to show in an edit box: the chosen name, else the variable."""
        return self._names.get(variable, variable)

    def stored(self, variable: str) -> str:
        """The value for ``PanelSettings.name`` (blank when there is no custom name)."""
        return self._names.get(variable, "")

    def set(self, variable: str, text: str) -> None:
        text = text.strip()
        if text and text != variable:
            self._names[variable] = text
        else:
            self._names.pop(variable, None)

    def apply(self, panels, variable: str | None = None):
        """Return ``panels`` with each panel's name taken from the mapping.

        Only panels showing ``variable`` change when it is given.
        """
        return [
            (
                replace(
                    panel,
                    settings=replace(
                        panel.settings, name=self.stored(panel.selection.variable)
                    ),
                )
                if variable is None or panel.selection.variable == variable
                else panel
            )
            for panel in panels
        ]
