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

"""Choosing a front end from the command line and the environment."""

from contextlib import redirect_stderr
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import rshow


class LauncherTests(unittest.TestCase):
    def launch(self, *arguments, missing=(), environment=None, platform="darwin"):
        """Run the launcher; returns ``(exit code, front end, its arguments, stderr)``."""
        started = []

        def load(module):
            name = module.rpartition(".")[2].partition("_")[0]
            if name in missing:
                raise ImportError("No module named " + name)
            return SimpleNamespace(main=lambda rest: started.append((name, rest)) or 0)

        errors = io.StringIO()
        with (
            patch.object(rshow.importlib, "import_module", load),
            patch.object(rshow.sys, "platform", platform),
            patch.dict(os.environ, environment or {}, clear=True),
            redirect_stderr(errors),
        ):
            code = rshow.main(list(arguments))
        name, rest = started[0] if started else (None, None)
        return code, name, rest, errors.getvalue()

    def test_qt_is_preferred_and_either_can_be_chosen(self):
        self.assertEqual(self.launch("a.phdf"), (0, "qt", ["a.phdf"], ""))
        for arguments in (["--gui", "tk"], ["--gui=TK"], ["--tk"]):
            self.assertEqual(self.launch(*arguments, "a")[1:3], ("tk", ["a"]))
        self.assertEqual(self.launch(environment={"RSHOW_GUI": "tk"})[1], "tk")
        # the command line wins over the environment
        self.assertEqual(self.launch("--qt", environment={"RSHOW_GUI": "tk"})[1], "qt")

    def test_a_missing_toolkit_falls_back_to_the_other_with_a_note(self):
        code, name, _rest, errors = self.launch(missing=("qt",))
        self.assertEqual((code, name), (0, "tk"))
        self.assertIn("falling back to tk", errors)
        self.assertEqual(self.launch("--tk", missing=("tk",))[1], "qt")
        code, name, _rest, errors = self.launch(missing=("qt", "tk"))
        self.assertEqual((code, name), (1, None))
        self.assertIn("no usable GUI", errors)

    def test_an_unknown_choice_is_rejected(self):
        self.assertEqual(self.launch("--gui", "gtk")[0], 2)

    def test_a_missing_display_is_explained_instead_of_aborting(self):
        code, name, _rest, errors = self.launch("a.phdf", platform="linux")
        self.assertEqual((code, name), (1, None))
        self.assertIn("ssh -X", errors)
        self.assertEqual(self.launch("--help", platform="linux")[1], "qt")
        for variable in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"):
            shown = self.launch(platform="linux", environment={variable: ":0"})
            self.assertEqual(shown[:2], (0, "qt"))


if __name__ == "__main__":
    unittest.main()
