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

"""Persistent rshow preferences shared by every front end.

Preferences are stored as one JSON object in ``~/.rshow/preferences.json`` (the
directory can be moved with the ``RSHOW_HOME`` environment variable). The class
mimics the ``value``/``setValue``/``sync`` subset of ``QSettings`` so widgets can
use either interchangeably.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional


def preferences_directory() -> Path:
    override = os.environ.get("RSHOW_HOME")
    return Path(override).expanduser() if override else Path.home() / ".rshow"


class Preferences:
    FILENAME = "preferences.json"

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = (
            Path(path) if path is not None else preferences_directory() / self.FILENAME
        )
        self._values: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def value(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)

    def setValue(self, key: str, value: Any) -> None:  # noqa: N802 (QSettings API)
        self._values[key] = value

    def sync(self) -> bool:
        """Write the preferences atomically; return False if the write failed."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(
                dir=str(self.path.parent), prefix=".preferences-", suffix=".tmp"
            )
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    json.dump(self._values, stream, indent=2, sort_keys=True)
                os.replace(temporary, self.path)
            except BaseException:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
                raise
        except OSError:
            return False
        return True
