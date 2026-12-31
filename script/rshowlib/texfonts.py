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

"""TeX-style text rendering for publication-quality figures.

Three modes are offered:

``standard``
    Matplotlib's default text (the appearance's own fonts).
``computer_modern``
    Computer Modern text and math from the fonts bundled with Matplotlib. It looks
    like TeX output but needs no TeX installation, so it is as fast as ``standard``.
``latex``
    Real LaTeX typesetting (``text.usetex``). It needs ``latex`` and ``dvipng`` on
    the ``PATH`` and is much slower, because every distinct string is typeset by TeX.

Matplotlib evaluates its text settings when text is drawn, so the mode is applied
to the process-wide ``rcParams`` with :func:`apply_text_rendering` (the same effect
as a ``matplotlibrc`` entry) and is reverted by selecting ``standard``.
"""

from __future__ import annotations

import shutil
import re
from dataclasses import replace
from typing import Any

STANDARD = "standard"
COMPUTER_MODERN = "computer_modern"
LATEX = "latex"
TEXT_RENDERING_MODES = (
    (STANDARD, "Standard"),
    (COMPUTER_MODERN, "Computer Modern (TeX-style)"),
    (LATEX, "LaTeX (requires TeX, slower)"),
)
DEFAULT_TEXT_RENDERING = STANDARD

_RC_BY_MODE = {
    COMPUTER_MODERN: {
        "text.usetex": False,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True,
    },
    LATEX: {
        "text.usetex": True,
        "font.family": "serif",
        "axes.unicode_minus": False,
        "text.latex.preamble": r"\usepackage{amsmath}",
    },
}
_FONT_FAMILY = {COMPUTER_MODERN: ("cmr10",), LATEX: ("serif",)}
_MANAGED_KEYS = tuple(sorted({key for rc in _RC_BY_MODE.values() for key in rc}))
_saved_rc: dict[str, Any] | None = None
_latex_status: tuple[bool, str] | None = None


def normalize_text_rendering(mode: str) -> str:
    return mode if mode in dict(TEXT_RENDERING_MODES) else DEFAULT_TEXT_RENDERING


def check_latex(refresh: bool = False) -> tuple[bool, str]:
    """Return ``(usable, reason)`` for ``text.usetex`` rendering.

    The executables are looked up first; if they exist, a small figure is typeset
    once so a missing LaTeX package is reported here instead of during a render.
    """
    global _latex_status
    if _latex_status is not None and not refresh:
        return _latex_status
    missing = [name for name in ("latex", "dvipng") if shutil.which(name) is None]
    if missing:
        _latex_status = (False, "{} not found on the PATH".format(", ".join(missing)))
        return _latex_status
    try:
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        with mpl.rc_context(_RC_BY_MODE[LATEX]):
            figure = Figure(figsize=(1, 1))
            FigureCanvasAgg(figure)
            figure.text(0.5, 0.5, r"$x^2$ rshow")
            figure.canvas.draw()
        _latex_status = (True, "")
    except Exception as exc:  # TeX failures surface as a variety of exceptions
        _latex_status = (False, "LaTeX could not typeset a test string: {}".format(exc))
    return _latex_status


def available_text_rendering() -> tuple[tuple[str, str], ...]:
    """The modes usable here; LaTeX is listed only when TeX is installed."""
    usable = shutil.which("latex") is not None and shutil.which("dvipng") is not None
    return tuple(
        (key, label) for key, label in TEXT_RENDERING_MODES if key != LATEX or usable
    )


def apply_text_rendering(mode: str) -> None:
    """Set the process-wide Matplotlib text settings for ``mode``."""
    import matplotlib as mpl

    global _saved_rc
    mode = normalize_text_rendering(mode)
    if _saved_rc is None:
        _saved_rc = {key: mpl.rcParams[key] for key in _MANAGED_KEYS}
    mpl.rcParams.update(_saved_rc)
    if mode in _RC_BY_MODE:
        mpl.rcParams.update(_RC_BY_MODE[mode])


def activate_text_rendering(mode: str) -> tuple[str, str]:
    """Apply ``mode``, falling back to Computer Modern if LaTeX is unusable.

    Returns ``(effective_mode, warning)``; ``warning`` is empty unless a fallback
    happened.
    """
    mode = normalize_text_rendering(mode)
    warning = ""
    if mode == LATEX:
        usable, reason = check_latex()
        if not usable:
            warning = "LaTeX text rendering is unavailable ({}); using Computer Modern.".format(
                reason
            )
            mode = COMPUTER_MODERN
    apply_text_rendering(mode)
    return mode, warning


def tex_escape(text: str) -> str:
    """Escape LaTeX special characters in plain text such as variable names."""
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
        "^": r"\^{}",
        "~": r"\~{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def typeset_text(text: str) -> str:
    """Return ``text`` safe for the current ``text.usetex`` setting."""
    import matplotlib as mpl

    return tex_escape(text) if mpl.rcParams["text.usetex"] else text


_SCRIPT = r"(?:[_^](?:\{[^{}]*\}|[A-Za-z0-9]))"
_MATH_TOKEN = re.compile(
    r"\\[A-Za-z]+" + _SCRIPT + r"*"  # \alpha, \alpha_0, \rho^{2}_i
    r"|(?<![\w\\])[A-Za-z0-9]+" + _SCRIPT + r"+"  # T_e, x^2
)


def custom_text(text: str) -> str:
    """Typeset a user-written name, understanding LaTeX-style math.

    Text between ``$...$`` is math, exactly as in Matplotlib. Outside ``$`` signs,
    bare LaTeX commands and sub/superscripts are recognised automatically, so
    ``\\alpha_0`` shows a Greek alpha with a subscript 0 and ``T_e [K]`` a
    subscripted ``T``; the rest stays ordinary text. Works with and without TeX.
    """
    parts = text.split("$")
    if len(parts) % 2 == 0:  # unbalanced ``$``: leave it for Matplotlib to report
        return text
    wrap = lambda match: "$" + match.group(0) + "$"  # noqa: E731
    # Even-numbered pieces are outside any ``$...$`` math and get the automatic
    # treatment; the math pieces are never altered.
    return "$".join(
        _MATH_TOKEN.sub(wrap, piece) if index % 2 == 0 else piece
        for index, piece in enumerate(parts)
    )


def style_appearance(appearance: Any, mode: str) -> Any:
    """Return ``appearance`` with fonts and number formats for a TeX-style mode."""
    mode = normalize_text_rendering(mode)
    if mode == STANDARD:
        return appearance
    return replace(
        appearance,
        # Computer Modern Roman has no bold weight in Matplotlib's bundled fonts.
        typography=replace(
            appearance.typography,
            font_family=_FONT_FAMILY[mode],
            title_weight="normal",
            axis_label_weight="normal",
        ),
        numbers=replace(appearance.numbers, use_math_text=True),
    )
