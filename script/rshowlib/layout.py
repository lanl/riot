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

"""Fitting panels and their text into a figure.

:class:`FigureLayout` chooses the borders around the panels (honoring adjustments made
with the toolbar's *Configure subplots*), keeps them steady from frame to frame, and
shrinks text that would overlap another panel. Measuring text is slow, so the results
are remembered by everything that determines them.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import re
import warnings
from weakref import WeakKeyDictionary

import matplotlib as mpl
from matplotlib.ticker import NullFormatter
import numpy as np

BORDERS = ("left", "right", "bottom", "top", "wspace", "hspace")
TEXT_SHRINK = 0.9
TEXT_MIN_SCALE = 0.6
TEXT_FIT_ROUNDS = 4
# Fraction of an axis from its end within which half a tick label may stick out.
END_REACH = 0.04
# Distinct frames whose layout is remembered; a long session stays bounded.
_MEMORY_LIMIT = 512


class _FigureTitle:
    """Stands in for the figure's suptitle when checking text for overlaps."""

    def __init__(self, text):
        self.text = text


@dataclass
class _FigureState:
    """What is remembered about one figure (forgotten together with it)."""

    borders: dict = field(default_factory=dict)  # structure -> automatic borders
    signatures: dict = field(default_factory=dict)  # structure -> frames laid out
    fitted: dict = field(default_factory=dict)  # frame -> (factors, any label hidden)
    held_scales: dict = field(default_factory=dict)  # structure -> smallest factors
    applied: tuple | None = None  # (kind, borders left on the figure, automatic ones)
    shrunk: tuple = ()  # tags of text drawn smaller than its style asks
    hidden: list = field(default_factory=list)  # clashing labels left out


@dataclass
class Drawn:
    """The parts of a rendered figure whose text and position are laid out."""

    axes: tuple
    colorbars: tuple
    title: object  # the figure title artist, or None
    context: object  # RenderContext
    kind: str  # plot kind that manual borders belong to
    margins: dict  # borders to start fitting from
    data_artists: tuple = ()  # skipped while measuring: they do not affect the layout
    title_size: float = 0.0  # of the figure title once it fits the figure's width


# -- reading the text of a figure ----------------------------------------------------


def drawn_tick_labels(axis):
    """Tick labels Matplotlib will actually draw.

    ``get_ticklabels`` also returns labels of ticks outside the view interval (for
    example the wide ``10^n`` labels a logarithmic colorbar keeps around for ticks it
    does not draw). Those never appear, so they must not take part in overlap tests or
    they force every panel's tick text to shrink.
    """
    try:
        ticks = axis._update_ticks()
    except Exception:
        return [
            text for minor in (False, True) for text in axis.get_ticklabels(minor=minor)
        ]
    return [label for tick in ticks for label in (tick.label1, tick.label2)]


def owner_texts(owner):
    """``{category: [Text, ...]}`` of the visible text of one axes (or title)."""
    groups = {"title": [], "label": [], "tick": []}

    def keep(category, texts):
        groups[category].extend(
            text for text in texts if text.get_visible() and text.get_text()
        )

    if isinstance(owner, _FigureTitle):
        keep("title", [owner.text])
        return groups
    keep("title", [owner.title])
    for axis in (owner.xaxis, owner.yaxis):
        keep("label", [axis.label])
        keep("tick", [*drawn_tick_labels(axis), axis.get_offset_text()])
    return groups


_DIGITS = re.compile(r"[0-9]")


def _tick_shapes(axis):
    """What the size and reach of an axis' tick labels depend on, without drawing.

    Digits are equally wide, so labels differing only in digits take the same room; the
    labels in between matter no more than their number. Whether a label sits at an end
    of the axis decides if it sticks out there. Most frames of a series then share one
    layout.
    """
    parts = []
    low, high = sorted(axis.get_view_interval())
    margin = 1.0e-9 * (high - low)
    to_scale = axis.get_transform().transform
    start, end = to_scale(np.array([low, high], dtype=float))
    for locator, formatter in (
        (axis.get_major_locator(), axis.get_major_formatter()),
        (axis.get_minor_locator(), axis.get_minor_formatter()),
    ):
        if isinstance(formatter, NullFormatter):
            parts.append(None)
            continue
        places = np.asarray(locator(), dtype=float)
        shown = (places >= low - margin) & (places <= high + margin)
        labels = formatter.format_ticks(places)
        reach = (to_scale(places[shown]) - start) / (end - start)
        parts.append(
            (
                frozenset(_DIGITS.sub("0", labels[i]) for i in np.flatnonzero(shown)),
                _DIGITS.sub("0", formatter.get_offset()),
                bool((reach < END_REACH).any()),
                bool((reach > 1.0 - END_REACH).any()),
            )
        )
    return tuple(parts)


def layout_signature(figure, axes, colorbars, context):
    """Hashable summary of everything that determines the layout of a frame.

    Layout depends on text extents, so the signature holds the strings that will be
    drawn, the fonts (via ``context``), the canvas geometry, and the view wherever the
    axes box or the text positions depend on it. Returns ``None`` if it cannot be
    computed, which simply disables reuse.
    """
    try:
        parts = [
            figure.dpi,
            mpl.rcParams["text.usetex"],
            mpl.rcParams["mathtext.fontset"],
            tuple(figure.get_size_inches()),
            context,
        ]
        for axis in (*axes, *(colorbar.ax for colorbar in colorbars)):
            aspect = axis.get_aspect()
            view = None
            scales = [axis.xaxis, axis.yaxis]
            if getattr(axis, "name", None) == "3d":
                view = (axis.elev, axis.azim, getattr(axis, "roll", 0.0))
                view += (*axis.get_xlim(), *axis.get_ylim(), *axis.get_zlim())
                scales.append(axis.zaxis)
            elif aspect != "auto":
                view = (*axis.get_xlim(), *axis.get_ylim())
            decor = getattr(axis, "_rshow_decor", None)
            parts.append(
                (
                    axis.get_xlabel(),
                    axis.get_ylabel(),
                    # A header's length is enough: titles do not move the axes.
                    len(axis.get_title()),
                    aspect,
                    view,
                    decor
                    and (
                        decor.show_axis_labels,
                        decor.show_tick_labels,
                        decor.show_ticks,
                    ),
                    tuple(_tick_shapes(scale) for scale in scales),
                )
            )
        hash(tuple(parts))
        return tuple(parts)
    except Exception:
        return None


def border_values(figure) -> dict:
    parameters = figure.subplotpars
    return {name: round(float(getattr(parameters, name)), 6) for name in BORDERS}


def _is_bare(drawn) -> bool:
    """True when no panel draws a colorbar, label, tick, tick label or header."""
    if drawn.colorbars:
        return False
    for axis in drawn.axes:
        decor = getattr(axis, "_rshow_decor", None)
        if (
            decor is None
            or decor.show_axis_labels
            or decor.show_tick_labels
            or decor.show_ticks
            or axis.get_title()
            or axis.get_legend() is not None
        ):
            return False
    return True


def _grid_geometry(axes):
    try:
        return tuple(axes[0].get_subplotspec().get_gridspec().get_geometry())
    except Exception:
        return None


@contextmanager
def _without_data(artists):
    """Hide the plotted data while measuring; resampling it would be wasted work."""
    visible = [artist for artist in artists if artist.get_visible()]
    for artist in visible:
        artist.set_visible(False)
    try:
        yield
    finally:
        for artist in visible:
            artist.set_visible(True)


def _layout_pass(figure):
    """Update artist geometry for measuring, without drawing a single pixel."""
    figure.draw_without_rendering()
    return figure.canvas.get_renderer()


def _fit_inset_colorbars(figure, colorbars):
    """Pull the right border in until every colorbar fits on the canvas."""
    for _ in range(4 if colorbars else 0):
        renderer = _layout_pass(figure)
        target = figure.bbox.x1 - max(6.0, 0.01 * figure.bbox.width)
        overflow = max(
            colorbar.ax.get_tightbbox(renderer).x1 - target for colorbar in colorbars
        )
        if overflow <= 0.5:
            break
        parameters = figure.subplotpars
        right = parameters.right - overflow / figure.bbox.width
        if right <= parameters.left + 0.05:
            break
        figure.subplots_adjust(right=right)


class FigureLayout:
    """Lays out figures, remembering each one's borders and text sizes."""

    def __init__(self):
        self._figures: WeakKeyDictionary = WeakKeyDictionary()
        self._manual: dict = {}  # plot kind -> the user's change to the borders
        self._hold = False

    def _state(self, figure) -> _FigureState:
        return self._figures.setdefault(figure, _FigureState())

    # -- borders -------------------------------------------------------------------

    @property
    def manual(self) -> dict:
        return {kind: dict(change) for kind, change in self._manual.items()}

    @manual.setter
    def manual(self, layouts) -> None:
        self._manual = {
            str(kind): {name: float(change[name]) for name in BORDERS}
            for kind, change in dict(layouts or {}).items()
        }

    def forget_manual(self) -> None:
        self._manual.clear()
        self.reset()
        for state in self._figures.values():
            state.applied = None

    def reset(self, figure=None) -> None:
        """Forget the borders and text sizes kept steady across frames."""
        states = self._figures.values() if figure is None else [self._state(figure)]
        for state in states:
            state.borders.clear()
            state.signatures.clear()
            state.held_scales.clear()

    def hold_text(self, enabled: bool) -> None:
        self._hold = bool(enabled)
        for state in self._figures.values():
            state.held_scales.clear()

    def detect_manual(self, figure) -> None:
        """Adopt borders the user changed through the toolbar's Configure subplots.

        The previous render recorded the borders it left on the figure; if they differ
        now, someone moved a slider.
        """
        applied = self._state(figure).applied
        if applied is None:
            return
        kind, left_on_figure, automatic = applied
        current = border_values(figure)
        if current != left_on_figure:
            self._manual[kind] = {
                name: round(current[name] - automatic[name], 6) for name in BORDERS
            }

    def _adjusted(self, automatic: dict, kind: str) -> dict:
        """The automatic borders moved by the user's adjustment (kept valid)."""
        change = self._manual.get(kind)
        if not change:
            return automatic
        result = {name: automatic[name] + change[name] for name in BORDERS}
        for name in ("left", "right", "bottom", "top"):
            result[name] = min(max(result[name], 0.0), 1.0)
        for name in ("wspace", "hspace"):
            result[name] = max(result[name], 0.0)
        for low, high in (("left", "right"), ("bottom", "top")):
            if result[high] <= result[low] + 0.05:
                result[low], result[high] = automatic[low], automatic[high]
        return result

    def figure_replaced(self, figure) -> None:
        """The figure's artists were rebuilt: nothing of the old text needs restoring."""
        state = self._state(figure)
        state.shrunk, state.hidden = (), []

    def apply(self, figure, drawn: Drawn) -> None:
        """Set the borders of ``figure`` and fit its text."""
        state = self._state(figure)
        axes, colorbars, title = drawn.axes, drawn.colorbars, drawn.title
        renderer = figure.canvas.get_renderer()
        if title is not None:
            title.set_fontsize(drawn.context.title_size)
            for _ in range(5):
                width = title.get_window_extent(renderer).width
                if width <= 0.96 * figure.bbox.width:
                    break
                title.set_fontsize(title.get_fontsize() * 0.9)
            drawn.title_size = title.get_fontsize()
        self._restore_text(state, drawn)
        is_3d = any(getattr(axis, "name", None) == "3d" for axis in axes)
        structure = (
            is_3d,
            tuple((axis.get_xlabel(), axis.get_ylabel()) for axis in axes),
            len(colorbars),
            tuple(round(value, 3) for value in figure.get_size_inches()),
            _grid_geometry(axes),
            title is not None,
        )
        signature = layout_signature(figure, axes, colorbars, drawn.context)
        seen = state.signatures.setdefault(structure, set())
        bare = not is_3d and _is_bare(drawn)
        figure._rshow_bare = bare
        with _without_data(drawn.data_artists):
            if signature is None or signature not in seen:
                automatic = self._automatic_borders(figure, drawn, is_3d, bare)
                state.borders[structure] = _steadied(
                    automatic, state.borders.get(structure)
                )
                if len(seen) >= _MEMORY_LIMIT:
                    seen.clear()
                if signature is not None:
                    seen.add(signature)
            # Otherwise everything that determines the layout matches a frame laid out
            # earlier, so measuring again would reproduce the remembered borders.
            automatic = state.borders[structure]
            figure.subplots_adjust(**self._adjusted(automatic, drawn.kind))
            self._fit_text(figure, drawn, state, structure, signature)
        state.applied = (drawn.kind, border_values(figure), automatic)

    @staticmethod
    def _automatic_borders(figure, drawn, is_3d, bare) -> dict:
        figure.subplots_adjust(**drawn.margins)
        if not is_3d:
            # Without any labels, ticks, colorbars or headers there is nothing to leave
            # room for: the plots go edge to edge.
            edge = 0.0 if bare else 0.02
            top = 1.0 - edge
            if drawn.title is not None:
                top = drawn.context.appearance.layout.title_y - 0.03
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                figure.tight_layout(
                    rect=(edge, edge, 1.0 - edge, top),
                    pad=0.0 if bare else 0.6,
                    h_pad=0.3 if bare else None,
                    w_pad=0.3 if bare else None,
                )
            _fit_inset_colorbars(figure, drawn.colorbars)
        return border_values(figure)

    # -- keeping text from different panels from overlapping -------------------------

    @staticmethod
    def _owners(drawn):
        """Everything that owns text, each with the panel its text belongs to."""
        owners = [*drawn.axes, *(colorbar.ax for colorbar in drawn.colorbars)]
        panels = list(range(len(drawn.axes)))
        for index, colorbar in enumerate(drawn.colorbars, start=len(panels)):
            # A colorbar's text may sit beside its own panel's plot, but never over
            # another panel's.
            parents = (
                i for i, axis in enumerate(drawn.axes) if colorbar.ax in axis.child_axes
            )
            panels.append(next(parents, index))
        if drawn.title is not None:
            owners.append(_FigureTitle(drawn.title))
            panels.append(len(panels))
        return owners, panels

    @staticmethod
    def _base_size(drawn, index, category):
        """Font size the style gives this text, before any shrinking."""
        context = drawn.context
        if index < len(drawn.axes):
            return {
                "title": context.title_size,
                "label": context.axis_label_size,
                "tick": context.tick_label_size,
            }[category]
        if index < len(drawn.axes) + len(drawn.colorbars):
            if category == "tick":
                return context.colorbar_tick_size
            return context.colorbar_label_size
        return drawn.title_size

    def _scale_text(self, drawn, owners, scales) -> None:
        for (index, category), factor in scales.items():
            owner = owners[index]
            size = max(self._base_size(drawn, index, category) * factor, 1.0)
            if isinstance(owner, _FigureTitle):
                owner.text.set_fontsize(size)
            elif category == "title":
                owner.title.set_fontsize(size)
            elif category == "label":
                owner.xaxis.label.set_fontsize(size)
                owner.yaxis.label.set_fontsize(size)
            else:
                owner.tick_params(axis="both", which="both", labelsize=size)
                owner.xaxis.get_offset_text().set_fontsize(size)
                owner.yaxis.get_offset_text().set_fontsize(size)

    def _restore_text(self, state, drawn) -> None:
        """Undo the previous frame's shrinking and hiding of text."""
        for text in state.hidden:
            text.set_visible(True)
        state.hidden = []
        if state.shrunk:
            owners, _panels = self._owners(drawn)
            self._scale_text(drawn, owners, dict.fromkeys(state.shrunk, 1.0))
            state.shrunk = ()

    def _fit_text(self, figure, drawn, state, structure, signature) -> None:
        """Shrink text until no text of one panel overlaps text of another.

        Panels keep their size; only fonts shrink. The factors found for a frame are
        remembered so that frames with the same text are not measured again.
        """
        owners, panels = self._owners(drawn)
        if len(owners) < 2:
            return
        key = signature and (
            signature,
            tuple(
                tuple(round(value, 5) for value in axis.get_position().bounds)
                for axis in drawn.axes
            ),
        )
        try:
            scales, hiding = (
                state.fitted.get(key, (None, True)) if key else (None, True)
            )
            if hiding:
                fitter = _TextFitter(self, figure, drawn, owners, panels, scales)
                scales = fitter.solve() if scales is None else scales
                fitter.hide_remaining()
                state.hidden = fitter.hidden
                if key:
                    if len(state.fitted) >= _MEMORY_LIMIT:
                        state.fitted.clear()
                    state.fitted[key] = scales, bool(fitter.hidden)
            else:
                self._scale_text(drawn, owners, scales)
            state.shrunk = tuple(scales)
            if self._hold:
                # Keep type sizes steady across frames: a layout only ever gets smaller
                # text than an earlier frame needed, never larger again.
                held = state.held_scales.setdefault(structure, {})
                for tag, factor in scales.items():
                    held[tag] = min(held.get(tag, 1.0), factor)
                extra = {
                    tag: factor
                    for tag, factor in held.items()
                    if factor < scales.get(tag, 1.0)
                }
                self._scale_text(drawn, owners, extra)
                state.shrunk = tuple({*scales, *extra})
        except Exception:
            pass  # fitting is a refinement; never let it fail a render


def _steadied(borders: dict, remembered) -> dict:
    """Keep the smallest panel area (and widest spacing) seen so far.

    Frames of one series must not make the panels jump.
    """
    if remembered is None:
        return borders
    merged = {
        name: (min if name in ("right", "top") else max)(
            borders[name], remembered[name]
        )
        for name in BORDERS
    }
    if merged["right"] > merged["left"] and merged["top"] > merged["bottom"]:
        return merged
    return borders


class _TextFitter:
    """Finds how much the text of one frame must shrink to clear other panels."""

    def __init__(self, layout, figure, drawn, owners, panels, scales=None):
        self._layout = layout
        self._figure = figure
        self._drawn = drawn
        self._owners = owners
        self._panels = panels
        self._scales: dict = dict(scales or {})
        self.hidden: list = []
        self._measured = self._apply()

    def _panel_of(self, tag):
        index = tag[0]
        return self._panels[index] if index < len(self._panels) else index

    def _measure(self):
        """Window extents ``(x0, y0, x1, y1)`` of every visible text and plot area."""
        renderer = _layout_pass(self._figure)
        boxes, tags, texts = [], [], []

        def add(box, tag, text=None):
            boxes.append(box)
            tags.append(tag)
            texts.append(text)

        for index, owner in enumerate(self._owners):
            for category, found in owner_texts(owner).items():
                for text in found:
                    extent = text.get_window_extent(renderer)
                    if extent.width > 0 and extent.height > 0:
                        add(extent.extents, (index, category), text)
            if not isinstance(owner, _FigureTitle):
                # The plot area itself is an obstacle for other panels' text.
                add(owner.get_window_extent(renderer).extents, (index, "area"))
        # Text must also stay on the canvas: the four strips outside the figure act as
        # obstacles belonging to no panel.
        width, height = self._figure.bbox.width, self._figure.bbox.height
        huge = 1.0e6
        for offset, strip in enumerate(
            (
                (-huge, -huge, 0.0, huge),
                (width, -huge, huge, huge),
                (-huge, -huge, huge, 0.0),
                (-huge, height, huge, huge),
            )
        ):
            add(strip, (len(self._owners) + offset, "area"))
        return np.asarray(boxes, dtype=float), tags, texts

    def _clashes(self, boxes, tags):
        """Index pairs where text overlaps text or a plot area of another panel."""
        low = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
        high = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
        clash = np.triu((high - low > 1.0).all(axis=-1), k=1)
        return [
            (int(first), int(second))
            for first, second in zip(*np.nonzero(clash))
            if self._panel_of(tags[first]) != self._panel_of(tags[second])
            and not (tags[first][1] == "area" and tags[second][1] == "area")
        ]

    def _shrink_clashing(self, boxes, tags) -> bool:
        """Shrink every clashing text one step; False when nothing can shrink."""
        clashing = set()
        for first, second in self._clashes(boxes, tags):
            pair = (tags[first], tags[second])
            # An end tick label poking past the canvas is dropped later rather than
            # shrinking every tick label in the figure to make it fit.
            off_canvas = any(tag[0] >= len(self._owners) for tag in pair)
            if not (off_canvas and any(tag[1] == "tick" for tag in pair)):
                clashing.update(tag for tag in pair if tag[1] != "area")
        changed = False
        for tag in clashing:
            current = self._scales.get(tag, 1.0)
            if current > TEXT_MIN_SCALE:
                self._scales[tag] = max(current * TEXT_SHRINK, TEXT_MIN_SCALE)
                changed = True
        return changed

    def _apply(self):
        self._layout._scale_text(self._drawn, self._owners, self._scales)
        return self._measure()

    def solve(self) -> dict:
        boxes, tags, _texts = self._measured
        # Predict the shrink analytically (boxes scale about their centers), which
        # avoids laying the figure out again for every candidate font size...
        centers = np.tile((boxes[:, :2] + boxes[:, 2:]) / 2.0, 2)
        predicted = boxes
        for _ in range(60):
            if not self._shrink_clashing(predicted, tags):
                break
            factors = np.array([self._scales.get(tag, 1.0) for tag in tags])[:, None]
            predicted = centers + (boxes - centers) * factors
        if self._scales:
            # ...then confirm with real measurements and tighten if anchors made the
            # prediction optimistic.
            self._measured = self._apply()
            for _ in range(TEXT_FIT_ROUNDS):
                if not self._shrink_clashing(*self._measured[:2]):
                    break
                self._measured = self._apply()
            if self._harmonize():
                # Smaller text only ever shrinks inside its old box, so evening the
                # sizes out cannot cause a new clash.
                self._measured = self._apply()
        return self._scales

    def _harmonize(self) -> bool:
        """Give every panel the smallest factor any panel needed, per kind of text."""
        changed = False
        content = [
            None if isinstance(owner, _FigureTitle) else owner_texts(owner)
            for owner in self._owners
        ]
        for category in ("title", "label", "tick"):
            having = [i for i, texts in enumerate(content) if texts and texts[category]]
            smallest = min(
                (self._scales.get((i, category), 1.0) for i in having), default=1.0
            )
            for i in having:
                if self._scales.get((i, category), 1.0) != smallest:
                    self._scales[(i, category)] = smallest
                    changed = True
        return changed

    def hide_remaining(self) -> None:
        """Last resort once fonts are at their minimum: drop clashing tick/axis labels.

        Titles are kept (they are already the smallest text and identify the panel).
        """
        boxes, tags, texts = self._measured
        for pair in self._clashes(boxes, tags):
            for index in pair:
                text = texts[index]
                if text is not None and tags[index][1] in ("tick", "label"):
                    text.set_visible(False)
                    self.hidden.append(text)
