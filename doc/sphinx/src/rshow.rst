Rshow PHDF plot viewer
======================

``rshow.py`` is an interactive viewer for one-, two-, and three-dimensional
Parthenon PHDF output. It supports multiple plot panels, dump playback,
several open dump series side by side, publication-quality figure output, and MP4 or GIF
movie export. Three-dimensional output can be viewed as a selected planar
slice or as one or more physical slices in an interactive three-dimensional
scene.

Requirements
------------

The viewer requires Python, NumPy, Matplotlib, h5py, and the Parthenon ``phdf``
reader. The reader must be importable as either ``phdf`` or
``parthenon_tools.phdf``. In addition, one GUI toolkit is needed:

* **Qt front end** (preferred): PySide6, installed with
  ``python -m pip install PySide6``.
* **Tk front end**: Python built with Tkinter support.

MP4 export additionally requires ``ffmpeg``. On macOS it can be installed
with::

   brew install ffmpeg

GIF export requires Pillow::

   python -m pip install pillow

Front ends
----------

rshow has two front ends over the same toolkit-independent ``rshowlib`` core:
a Qt front end (``rshowlib.qt_app``) and a Tk front end (``rshowlib.tk_app``).
Both provide the same features, described below, with the same control names,
because everything they do is implemented once (see :ref:`rshow-new-frontend`).
The two front ends also share one preferences file (see
:ref:`rshow-preferences`), so a theme or colormap chosen in one is used by the
other.

By default (``auto``) ``rshow.py`` uses Qt when PySide6 can be imported and
otherwise Tk. Select one explicitly with::

   python path/to/rshow.py --gui qt problem.out0.00000.phdf
   python path/to/rshow.py --gui tk problem.out0.00000.phdf

``--qt`` and ``--tk`` are shorthand for ``--gui qt`` and ``--gui tk``. The
``RSHOW_GUI`` environment variable (``qt``, ``tk``, or ``auto``) sets the
default. If the requested front end cannot be imported because PySide6 or
Tkinter is missing, rshow falls back to the other one and prints a note to
standard error; it exits with an error only when neither is available. The
fallback applies to import failures only. A front end that imports but then
fails at run time is not replaced.

``rshow.py`` runs with the Python interpreter that you use to start it. To use
a different interpreter, run that interpreter on ``rshow.py`` directly. A
common cause of an unexpected Tk fallback is that this interpreter does not
have PySide6.

In a Riot installation (see :doc:`building`) the ``rshow`` command in ``bin``
starts ``rshow.py`` from the installation's ``python`` directory with the
installation's own Python environment, or with ``python3`` from the active
environment if the installation does not have one. To use a different interpreter, set ``RIOT_PYTHON``.
Sourcing ``riot-env.sh`` also puts the installed ``rshowlib``, ``parthenon_tools``,
``riot.py``, and ``singularity_eos`` on ``PYTHONPATH``, so host applications can
import ``rshowlib`` without a copy of the viewer.

Running the viewer
------------------

Start with an empty viewer::

   python path/to/rshow.py

or open a particular dump immediately::

   python path/to/rshow.py path/to/problem.out0.00000.phdf

Pass several dumps to start with several dump series open at once::

   python path/to/rshow.py path/to/runA.out0.00000.phdf path/to/runB.out0.00000.phdf

Both front ends open an empty window when no dump is given; load one with
**Open...** in the **Datasets** section.

Opening a dump also discovers frames from the same Parthenon output series in
the directory. They become available in the **Dump** selector, through **Previous**
and **Next**, and for playback and movie export. Other output streams in the
same directory are excluded.

Basic plotting
--------------

1. Select **Open...** in the **Datasets** section and choose a PHDF file.
2. Choose a field from **Variable**.
3. If the field has non-spatial dimensions, enter one comma-separated integer
   per dimension in **Selector indices**. For example, an indexed vector or
   material field may require a component or material index. Spatial slicing
   of a three-dimensional mesh is controlled separately with **Plane** and the
   physical slice position. The field shape and number of selectable axes are
   displayed next to the entry.
4. Adjust the limits or plotting options, then select **Plot**.

Fields may be centered on cells, faces, edges or nodes. The text next to the entry says
which, and the first index of a face or edge field selects the direction: the face
normal or the edge along x (0), y (1) or z (2). Values are drawn where they are stored,
not averaged to cells: each one fills the space halfway to its neighbors, so a block of
face values starts and ends with a half-width interval, and lines pass through the
faces themselves. A slice or lineout shows the layer of values nearest to its position.
Fields stored at Parthenon's doubled (``Fine``) resolution are drawn at that resolution.
Fields that are not tied to the mesh are not listed.

The viewer detects the mesh dimensionality. A one-dimensional mesh is drawn
as a line plot, a two-dimensional mesh is drawn as a pseudocolor image, and a
three-dimensional mesh is reduced to an ``xy``, ``xz``, or ``yz`` slice.
Selecting a different dump or variable recalculates the ranges automatically.

Three-dimensional slices
-------------------------

For a three-dimensional dump, use **Plane** to select ``xy``, ``xz``, or
``yz``. Move the slider, enter a physical coordinate, or use **- cell** and
**+ cell** to move through the normal direction. **Swap displayed axes**
reverses the horizontal and vertical axes without changing the slice plane.

Only blocks intersected by the selected plane are read. Slices on AMR block boundaries select one side consistently, so
cells are not duplicated. Slice and domain bounds are the cell faces stored in the
dump, so the displayed extent includes the full cells rather than stopping at
their centers, and is exact on cylindrical and other curvilinear meshes too.

Every opened three-dimensional dump starts with its current slice stored in
the slice list. **Add**, **Update**, and **Remove** manage this collection
whether or not three-dimensional rendering is enabled. Changing the plane,
position, or displayed-axis order updates the selected list entry. In normal
two-dimensional slice mode, click any stored slice to make it the active slice
and redraw the plot.

Enable **Render slices in interactive 3-D** to place every stored slice at its
physical position inside one three-dimensional axes. The scene uses simple
two-sided lighting to distinguish differently oriented planes. **Block
outlines** draws antialiased block boundaries with depth ordering, so opaque
slices hide boundaries behind them.

The three-dimensional mouse and toolbar controls are:

* Drag with the left mouse button to rotate.
* Drag with the middle mouse button to pan.
* Drag with the right mouse button, or use the mouse wheel or trackpad, to
  zoom.
* Use the toolbar's rectangle tool to zoom to a screen-space region. Because a
  two-dimensional rectangle has no depth information, rshow preserves the
  depths required to keep the stored slice planes visible.
* Use **Home** to restore the original view; **Back** and **Forward** traverse
  the interaction history.

Each stored slice has an **Opacity** from 0 to 1, applied by **Add** and
**Update**. **Reset 3-D view** restores the default camera for the scene.

Camera orientation and limits are retained while stepping through the same
output series. A genuinely new result resets automatic camera limits.

Two-dimensional lineouts
------------------------

For a two-dimensional dump, enable **Plot 1-D lineout instead of image** in the
**2-D lineout** group to plot a one-dimensional cut through the data for the
selected panel (other panels can stay images, so one figure can mix both), in the
same way a plane is chosen from a three-dimensional dump. **Direction** selects
the axis the line runs along (**Along x** holds ``y`` fixed; **Along y** holds
``x`` fixed). Move the slider, enter a physical coordinate, or use **- cell**
and **+ cell** to position the line. A position on the shared edge of two mesh
blocks selects one side consistently, so cells are not duplicated.

The lineout is drawn with the one-dimensional plot machinery, so log scale,
**Fast AMR rendering**, block outlines, multiple panels, several datasets, still
images, and movie export all work. The plotted position appears in the title.
The panel's **Plot limits** apply to the line (``x min``/``x max`` to the coordinate and
``y min``/``y max`` to the plotted value). Playback keeps the lineout position
and direction while stepping through a series.

Reflection across domain boundaries
-----------------------------------

The **Reflect across domain boundary** group mirrors a two-dimensional plot
across the ``x min``, ``x max``, ``y min``, or ``y max`` boundary of the
domain, for example to show both sides of the ``r = 0`` axis of an ``(r, z)``
cylindrical run. Select more than one boundary to build up a larger picture;
reflecting across one x and one y boundary also fills the diagonal quadrant.
Mirrored copies reuse the original data and meshes, so fast rendering, block
outlines, colorbars and several datasets work as usual, and **Auto ranges** widen the
limits to include the mirrored region. In lineout mode a boundary along the
line direction extends the line across the boundary; a boundary on the held
axis has no effect.

Reflection mirrors scalar values only. Vector components that change sign
across the boundary (such as a radial velocity) are drawn with the original
sign. Reflection is available for two-dimensional dumps.

Open datasets
-------------

Any number of dump series can be open at once. The **Datasets** list, like the
**Panels** list, has one row per open dataset: **Hide** keeps it open but removes
it from the plots, **Link** (on by default) makes it move together with the other
linked datasets, and the row's name selects it. **Open...** adds another dump
series (the first one opened is simply the first dataset) and selects it, and
**Close** closes the selected one; when the first dataset is closed the next one
takes its place. **Reload** reads the selected dataset's current dump again, for
example after a simulation wrote it anew.

Datasets are named by the shortest name that tells them apart. A dump's series
name is used on its own (``triple.out1`` for ``triple.out1.00000.phdf``), and
directory names are added only when two open series would otherwise share a name,
such as ``runA/triple.out1`` and ``runB/triple.out1``.

You can rename a dataset: double-click its name in the list (Qt edits it in
place, Tk asks in a small dialog). The name you give is used everywhere the dataset
is named, in the panel headers, the line-plot legends and the information line.
Clearing the name restores the automatic one, and a name stays with its dataset
when other datasets are closed.

The selected dataset is the one the **Dump** selector shows. **Previous**,
**Next**, **Play** and the dump selector change its dump, and every linked
dataset follows. By default linked datasets are matched by simulation time: each
follows to the dump nearest in time to the one that changed, which tolerates
different output cadences and clamps at a series' last dump. Choose **Match by
output index** in the matching selector to pair dumps by index instead. Unlink a
dataset to decouple it: it keeps its own dump, and while it is the selected
dataset the stepping controls move only it. Linking it again snaps it to the
others.

Every panel is drawn for every shown dataset. For one-dimensional dumps (and
one-dimensional lineouts of two-dimensional dumps) the datasets' lines are drawn on
the same axes, with a legend naming them and shared limits that fit all of them.
For two-dimensional and three-dimensional dumps each dataset gets its own axes for
a panel, headed by its name, with common spatial and value ranges and one
colorbar.

Open datasets apply during playback, still-image saving, and movie export; a movie
steps through the first dataset's series, and linked datasets follow it. Unlinked
datasets stay on their current dump.

A dataset must have the same dimensionality as the first one and contain the
variables being plotted; otherwise it is rejected with an explanatory message. If
you later change the first dataset so that another no longer matches (for example
moving from a two-dimensional to a one-dimensional result), that dataset is closed
automatically and the status line says so, instead of the change failing.

Plot controls
-------------

``Color min`` and ``Color max`` set the color limits for a two-dimensional
plot or three-dimensional slice. Equal limits and constant-valued fields are
expanded automatically. For one-dimensional plots, ``y min`` and ``y max`` set the
vertical limits. **Lock value scale across dumps** captures the current automatic
range for every displayed variable (the color range, or the y range of a line plot)
and keeps it fixed while stepping, playing, comparing, or exporting frames; limits
you type while it is on become the fixed ones. **Find ranges over series** reads
every dump of the series and locks the scale to the range over all of them.
Blank limit fields use automatically determined values.

**Log scale** applies logarithmic color normalization in two dimensions and a
logarithmic y-axis in one dimension. Values at or below **Log floor** are not
used to determine an automatic logarithmic range.

**Colormap** accepts any registered Matplotlib colormap name, including the
``cmasher`` maps when that package is installed. Type a name or choose one from
the list. **Reverse colormap** uses the reversed variant of the selected map.
**Theme** selects the dark or classic light plot appearance. **Y-axis label**
(in the selected-panel settings) overrides that panel's label; leave it blank
for the automatic label.

**Display name** sits under the **Variable** selector and starts as the variable
name. Edit it to label that variable's colorbar or line-plot axis (and its entry
in the panel list) with something nicer. The name belongs to the variable, not
the panel: every panel showing the variable uses it, and the viewer remembers it
for the rest of the session, so switching a panel to another variable and back
restores both names. Clearing the box returns to the variable name. The name
understands LaTeX-style math: ``\alpha_0`` shows a Greek alpha with a subscript
0, ``T_e [K]`` a subscripted T followed by ordinary text, and ``x^{2}`` a
superscript. Bare commands and sub/superscripts are recognised automatically;
for anything more elaborate put the math between ``$`` signs, as in Matplotlib
(``Density [g/cm$^{3}$]``, ``$\frac{\rho}{\rho_0}$``). Text between ``$`` signs
is never altered. The same rules apply to **Y-axis label**. Names work in every
text-rendering mode, including LaTeX.

The **Show** options of the selected panel switch off its **Colorbar**, **Axis
labels** (the x and y labels; a colorbar keeps its label), **Tick labels** (the
numbers, on the axes and the colorbar), and **Ticks** (the tick marks). They are
per panel and follow **Apply changes to all panels** like the other panel
settings, which makes clean figures of several panels easy, for example numbers
only on the outer panels.

**Text rendering** selects how plot text is typeset, for publication-quality
figures:

* **Standard** uses the theme's own fonts.
* **Computer Modern (TeX-style)** uses the Computer Modern fonts and math that
  ship with Matplotlib, so figures look like TeX output with no TeX
  installation and no speed penalty. Titles and axis labels use the regular
  (not bold) weight, because Matplotlib's Computer Modern has no bold face.
* **LaTeX** typesets every string with a real TeX installation (``text.usetex``).
  It is offered only when ``latex`` and ``dvipng`` are on the ``PATH``, and it is
  noticeably slower because each distinct string is run through TeX; use it for
  final figures rather than playback. If TeX turns out to be unusable the viewer
  reports why and falls back to Computer Modern.

The setting applies to the display, saved figures, and movies, and is process-wide
(it sets Matplotlib's ``text.usetex``, ``mathtext.fontset`` and related settings,
as a ``matplotlibrc`` entry would; choosing **Standard** restores them). Variable
names such as ``cons_rho`` are escaped automatically in LaTeX mode, while text you
type into **Y-axis label** is passed through unchanged, so you can write
``$T$ [K]`` or ``$\rho$ [g\,cm$^{-3}$]``.

Plot titles are kept to a minimum. The dump name and time, the slice or lineout
position, and (with several datasets) each dataset's name, dump and time appear in
an information line above the plot instead; panels are headed only by the
dataset's short name (and one-dimensional overlays use a legend of the names). Turn on **Show info in figure title** to also put that description in
the figure itself, which is useful for saved figures and for movies where the time
should be visible in every frame.

Text never overlaps another panel's text or plots, and never runs off the canvas.
After the layout is set, titles, axis labels, tick labels, offset texts, colorbar labels
and the figure title are measured against each other, against every other panel's plot
area (and its colorbar), and against the edges of the figure. Any text that would collide
is shrunk, by the same factor for every panel so the type stays consistent, until it fits.
The panels themselves keep their size. In the rare case that tick or axis labels still
collide once everything is at its minimum size, the colliding labels are omitted. 

**Block outlines** draws the boundary of each mesh block in two-dimensional
plots and on three-dimensional slice planes. **Equal aspect** uses equal
physical scaling in the displayed axes. **Auto-scale plot styling** adjusts
fonts, tick marks, axes frames, and line widths as the window is resized. The
**Base font size** controls the reference size. **Font scale** multiplies every
plot font (title, axis labels, tick labels, colorbar text, and the tick lengths
derived from them) by a percentage from 25% to 400%, starting at 100%. It
stacks with automatic scaling, so the plot keeps responding to window size
while you make all text larger or smaller.

**Fast AMR rendering** composites visible AMR blocks into one image per panel.
The image is regenerated at the current screen or output resolution after
zooming, resizing, or saving. Disable it when individual Matplotlib mesh
artists are required.

Use **Auto ranges** to restore data and cell-edge coordinate limits.

**Save figure...** first asks for the **Format**, which defaults to PNG (also PDF,
SVG, JPEG, TIFF, and the MP4 and animated-GIF movies), and the options that apply
to it: **Resolution** in dpi (default 300; vector formats use it only for the
raster content they embed, and movies use their own), **JPEG quality** (1-100,
default 95) for JPEG, and **Transparent background** where the format allows it.
It then asks for the file name. Your last choices are remembered between
sessions. PDF and SVG are preferable for publication figures.

Saved figures and movies contain only the plot: the image is trimmed to the panels
with their labels and colorbars (with a small margin, or none when the plots run
edge to edge) rather than the whole window. Movie frames are sized to the plot's
shape the same way, measured on the first dump, so every frame has the same size.

Multiple panels
---------------

The **Panels** list shows every panel, including the default one, each with a
**Hide** checkbox that removes its plot from the figure without deleting the
panel. Use **Add...** to add a panel for another variable and its selector
indices (it starts with a copy of the selected panel's settings) and **Remove**
to delete the selected panel; at least one panel always remains. Panels work
for both line and pseudocolor plots.

Controls are split into two sections:

* **Selected panel** holds everything that belongs to one panel: its variable
  and selector indices, colormap and reversal, log scale, block outlines, equal
  aspect, 2-D lineout and reflection, plot limits, Y-axis label, the **Show** options, and **Auto
  ranges**. Choose a panel in the list to see and change its settings.
  Check **Apply changes to all panels** to make each change you make reach every
  panel (variables, hidden state, labels and color ranges are never copied this
  way), or press **Copy to all** (Qt) / **Copy settings to all panels** (Tk) to
  copy the selected panel's settings to the others once.
* **Global settings (all panels)** holds what is shared by the whole figure:
  theme, panel layout, base font size, font scale, text rendering, log floor,
  auto-scaled styling, fast AMR rendering, the figure title, locking the value
  scale across dumps, and the 3-D slice controls.

**Layout** can arrange panels left-to-right, top-to-bottom, or automatically.
**Auto** chooses the rows-by-columns grid that gives the largest plots for the
window and for the shape of the data: equal-aspect images use the shape of the
domain (including any reflection or axis limits you set), so tall, narrow
domains go side by side and wide domains are stacked; line plots, which can take
any shape, follow the window. With several datasets the per-dataset panels follow the same selector: **Left-right** puts all of them
in one row, **Top-bottom** in one column, and **Auto** uses the same largest-plot rule, restricted to grids whose rows hold a panel's datasets together (a single
panel's datasets are placed side by side or stacked).

Borders around the plots
------------------------

Panels are fitted automatically so they fill the window without overlapping
labels. The border shrinks and grows with what is drawn: with colorbars, labels,
tick labels, or ticks switched off the plots come closer to the window edge, and
when none of them is present at all the plots run edge to edge with no border.

To set the borders yourself, use the toolbar's **Configure subplots** button
(left, right, bottom, top, and the spacing between panels). Your change is kept as
an adjustment to the automatic border, so it still makes sense when colorbars or
labels are added or removed. It applies to every dump you step or play through, to
other result series opened in the same session, and to saved figures and movies
(separately for 1-D, 2-D, and 3-D plots), but it is not remembered when you close
the viewer. Press **Auto borders** on the toolbar to return to fully automatic
fitting.

Playback and movie export
-------------------------

Set **FPS** and select **Play** to step through every discovered frame in the
selected output series. **Loop** restarts at the first dump after the last one.

Select **Export movie...** to render all discovered dumps with the current
variables, panels, limits, and styling. Use a filename ending in ``.mp4`` for
an MP4 movie through ffmpeg, or ``.gif`` for an animated GIF. MP4 output uses
even-sized, fixed-resolution H.264 frames with ``yuv420p`` compatibility. The file
appears once it is complete: a failed or cancelled export leaves no partial output,
and an existing movie of that name is kept. Errors include the details that ffmpeg
reported. A progress dialog with **Cancel** appears during export. Choosing a ``.mp4`` or ``.gif`` filename
in **Save figure...** exports a movie in the same way.

.. _rshow-preferences:

Preferences
-----------

Both front ends remember their settings between sessions in
``~/.rshow/preferences.json``: playback FPS and looping, colormap (and
reversal), theme, panel layout, base font size, font scale, text rendering, figure-title option, log floor,
block outlines, equal aspect, auto-scaled styling, fast rendering, locked value
scale, dataset matching (time or index), and the options of **Save figure...**. The file is
written when the viewer closes. Set ``RSHOW_HOME`` to use a different directory. A
missing, unreadable, or corrupt file is ignored, and any stored value that makes no
sense is replaced by its default. Applications that embed the Qt widget share the same file
unless they pass their own ``settings`` object, which may be a ``QSettings`` or
``rshowlib.preferences.Preferences``.

Embedding in another application
--------------------------------

Qt applications should embed the Qt front end rather than reimplementing it.
``rshowlib.qt_app.ResultsViewerWidget`` is a ``QWidget`` that provides the
complete viewer, and ``rshowlib.qt_app.main`` is the standalone window used by
``rshow.py``. Importing ``rshowlib.qt_app`` requires PySide6; importing
``rshowlib`` itself does not. The ``qt_viewer_v1`` entry in
``RSHOW_CAPABILITIES`` advertises it::

   from rshowlib.qt_app import ResultsViewerWidget

   viewer = ResultsViewerWidget(dump_path, parent=parent)
   viewer.open_result(other_dump_path)   # optional: replace the dump
   viewer.dump_changed.connect(on_dump_changed)  # signal carrying the file name
   ...
   viewer.shutdown()    # on close: stops playback, saves preferences, closes files

``dump_path`` may be omitted to start empty, and ``rshow`` defaults to the
``rshowlib`` package containing the widget. Preferences are stored in ``~/.rshow`` under the
``SETTINGS_PREFIX`` key (``visualization``), which subclasses may override. Host
applications that need extra behavior should subclass the widget; RiotUI, for
example, adds an automation API in a mixin and composes it with the widget from
the ``rshowlib`` that it imports. ``panel_specs`` gives every panel as a
``PanelSpec`` (field and settings) and ``set_panel_specs(specs)`` replaces them;
after changing other controls directly, ``apply_controls()`` makes the viewer act on
them. ``suspend_file_access()`` and ``resume_file_access()`` close and reopen the
open dumps so a host can let a simulation overwrite them, and ``current_path``
reports the selected dataset's file.
Because the widget is part of ``rshowlib``, a host application never needs its
own copy of the viewer.

.. _rshow-new-frontend:

Adding a front end
------------------

``rshowlib.frontend.ViewerFrontend`` implements everything the viewer does in response
to the user: opening and stepping dumps, editing panels and slices, playback, saving,
preferences, error handling. ``qt_app`` and ``tk_app`` only hold widgets, and another
toolkit needs only the same two things from a subclass:

* **Controls**: ``self.controls`` maps each name in ``rshowlib.frontend.CONTROLS`` to an
  object with ``get()`` and ``set(value)`` for the widget that holds the value.
* **Hooks**: the methods at the end of the class, such as ``_ask_open_path``,
  ``_schedule``, ``_redraw`` and ``_list_panels``.

``script/tests/test_rshow_frontend.py`` runs one set of scenarios through every front
end; add the new one there.

Toolkit-independent API
-----------------------

``rshowlib.RshowViewer`` holds the state and orchestration without any user interface.
It owns the open dataset sessions, field selections, three-dimensional slice state,
dataset frame matching, persistent value ranges, plot request construction, and renderer
handoff.

Per-panel settings (capability ``per_panel_settings_v1``) live in
``rshowlib.PanelSettings``: ``hidden``, ``colormap`` (``_r`` reverses),
``logarithmic``, ``show_block_outlines``, ``equal_aspect``, ``as_lineout`` with
``lineout``, ``reflection``, ``limits`` (including the color range), and
``y_label``. Lineouts and reflection apply to two-dimensional dumps and are ignored for
others (capabilities ``lineout_v1`` and ``reflection_v1``); ``rshowlib.LineoutView``
exposes a line as a one-dimensional dataset for custom use. ``viewer.panels`` returns every panel as a ``PanelSpec`` (selection
and settings, primary first); ``viewer.set_panels(specs)`` and
``viewer.set_panel_settings(index, settings)`` change them,
``viewer.lineout_state_for(spec)`` gives a lineout's position limits, and
``viewer.suggested_ranges(selection, panel=index)`` computes ranges for the
panel as configured. ``viewer.set_style(style)`` sets the figure-wide
``PlotStyle`` without touching any panel. ``PlotRequest.panels``, when set, is
authoritative over the request-wide ``limits`` and the per-panel fields of ``style``;
hidden panels are skipped by the renderer.

Rendering the same figure again is cheap when only the data, limits, slice positions or
camera changed: ``RshowRenderer`` then keeps the axes and updates what they show. A
``RenderCustomizer`` therefore receives the same artists again and must be repeatable:
set properties rather than add artists.

For example::

   viewer = rshowlib.RshowViewer()
   viewer.open(dump_path)
   viewer.select_primary("cons.rho")
   viewer.set_slice(rshowlib.SlicePlane.XZ, position=0.0)
   viewer.set_render_mode(rshowlib.RenderMode.SCENE_3D)
   viewer.add_scene_slice(
       rshowlib.SliceSpec(rshowlib.SlicePlane.YZ, position=0.0),
       opacity=0.7,
   )
   viewer.add_dataset(other_dump_path)
   viewer.set_match_mode(rshowlib.MatchMode.TIME)
   viewer.configure(
       style=rshowlib.PlotStyle(fast_render=True),
       limits=rshowlib.AxisLimits(),
   )
   viewer.set_value_scale_locked(True)
   result = viewer.render(renderer, figure, (canvas_width, canvas_height))

Use ``viewer.slice_state`` to populate and step slice controls,
``viewer.scene_slices`` to populate the stored-slice list,
``viewer.activate_scene_slice(index)`` to make a stored slice active in
two-dimensional mode,
``viewer.suggested_ranges()`` for automatic limit controls,
``viewer.next_path(loop=True)`` from a frontend timer, and
``viewer.movie_plan()`` (``(paths, extra_paths, labels)``) when calling
``rshowlib.export_movie(..., extra_paths=..., run_labels=...)``. Call
``viewer.lock_range(panel)`` after the user typed value limits while the scale is locked,
so that they become the locked ones.

Open datasets (capability ``datasets_v1``): ``viewer.datasets`` lists them as
``DatasetEntry`` objects (``label``, ``path``, ``paths``, ``dump_index``, ``time``,
``hidden``, ``linked``, ``default_label``); ``viewer.add_dataset(path)``, ``close_dataset(index)``,
``set_dataset_hidden(index, hidden)``, ``set_dataset_name(index, name)``,
``set_dataset_linked(index, linked)`` and ``set_match_mode(MatchMode.TIME or INDEX)`` manage them; ``viewer.step(amount,
index=0)``, ``viewer.open_in(index, path)`` and ``viewer.next_path(loop,
index=0)`` move one dataset (linked ones follow; ``step`` returns ``None`` at the end of
the series). ``viewer.open(path)`` replaces the
first dataset's dump. ``RshowRenderer.render`` takes ``extra_datasets`` and
``run_labels`` to draw several datasets.

For a three-dimensional dataset, ``viewer.open()`` guarantees that
``viewer.scene_slices`` contains at least the normalized default slice, even
when the current render mode is ``SLICE_2D``. ``viewer.add_scene_slice()``,
``viewer.update_scene_slice()``, and ``viewer.remove_scene_slice()`` manage the
stored collection independently of the active render mode.

``viewer.scene_slices`` and ``viewer.camera`` expose serializable,
frontend-neutral three-dimensional scene state. A frontend updates the camera
from its canvas interaction callbacks with ``viewer.set_camera()``; the same
state is consumed by still rendering and movie export. Frontends using
Matplotlib can call ``RshowRenderer.zoom_3d_axis()`` for wheel gestures and
``RshowRenderer.zoom_3d_axis_to_rectangle()`` for rectangle zoom with slice
depth preservation. The ``three_dimensional_scene_v1`` capability advertises
the scene API.

Three-dimensional sizing is controlled by ``PlotAppearance.layout`` rather
than a frontend widget toolkit. Customize ``three_dimensional`` margins,
``three_dimensional_zoom``, ``three_dimensional_colorbar_size``,
``three_dimensional_colorbar_padding``, and ``three_dimensional_max_ticks`` to
fit a host application's canvas. These controls are independent of the 1-D
and 2-D layout settings.

By default, ``three_dimensional_auto_zoom`` expands the scene on wide canvases
up to ``three_dimensional_max_zoom`` while leaving square and compact canvases
at ``three_dimensional_zoom``. Disable it when a frontend requires a fixed
physical scene scale.

``PlotAppearance.lighting`` applies inexpensive two-sided ambient and diffuse
lighting to three-dimensional slices. Its world-space ``direction`` makes
orthogonal planes visually distinct without changing the colorbar's mapping
from values to colors. ``ambient`` and ``diffuse`` control the strength, and
``enabled=False`` restores unlit colormap colors. The model uses one lighting
calculation per plane, not per cell.

After ``viewer.open()``, ``viewer.last_result_transition`` distinguishes a
new result from another frame in the same PHDF series. For same-series frame
changes, pass ``preserve_spatial_limits=True`` to
``viewer.suggested_ranges()`` to retain spatial X/Y limits while refreshing
the plotted value or color range. In one-dimensional plots, X is retained and
the value-bearing Y range is refreshed. Use the default full automatic range
for ``ResultTransition.NEW_RESULT``.

The ``viewer_orchestration_v1`` entry in ``RSHOW_CAPABILITIES`` indicates that
this API is available in the ``rshowlib`` that is being used.

``rshowlib.publication_appearance()`` returns the same publication-oriented
fonts, inward ticks, top and right ticks, minor ticks, and scientific-number
formatting used by the Tk frontend (and the light theme of the Qt frontend) as a backend-neutral ``PlotAppearance``.
Pass it as ``PlotStyle(appearance=rshowlib.publication_appearance())`` from any
frontend. It does not mutate Matplotlib ``rcParams`` or other process-global
state.

