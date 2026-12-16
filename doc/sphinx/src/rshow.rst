Rshow PHDF plot viewer
======================

``rshow.py`` is an interactive viewer for one-, two-, and three-dimensional
Parthenon PHDF output. It supports multiple plot panels, dump playback,
side-by-side run comparison, publication-quality figure output, and MP4 or GIF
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
Both provide the features described below, although control names and layout
differ slightly. The Qt front end names its second-run button **Open run B...**,
adds a **Theme** selector (dark and classic light), a **Colormap** selector that
lists every registered Matplotlib colormap, and **Y-axis labels** for
per-panel labels separated by ``|``, and it remembers its preferences between
sessions with ``QSettings``. Where this document names a control, the Qt label
is the same except as noted here.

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
starts ``rshow.py`` from the installation's ``python`` directory with ``python3``
from the active environment. To use a different interpreter, set ``RIOT_PYTHON``.
Sourcing ``riot-env.sh`` also puts the installed ``rshowlib``, ``parthenon_tools``,
``riot.py``, and ``singularity_eos`` on ``PYTHONPATH``, so host applications can
import ``rshowlib`` without a copy of the viewer.

Running the viewer
------------------

Start with an empty viewer::

   python path/to/rshow.py

or open a particular dump immediately::

   python path/to/rshow.py path/to/problem.out0.00000.phdf

Pass a second dump to start with two runs in comparison mode::

   python path/to/rshow.py path/to/runA.out0.00000.phdf path/to/runB.out0.00000.phdf

Both front ends open an empty window when no dump is given; load one with
**Open dump...**.

Opening a dump also discovers frames from the same Parthenon output series in
the directory. They become available in the **Dump** selector, through **Previous**
and **Next**, and for playback and movie export. Other output streams in the
same directory are excluded.

Basic plotting
--------------

1. Select **Open dump...** and choose a PHDF file.
2. Choose a field from **Variable**.
3. If the field has non-spatial dimensions, enter one comma-separated integer
   per dimension in **Selector indices**. For example, an indexed vector or
   material field may require a component or material index. Spatial slicing
   of a three-dimensional mesh is controlled separately with **Plane** and the
   physical slice position. The field shape and number of selectable axes are
   displayed above the entry.
4. Adjust the limits or plotting options, then select **Plot**.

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

Only blocks intersected by the selected plane are read from a cell-centered
PHDF field. Slices on AMR block boundaries select one side consistently, so
cells are not duplicated. Slice and domain bounds are derived from coordinate
edges, so the displayed extent includes the full cells rather than stopping at
their centers.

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

Camera orientation and limits are retained while stepping through the same
output series. A genuinely new result resets automatic camera limits.

Run comparison
--------------

Use **Open second run...** (**Open run B...** in the Qt front end) to add run B. Every selected variable is then shown
as an A/B panel pair with common spatial and value ranges. By default, each
run-B frame is matched to the run-A frame nearest in simulation time. Disable
**Match B to A by time** to match by output index instead. Matching tolerates
different output cadences and clamps at the final available run-B frame.

Run comparison applies during playback, still-image saving, and movie export.

Plot controls
-------------

``Color min`` and ``Color max`` set the color limits for a two-dimensional
plot or three-dimensional slice. Equal limits and constant-valued fields are
expanded automatically. **Lock value scale across dumps** captures the
current automatic range for every displayed variable and keeps it fixed while
stepping, playing, comparing, or exporting frames.
For one-dimensional plots, ``y min`` and ``y max`` set the vertical limits.
Blank limit fields use automatically determined values.

**Log scale** applies logarithmic color normalization in two dimensions and a
logarithmic y-axis in one dimension. Values at or below **Log floor** are not
used to determine an automatic logarithmic range.

**Block outlines** draws the boundary of each mesh block in two-dimensional
plots and on three-dimensional slice planes. **Equal aspect** uses equal
physical scaling in the displayed axes. **Auto-scale plot styling** adjusts
fonts, tick marks, axes frames, and line widths as the window is resized. The
**Base font size** controls the reference size.

**Fast rendering** (**Fast AMR rendering** in the Qt front end) composites visible AMR blocks into one image per panel.
The image is regenerated at the current screen or output resolution after
zooming, resizing, or saving. Disable it when individual Matplotlib mesh
artists are required.

Use **Auto ranges** to restore data and cell-edge coordinate limits. **Save
figure...** writes PDF, SVG, PNG, MP4, or GIF; PDF and SVG are preferable for
publication figures.

Multiple panels
---------------

Use **Add...** under **Additional panels** to select another variable and its
selector indices. Additional panels work for both line and pseudocolor plots.

Select a panel and use **Edit...**, or double-click its list entry, to change
its variable or selector indices. **Remove** deletes the selected panel.
**Layout** can arrange panels left-to-right, top-to-bottom, or automatically
according to the window shape.

Playback and movie export
-------------------------

Set **FPS** and select **Play** to step through every discovered frame in the
selected output series. **Loop** restarts at the first dump after the last one.

Select **Export movie...** to render all discovered dumps with the current
variables, panels, limits, and styling. Use a filename ending in ``.mp4`` for
an MP4 movie through ffmpeg, or ``.gif`` for an animated GIF. MP4 output uses
even-sized, fixed-resolution H.264 frames with ``yuv420p`` compatibility. A
failed export removes its partial output and includes captured ffmpeg details
in the error message.

Embedding in another application
--------------------------------

Qt applications should embed the Qt front end rather than reimplementing it.
``rshowlib.qt_app.ResultsViewerWidget`` is a ``QWidget`` that provides the
complete viewer, and ``rshowlib.qt_app.main`` is the standalone window used by
``rshow.py``. Importing ``rshowlib.qt_app`` requires PySide6; importing
``rshowlib`` itself does not. The ``qt_viewer_v1`` entry in
``RSHOW_CAPABILITIES`` advertises it::

   from PySide6.QtCore import QSettings
   from rshowlib.qt_app import ResultsViewerWidget

   viewer = ResultsViewerWidget(dump_path, settings=QSettings(), parent=parent)
   viewer.open_comparison(other_dump_path)   # optional
   viewer.dump_changed.connect(on_dump_changed)  # signal carrying the file name
   ...
   viewer.shutdown()    # on close: stops playback, saves settings, closes files

``dump_path`` may be omitted to start empty, and ``rshow`` defaults to the
``rshowlib`` package containing the widget. Preferences are stored under the
``SETTINGS_PREFIX`` key (``visualization``), which subclasses may override. Host
applications that need extra behavior should subclass the widget; RiotUI, for
example, adds an automation API in a mixin and composes it with the widget from
the ``rshowlib`` that it imports. ``suspend_file_access()`` and
``resume_file_access()`` close and reopen the current dump so a host can let a
simulation overwrite it, and ``current_path`` reports the open file.
Because the widget is part of ``rshowlib``, a host application never needs its
own copy of the viewer.

Non-Qt frontends use the toolkit-independent API below.

``rshowlib.RshowViewer`` is the toolkit-independent state and orchestration
API. Frontends should use it instead of reproducing the behavior of the Tk
or Qt applications. It owns the primary and comparison sessions, field selections,
three-dimensional slice state, comparison frame matching, persistent value
ranges, plot request construction, and renderer handoff. Scheduling playback,
dialogs, progress reporting, and widget synchronization remain frontend
responsibilities.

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
   viewer.open_comparison(other_dump_path)
   viewer.set_comparison_mode(rshowlib.ComparisonMode.TIME)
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
``viewer.comparison_paths_for(viewer.dump_info.neighboring_dumps)`` when
calling ``rshowlib.export_movie``. ``viewer.session`` and
``viewer.comparison_session`` remain available for incremental migration of
existing integrations that already use ``RshowSession``.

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

