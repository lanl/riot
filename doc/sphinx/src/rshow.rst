Rshow PHDF plot viewer
======================

``rshow.py`` is an interactive viewer for one-, two-, and three-dimensional
Parthenon PHDF output. It supports multiple plot panels, dump playback,
side-by-side run comparison, publication-quality figure output, and MP4 or GIF
movie export. Three-dimensional output is displayed as an interactive planar
slice.

Requirements
------------

The viewer requires Python with Tkinter support, NumPy, Matplotlib, and the
Parthenon ``phdf`` reader. The reader must be importable as either ``phdf`` or
``parthenon_tools.phdf``.

MP4 export additionally requires ``ffmpeg``. On macOS it can be installed
with::

   brew install ffmpeg

GIF export requires Pillow::

   python -m pip install pillow

Running the viewer
------------------

Start with an empty viewer::

   python path/to/rshow.py

or open a particular dump immediately::

   python path/to/rshow.py path/to/problem.out0.00000.phdf

Pass a second dump to start with two runs in comparison mode::

   python path/to/rshow.py path/to/runA.out0.00000.phdf path/to/runB.out0.00000.phdf

Opening a dump also discovers frames from the same Parthenon output series in
the directory. They become available in the **Dump** menu, through **Previous**
and **Next**, and for playback and movie export. Other output streams in the
same directory are excluded.

Basic plotting
--------------

1. Select **Open dump...** and choose a PHDF file.
2. Choose a field from **Variable**.
3. If the field has component or slice dimensions, enter one comma-separated
   integer per dimension in **Selector indices**. For example, ``4,0`` selects
   component 4 and z-plane 0. The field shape and number of selectable axes
   are displayed above the entry.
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
cells are not duplicated.

Run comparison
--------------

Use **Open second run...** to add run B. Every selected variable is then shown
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

**Block outlines** draws the boundary of each mesh block. **Equal aspect**
uses equal physical scaling in x and y. **Auto-scale plot styling** adjusts
fonts, tick marks, axes frames, and line widths as the window is resized. The
**Base font size** controls the reference size.

**Fast rendering** composites visible AMR blocks into one image per panel.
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

