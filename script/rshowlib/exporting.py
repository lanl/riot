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

"""Backend-neutral still-image and animation export."""

import math
import os
from pathlib import Path
import shutil

import matplotlib as mpl
import matplotlib.animation as animation
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .errors import ExportCancelled, ExportDependencyError, RshowError
from .phdf_source import DumpDataset, default_reader_factory
from .prefetch import DumpPrefetcher

MOVIE_DPI = 200
MIN_VALID_MOVIE_BYTES = 1024
FFMPEG_FALLBACK_PATHS = (
    "/opt/homebrew/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
    "/usr/bin/ffmpeg",
    "/opt/local/bin/ffmpeg",
)


def configure_ffmpeg() -> None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        executable = next(
            (
                candidate
                for candidate in FFMPEG_FALLBACK_PATHS
                if os.path.isfile(candidate) and os.access(candidate, os.X_OK)
            ),
            None,
        )
    if executable is not None:
        mpl.rcParams["animation.ffmpeg_path"] = executable


# Still-image formats offered when saving a figure: (extension, description).
FIGURE_FORMATS = (
    ("png", "PNG image"),
    ("pdf", "PDF (vector)"),
    ("svg", "SVG (vector)"),
    ("jpg", "JPEG image"),
    ("tiff", "TIFF image"),
)
MOVIE_FORMATS = (("mp4", "MP4 movie"), ("gif", "Animated GIF"))
DEFAULT_FIGURE_FORMAT = "png"
DEFAULT_FIGURE_DPI = 300.0
DEFAULT_JPEG_QUALITY = 95
# Formats whose pixels are produced at the chosen resolution; vector formats only
# use it for the raster content they embed (the pcolor meshes of fast rendering).
RASTER_FORMATS = frozenset({"png", "jpg", "tiff"})


# Space left around the plot when a saved figure is cropped to its content.
CROP_PAD_INCHES = 0.05


def content_pad(figure) -> float:
    """Padding for a content crop: none when the plot is edge to edge by design."""
    return 0.0 if getattr(figure, "_rshow_bare", False) else CROP_PAD_INCHES


def content_bbox(figure, pad_inches=None):
    """Bounding box (inches) of everything drawn on ``figure`` plus a pad."""
    pad = content_pad(figure) if pad_inches is None else pad_inches
    renderer = figure.canvas.get_renderer()
    return figure.get_tightbbox(renderer).padded(pad)


def save_figure(
    figure,
    destination: Path,
    dpi=None,
    quality=None,
    transparent=False,
    crop=True,
) -> None:
    """Save ``figure``; the format follows the file extension.

    ``dpi`` sets the resolution (``None`` keeps the figure's), ``quality`` (1-100)
    applies to JPEG, and ``transparent`` drops the background where the format
    allows it. With ``crop`` (the default) the image is trimmed to the plot, with
    its labels and colorbars, instead of the whole window-sized canvas.
    """
    destination = Path(destination)
    try:
        options = {}
        if crop:
            options["bbox_inches"] = "tight"
            options["pad_inches"] = content_pad(figure)
        if dpi is not None:
            options["dpi"] = dpi
        if transparent:
            options["transparent"] = True
        if quality is not None and destination.suffix.lower() in {".jpg", ".jpeg"}:
            options["pil_kwargs"] = {"quality": int(quality)}
        figure.savefig(destination, **options)
    except Exception as exc:
        raise RshowError(f"Could not save figure to {destination}: {exc}") from exc


def _even(inches: float) -> int:
    """Pixels at the movie resolution, rounded down to the even number H.264 needs."""
    return max(2, int(round(inches * MOVIE_DPI)) // 2 * 2)


def _movie_writer(suffix: str, fps: float):
    if suffix not in {".mp4", ".gif"}:
        raise ExportDependencyError("Movie filename must end in .mp4 or .gif")
    name, instruction = "pillow", "install Pillow"
    if suffix == ".mp4":
        configure_ffmpeg()
        name, instruction = "ffmpeg", "install ffmpeg"
    if not animation.writers.is_available(name):
        raise ExportDependencyError(
            f"{name} is unavailable; {instruction} to export {suffix} files"
        )
    if suffix == ".gif":
        return animation.PillowWriter(fps=fps)
    return animation.FFMpegWriter(
        fps=fps,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        metadata={"artist": "PHDF Plot Viewer"},
    )


def export_movie(
    paths,
    destination: Path,
    fps: float,
    figure,
    request,
    renderer,
    reader_factory=default_reader_factory,
    on_progress=None,
    is_cancelled=None,
    extra_paths=None,
    run_labels=(),
) -> None:
    """Render every dump of ``paths`` to a movie.

    ``extra_paths`` holds, for every further dataset drawn next to the main one, the
    dump to use at each frame (same length as ``paths``); ``run_labels`` name all
    the datasets. ``figure`` only provides the size and resolution to draw at. The
    movie appears at ``destination`` once it is complete; a file already there is left
    alone if the export fails or is cancelled.
    """
    destination = Path(destination)
    frames = list(
        zip(*(tuple(Path(p) for p in plan) for plan in (paths, *(extra_paths or ()))))
    )
    if not math.isfinite(fps) or fps <= 0:
        raise ExportDependencyError("Frames per second must be finite and positive")
    if len(paths) < 2:
        raise ExportDependencyError("Movie export requires at least two PHDF dumps")
    if any(len(plan) != len(paths) for plan in extra_paths or ()):
        raise ExportDependencyError("Each extra dataset needs one dump per movie frame")
    writer = _movie_writer(destination.suffix.lower(), fps)
    partial = destination.with_name(
        f".{destination.stem}.partial-{os.getpid()}{destination.suffix}"
    )
    # Frames are drawn on a private off-screen figure: drawing on the window's own
    # would resize and clear it while its canvas keeps repainting.
    canvas = Figure(figsize=figure.get_size_inches(), dpi=figure.dpi)
    FigureCanvasAgg(canvas)
    # The datasets of the current frame, and of the next one while it is drawn.
    prefetcher = DumpPrefetcher(reader_factory, slots=2 * len(frames[0]))
    selections = (request.primary, *request.additional_panels)

    def draw(dumps) -> None:
        size = tuple(_even(length) for length in canvas.get_size_inches())
        datasets = []
        try:
            for path in dumps:
                datasets.append(
                    prefetcher.take(path) or DumpDataset(path, reader_factory)
                )
            renderer.render(
                canvas,
                datasets[0],
                request,
                size,
                extra_datasets=tuple(datasets[1:]),
                run_labels=tuple(run_labels),
            )
            renderer.refresh_rasters(canvas, dpi=MOVIE_DPI)
        finally:
            for dataset in datasets:
                dataset.close()

    renderer.hold_text_scales(True)  # fixed type sizes from frame to frame
    try:
        # Size the frames to the plot rather than the window: draw the first dump at the
        # window's size and fit its content's shape into the same box.
        draw(frames[0])
        box, full = content_bbox(canvas), canvas.get_size_inches()
        scale = min(full[0] / box.width, full[1] / box.height)
        inches = [_even(side * scale) / MOVIE_DPI for side in (box.width, box.height)]
        canvas.set_size_inches(*inches, forward=False)
        with (
            mpl.rc_context({"savefig.bbox": None}),
            writer.saving(canvas, str(partial), dpi=MOVIE_DPI),
        ):
            for number, dumps in enumerate(frames, start=1):
                if is_cancelled is not None and is_cancelled():
                    raise ExportCancelled("Movie export was cancelled")
                if number < len(frames):  # load the next frame while drawing this one
                    prefetcher.want((*dumps, *frames[number]), selections)
                draw(dumps)
                writer.grab_frame()
                if on_progress is not None:
                    on_progress(number, len(frames), dumps[0])
        written = partial.stat().st_size if partial.exists() else None
        if written is not None:
            if written < MIN_VALID_MOVIE_BYTES:
                raise ExportDependencyError(
                    f"The movie file is only {written} bytes; no valid frames were written"
                )
            os.replace(partial, destination)
    except Exception as exc:
        # Closing a movie without frames fails too; report what stopped it first.
        cause = exc.__context__ if isinstance(exc.__context__, ExportCancelled) else exc
        if isinstance(cause, RshowError):
            raise cause from None
        detail = f"Could not export movie: {exc}"
        output = getattr(exc, "stderr", None) or getattr(exc, "output", None)
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        if output:
            detail += f"\n\nffmpeg output:\n{str(output).strip()[-1500:]}"
        raise ExportDependencyError(detail) from exc
    finally:
        partial.unlink(missing_ok=True)
        renderer.hold_text_scales(False)
        prefetcher.close()
