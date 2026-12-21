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


def _content_frame_size(
    path,
    extra_paths,
    run_labels,
    figure,
    request,
    renderer,
    reader_factory,
    width,
    height,
):
    """Even pixel size for movie frames that fit the plot's content.

    The first dump is rendered at the window size and measured; the frame keeps the
    content's aspect ratio and fills the same box as the window. Falls back to the
    window size if anything goes wrong.
    """
    extras = []
    try:
        for extra in extra_paths:
            extras.append(DumpDataset(extra, reader_factory))
        with DumpDataset(path, reader_factory) as dataset:
            renderer.render(
                figure,
                dataset,
                request,
                (width, height),
                extra_datasets=tuple(extras),
                run_labels=run_labels,
            )
            box = content_bbox(figure)
        full_width, full_height = width / MOVIE_DPI, height / MOVIE_DPI
        scale = min(full_width / box.width, full_height / box.height)
        new_width = max(2, int(round(box.width * scale * MOVIE_DPI)) // 2 * 2)
        new_height = max(2, int(round(box.height * scale * MOVIE_DPI)) // 2 * 2)
        return new_width, new_height
    except Exception:
        return width, height
    finally:
        for extra in extras:
            extra.close()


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
    the datasets.
    """
    paths = tuple(Path(path) for path in paths)
    destination = Path(destination)
    if not math.isfinite(fps) or fps <= 0:
        raise ExportDependencyError("Frames per second must be finite and positive")
    if len(paths) < 2:
        raise ExportDependencyError("Movie export requires at least two PHDF dumps")
    suffix = destination.suffix.lower()
    if suffix not in {".mp4", ".gif"}:
        raise ExportDependencyError("Movie filename must end in .mp4 or .gif")
    writer_name = "ffmpeg" if suffix == ".mp4" else "pillow"
    if suffix == ".mp4":
        configure_ffmpeg()
    if not animation.writers.is_available(writer_name):
        instruction = "install ffmpeg" if suffix == ".mp4" else "install Pillow"
        raise ExportDependencyError(
            f"{writer_name} is unavailable; {instruction} to export {suffix} files"
        )
    writer = (
        animation.FFMpegWriter(
            fps=fps,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            metadata={"artist": "PHDF Plot Viewer"},
        )
        if suffix == ".mp4"
        else animation.PillowWriter(fps=fps)
    )
    extra_paths = tuple(tuple(Path(p) for p in plan) for plan in (extra_paths or ()))
    if any(len(plan) != len(paths) for plan in extra_paths):
        raise ExportDependencyError("Each extra dataset needs one dump per movie frame")
    primary_prefetch = DumpPrefetcher(reader_factory)
    extra_prefetch = [DumpPrefetcher(reader_factory) for _ in extra_paths]
    original_size = tuple(figure.get_size_inches())
    # Frames are drawn on a private off-screen figure. Rendering into the window's
    # own figure resizes and clears it dozens of times while its canvas keeps
    # repainting (the progress dialog runs the event loop), which shows up in the
    # app as flicker and noise.
    figure = Figure(figsize=original_size, dpi=figure.dpi)
    FigureCanvasAgg(figure)
    width = max(2, int(round(original_size[0] * MOVIE_DPI)) // 2 * 2)
    height = max(2, int(round(original_size[1] * MOVIE_DPI)) // 2 * 2)
    locked_size = (width / MOVIE_DPI, height / MOVIE_DPI)
    hold = getattr(renderer, "hold_text_scales", None)
    if callable(hold):
        hold(True)  # fixed type sizes from frame to frame
    try:
        figure.set_size_inches(*locked_size, forward=False)
        # Fit the frame to the plot instead of the window: measure the first frame
        # and size every frame to its content.
        width, height = _content_frame_size(
            paths[0],
            tuple(plan[0] for plan in extra_paths),
            tuple(run_labels),
            figure,
            request,
            renderer,
            reader_factory,
            width,
            height,
        )
        locked_size = (width / MOVIE_DPI, height / MOVIE_DPI)
        figure.set_size_inches(*locked_size, forward=False)
        with mpl.rc_context({"savefig.bbox": None}):
            with writer.saving(figure, str(destination), dpi=MOVIE_DPI):
                for number, path in enumerate(paths, start=1):
                    if is_cancelled is not None and is_cancelled():
                        raise ExportCancelled("Movie export was cancelled")
                    # Load the following frame while this one renders.
                    if number < len(paths):
                        selections = (request.primary, *request.additional_panels)
                        primary_prefetch.request(paths[number], selections)
                        for prefetcher, plan in zip(extra_prefetch, extra_paths):
                            prefetcher.request(plan[number], selections)
                    primary_dataset = primary_prefetch.take(path) or DumpDataset(
                        path, reader_factory
                    )
                    with primary_dataset as dataset:
                        extras = [
                            prefetcher.take(plan[number - 1])
                            or DumpDataset(plan[number - 1], reader_factory)
                            for prefetcher, plan in zip(extra_prefetch, extra_paths)
                        ]
                        try:
                            renderer.render(
                                figure,
                                dataset,
                                request,
                                (width, height),
                                extra_datasets=tuple(extras),
                                run_labels=tuple(run_labels),
                            )
                            renderer.refresh_rasters(figure, dpi=MOVIE_DPI)
                            figure.set_size_inches(*locked_size, forward=False)
                            writer.grab_frame()
                        finally:
                            for extra in extras:
                                extra.close()
                    if on_progress is not None:
                        on_progress(number, len(paths), path)
        if destination.exists() and destination.stat().st_size < MIN_VALID_MOVIE_BYTES:
            raise ExportDependencyError(
                f"The movie file is only {destination.stat().st_size} bytes; no valid frames were written"
            )
    except (ExportCancelled, RshowError):
        destination.unlink(missing_ok=True)
        raise
    except Exception as exc:
        destination.unlink(missing_ok=True)
        extra = getattr(exc, "stderr", None) or getattr(exc, "output", None)
        if isinstance(extra, bytes):
            extra = extra.decode(errors="replace")
        detail = f"Could not export movie: {exc}"
        if extra:
            detail += f"\n\nffmpeg output:\n{str(extra).strip()[-1500:]}"
        raise ExportDependencyError(detail) from exc
    finally:
        if callable(hold):
            hold(False)
        primary_prefetch.close()
        for prefetcher in extra_prefetch:
            prefetcher.close()
