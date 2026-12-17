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


def save_figure(figure, destination: Path, dpi=None) -> None:
    try:
        options = {} if dpi is None else {"dpi": dpi}
        figure.savefig(Path(destination), **options)
    except Exception as exc:
        raise RshowError(f"Could not save figure to {destination}: {exc}") from exc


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
    comparison_paths=None,
) -> None:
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
    comparison_paths = None if comparison_paths is None else tuple(comparison_paths)
    if comparison_paths is not None and len(comparison_paths) != len(paths):
        raise ExportDependencyError(
            "Comparison movie paths must match the primary frame count"
        )
    primary_prefetch = DumpPrefetcher(reader_factory)
    comparison_prefetch = DumpPrefetcher(reader_factory)
    original_size = tuple(figure.get_size_inches())
    width = max(2, int(round(original_size[0] * MOVIE_DPI)) // 2 * 2)
    height = max(2, int(round(original_size[1] * MOVIE_DPI)) // 2 * 2)
    locked_size = (width / MOVIE_DPI, height / MOVIE_DPI)
    hold = getattr(renderer, "hold_text_scales", None)
    if callable(hold):
        hold(True)  # fixed type sizes from frame to frame
    try:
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
                        if comparison_paths is not None:
                            comparison_prefetch.request(
                                comparison_paths[number], selections
                            )
                    primary_dataset = primary_prefetch.take(path) or DumpDataset(
                        path, reader_factory
                    )
                    with primary_dataset as dataset:
                        comparison_context = (
                            comparison_prefetch.take(comparison_paths[number - 1])
                            or DumpDataset(comparison_paths[number - 1], reader_factory)
                            if comparison_paths is not None
                            else None
                        )
                        try:
                            renderer.render(
                                figure,
                                dataset,
                                request,
                                (width, height),
                                comparison_dataset=comparison_context,
                            )
                            renderer.refresh_rasters(figure, dpi=MOVIE_DPI)
                            figure.set_size_inches(*locked_size, forward=False)
                            writer.grab_frame()
                        finally:
                            if comparison_context is not None:
                                comparison_context.close()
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
        comparison_prefetch.close()
        figure.set_size_inches(*original_size, forward=False)
