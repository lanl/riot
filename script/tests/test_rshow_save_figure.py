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

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rshowlib import save_figure
from rshowlib.exporting import (
    DEFAULT_FIGURE_DPI,
    DEFAULT_FIGURE_FORMAT,
    FIGURE_FORMATS,
)


def noisy_figure():
    figure = Figure(figsize=(2, 1.5))
    FigureCanvasAgg(figure)
    figure.add_subplot().imshow(np.random.default_rng(0).random((40, 40)))
    return figure


class SaveFigureTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_defaults_are_png_at_300_dpi(self):
        self.assertEqual(DEFAULT_FIGURE_FORMAT, "png")
        self.assertEqual(DEFAULT_FIGURE_DPI, 300.0)
        self.assertEqual(FIGURE_FORMATS[0][0], "png")

    def test_dpi_sets_png_resolution(self):
        from PIL import Image

        for dpi, width in ((100, 200), (300, 600)):
            target = self.path / f"fig{dpi}.png"
            save_figure(noisy_figure(), target, dpi=dpi, crop=False)
            with Image.open(target) as image:
                self.assertEqual(image.size[0], width)
        # cropped output scales with the resolution too
        sizes = []
        for dpi in (100, 300):
            target = self.path / f"crop{dpi}.png"
            save_figure(noisy_figure(), target, dpi=dpi)
            with Image.open(target) as image:
                sizes.append(image.size[0])
        self.assertAlmostEqual(sizes[1] / sizes[0], 3.0, delta=0.1)

    def test_saved_figure_is_cropped_to_the_plot_not_the_window(self):
        from PIL import Image

        figure = Figure(figsize=(8, 6))  # a big canvas with a small plot in it
        FigureCanvasAgg(figure)
        figure.add_axes((0.4, 0.4, 0.2, 0.2)).plot([0, 1])
        full, cropped = self.path / "full.png", self.path / "cropped.png"
        save_figure(figure, full, dpi=100, crop=False)
        save_figure(figure, cropped, dpi=100)
        with Image.open(full) as a, Image.open(cropped) as b:
            self.assertEqual(a.size, (800, 600))
            self.assertLess(b.size[0], 400)
            self.assertLess(b.size[1], 300)

    def test_edge_to_edge_plots_are_not_padded(self):
        from PIL import Image

        figure = Figure(figsize=(2, 2))
        FigureCanvasAgg(figure)
        axis = figure.add_axes((0, 0, 1, 1))
        axis.set_axis_off()
        axis.imshow(np.zeros((4, 4)))
        figure._rshow_bare = True
        target = self.path / "bare.png"
        save_figure(figure, target, dpi=100)
        with Image.open(target) as image:
            self.assertEqual(image.size, (200, 200))

    def test_jpeg_quality_changes_file_size(self):
        low, high = self.path / "low.jpg", self.path / "high.jpg"
        save_figure(noisy_figure(), low, dpi=100, quality=10)
        save_figure(noisy_figure(), high, dpi=100, quality=95)
        self.assertLess(low.stat().st_size, high.stat().st_size)

    def test_every_still_format_is_written(self):
        for extension, _label in FIGURE_FORMATS:
            target = self.path / f"fig.{extension}"
            save_figure(noisy_figure(), target, dpi=72)
            self.assertGreater(target.stat().st_size, 0, extension)

    def test_transparent_background(self):
        from PIL import Image

        target = self.path / "clear.png"
        figure = Figure(figsize=(1, 1))
        FigureCanvasAgg(figure)
        save_figure(figure, target, dpi=50, transparent=True)
        with Image.open(target) as image:
            self.assertEqual(image.convert("RGBA").getpixel((0, 0))[3], 0)


class SaveDialogTests(unittest.TestCase):
    def test_qt_dialog_defaults_and_visibility(self):
        try:
            from PySide6.QtWidgets import QApplication

            from rshowlib.qt_app import SaveFigureDialog
        except ImportError:
            self.skipTest("PySide6 is not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        QApplication.instance() or QApplication([])
        dialog = SaveFigureDialog(None)
        options = dialog.options()
        self.assertEqual((options["format"], options["dpi"]), ("png", 300.0))
        self.assertTrue(dialog.dpi.isEnabled())
        dialog.format.setCurrentIndex(dialog.format.findData("jpg"))
        self.assertFalse(dialog.quality.isHidden())
        dialog.format.setCurrentIndex(dialog.format.findData("mp4"))
        self.assertFalse(dialog.dpi.isEnabled())
        remembered = SaveFigureDialog(None, {"format": "pdf", "dpi": 600})
        self.assertEqual(remembered.options()["format"], "pdf")
        self.assertEqual(remembered.options()["dpi"], 600.0)

    def test_publication_save_passes_only_supported_options(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from rshowlib.qt_app import save_publication_figure

        received = {}

        def modern(figure, destination, dpi=None, quality=None, transparent=False):
            received.update(dpi=dpi, quality=quality, transparent=transparent)

        save_publication_figure(
            SimpleNamespace(save_figure=modern),
            SimpleNamespace(refresh_rasters=Mock()),
            object(),
            Path("a.png"),
            dpi=150,
            quality=80,
            transparent=True,
        )
        self.assertEqual(received, {"dpi": 150, "quality": 80, "transparent": True})


if __name__ == "__main__":
    unittest.main()
