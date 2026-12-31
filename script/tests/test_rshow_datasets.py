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

import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rshowlib import (
    FieldSelection,
    PanelSettings,
    PanelSpec,
    PlotRequest,
    RshowRenderer,
)
from rshowlib.datasets import unambiguous_names
from rshowlib.exporting import export_movie
from test_rshow_lineout_reflection import Fake2D as _Fake2D


class Fake2D(_Fake2D):
    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


F = FieldSelection("f")


def canvas(size=(10, 6)):
    figure = Figure(figsize=size)
    FigureCanvasAgg(figure)
    return figure


class DialogDirectoryTests(unittest.TestCase):
    def test_a_deleted_directory_falls_back_to_the_nearest_existing_parent(self):
        from rshowlib.datasets import existing_directory

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            gone = root / "runs" / "series"
            self.assertEqual(existing_directory(gone), root)
            gone.mkdir(parents=True)  # regenerated
            self.assertEqual(existing_directory(gone), gone)


class NameTests(unittest.TestCase):
    def test_unique_series_use_just_the_series_name(self):
        self.assertEqual(
            unambiguous_names(["/a/run/t.out1.00000.phdf", "/a/run/u.out2.00001.phdf"]),
            ["t.out1", "u.out2"],
        )

    def test_directories_are_added_only_when_needed(self):
        names = unambiguous_names(
            [
                "/sim/runA/t.out1.00000.phdf",
                "/sim/runB/t.out1.00007.phdf",
                "/sim/runA/u.out2.00000.phdf",
            ]
        )
        self.assertEqual(names, ["runA/t.out1", "runB/t.out1", "u.out2"])

    def test_deeper_directories_when_parents_match_too(self):
        names = unambiguous_names(
            ["/x/p/run/t.out1.00000.phdf", "/x/q/run/t.out1.00000.phdf"]
        )
        self.assertEqual(names, ["p/run/t.out1", "q/run/t.out1"])

    def test_the_same_series_twice_is_numbered(self):
        names = unambiguous_names(["/a/t.out1.00000.phdf", "/a/t.out1.00004.phdf"])
        self.assertEqual(names, ["t.out1", "t.out1 (2)"])


class HeaderTests(unittest.TestCase):
    def test_names_are_never_cut_in_the_middle_of_a_directory(self):
        wrap = RshowRenderer._wrap_label
        self.assertEqual(wrap("just_triple/triple.out1"), "just_triple/triple.out1")
        self.assertEqual(
            wrap("very_long_directory_name/another_long_directory/triple.out1"),
            "very_long_directory_name/\nanother_long_directory/\ntriple.out1",
        )
        # only a single oversized component is shortened
        self.assertIn("…", wrap("x" * 60))


class ManyDatasetRenderTests(unittest.TestCase):
    def render(self, panels, count, labels=("one", "two", "three")):
        figure = canvas()
        request = PlotRequest(F, panels=tuple(panels))
        result = RshowRenderer().render(
            figure,
            Fake2D(),
            request,
            (1000, 600),
            extra_datasets=tuple(Fake2D() for _ in range(count - 1)),
            run_labels=labels[:count],
        )
        return figure, result

    def test_images_get_one_axis_per_dataset_with_labelled_headers(self):
        figure, result = self.render([PanelSpec(F)], 3)
        self.assertEqual(result.panel_count, 3)
        self.assertEqual([a.get_title() for a in figure.axes], ["one", "two", "three"])
        self.assertIn("two: ", result.title)
        # one shared colorbar per panel, on the last dataset
        self.assertEqual([len(a.child_axes) for a in figure.axes], [0, 0, 1])

    def test_lines_overlay_every_dataset_with_a_legend(self):
        line = PanelSettings(as_lineout=True)
        figure, result = self.render([PanelSpec(F, line)], 3)
        self.assertEqual(result.panel_count, 1)
        legend = figure.axes[0].get_legend()
        self.assertEqual(
            [t.get_text() for t in legend.get_texts()], ["one", "two", "three"]
        )

    def test_panels_times_datasets_fill_the_grid(self):
        figure, result = self.render([PanelSpec(F), PanelSpec(F)], 3)
        self.assertEqual(result.panel_count, 6)

    def test_a_message_replaces_the_figure_when_nothing_is_drawn(self):
        figure = canvas()
        result = RshowRenderer().render_message(figure, "All datasets are hidden")
        self.assertEqual(result.panel_count, 0)
        self.assertEqual(figure.axes, [])
        self.assertEqual(figure.texts[0].get_text(), "All datasets are hidden")


class MovieDatasetTests(unittest.TestCase):
    def test_extra_datasets_are_drawn_in_every_frame(self):
        frames = []

        class Writer:
            def saving(self, *_args, **_kwargs):
                return nullcontext()

            def grab_frame(self):
                frames.append(1)

        figure = canvas()
        seen = []

        class Recording(RshowRenderer):
            def render(self, fig, dataset, request, size=None, **kwargs):
                seen.append(
                    (len(kwargs.get("extra_datasets", ())), kwargs.get("run_labels"))
                )
                return super().render(fig, dataset, request, size, **kwargs)

        with (
            patch(
                "rshowlib.exporting.animation.writers.is_available", return_value=True
            ),
            patch("rshowlib.exporting.animation.PillowWriter", return_value=Writer()),
            patch("rshowlib.exporting.DumpDataset", side_effect=lambda *_a: Fake2D()),
        ):
            export_movie(
                (Path("a0.phdf"), Path("a1.phdf")),
                Path("movie.gif"),
                5,
                figure,
                PlotRequest(F, panels=(PanelSpec(F),)),
                Recording(),
                extra_paths=((Path("b0.phdf"), Path("b1.phdf")),),
                run_labels=("a", "b"),
            )
        self.assertEqual(len(frames), 2)
        self.assertTrue(all(item == (1, ("a", "b")) for item in seen))

    def test_extra_paths_must_match_the_frame_count(self):
        from rshowlib.errors import ExportDependencyError

        with (
            patch(
                "rshowlib.exporting.animation.writers.is_available", return_value=True
            ),
            patch("rshowlib.exporting.animation.PillowWriter"),
        ):
            with self.assertRaises(ExportDependencyError):
                export_movie(
                    (Path("a0.phdf"), Path("a1.phdf")),
                    Path("movie.gif"),
                    5,
                    canvas(),
                    PlotRequest(F, panels=(PanelSpec(F),)),
                    RshowRenderer(),
                    extra_paths=((Path("b0.phdf"),),),
                )


if __name__ == "__main__":
    unittest.main()
