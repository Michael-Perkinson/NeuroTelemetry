from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects  # noqa: F401
except ModuleNotFoundError:
    plotly_module = types.ModuleType("plotly")
    graph_objects_module = types.ModuleType("plotly.graph_objects")

    class _FakeTrace:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _FakeLayout:
        def __init__(self):
            self.shapes = []

    class _FakeFigure:
        def __init__(self):
            self.data = []
            self.layout = _FakeLayout()

        def add_trace(self, trace):
            self.data.append(trace)

        def add_vrect(self, **kwargs):
            self.layout.shapes.append(kwargs)

        def update_layout(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self.layout, key, value)

        def write_html(self, path):
            Path(path).write_text("<html></html>", encoding="utf-8")

    graph_objects_module.__dict__["Figure"] = _FakeFigure
    graph_objects_module.__dict__["Scatter"] = _FakeTrace
    graph_objects_module.__dict__["Bar"] = _FakeTrace
    plotly_module.__dict__["graph_objects"] = graph_objects_module
    sys.modules["plotly"] = plotly_module
    sys.modules["plotly.graph_objects"] = graph_objects_module

from src.core.export.export_graphs import (
    create_interactive_plot,
    create_static_plot,
    export_behavior_plots_per_window,
    export_full_time_range_plot,
    filter_df_by_time,
    filter_times_to_range,
    prepare_peaks_for_range,
)


def _main_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TimeSinceReference": [0.0, 60.0, 120.0],
            "SmoothedPressure": [1.0, 3.0, 2.0],
        }
    )


def _temp_df() -> pd.DataFrame:
    return pd.DataFrame({"TimeSinceReference": [0.0, 60.0], "Temp": [36.0, 37.0]})


def _activity_df() -> pd.DataFrame:
    return pd.DataFrame(
        {"TimeSinceReference": [0.0, 30.0, 60.0], "Activity": [1.0, 3.0, 5.0]}
    )


class TestExportGraphHelpers(unittest.TestCase):
    def test_filter_df_by_time_is_inclusive(self) -> None:
        filtered = filter_df_by_time(_main_df(), 60.0, 120.0)

        self.assertEqual(filtered["TimeSinceReference"].tolist(), [60.0, 120.0])

    def test_filter_df_by_time_accepts_schema_less_optional_frame(self) -> None:
        filtered = filter_df_by_time(pd.DataFrame(), 0.0, 1.0)

        self.assertTrue(filtered.empty)

    def test_filter_times_to_range_is_inclusive(self) -> None:
        self.assertEqual(
            filter_times_to_range([-1.0, 0.0, 1.0, 2.0], 0.0, 1.0),
            [0.0, 1.0],
        )

    def test_prepare_peaks_for_range_trims_to_matching_lengths(self) -> None:
        peaks, pre_peaks = prepare_peaks_for_range(
            [0.0, 1.0, 2.0],
            [0.0, 1.0],
            0.0,
            2.0,
        )

        self.assertEqual(peaks, [0.0, 1.0])
        self.assertEqual(pre_peaks, [0.0, 1.0])

    def test_prepare_peaks_for_range_keeps_empty_side_as_is(self) -> None:
        peaks, pre_peaks = prepare_peaks_for_range([0.0, 1.0], [], 0.0, 1.0)

        self.assertEqual(peaks, [0.0, 1.0])
        self.assertEqual(pre_peaks, [])

    def test_create_interactive_plot_adds_expected_traces_and_shapes(self) -> None:
        atm = pd.DataFrame(
            {
                "TimeSinceReference": [0.0, 60.0, 120.0],
                "AtmPressure": [100.0, 101.0, 102.0],
            }
        )

        fig = create_interactive_plot(
            _main_df(),
            _temp_df(),
            _activity_df(),
            peak_times=[60.0],
            pre_peak_times=[120.0],
            title="Title",
            main_signal_col="SmoothedPressure",
            main_signal_label="Pressure",
            atm_pressure_data=atm,
            behavior_windows=[(0.0, 60.0)],
        )

        trace_names = [trace.name for trace in fig.data]
        self.assertIn("Pressure", trace_names)
        self.assertIn("Temperature", trace_names)
        self.assertIn("Activity (1-min bins)", trace_names)
        self.assertIn("Peaks", trace_names)
        self.assertIn("Pre-Peaks", trace_names)
        self.assertIn("Atm. Pressure", trace_names)
        self.assertEqual(len(fig.layout.shapes), 1)

    def test_atm_trace_is_kept_when_clipping_leaves_no_rows(self) -> None:
        outside_atm = pd.DataFrame(
            {"TimeSinceReference": [500.0, 560.0], "AtmPressure": [760.0, 761.0]}
        )
        wrong_column_atm = pd.DataFrame(
            {"TimeSinceReference": [0.0, 60.0], "Other": [1.0, 2.0]}
        )
        args: tuple[
            pd.DataFrame,
            pd.DataFrame,
            pd.DataFrame,
            list[float],
            list[float],
            str,
            str,
            str,
        ] = (
            _main_df(),
            pd.DataFrame(),
            pd.DataFrame(),
            [],
            [],
            "title",
            "SmoothedPressure",
            "Pressure",
        )

        clipped = create_interactive_plot(*args, atm_pressure_data=outside_atm)
        skipped = create_interactive_plot(*args, atm_pressure_data=wrong_column_atm)

        clipped_names = [trace.name for trace in clipped.data]
        self.assertIn("Atm. Pressure", clipped_names)
        atm_trace = clipped.data[clipped_names.index("Atm. Pressure")]
        self.assertEqual(len(atm_trace.x), 0)
        self.assertNotIn("Atm. Pressure", [trace.name for trace in skipped.data])

    def test_create_static_plot_writes_svg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "plot.svg"

            create_static_plot(
                _main_df(),
                _temp_df(),
                _activity_df(),
                peak_times=[60.0],
                pre_peak_times=[120.0],
                save_path=str(save_path),
                title="Title",
                main_signal_col="SmoothedPressure",
                main_signal_label="Pressure",
                atm_pressure_data=pd.DataFrame(
                    {
                        "TimeSinceReference": [0.0, 60.0],
                        "AtmPressure": [100.0, 101.0],
                    }
                ),
                behavior_windows=[(0.0, 60.0)],
            )

            self.assertTrue(save_path.exists())
            self.assertIn("<svg", save_path.read_text(encoding="utf-8"))


class TestExportGraphEntrypoints(unittest.TestCase):
    def test_export_full_time_range_plot_writes_html_and_svg(self) -> None:
        fake_fig = Mock()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "src.core.export.export_graphs.create_interactive_plot",
                return_value=fake_fig,
            ),
            patch("src.core.export.export_graphs.create_static_plot") as static_plot,
        ):
            export_full_time_range_plot(
                _main_df(),
                _temp_df(),
                _activity_df(),
                valid_peak_times_all=[60.0],
                valid_pre_peak_times_all=[120.0],
                min_time=0.0,
                max_time=120.0,
                behaviour_to_plot="Sleep",
                full_trace_folder=tmp,
                file_base="file",
                main_signal_col="SmoothedPressure",
                main_signal_label="Pressure",
            )

        fake_fig.write_html.assert_called_once()
        static_plot.assert_called_once()

    def test_export_behavior_plots_per_window_skips_empty_segments(self) -> None:
        fake_fig = Mock()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "src.core.export.export_graphs.create_interactive_plot",
                return_value=fake_fig,
            ),
            patch("src.core.export.export_graphs.create_static_plot") as static_plot,
        ):
            export_behavior_plots_per_window(
                time_windows=[(0.0, 120.0), (500.0, 600.0)],
                pressure_data=_main_df(),
                temp_data=_temp_df(),
                activity_data=_activity_df(),
                valid_peak_times_all=[60.0],
                valid_pre_peak_times_all=[120.0],
                behaviour_to_plot="Sleep",
                html_save_folder=tmp,
                svg_save_folder=tmp,
                file_base="file",
                main_signal_col="SmoothedPressure",
                main_signal_label="Pressure",
            )

        fake_fig.write_html.assert_called_once()
        static_plot.assert_called_once()

    def test_full_trace_export_passes_clipped_inputs_paths_and_logs(self) -> None:
        fake_fig = Mock()
        atm = pd.DataFrame({"TimeSinceReference": [0.0], "AtmPressure": [760.0]})

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "src.core.export.export_graphs.create_interactive_plot",
                return_value=fake_fig,
            ) as interactive_plot,
            patch("src.core.export.export_graphs.create_static_plot") as static_plot,
            patch("src.core.export.export_graphs.log_info") as log_info,
        ):
            export_full_time_range_plot(
                _main_df(),
                _temp_df(),
                _activity_df(),
                valid_peak_times_all=[0.0, 60.0, 200.0],
                valid_pre_peak_times_all=[30.0],
                min_time=0.0,
                max_time=60.0,
                behaviour_to_plot="Sleep",
                full_trace_folder=tmp,
                file_base="file",
                main_signal_col="SmoothedPressure",
                main_signal_label="Pressure",
                atm_pressure_data=atm,
                behavior_windows=[(0.0, 30.0)],
            )

        stem = str(Path(tmp) / "file_full_trace_0.00_to_60.00")
        main_arg, temp_arg, activity_arg, peaks, pre_peaks, title, col, label = (
            interactive_plot.call_args.args
        )
        self.assertEqual(main_arg["TimeSinceReference"].tolist(), [0.0, 60.0])
        self.assertEqual(temp_arg["TimeSinceReference"].tolist(), [0.0, 60.0])
        self.assertEqual(activity_arg["TimeSinceReference"].tolist(), [0.0, 30.0, 60.0])
        # Peak lists are trimmed to a common length for the full trace only.
        self.assertEqual((peaks, pre_peaks), ([0.0], [30.0]))
        self.assertEqual(title, "Sleep: Full Time Range 0.00 to 60.00")
        self.assertEqual((col, label), ("SmoothedPressure", "Pressure"))
        self.assertIs(interactive_plot.call_args.kwargs["atm_pressure_data"], atm)
        self.assertEqual(
            interactive_plot.call_args.kwargs["behavior_windows"], [(0.0, 30.0)]
        )
        fake_fig.write_html.assert_called_once_with(f"{stem}.html")
        static_args = static_plot.call_args.args
        self.assertEqual(
            static_args[3:], ([0.0], [30.0], f"{stem}.svg", title, col, label)
        )
        self.assertIs(static_plot.call_args.kwargs["atm_pressure_data"], atm)
        self.assertEqual(
            [c.args[0] for c in log_info.call_args_list],
            [
                f"Saved full trace HTML: {stem}.html",
                f"Saved full trace SVG: {stem}.svg",
            ],
        )

    def test_per_window_export_passes_untrimmed_peaks_paths_and_logs(self) -> None:
        fake_fig = Mock()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "src.core.export.export_graphs.create_interactive_plot",
                return_value=fake_fig,
            ) as interactive_plot,
            patch("src.core.export.export_graphs.create_static_plot") as static_plot,
            patch("src.core.export.export_graphs.log_info") as log_info,
            patch("src.core.export.export_graphs.log_warning") as log_warning,
        ):
            export_behavior_plots_per_window(
                time_windows=[(500.0, 600.0), (0.0, 60.0)],
                pressure_data=_main_df(),
                temp_data=_temp_df(),
                activity_data=_activity_df(),
                valid_peak_times_all=[0.0, 60.0, 200.0],
                valid_pre_peak_times_all=[30.0],
                behaviour_to_plot="Sleep",
                html_save_folder=str(Path(tmp) / "html"),
                svg_save_folder=str(Path(tmp) / "svg"),
                file_base="file",
                main_signal_col="SmoothedPressure",
                main_signal_label="Pressure",
            )

        stem = "Sleep_behavior_1_from_0.00_to_60.00"
        html_path = str(Path(tmp) / "html" / f"{stem}.html")
        svg_path = str(Path(tmp) / "svg" / f"{stem}.svg")
        args = interactive_plot.call_args.args
        self.assertEqual(
            args[3:],
            (
                [0.0, 60.0],
                [30.0],
                "Sleep from 0.00 to 60.00",
                "SmoothedPressure",
                "Pressure",
            ),
        )
        self.assertEqual(interactive_plot.call_args.kwargs, {})
        fake_fig.write_html.assert_called_once_with(html_path)
        self.assertEqual(static_plot.call_args.args[5], svg_path)
        self.assertEqual(static_plot.call_args.kwargs, {})
        log_warning.assert_called_once_with(
            "Skipping plot for window 500.0-600.0: no data."
        )
        self.assertEqual(
            [c.args[0] for c in log_info.call_args_list],
            [
                f"Saved behavior HTML: {html_path}",
                f"Saved behavior SVG: {svg_path}",
                "Finished exporting all interactive and static plots to folders.",
            ],
        )


class TestExportGraphPrivateHelpers(unittest.TestCase):
    def test_values_at_times_matches_exact_times_in_request_order(self) -> None:
        from src.core.export.export_graphs import _values_at_times

        data = pd.DataFrame(
            {
                "TimeSinceReference": [0.0, 0.5, 1.0, 1.5],
                "SmoothedPressure": [10.0, np.nan, 12.0, 13.0],
                "Other": ["a", "b", "c", "d"],
            },
            index=[7, 8, 9, 10],
        )

        values = _values_at_times(data, "SmoothedPressure", [1.5, 0.5, 2.0, 0.0, 1.5])

        self.assertEqual(values.index.tolist(), [1.5, 0.0, 1.5])
        self.assertEqual(values.tolist(), [13.0, 10.0, 13.0])
        self.assertEqual(values.dtype, np.float64)
        self.assertEqual(values.name, "SmoothedPressure")
        self.assertEqual(data["Other"].tolist(), ["a", "b", "c", "d"])

    def test_values_at_times_rejects_duplicate_source_times(self) -> None:
        from src.core.export.export_graphs import _values_at_times

        data = pd.DataFrame(
            {"TimeSinceReference": [0.0, 0.0], "SmoothedPressure": [1.0, 2.0]}
        )

        with self.assertRaises(ValueError):
            _values_at_times(data, "SmoothedPressure", [0.0])

    def test_activity_minute_bins_floor_negative_times_without_mutation(self) -> None:
        from src.core.export.export_graphs import _activity_minute_bins

        activity = pd.DataFrame(
            {
                "TimeSinceReference": [-30.0, 0.0, 59.9, 60.0, 185.0],
                "Activity": [2.0, 1.0, 3.0, np.nan, 4.0],
            },
            index=[4, 3, 2, 1, 0],
        )
        before = activity.copy()

        binned = _activity_minute_bins(activity)

        pd.testing.assert_frame_equal(activity, before)
        pd.testing.assert_frame_equal(
            binned,
            pd.DataFrame({"Bin": [-1, 0, 1, 3], "Activity": [2.0, 2.0, np.nan, 4.0]}),
        )


if __name__ == "__main__":
    unittest.main()
