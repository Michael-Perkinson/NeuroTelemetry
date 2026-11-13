from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.core.export.export_data import (
    build_metrics_export_tables,
    export_data_to_excel,
    insert_blank_rows,
    summarize_peak_counts_per_window,
)


class TestExportData(unittest.TestCase):
    def test_export_data_to_excel_propagates_write_failure(self) -> None:
        with (
            patch(
                "src.core.export.export_data.pd.ExcelWriter",
                side_effect=PermissionError("workbook is locked"),
            ),
            self.assertRaisesRegex(PermissionError, "locked"),
        ):
            export_data_to_excel([], {}, Path("unused"))

    def test_export_data_to_excel_places_atmospheric_pressure_blocks(self) -> None:
        from openpyxl import load_workbook

        overall = pd.DataFrame({"Mean": [1.5, 2.5]})
        binned = pd.DataFrame({"Bin": [0, 1, 2], "Mean": [1.0, 2.0, 3.0]})
        cases = {
            "both": (overall, binned, [(1, "Overall Session"), (6, "Binned")]),
            "overall_only": (overall, None, [(1, "Overall Session")]),
            "binned_only": (pd.DataFrame(), binned, [(1, "Binned")]),
        }
        for name, (overall_df, binned_df, titles) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "Rec_PressureAnalysis"
                folder.mkdir()
                export_data_to_excel(
                    [],
                    {},
                    folder,
                    session_overall_df=overall_df,
                    session_binned_df=binned_df,
                )
                (xlsx,) = folder.glob("*.xlsx")
                sheet = load_workbook(xlsx)["Atmospheric Pressure"]
                column_a = {
                    row: sheet.cell(row=row, column=1).value
                    for row in range(1, sheet.max_row + 1)
                }
                for row, title in titles:
                    self.assertEqual(column_a[row], title)
                    self.assertIn(column_a[row + 1], {"Mean", "Bin"})
                self.assertEqual(
                    sum(
                        value in {"Overall Session", "Binned"}
                        for value in column_a.values()
                    ),
                    len(titles),
                )

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Rec_PressureAnalysis"
            folder.mkdir()
            export_data_to_excel([], {}, folder)
            (xlsx,) = folder.glob("*.xlsx")
            self.assertNotIn("Atmospheric Pressure", load_workbook(xlsx).sheetnames)

    def test_summarize_peak_counts_per_window_counts_peaks_in_valid_periods(
        self,
    ) -> None:
        summary = summarize_peak_counts_per_window(
            valid_peak_times_all=[1.0, 2.0, 3.0, 12.0],
            updated_valid_periods=[(0.0, 4.0)],
            time_windows=[(0.0, 10.0)],
        )

        self.assertEqual(summary[0]["Description"], "Overall Time Window")
        self.assertEqual(summary[0]["Duration (s)"], 10.0)
        self.assertEqual(summary[1]["Description"], "Valid Period")
        self.assertEqual(summary[1]["Number of Peaks"], 3)
        self.assertEqual(summary[1]["Peaks per Minute"], 45.0)

    def test_summarize_peak_counts_preserves_inclusive_unsorted_peak_bounds(
        self,
    ) -> None:
        summary = summarize_peak_counts_per_window(
            valid_peak_times_all=[3.0, float("nan"), 1.0, 2.0],
            updated_valid_periods=[(1.0, 3.0)],
            time_windows=[(0.0, 4.0)],
        )

        self.assertEqual(summary[1]["Number of Peaks"], 3)

    def test_summarize_peak_counts_keeps_inverted_periods_empty(self) -> None:
        summary = summarize_peak_counts_per_window(
            valid_peak_times_all=[6.0, 7.0],
            updated_valid_periods=[(8.0, 5.0)],
            time_windows=[(0.0, 10.0)],
        )

        self.assertEqual(summary[1]["Number of Peaks"], 0)

    def test_summarize_peak_counts_ignores_infinite_peaks(self) -> None:
        summary = summarize_peak_counts_per_window(
            valid_peak_times_all=[1.0, float("inf"), float("-inf")],
            updated_valid_periods=[(0.0, 2.0)],
            time_windows=[(0.0, 2.0)],
        )

        self.assertEqual(summary[1]["Number of Peaks"], 1)

    def test_insert_blank_rows_separates_group_changes(self) -> None:
        first = pd.DataFrame({"Period": ["A"], "Value": [1]})
        second = pd.DataFrame({"Period": ["B"], "Value": [2]})

        combined = insert_blank_rows([first, second], "Period")

        self.assertEqual(len(combined), 3)
        self.assertEqual(combined.loc[0, "Period"], "A")
        self.assertEqual(combined.loc[1, "Period"], "")
        self.assertEqual(combined.loc[2, "Period"], "B")

    def test_insert_blank_rows_returns_empty_frame_for_empty_inputs(self) -> None:
        self.assertTrue(insert_blank_rows([pd.DataFrame()], "Period").empty)

    def test_build_metrics_export_tables_shapes_per_bin_period_and_window_tables(
        self,
    ) -> None:
        all_metrics = {
            "0.0-10.0": {
                "WindowSummary": {"T_I_mean": 0.5},
                "Periods": {
                    "Period_1": {
                        "Binned": pd.DataFrame(
                            {
                                "Bin_Start": [0.0],
                                "Bin_End": [5.0],
                                "T_I_mean": [0.4],
                            }
                        ),
                        "Summary": {"T_I_mean": 0.45},
                    }
                },
            },
            "GlobalSummary": {"T_I_mean": 0.5},
        }

        per_bin, per_period, per_window = build_metrics_export_tables(all_metrics)

        self.assertEqual(per_bin.loc[0, "Window"], "0.0-10.0")
        self.assertEqual(per_bin.loc[0, "Period"], "Period_1")
        self.assertEqual(float(per_bin.loc[0, "T_I_mean"]), 0.4)
        self.assertEqual(per_period.loc[0, "Period"], "Period_1")
        self.assertEqual(float(per_period.loc[0, "T_I_mean"]), 0.45)
        self.assertEqual(per_window.loc[0, "Window"], "0.0-10.0")
        self.assertEqual(float(per_window.loc[0, "T_I_mean"]), 0.5)


if __name__ == "__main__":
    unittest.main()
