from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
from openpyxl import load_workbook

from src.core.export import export_data


class TestExcelExportSafety(unittest.TestCase):
    def test_workbook_save_failure_preserves_destination_and_removes_temporary_file(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            destination = self._export(folder, pd.DataFrame({"Value": [1]}))
            old_contents = destination.read_bytes()
            failure = OSError("out of space")

            with (
                patch("openpyxl.Workbook.save", side_effect=failure),
                self.assertRaisesRegex(OSError, "out of space") as raised,
            ):
                self._export(folder, pd.DataFrame({"Value": [2]}))

            self.assertIs(raised.exception, failure)
            self.assertEqual(destination.read_bytes(), old_contents)
            self.assertEqual(list(folder.iterdir()), [destination])

    def test_locked_destination_preserves_old_workbook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            destination = self._export(folder, pd.DataFrame({"Value": [1]}))
            old_contents = destination.read_bytes()
            with (
                patch.object(export_data.os, "replace", side_effect=PermissionError),
                self.assertRaises(PermissionError),
            ):
                self._export(folder, pd.DataFrame({"Value": [2]}))
            self.assertEqual(destination.read_bytes(), old_contents)
            self.assertEqual(list(folder.iterdir()), [destination])

    def _export(self, folder: Path, raw: pd.DataFrame) -> Path:
        export_data.export_binned_data_to_excel(
            folder,
            "recording.xlsx",
            pd.DataFrame({"Peak": [1]}),
            pd.DataFrame({"Signal": [2]}),
            raw,
        )
        return folder / "recording.xlsx"

    def test_raw_data_splits_in_order_at_configured_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = pd.DataFrame({"Value": range(5)})
            with patch.object(export_data, "EXCEL_MAX_DATA_ROWS", 2):
                workbook_path = self._export(folder, raw)

            workbook = load_workbook(workbook_path, read_only=True)
            try:
                self.assertEqual(
                    workbook.sheetnames,
                    ["Binned Data", "Raw Data", "Raw Data 2", "Raw Data 3"],
                )
                self.assertEqual(
                    [list(workbook[name].values) for name in workbook.sheetnames[1:]],
                    [
                        [("Value",), (0,), (1,)],
                        [("Value",), (2,), (3,)],
                        [("Value",), (4,)],
                    ],
                )
                self.assertEqual(
                    list(workbook["Binned Data"].values),
                    [("Peak",), (1,), (None,), (None,), ("Signal",), (2,)],
                )
            finally:
                workbook.close()

    def test_empty_and_exact_limit_keep_one_raw_sheet(self) -> None:
        for raw in (
            pd.DataFrame({"Value": pd.Series(dtype="int64")}),
            pd.DataFrame({"Value": [1, 2]}),
        ):
            with self.subTest(rows=len(raw)), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                with patch.object(export_data, "EXCEL_MAX_DATA_ROWS", 2):
                    workbook_path = self._export(folder, raw)
                workbook = load_workbook(workbook_path, read_only=True)
                try:
                    self.assertEqual(workbook.sheetnames, ["Binned Data", "Raw Data"])
                    self.assertEqual(
                        list(workbook["Raw Data"].values),
                        [("Value",), *[(v,) for v in raw["Value"].tolist()]],
                    )
                finally:
                    workbook.close()

    def test_failed_export_preserves_destination_and_removes_temporary_file(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            destination = self._export(folder, pd.DataFrame({"Value": [1]}))
            old_contents = destination.read_bytes()
            original_to_excel = pd.DataFrame.to_excel

            def fail_on_raw_sheet(
                frame: pd.DataFrame, writer: Any, *args: Any, **kwargs: Any
            ) -> None:
                if kwargs.get("sheet_name") == "Raw Data":
                    raise OSError("injected export failure")
                original_to_excel(frame, writer, *args, **kwargs)

            with patch.object(pd.DataFrame, "to_excel", new=fail_on_raw_sheet):
                with self.assertRaisesRegex(OSError, "injected export failure"):
                    self._export(folder, pd.DataFrame({"Value": [2]}))

            self.assertEqual(destination.read_bytes(), old_contents)
            self.assertEqual(list(folder.iterdir()), [destination])


if __name__ == "__main__":
    unittest.main()
