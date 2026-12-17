"""Characterize the photometry workbook before adding overflow sheets."""

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from src.core.export.export_data import export_binned_data_to_excel


def test_single_sheet_photometry_workbook(tmp_path: Path) -> None:
    raw = pd.DataFrame({"TimeRel": [-1, 0, 1], "Temp": [36.5, None, 37.0]})
    export_binned_data_to_excel(
        tmp_path,
        "recording.xlsx",
        pd.DataFrame({"Peaks": [2]}),
        pd.DataFrame({"Mean": [0.25]}),
        raw,
    )
    book = load_workbook(tmp_path / "recording.xlsx", read_only=True)
    try:
        assert book.sheetnames == ["Binned Data", "Raw Data"]
        assert list(book["Binned Data"].values) == [
            ("Peaks",),
            (2,),
            (None,),
            (None,),
            ("Mean",),
            (0.25,),
        ]
        assert list(book["Raw Data"].values) == [
            ("TimeRel", "Temp"),
            (-1, 36.5),
            (0, None),
            (1, 37),
        ]
    finally:
        book.close()
