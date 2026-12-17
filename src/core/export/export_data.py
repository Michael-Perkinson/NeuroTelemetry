import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from src.core.logger import log_error, log_info
from src.core.respiratory.period_analysis import period_within_window

EXCEL_MAX_DATA_ROWS = 1_048_575


def summarize_peak_counts_per_window(
    valid_peak_times_all: list[float],
    updated_valid_periods: list[tuple[float, float]],
    time_windows: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    """
    Create a summary of valid respiratory periods and total peaks per time window.

    Returns a list of dictionaries suitable for DataFrame export.
    """
    summary_data = []
    peak_times = np.asarray(valid_peak_times_all, dtype=float)
    sorted_peak_times = np.sort(peak_times[np.isfinite(peak_times)])

    for window_start_time, window_end_time in time_windows:
        summary_data.append(
            {
                "Description": "Overall Time Window",
                "Start Time": window_start_time,
                "End Time": window_end_time,
                "Number of Peaks": None,
                "Duration (s)": window_end_time - window_start_time,
                "Peaks per Minute": None,
            }
        )

        for valid_start, valid_end in updated_valid_periods:
            if period_within_window(
                window_start_time, window_end_time, valid_start, valid_end
            ):
                if (
                    np.isfinite(valid_start)
                    and np.isfinite(valid_end)
                    and valid_start <= valid_end
                ):
                    num_valid_peaks = int(
                        np.searchsorted(sorted_peak_times, valid_end, side="right")
                        - np.searchsorted(sorted_peak_times, valid_start, side="left")
                    )
                elif valid_start > valid_end:
                    num_valid_peaks = 0
                else:
                    num_valid_peaks = sum(
                        valid_start <= peak <= valid_end
                        for peak in valid_peak_times_all
                    )
                duration = valid_end - valid_start
                ppm = (num_valid_peaks / duration) * 60 if duration > 0 else None

                summary_data.append(
                    {
                        "Description": "Valid Period",
                        "Start Time": valid_start,
                        "End Time": valid_end,
                        "Number of Peaks": num_valid_peaks,
                        "Duration (s)": duration,
                        "Peaks per Minute": ppm,
                    }
                )

    return summary_data


def insert_blank_rows(dataframes: list[pd.DataFrame], group_key: str) -> pd.DataFrame:
    """Insert blank rows between group changes (e.g., Period or Window)."""
    rows = []
    last_group = None
    for df in dataframes:
        if df.empty:
            continue
        current_group = df[group_key].iloc[0]
        if last_group is not None and current_group != last_group:
            rows.append(pd.DataFrame([[""] * len(df.columns)], columns=df.columns))
        rows.append(df)
        last_group = current_group
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_metrics_export_tables(
    all_metrics: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare per-bin, per-period, and per-window dataframes with spacing."""
    per_bin_rows, per_period_rows, per_window_rows = [], [], []

    for window_key, window_content in all_metrics.items():
        if window_key == "GlobalSummary":
            continue

        window_summary = window_content.get("WindowSummary", {})
        if window_summary:
            per_window_rows.append({"Window": window_key, **window_summary})

        for period_name, period_data in window_content.get("Periods", {}).items():
            binned_df = period_data.get("Binned", pd.DataFrame())

            if not binned_df.empty:
                binned_df = binned_df.copy()
                binned_df.insert(0, "Period", period_name)
                binned_df.insert(0, "Window", window_key)
                per_bin_rows.append(binned_df)
            else:
                continue

            period_summary = period_data.get("Summary", {})
            if period_summary:
                summary_df = pd.DataFrame(
                    [{"Window": window_key, "Period": period_name, **period_summary}]
                )
                per_period_rows.append(summary_df)

    per_bin_df = insert_blank_rows(per_bin_rows, "Period")
    per_period_df = insert_blank_rows(per_period_rows, "Window")
    per_window_df = pd.DataFrame(per_window_rows)

    return per_bin_df, per_period_df, per_window_df


def export_data_to_excel(
    summary_data: list[dict],
    all_metrics: dict,
    analysis_folder: Path,
    session_overall_df: pd.DataFrame | None = None,
    session_binned_df: pd.DataFrame | None = None,
    psd_results: dict[str, Any] | None = None,
) -> None:
    """Export data to Excel into the shared analysis folder alongside the graphs."""
    try:
        summary_df = pd.DataFrame(summary_data)
        global_summary = all_metrics.get("GlobalSummary", {})
        global_summary_df = (
            pd.DataFrame([global_summary]) if global_summary else pd.DataFrame()
        )
        psd_per_window_df = pd.DataFrame()
        psd_pooled_df = pd.DataFrame()
        psd_segment_summary_df = pd.DataFrame()
        if psd_results:
            psd_per_window_df = psd_results.get("per_window_psd", pd.DataFrame())
            psd_pooled_df = psd_results.get("pooled_psd", pd.DataFrame())
            psd_segment_summary_df = psd_results.get("segment_summary", pd.DataFrame())

        per_bin_df, per_period_df, per_window_df = build_metrics_export_tables(
            all_metrics
        )

        date_str = datetime.now().strftime("%Y%m%d")
        excel_path = analysis_folder / f"{analysis_folder.name}_{date_str}.xlsx"

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="Summary Data", index=False)

            start_row = 0
            for block_title, block_df in (
                ("Overall Session", session_overall_df),
                ("Binned", session_binned_df),
            ):
                if block_df is None or block_df.empty:
                    continue
                # Title row, then df one row below
                block_df.to_excel(
                    writer,
                    sheet_name="Atmospheric Pressure",
                    index=False,
                    startrow=start_row + 1,
                )
                ws = writer.sheets["Atmospheric Pressure"]
                ws.cell(row=start_row + 1, column=1).value = block_title
                start_row += len(block_df) + 3

            global_summary_df.to_excel(writer, sheet_name="Global Summary", index=False)
            per_bin_df.to_excel(writer, sheet_name="Per Bin", index=False)
            per_period_df.to_excel(writer, sheet_name="Per Period", index=False)
            per_window_df.to_excel(writer, sheet_name="Per Window", index=False)
            psd_per_window_df.to_excel(writer, sheet_name="PSD Per Window", index=False)
            psd_pooled_df.to_excel(writer, sheet_name="PSD Pooled", index=False)
            psd_segment_summary_df.to_excel(
                writer,
                sheet_name="PSD Segment Summary",
                index=False,
            )

        log_info(f"Exported to {excel_path}")

    except Exception as e:
        log_error(f"Export failed: {e}")
        raise


def export_binned_data_to_excel(
    output_folder: Path,
    excel_filename: str,
    peaks_binned: pd.DataFrame,
    signal_binned: pd.DataFrame,
    df_raw: pd.DataFrame,
):
    output_folder.mkdir(parents=True, exist_ok=True)
    out_file = output_folder / excel_filename
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".nt-", suffix=".xlsx", dir=output_folder
    )
    temporary_file = Path(temporary_name)

    try:
        with (
            os.fdopen(descriptor, "w+b") as handle,
            pd.ExcelWriter(cast(Any, handle), engine="openpyxl") as writer,
        ):
            # Peaks + signals (same sheet as before)
            peaks_binned.to_excel(
                writer, sheet_name="Binned Data", index=False, startrow=0
            )
            start_row = len(peaks_binned) + 3
            signal_binned.to_excel(
                writer, sheet_name="Binned Data", index=False, startrow=start_row
            )

            for sheet_number, start in enumerate(
                range(0, len(df_raw), EXCEL_MAX_DATA_ROWS), start=1
            ):
                sheet_name = (
                    "Raw Data" if sheet_number == 1 else f"Raw Data {sheet_number}"
                )
                df_raw.iloc[start : start + EXCEL_MAX_DATA_ROWS].to_excel(
                    writer, sheet_name=sheet_name, index=False
                )
            if df_raw.empty:
                df_raw.to_excel(writer, sheet_name="Raw Data", index=False)

        os.replace(temporary_file, out_file)
    finally:
        temporary_file.unlink(missing_ok=True)

    log_info(f"Exported binned + raw data to {out_file}")
