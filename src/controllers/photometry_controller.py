from datetime import datetime
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from src import __version__
from src.controllers.controller_helpers import (
    analysis_folder_for,
    data_loading_error_message,
    log_total_runtime,
    mark_run_failed,
    mark_run_finished,
    start_run_clock,
)
from src.core.export.export_data import (
    export_binned_data_to_excel,
)
from src.core.export.export_graphs import (
    export_full_time_range_plot,
)
from src.core.export.photometry_report_graphs import export_report_bundle
from src.core.ingestion.data_file_parser import (
    read_and_process_photometry_file,
    retrieve_telemetry_data,
)
from src.core.ingestion.telemetry_processing import (
    prepare_raw_data,
    process_telemetry_to_aligned_frame,
)
from src.core.logger import log_exception, log_info, resolve_log_callback
from src.core.output_paths import (
    analysis_output_location,
    output_path_exceeds_platform_budget,
)
from src.core.photometry.photometry_metrics import (
    bin_signal,
    combine_signal_bins,
    make_bin_edges,
    trim_to_window,
)
from src.core.photometry.photometry_peaks import analyse_photometry_peaks, bin_peaks
from src.core.photometry.photometry_report import DEFAULT_GAP_MIN, build_report
from src.core.respiratory.signal_processing import (
    compute_time_window,
    filter_df_by_time,
    get_time_bounds,
)
from src.core.run_manifest import write_run_config
from src.core.validation import require_positive_integer

MAIN_SIGNAL = "dFoF_465"


def photometry_analysis_folder(
    telemetry_path: Path, analysis_root: Path | None = None
) -> Path:
    """Return the canonical output folder for a photometry analysis."""
    return analysis_folder_for(telemetry_path, "PhotometryAnalysis", analysis_root)


def load_photometry_data(
    photometry_path: Path,
    telemetry_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load photometry and event files with logging + error context."""
    try:
        log_info(f"Loading photometry: {photometry_path}")
        log_info(f"Loading telemetry file: {telemetry_path}")
        photometry_df = read_and_process_photometry_file(photometry_path)
        telemetry_df = retrieve_telemetry_data(telemetry_path)
        log_info("Data loaded successfully.")
        return photometry_df, telemetry_df

    except Exception as e:
        log_exception(e)
        error_message = data_loading_error_message(
            [("Photometry", photometry_path), ("Telemetry", telemetry_path)],
            ["csv", "txt"],
        )
        raise RuntimeError(f"{error_message}\n\nReason: {e}") from e


def run_photometry_pipeline(
    telemetry_df: pd.DataFrame,
    photometry_df: pd.DataFrame,
    photometry_start_time: str,
    injection_sec: int,
    pre_min: int | float,
    post_min: int | float,
    bin_min: int | float,
    telemetry_path: Path,
    log_callback=None,
    analysis_root: Path | None = None,
    gap_min: float = DEFAULT_GAP_MIN,
    generate_report: bool = False,
) -> dict | None:
    """Run full analysis pipeline for photometry aligned to injection events."""
    validated_pre_min = require_positive_integer(pre_min, "pre_min")
    validated_post_min = require_positive_integer(post_min, "post_min")
    validated_bin_min = require_positive_integer(bin_min, "bin_min")
    validated_gap_min = float(gap_min)
    if not isfinite(validated_gap_min) or validated_gap_min < 0:
        raise ValueError("gap_min must be a finite non-negative number")
    log = resolve_log_callback(log_callback)
    start_time, date_str = start_run_clock()
    output_location = analysis_output_location(
        telemetry_path, "PhotometryAnalysis", analysis_root
    )
    analysis_folder = output_location.folder
    if output_path_exceeds_platform_budget(output_location):
        raise ValueError(
            "Analysis output path is too long for Windows. Choose a shorter "
            "output folder and retry."
        )
    analysis_folder.mkdir(parents=True, exist_ok=True)
    log(f"Output folder: {analysis_folder}")
    config_path = analysis_folder / f"analysis_config_{date_str}.json"
    metadata = {
        "ConfigSchemaVersion": 2,
        "RunDate": date_str,
        "PipelineVersion": __version__,
        "TelemetryFile": str(telemetry_path),
        "InjectionTime_s": injection_sec,
        "PreWindow_min": validated_pre_min,
        "PostWindow_min": validated_post_min,
        "BinSize_min": validated_bin_min,
        "InjectionGap_min": validated_gap_min,
        "FeverAnalysis": bool(generate_report),
        "PhotometryStartTime": photometry_start_time,
        "AlignTime": photometry_start_time,
        "AnalysisStatus": "started",
    }
    write_run_config(config_path, metadata)

    try:
        result = _run_photometry_steps(
            telemetry_df=telemetry_df,
            photometry_df=photometry_df,
            photometry_start_time=photometry_start_time,
            injection_sec=injection_sec,
            pre_min=validated_pre_min,
            post_min=validated_post_min,
            bin_min=validated_bin_min,
            telemetry_path=telemetry_path,
            gap_min=validated_gap_min,
            generate_report=generate_report,
            analysis_folder=analysis_folder,
            config_path=config_path,
            start_time=start_time,
            date_str=date_str,
            log=log,
        )
    except Exception as exc:
        mark_run_failed(config_path, metadata, exc)
        raise

    mark_run_finished(
        config_path, metadata, "no_data" if result is None else "complete"
    )
    return result


def _run_photometry_steps(
    *,
    telemetry_df: pd.DataFrame,
    photometry_df: pd.DataFrame,
    photometry_start_time: str,
    injection_sec: int,
    pre_min: int,
    post_min: int,
    bin_min: int,
    telemetry_path: Path,
    gap_min: float,
    generate_report: bool,
    analysis_folder: Path,
    config_path: Path,
    start_time: datetime,
    date_str: str,
    log,
) -> dict | None:
    """Execute photometry phases after the run manifest has been started."""
    file_base = telemetry_path.stem
    excel_filename = f"{file_base}_photometry_{date_str}.xlsx"

    log("Processing telemetry...")
    processed_telemetry = process_telemetry_to_aligned_frame(
        telemetry_df,
        behaviour_data=None,
        alignment_date_time=photometry_start_time,
        timeline_origin="alignment",
    )
    temp_value = processed_telemetry.get("Temp")
    activity_value = processed_telemetry.get("Activity")
    temp_data: pd.DataFrame = (
        temp_value if isinstance(temp_value, pd.DataFrame) else pd.DataFrame()
    )
    activity_data: pd.DataFrame = (
        activity_value if isinstance(activity_value, pd.DataFrame) else pd.DataFrame()
    )

    log("Processing photometry data...")
    photo_min_time, photo_max_time = get_time_bounds(photometry_df)
    window_start, window_end = compute_time_window(
        photo_min_time, photo_max_time, injection_sec, pre_min, post_min
    )
    photometry_df = filter_df_by_time(
        photometry_df, window_start, window_end
    ).reset_index(drop=True)
    trimmed_temp_data = trim_to_window(temp_data, window_start, window_end)
    trimmed_activity_data = trim_to_window(activity_data, window_start, window_end)
    temp_data = (
        trimmed_temp_data
        if isinstance(trimmed_temp_data, pd.DataFrame)
        else pd.DataFrame()
    )
    activity_data = (
        trimmed_activity_data
        if isinstance(trimmed_activity_data, pd.DataFrame)
        else pd.DataFrame()
    )

    if photometry_df.empty:
        log("Photometry data is empty after time-window trimming; aborting.")
        return None

    per_peak_df, peak_times, summary = analyse_photometry_peaks(
        photometry_df, main_signal_col=MAIN_SIGNAL
    )
    df_raw = prepare_raw_data(photometry_df, temp_data, activity_data, injection_sec)
    report_frame = df_raw.copy()
    if "dFoF_405" in photometry_df.columns and not report_frame.empty:
        report_frame["dFoF_405"] = np.interp(
            report_frame["TimeRel"],
            photometry_df["TimeSinceReference"] - injection_sec,
            photometry_df["dFoF_405"],
            left=np.nan,
            right=np.nan,
        )
    report = None
    report_paths = None
    report_error = None
    if generate_report:
        if df_raw.empty:
            report_error = "no aligned raw data available for fever analysis"
            log(f"Fever analysis skipped: {report_error}")
        else:
            try:
                log("Building fever analysis report...")
                report = build_report(
                    report_frame,
                    pre_min=float(pre_min),
                    post_min=float(post_min),
                    gap_min=float(gap_min),
                    provenance={
                        "source_telemetry": str(telemetry_path),
                        "injection_sec": float(injection_sec),
                        "photometry_start_time": photometry_start_time,
                        "pipeline_version": __version__,
                    },
                )
                report_folder = analysis_folder / f"report_{date_str}"
                report_paths = export_report_bundle(report, report_folder)
                log(f"Saved fever report: {report_folder}")
            except Exception as exc:
                report_error = f"{type(exc).__name__}: {exc}"
                log(
                    "Fever analysis failed; continuing with core outputs: "
                    f"{report_error}"
                )

    log("Summarizing data...")
    bin_edges = make_bin_edges(pre_min, post_min, bin_min)
    photometry_binned = bin_signal(photometry_df, bin_edges, MAIN_SIGNAL, injection_sec)
    temp_binned = bin_signal(temp_data, bin_edges, "Temp", injection_sec)
    activity_binned = bin_signal(activity_data, bin_edges, "Activity", injection_sec)
    peaks_binned = bin_peaks(per_peak_df, bin_edges, injection_sec)
    signal_binned = combine_signal_bins(photometry_binned, temp_binned, activity_binned)

    log("Creating output folders...")
    full_trace_folder = analysis_folder / "full_trace"
    full_trace_folder.mkdir(parents=True, exist_ok=True)
    log("Exporting full time-range plot...")
    export_full_time_range_plot(
        photometry_df,
        temp_data,
        activity_data,
        peak_times,
        [],
        window_start,
        window_end,
        "Injection Window",
        str(full_trace_folder),
        file_base,
        main_signal_col=MAIN_SIGNAL,
        main_signal_label="Photometry",
    )

    try:
        log("Saving Excel output...")
        export_binned_data_to_excel(
            output_folder=analysis_folder,
            excel_filename=excel_filename,
            peaks_binned=peaks_binned,
            signal_binned=signal_binned,
            df_raw=df_raw,
        )
    except Exception as exc:
        log(f"Failed to save Excel output: {exc}")
        raise
    log_total_runtime(log, start_time)
    return {
        "summary": summary,
        "per_peak_df": per_peak_df,
        "signal_binned": signal_binned,
        "peaks_binned": peaks_binned,
        "analysis_folder": analysis_folder,
        "excel_path": analysis_folder / excel_filename,
        "config_path": config_path,
        "report": report,
        "report_paths": report_paths,
        "report_error": report_error,
    }
