from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.controllers.controller_helpers import (
    analysis_folder_for,
    data_loading_error_message,
    log_total_runtime,
    mark_run_failed,
    mark_run_finished,
    start_run_clock,
)
from src.core.export.export_data import (
    export_data_to_excel,
    summarize_peak_counts_per_window,
)
from src.core.export.export_graphs import (
    export_behavior_plots_per_window,
    export_full_time_range_plot,
)
from src.core.file_utilities import create_folders_for_graphs
from src.core.ingestion.data_file_parser import retrieve_telemetry_data
from src.core.ingestion.event_file_parser import (
    classify_behaviour_windows,
    read_and_process_event_file,
    select_fully_covered_ranges,
    structure_behaviour_events,
)
from src.core.ingestion.telemetry_processing import (
    ProcessedTelemetry,
    process_telemetry_to_aligned_frame,
    require_signal_frame,
)
from src.core.logger import log_exception, log_info, resolve_log_callback
from src.core.output_paths import (
    analysis_output_location,
    output_path_exceeds_platform_budget,
)
from src.core.respiratory.peak_detection import analyse_peaks
from src.core.respiratory.period_analysis import (
    compute_respiratory_metrics_for_periods,
    find_valid_periods,
    make_window_key,
)
from src.core.respiratory.respiratory_metrics import (
    compute_atm_pressure_session_summary,
    compute_atm_pressure_time_bins,
)
from src.core.respiratory.respiratory_psd_analysis import (
    analyze_ttot_psd,
    default_psd_manifest_fields,
    export_ttot_traces,
    plot_psd_results,
)
from src.core.respiratory.signal_processing import get_time_bounds
from src.core.run_manifest import write_run_config
from src.core.validation import require_positive_integer

PRESSURE_PLOT_SIGNAL = {
    "main_signal_col": "SmoothedPressure",
    "main_signal_label": "Pressure",
}


def load_pressure_data(
    telemetry_path: Path,
    event_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load telemetry and event data from disk into DataFrames."""
    try:
        log_info(f"Loading telemetry: {telemetry_path}")
        log_info(f"Loading event file: {event_path}")
        telemetry_df = retrieve_telemetry_data(telemetry_path)
        event_df = read_and_process_event_file(event_path)
        log_info("Data loaded successfully.")
        return telemetry_df, event_df

    except Exception as e:
        log_exception(e)
        error_message = data_loading_error_message(
            [("Telemetry", telemetry_path), ("Event", event_path)],
            ["csv", "txt", "ascii"],
        )
        raise RuntimeError(error_message) from e


def pressure_analysis_folder(
    output_path: Path, analysis_root: Path | None = None
) -> Path:
    """Return the canonical output folder for a pressure analysis."""
    return analysis_folder_for(output_path, "PressureAnalysis", analysis_root)


def _build_pressure_metadata(
    *,
    date_str: str,
    behaviour_to_plot: str,
    video_time: str,
    output_path: Path,
    bin_size_sec: int,
    atm_bin_size_sec: int,
    export_atm_summary: bool,
    event_path: Path | None,
) -> dict:
    """Build the stable manifest fields shared by every pressure run."""
    metadata = {
        "ConfigSchemaVersion": 3,
        "RunDate": date_str,
        "BehaviourToPlot": behaviour_to_plot,
        "VideoStartTime": video_time,
        "VideoTime": video_time,
        "AlignmentMethod": "absolute_video_start",
        "AnalysisStatus": "started",
        "TelemetryFile": str(output_path.resolve()),
        "BinSize_s": bin_size_sec,
        "AtmPressureBinSize_s": atm_bin_size_sec,
        "ExportAtmPressureSummary": export_atm_summary,
        **default_psd_manifest_fields(),
    }
    if event_path is not None:
        metadata["EventFile"] = str(event_path.resolve())
    return metadata


def _update_pressure_coverage_metadata(
    metadata: dict,
    processed_data: ProcessedTelemetry,
    coverage: list[dict],
    min_time: float,
    max_time: float,
) -> Counter:
    """Add coverage diagnostics to a pressure run manifest."""
    metadata["TelemetryFirstValidTimestamp"] = processed_data[
        "FirstValidTimestamp"
    ].isoformat()
    metadata["TelemetryCoverageStart_s"] = float(min_time)
    metadata["TelemetryCoverageEnd_s"] = float(max_time)
    metadata["TelemetryContinuousCoverageIntervals_s"] = processed_data[
        "PressureCoverageIntervals"
    ]
    metadata["TelemetryCoverageMaxGap_s"] = processed_data[
        "PressureCoverageMaxGapSeconds"
    ]
    metadata["TelemetryAnalyzableIntervals_s"] = processed_data[
        "PressureAnalyzableIntervals"
    ]
    metadata["PressureFilterEdgeMargin_s"] = processed_data[
        "PressureFilterEdgeMarginSeconds"
    ]
    coverage_counts = Counter(record["status"] for record in coverage)
    metadata["BehaviourCoverageCounts"] = dict(coverage_counts)
    metadata["BehaviourCoverage"] = coverage
    return coverage_counts


def _log_behaviour_coverage(
    coverage: list[dict], coverage_counts: Counter, log
) -> None:
    """Log coverage totals and the reason each excluded instance was dropped."""
    log(
        "Behavior coverage: "
        + ", ".join(
            f"{status}={coverage_counts.get(status, 0)}"
            for status in (
                "fully_covered",
                "partially_covered",
                "unavailable",
                "filtered",
            )
        )
    )
    for record in coverage:
        if record["status"] != "fully_covered":
            start_label = (
                "missing" if record["start"] is None else f"{record['start']:.3f}s"
            )
            end_label = "missing" if record["end"] is None else f"{record['end']:.3f}s"
            log(
                f"Behavior instance {record['instance']} excluded: "
                f"{record['status']} ({record['reason']}; "
                f"{start_label} to {end_label})."
            )


def _finish_without_windows(
    analysis_folder: Path, date_str: str, config_path: Path, metadata: dict, log
) -> None:
    """Close the manifest and leave a marker when no window is analysable."""
    mark_run_finished(config_path, metadata, "no_eligible_windows")
    no_results_path = analysis_folder / f"NO_RESULTS_{date_str}.txt"
    no_results_path.write_text(
        "No fully covered eligible behavior windows were available.\n"
        f"See logs/{config_path.name} for coverage details.\n",
        encoding="utf-8",
    )
    log("No fully covered eligible time windows found.")
    log(f"No-results marker: {no_results_path}")


def _compute_atm_summaries(
    pressure_data: pd.DataFrame,
    atm_pressure_data: pd.DataFrame,
    atm_bin_size_sec: int,
    log,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarise atmospheric pressure over the session and in time bins."""
    log("Computing atmospheric pressure session summary...")
    atm_overall_df = compute_atm_pressure_session_summary(
        atm_pressure_data=atm_pressure_data,
    )
    atm_binned_df = compute_atm_pressure_time_bins(
        pressure_data=pressure_data,
        atm_pressure_data=atm_pressure_data,
        bin_size_sec=atm_bin_size_sec,
    )
    log(f"Atm overall: {atm_overall_df.shape}, binned: {atm_binned_df.shape}")
    return atm_overall_df, atm_binned_df


def _export_pressure_plots(
    *,
    analysis_folder: Path,
    pressure_data: pd.DataFrame,
    temp_data: pd.DataFrame,
    activity_data: pd.DataFrame,
    atm_pressure_data: pd.DataFrame,
    valid_peak_times_all: list[float],
    valid_pre_peak_times_all: list[float],
    min_time: float,
    max_time: float,
    time_windows: list[tuple[float, float]],
    behaviour_to_plot: str,
    log,
) -> None:
    """Write the full-trace plot and one plot per analysed behaviour window."""
    log("Creating output folders...")
    html_folder, svg_folder, full_trace_folder, base_name = create_folders_for_graphs(
        analysis_folder
    )

    log("Exporting full time-range plot...")
    export_full_time_range_plot(
        pressure_data,
        temp_data,
        activity_data,
        valid_peak_times_all,
        valid_pre_peak_times_all,
        min_time,
        max_time,
        behaviour_to_plot,
        str(full_trace_folder),
        base_name,
        **PRESSURE_PLOT_SIGNAL,
        atm_pressure_data=atm_pressure_data,
        behavior_windows=time_windows,
    )

    log("Exporting per-behavior plots...")
    export_behavior_plots_per_window(
        time_windows,
        pressure_data,
        temp_data,
        activity_data,
        valid_peak_times_all,
        valid_pre_peak_times_all,
        behaviour_to_plot,
        str(html_folder),
        str(svg_folder),
        base_name,
        **PRESSURE_PLOT_SIGNAL,
    )


def run_pressure_pipeline(
    telemetry_df: pd.DataFrame,
    event_df: pd.DataFrame,
    behaviour_to_plot: str,
    video_time: str,
    bin_size_sec: int | float,
    output_path: Path,
    atm_bin_size_sec: int | float = 300,
    export_atm_summary: bool = True,
    log_callback=None,
    analysis_root: Path | None = None,
    event_path: Path | None = None,
) -> dict | None:
    """Run full analysis pipeline for pressure telemetry aligned to behaviors."""

    validated_bin_size_sec = require_positive_integer(bin_size_sec, "bin_size_sec")
    validated_atm_bin_size_sec = require_positive_integer(
        atm_bin_size_sec, "atm_bin_size_sec"
    )
    log = resolve_log_callback(log_callback)

    start_time, date_str = start_run_clock()
    output_location = analysis_output_location(
        output_path, "PressureAnalysis", analysis_root
    )
    analysis_folder = output_location.folder
    if output_path_exceeds_platform_budget(output_location):
        raise ValueError(
            "Analysis output path is too long for Windows. Choose a shorter "
            "output folder and retry."
        )
    analysis_folder.mkdir(parents=True, exist_ok=True)
    log(f"Output folder: {analysis_folder}")

    metadata = _build_pressure_metadata(
        date_str=date_str,
        behaviour_to_plot=behaviour_to_plot,
        video_time=video_time,
        output_path=output_path,
        bin_size_sec=validated_bin_size_sec,
        atm_bin_size_sec=validated_atm_bin_size_sec,
        export_atm_summary=export_atm_summary,
        event_path=event_path,
    )

    logs_folder = analysis_folder / "logs"
    logs_folder.mkdir(parents=True, exist_ok=True)
    config_path = logs_folder / f"analysis_config_{date_str}.json"
    write_run_config(config_path, metadata)

    try:
        result = _run_pressure_steps(
            telemetry_df=telemetry_df,
            event_df=event_df,
            behaviour_to_plot=behaviour_to_plot,
            video_time=video_time,
            bin_size_sec=validated_bin_size_sec,
            atm_bin_size_sec=validated_atm_bin_size_sec,
            export_atm_summary=export_atm_summary,
            analysis_folder=analysis_folder,
            date_str=date_str,
            config_path=config_path,
            metadata=metadata,
            start_time=start_time,
            log=log,
        )
        if result is not None:
            mark_run_finished(config_path, metadata, "complete")
    except Exception as e:
        mark_run_failed(config_path, metadata, e)
        raise

    return result


def _run_pressure_steps(
    *,
    telemetry_df: pd.DataFrame,
    event_df: pd.DataFrame,
    behaviour_to_plot: str,
    video_time: str,
    bin_size_sec: int,
    atm_bin_size_sec: int,
    export_atm_summary: bool,
    analysis_folder: Path,
    date_str: str,
    config_path: Path,
    metadata: dict,
    start_time: datetime,
    log,
) -> dict | None:
    """Execute pressure phases after the run manifest has been started."""
    log("Preparing behavior data...")
    behaviour_data = structure_behaviour_events(event_df)

    log("Processing telemetry...")
    processed_data = process_telemetry_to_aligned_frame(
        telemetry_df,
        behaviour_data,
        video_time,
        timeline_origin="alignment",
    )

    pressure_data = require_signal_frame(processed_data, "Pressure")
    temp_data = require_signal_frame(processed_data, "Temp")
    activity_data = require_signal_frame(processed_data, "Activity")
    atm_pressure_data = require_signal_frame(processed_data, "AtmPressure")
    n_atm = len(atm_pressure_data)
    log(f"AtmPressure data: {n_atm} rows, empty={atm_pressure_data.empty}")

    behaviour_data = processed_data.get("Behaviours", {})
    new_reference_timestamp = processed_data["ReferenceTimestamp"]
    metadata["TelemetryReferenceTime"] = new_reference_timestamp.isoformat()

    min_time, max_time = get_time_bounds(pressure_data)
    coverage = classify_behaviour_windows(
        behaviour_to_plot,
        behaviour_data,
        telemetry_bounds=(min_time, max_time),
        telemetry_intervals=processed_data["PressureAnalyzableIntervals"],
    )
    coverage_counts = _update_pressure_coverage_metadata(
        metadata, processed_data, coverage, min_time, max_time
    )
    write_run_config(config_path, metadata)

    if coverage:
        _log_behaviour_coverage(coverage, coverage_counts, log)
    elif behaviour_to_plot not in behaviour_data:
        available = sorted(behaviour_data)
        metadata["BehaviourSelectionStatus"] = "label_not_found"
        metadata["AvailableBehaviours"] = available
        write_run_config(config_path, metadata)
        log(
            f"Behavior label {behaviour_to_plot!r} was not found. "
            f"Available labels: {available or 'none'}."
        )

    log("Selecting time windows...")
    time_windows = select_fully_covered_ranges(coverage)

    if not time_windows:
        _finish_without_windows(analysis_folder, date_str, config_path, metadata, log)
        return None

    log(f"Found {len(time_windows)} time windows.")
    log("Analyzing shoulders...")

    results = {
        make_window_key(start, end): analyse_peaks(
            time_windows=[(start, end)],
            pressure_data=pressure_data,
        )
        for start, end in time_windows
    }

    log("Extracting peak timings...")
    log("Finding valid periods...")
    (
        valid_peak_times_all,
        valid_pre_peak_times_all,
        updated_valid_periods,
        window_periods,
    ) = find_valid_periods(
        results,
        pressure_data,
        time_windows,
    )

    log("Computing respiratory metrics...")
    all_metrics = compute_respiratory_metrics_for_periods(
        window_periods,
        pressure_data,
        temp_data,
        activity_data,
        time_windows,
        bin_size_sec,
    )

    atm_overall_df = None
    atm_binned_df = None
    if export_atm_summary:
        atm_overall_df, atm_binned_df = _compute_atm_summaries(
            pressure_data, atm_pressure_data, atm_bin_size_sec, log
        )

    summary_data = summarize_peak_counts_per_window(
        valid_peak_times_all, updated_valid_periods, time_windows
    )

    _export_pressure_plots(
        analysis_folder=analysis_folder,
        pressure_data=pressure_data,
        temp_data=temp_data,
        activity_data=activity_data,
        atm_pressure_data=atm_pressure_data,
        valid_peak_times_all=valid_peak_times_all,
        valid_pre_peak_times_all=valid_pre_peak_times_all,
        min_time=min_time,
        max_time=max_time,
        time_windows=time_windows,
        behaviour_to_plot=behaviour_to_plot,
        log=log,
    )

    log("Computing Ttot variability PSD...")
    psd_export_folder = analysis_folder / "PSD"
    psd_results = analyze_ttot_psd(
        window_periods=window_periods,
        output_folder=psd_export_folder,
        log=log,
    )
    plot_psd_results(psd_results, psd_export_folder, show=False, log=log)

    log("Saving Excel output...")
    export_data_to_excel(
        summary_data,
        all_metrics,
        analysis_folder,
        session_overall_df=atm_overall_df,
        session_binned_df=atm_binned_df,
        psd_results=psd_results,
    )

    log("Exporting Ttot breath-by-breath traces...")
    ttot_export_folder = analysis_folder / "Ttot_Traces"
    export_ttot_traces(
        window_periods=window_periods, output_folder=ttot_export_folder, log=log
    )

    log_total_runtime(log, start_time)

    return {
        "summary": summary_data,
        "metrics": all_metrics,
        "psd": psd_results,
        "analysis_folder": analysis_folder,
        "time_windows": time_windows,
        "behaviour_coverage": coverage,
        "config_path": config_path,
    }
