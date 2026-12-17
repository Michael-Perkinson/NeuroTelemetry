from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.signal import welch
from scipy.signal.windows import hamming

from src.core.validation import require_non_negative_integer, require_positive_integer

DEFAULT_PSD_RESAMPLE_HZ: float = 10.0  # Hz
DEFAULT_PSD_SEGMENT_SECONDS: float = 50.0  # s — Nico: 50 s keeps segments stationary
DEFAULT_PSD_END_TRIM_SAMPLES: int = 10  # Nico: drop first/last 10 samples per period
DEFAULT_PSD_WELCH_WINDOWS: int = 3  # Nico comparison window length: round(N / 3)
DEFAULT_PSD_OVERLAP_FRACTION: float = 0.5
DEFAULT_PSD_NFFT: int = 2048  # Nico: zero-pad to 2048 for smooth curve
DEFAULT_PSD_SMOOTH_NPERSEG: int = (
    100  # Nico: fixed 100-sample window for saved/averaged PSD
)
DEFAULT_PSD_AUC_BAND_HZ: float = 0.25  # ±Hz around fmax
DEFAULT_PSD_WINDOW: str = "hamming"
DEFAULT_PSD_DRIFT_R2_THRESHOLD: float = 0.3  # segments with linear-trend R2 above
# this are flagged as drift-dominated (see _segment_drift_r2)
PSD_METRIC = "Ttot"
PSD_WINDOW_SAMPLING = "symmetric"
PSD_AUC_BAND_STATUS = "Exploratory mouse adaptation"

SEGMENT_PSD_COLUMNS = ["Window", "Period", "SegmentIndex", "Frequency_Hz", "PSD"]
WINDOW_PSD_COLUMNS = ["Window", "Frequency_Hz", "PSD"]
SEGMENT_SUMMARY_COLUMNS = [
    "Window",
    "Period",
    "SegmentIndex",
    "SegmentStart_s",
    "SegmentEnd_s",
    "SegmentDuration_s",
    "RawBreaths",
    "ResampledPoints",
    "ResampleHz",
    "MeanTtot_s",
    "DriftR2",
    "DriftDominated",
]
RESAMPLED_TRACE_COLUMNS = [
    "Window",
    "Period",
    "SegmentIndex",
    "SegmentTime_s",
    "AbsoluteTime_s",
    "Ttot_s",
]
WINDOW_METRICS_COLUMNS = [
    "Window",
    "fmax_Hz",
    "PSDmax_s2_per_Hz",
    "AUC_s2",
    "n_segments",
    "NominalWelchResolution_Hz",
    "QC_Warning",
]
REJECTION_COLUMNS = [
    "Window",
    "Period",
    "RejectionReason",
    "PeriodDuration_s",
    "RawBreaths",
    "SegmentIndex",
]


def default_psd_manifest_fields() -> dict[str, Any]:
    """Describe the default Ttot PSD settings for a pressure run manifest."""
    return {
        "PSDMetric": PSD_METRIC,
        "PSDResampleHz": DEFAULT_PSD_RESAMPLE_HZ,
        "PSDSegmentDuration_s": DEFAULT_PSD_SEGMENT_SECONDS,
        "PSDEndTrimSamples": DEFAULT_PSD_END_TRIM_SAMPLES,
        "PSDWelchSmoothNperseg": DEFAULT_PSD_SMOOTH_NPERSEG,
        "PSDWelchComparisonDivisor": DEFAULT_PSD_WELCH_WINDOWS,
        "PSDWelchOverlapFraction": DEFAULT_PSD_OVERLAP_FRACTION,
        "PSDWelchWindow": DEFAULT_PSD_WINDOW,
        "PSDWelchWindowSampling": PSD_WINDOW_SAMPLING,
        "PSDNominalWelchResolutionHz": (
            DEFAULT_PSD_RESAMPLE_HZ / DEFAULT_PSD_SMOOTH_NPERSEG
        ),
        "PSDMeanCentered": True,
        "PSDDetrended": False,
        "PSDNFFT": DEFAULT_PSD_NFFT,
        "PSDAUCBandHz": DEFAULT_PSD_AUC_BAND_HZ,
        "PSDAUCBandStatus": PSD_AUC_BAND_STATUS,
    }


# Internal helpers


def _fmax_high_warn_hz(resample_hz: float) -> float:
    """Return the near-Nyquist warning threshold for a sample rate."""
    return resample_hz / 2 * 0.8


def _rejection_row(
    window_key: str,
    period_name: str,
    reason: str,
    period_duration: float,
    raw_breaths: int,
    segment_index: int | float,
) -> dict[str, Any]:
    """Build one rejection record with the stable exported column order."""
    return {
        "Window": window_key,
        "Period": period_name,
        "RejectionReason": reason,
        "PeriodDuration_s": period_duration,
        "RawBreaths": raw_breaths,
        "SegmentIndex": segment_index,
    }


def _concat_or_empty(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    """Concatenate result frames, or return an empty frame with ``columns``."""
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame(columns=columns)


def _segment_psd_frame(
    window_key: str,
    period_name: str,
    segment_idx: int,
    freq_hz: np.ndarray,
    psd: np.ndarray,
) -> pd.DataFrame:
    """Build the long-format PSD curve for one resampled segment."""
    return pd.DataFrame(
        {
            "Window": window_key,
            "Period": period_name,
            "SegmentIndex": segment_idx,
            "Frequency_Hz": freq_hz,
            "PSD": psd,
        }
    )


def _sanitize_peak_times(peak_times: pd.Series) -> np.ndarray:
    """Return finite, strictly increasing peak timestamps."""
    peaks = np.asarray(peak_times, dtype=float)
    peaks = peaks[np.isfinite(peaks)]
    if peaks.size < 2:
        return np.array([], dtype=float)
    return np.unique(peaks)


def _build_ttot_trace(period: dict[str, Any]) -> pd.DataFrame:
    """Create a clean breath-by-breath Ttot trace from period peak times."""
    peak_times = _sanitize_peak_times(period["peak_times"])
    if peak_times.size < 2:
        return pd.DataFrame(columns=["TimeOfBreath_s", "Ttot_s"])

    trace = pd.DataFrame(
        {
            "TimeOfBreath_s": peak_times[:-1],
            "Ttot_s": np.diff(peak_times),
        }
    )
    trace = trace.replace([np.inf, -np.inf], np.nan).dropna()
    trace = trace[trace["Ttot_s"] > 0].copy()
    trace = trace.drop_duplicates(subset="TimeOfBreath_s", keep="first")
    trace = trace.sort_values("TimeOfBreath_s").reset_index(drop=True)
    if trace.empty:
        return trace

    monotonic_mask = np.concatenate(
        ([True], np.diff(trace["TimeOfBreath_s"].to_numpy(dtype=float)) > 0)
    )
    return trace.loc[monotonic_mask].reset_index(drop=True)


def _trim_period_ends(trace_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """Drop the first and last n_samples breaths from a period trace.

    Nico trims 10 samples each end to remove edge instability before
    segmenting, avoiding the need for any HP filter or detrend.
    """
    if len(trace_df) <= 2 * n_samples:
        return pd.DataFrame(columns=trace_df.columns)
    return trace_df.iloc[n_samples : len(trace_df) - n_samples].reset_index(drop=True)


class _PeriodRejection(NamedTuple):
    reason: str
    period_duration: float
    raw_breaths: int


def _prepare_period_segments(
    period: dict[str, Any], end_trim_samples: int, segment_seconds: float
) -> tuple[pd.DataFrame, list[tuple[float, float]], float, int] | _PeriodRejection:
    """Build, end-trim, and segment one period's Ttot trace.

    Returns the trimmed trace, its segment bounds, its duration, and its breath
    count, or the reason the period cannot contribute any segment.
    """
    trace_df = _build_ttot_trace(period)
    if trace_df.empty:
        return _PeriodRejection("no valid breaths after sanitization", np.nan, 0)

    # Trim period ends before segmenting (Nico: 10 samples each end)
    trace_df = _trim_period_ends(trace_df, end_trim_samples)
    if trace_df.empty:
        return _PeriodRejection(
            f"too few breaths after trimming {end_trim_samples} samples each end",
            np.nan,
            0,
        )

    trace_start = float(trace_df["TimeOfBreath_s"].iloc[0])
    trace_end = float(trace_df["TimeOfBreath_s"].iloc[-1])
    period_duration = trace_end - trace_start
    n_raw_breaths = len(trace_df)

    segment_bounds = _get_segment_bounds(trace_start, trace_end, segment_seconds)
    if not segment_bounds:
        return _PeriodRejection(
            f"period too short for one {segment_seconds:.0f}s segment "
            f"({period_duration:.1f}s after trimming)",
            round(period_duration, 2),
            n_raw_breaths,
        )
    return trace_df, segment_bounds, period_duration, n_raw_breaths


def _get_segment_bounds(
    start_time: float,
    end_time: float,
    segment_seconds: float,
) -> list[tuple[float, float]]:
    """Split a trace span into successive contiguous fixed-length segments."""
    total_duration = end_time - start_time
    if total_duration < segment_seconds:
        return []
    n_segments = int(total_duration // segment_seconds)
    return [
        (
            start_time + i * segment_seconds,
            start_time + (i + 1) * segment_seconds,
        )
        for i in range(n_segments)
    ]


def _resample_segment(
    trace_df: pd.DataFrame,
    segment_start: float,
    segment_seconds: float,
    resample_hz: float,
) -> pd.DataFrame | None:
    """Resample a Ttot trace segment with cubic spline interpolation.

    Uses one breath of padding on either side of the segment boundary so the
    spline never extrapolates. Returns None if coverage is insufficient or if
    the spline produces any NaN.

    No HP filter or detrend is applied here — Nico's approach is to trim
    period ends (removing edge instability) and then mean-subtract inline
    in the Welch call. This preserves the low-frequency content including
    the ~0.02 Hz peak that a 0.02 Hz HP filter would destroy.
    """
    times = trace_df["TimeOfBreath_s"].to_numpy(dtype=float)
    values = trace_df["Ttot_s"].to_numpy(dtype=float)
    if times.size < 4:
        return None

    segment_end = segment_start + segment_seconds
    resampled_time = segment_start + np.arange(
        0.0, segment_seconds, 1.0 / resample_hz, dtype=float
    )

    idx_start = int(np.searchsorted(times, segment_start, side="left"))
    idx_end = int(np.searchsorted(times, segment_end, side="right"))
    lo = max(0, idx_start - 1)
    hi = min(times.size, idx_end + 1)

    segment_times = times[lo:hi]
    segment_values = values[lo:hi]

    if segment_times.size < 4:
        return None
    if segment_times[0] > resampled_time[0] or segment_times[-1] < resampled_time[-1]:
        return None

    spline = CubicSpline(segment_times, segment_values, extrapolate=False)
    resampled_ttot = spline(resampled_time)
    if not np.isfinite(resampled_ttot).all() or np.any(resampled_ttot <= 0):
        return None

    return pd.DataFrame(
        {
            "SegmentTime_s": resampled_time - segment_start,
            "AbsoluteTime_s": resampled_time,
            "Ttot_s": resampled_ttot,
        }
    )


def _segment_drift_r2(time_s: np.ndarray, values: np.ndarray) -> float:
    """R² of a linear trend fit, i.e. the fraction of segment variance explained
    by drift rather than oscillation.

    No detrending is applied before the Welch PSD (see _resample_segment), so a
    segment dominated by linear drift will have its PSD dominated by near-DC
    power instead of any genuine respiratory oscillation. This is used purely
    as a QC flag — it never alters the PSD/fmax computation itself.
    """
    total_ss = float(np.sum((values - values.mean()) ** 2))
    if total_ss == 0.0:
        return 0.0
    slope, intercept = np.polyfit(time_s, values, deg=1)
    residuals = values - (slope * time_s + intercept)
    residual_ss = float(np.sum(residuals**2))
    return max(0.0, 1.0 - residual_ss / total_ss)


def _compute_welch_psd(
    signal: np.ndarray,
    resample_hz: float,
    smooth_nperseg: int,
    overlap_fraction: float,
    nfft: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD using MATLAB-compatible Hamming windows.

    Nico uses a fixed 100-sample window (not signal_length/3) with 50%
    overlap and nfft=2048 for the averaged PSD. This gives a smooth curve
    on a fine frequency grid via zero-padding. Mean is subtracted
    inline before the Welch call rather than via a separate centering step.
    """
    if signal.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    nperseg = min(smooth_nperseg, signal.size)
    if nperseg < 2:
        return np.array([], dtype=float), np.array([], dtype=float)
    if not 0 <= overlap_fraction < 1:
        raise ValueError("Welch overlap fraction must be in [0, 1).")
    if nfft < nperseg:
        raise ValueError("NFFT must be at least as large as the Welch window.")
    noverlap = int(round(nperseg * overlap_fraction))
    if noverlap >= nperseg:
        raise ValueError("Welch overlap must be smaller than the window length.")
    centered = signal - float(np.mean(signal))
    freq_hz, psd = welch(
        centered,
        fs=resample_hz,
        window=hamming(nperseg, sym=True),
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=False,
        scaling="density",
    )
    return freq_hz, psd


def _extract_psd_metrics(
    freq_hz: np.ndarray,
    mean_psd: np.ndarray,
    auc_band: float,
) -> dict[str, float]:
    """Extract fmax, PSDmax, and AUC (±auc_band Hz) from a mean PSD curve."""
    idx = int(np.argmax(mean_psd))
    fmax = float(freq_hz[idx])
    PSDmax = float(mean_psd[idx])
    mask = (freq_hz >= fmax - auc_band) & (freq_hz <= fmax + auc_band)
    AUC = (
        float(simpson(mean_psd[mask], x=freq_hz[mask])) if np.sum(mask) > 1 else np.nan
    )
    return {"fmax": fmax, "PSDmax": PSDmax, "AUC": AUC}


def _psd_curve_table(
    key_name: str,
    key_value: str,
    freq_hz: np.ndarray,
    psd_arrays: list[np.ndarray],
) -> pd.DataFrame:
    """Build a long-format mean PSD DataFrame for one summary group."""
    if not psd_arrays:
        cols = ([key_name] if key_name else []) + ["Frequency_Hz", "PSD"]
        return pd.DataFrame(columns=cols)
    mean_psd = np.mean(np.vstack(psd_arrays), axis=0)
    data: dict[str, Any] = {"Frequency_Hz": freq_hz, "PSD": mean_psd}
    if key_name:
        data = {key_name: [key_value] * len(freq_hz), **data}
    return pd.DataFrame(data)


def _aggregate_window_psds(
    window_key: str,
    pooled_freq_hz: np.ndarray | None,
    window_psds: list[np.ndarray],
    comparison_window_psds: list[np.ndarray],
    auc_band_hz: float,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict[str, float] | None]:
    """Aggregate accepted segment PSDs into window curves and metrics."""
    if pooled_freq_hz is None or not window_psds:
        return None, None, None

    per_window_psd = _psd_curve_table(
        key_name="Window",
        key_value=window_key,
        freq_hz=pooled_freq_hz,
        psd_arrays=window_psds,
    )
    mean_psd = np.mean(np.vstack(window_psds), axis=0)
    metrics = _extract_psd_metrics(pooled_freq_hz, mean_psd, auc_band_hz)
    metrics["n_segments"] = len(window_psds)
    comparison_per_window_psd = _psd_curve_table(
        key_name="Window",
        key_value=window_key,
        freq_hz=pooled_freq_hz,
        psd_arrays=comparison_window_psds,
    )
    return per_window_psd, comparison_per_window_psd, metrics


def _psd_metrics_summary_table(
    per_window_metrics: dict[str, dict[str, float]],
    resample_hz: float,
    smooth_nperseg: int,
    window_drift_flags: dict[str, bool] | None = None,
) -> pd.DataFrame:
    """Build the compact per-window PSD table intended for collation/QC."""
    rows: list[dict[str, Any]] = []
    fmax_high_warn = _fmax_high_warn_hz(resample_hz)
    nominal_resolution_hz = resample_hz / smooth_nperseg
    window_drift_flags = window_drift_flags or {}

    for window_key, metrics in per_window_metrics.items():
        fmax = float(metrics.get("fmax", np.nan))
        warnings: list[str] = []
        if np.isfinite(fmax):
            if fmax == 0.0:
                warnings.append("fmax at 0 Hz; inspect PSD curve")
            elif fmax < nominal_resolution_hz:
                warnings.append(
                    "fmax below nominal Welch resolution; interpret as "
                    "very-low-frequency power"
                )
            elif fmax > fmax_high_warn:
                warnings.append("fmax near Nyquist; inspect PSD curve")

        if window_drift_flags.get(window_key, False):
            warnings.append(
                "possible drift dominates one or more segments; fmax may "
                "reflect trend, not oscillation"
            )
        warning = "; ".join(warnings)

        rows.append(
            {
                "Window": window_key,
                "fmax_Hz": fmax,
                "PSDmax_s2_per_Hz": float(metrics.get("PSDmax", np.nan)),
                "AUC_s2": float(metrics.get("AUC", np.nan)),
                "n_segments": int(metrics.get("n_segments", 0)),
                "NominalWelchResolution_Hz": nominal_resolution_hz,
                "QC_Warning": warning,
            }
        )

    return pd.DataFrame(rows, columns=WINDOW_METRICS_COLUMNS)


def _export_psd_workbook(
    output_folder: Path,
    config: dict[str, Any],
    metrics_df: pd.DataFrame,
    rejection_df: pd.DataFrame,
    segment_summary_df: pd.DataFrame,
    per_window_psd_df: pd.DataFrame,
    comparison_per_window_psd_df: pd.DataFrame,
    log=print,
) -> None:
    """Write the PSD workbook students can send back for easy collation."""
    workbook_path = output_folder / "ttot_psd_summary.xlsx"

    accepted_segments = int(len(segment_summary_df))
    rejected_rows = int(len(rejection_df))
    windows_with_psd = (
        int(metrics_df["Window"].nunique()) if not metrics_df.empty else 0
    )
    windows_with_warnings = (
        int((metrics_df["QC_Warning"].fillna("") != "").sum())
        if not metrics_df.empty
        else 0
    )

    summary_rows = [
        {"Field": "Metric", "Value": config.get("Metric", PSD_METRIC)},
        {"Field": "AcceptedSegments", "Value": accepted_segments},
        {"Field": "RejectedPeriodsOrSegments", "Value": rejected_rows},
        {"Field": "WindowsWithPSD", "Value": windows_with_psd},
        {"Field": "WindowsWithQCWarnings", "Value": windows_with_warnings},
        {"Field": "SummaryPlotPNG", "Value": "ttot_psd_summary.png"},
        {"Field": "SummaryPlotSVG", "Value": "ttot_psd_summary.svg"},
    ]
    summary_rows.extend(
        {"Field": key, "Value": value}
        for key, value in config.items()
        if key != "Metric"
    )
    summary_df = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Run Summary", index=False)
        metrics_df.to_excel(writer, sheet_name="Window Metrics", index=False)
        rejection_df.to_excel(writer, sheet_name="Rejected", index=False)
        segment_summary_df.to_excel(writer, sheet_name="Segment Summary", index=False)
        per_window_psd_df.to_excel(writer, sheet_name="Mean PSD Curves", index=False)
        comparison_per_window_psd_df.to_excel(
            writer, sheet_name="Comparison PSD", index=False
        )

        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            for column_cells in sheet.columns:
                max_length = max(
                    len(str(cell.value)) if cell.value is not None else 0
                    for cell in column_cells
                )
                adjusted_width = min(max(max_length + 2, 12), 48)
                sheet.column_dimensions[
                    column_cells[0].column_letter
                ].width = adjusted_width

    log(f"Ttot PSD workbook saved: {workbook_path}")


def _validate_psd_settings(
    resample_hz: float,
    segment_seconds: float,
    end_trim_samples: int,
    welch_windows: int,
    overlap_fraction: float,
    nfft: int,
    smooth_nperseg: int,
    auc_band_hz: float,
) -> tuple[int, int, int, int, int]:
    """Validate PSD settings and derive the primary/comparison Welch windows.

    Returns the normalised ``end_trim_samples``, ``nfft`` and
    ``welch_windows`` followed by the primary and comparison nperseg.
    """
    if not np.isfinite(resample_hz) or resample_hz <= 0:
        raise ValueError("PSD resample rate must be a positive finite value.")
    if not np.isfinite(segment_seconds) or segment_seconds <= 0:
        raise ValueError("PSD segment duration must be a positive finite value.")
    end_trim_samples = require_non_negative_integer(end_trim_samples, "PSD end trim")
    smooth_nperseg = require_positive_integer(smooth_nperseg, "smooth_nperseg")
    if smooth_nperseg < 2:
        raise ValueError("Primary Welch window must contain at least two samples.")
    if not np.isfinite(auc_band_hz) or auc_band_hz < 0:
        raise ValueError("PSD AUC band must be a finite non-negative value.")
    nfft = require_positive_integer(nfft, "nfft")
    if nfft < 2:
        raise ValueError("PSD NFFT must contain at least two samples.")
    welch_windows = require_positive_integer(welch_windows, "welch_windows")
    if not np.isfinite(overlap_fraction) or not 0 <= overlap_fraction < 1:
        raise ValueError("Welch overlap fraction must be in [0, 1).")
    segment_point_count = len(
        np.arange(0.0, segment_seconds, 1.0 / resample_hz, dtype=float)
    )
    if segment_point_count < 2:
        raise ValueError("PSD segments must contain at least two resampled points.")
    primary_nperseg = min(smooth_nperseg, segment_point_count)
    if primary_nperseg > nfft:
        raise ValueError("PSD primary Welch window cannot exceed the configured NFFT.")
    comparison_nperseg = max(2, round(segment_point_count / welch_windows))
    if comparison_nperseg > nfft:
        raise ValueError(
            "PSD comparison Welch window cannot exceed the configured NFFT."
        )
    return (
        end_trim_samples,
        nfft,
        welch_windows,
        primary_nperseg,
        comparison_nperseg,
    )


def _write_csvs(output_folder: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Write each table to ``output_folder / name`` without the index."""
    for filename, table in tables.items():
        table.to_csv(output_folder / filename, index=False)


# Public API


def export_ttot_traces(
    window_periods: dict[str, list[dict[str, Any]]],
    output_folder: Path,
    log=print,
) -> None:
    """Export raw breath-by-breath Ttot traces to CSV for each behavioural window.

    Columns: TimeOfBreath_s, Ttot_s, PeriodIndex
    """
    output_folder.mkdir(parents=True, exist_ok=True)

    for window_key, periods in window_periods.items():
        trace_frames = []
        for period_idx, period in enumerate(periods, start=1):
            trace_df = _build_ttot_trace(period)
            if not trace_df.empty:
                trace_frames.append(trace_df.assign(PeriodIndex=period_idx))
        if not trace_frames:
            continue
        df = pd.concat(trace_frames, ignore_index=True)[
            ["TimeOfBreath_s", "Ttot_s", "PeriodIndex"]
        ]
        safe_key = window_key.replace(":", "_").replace("-", "_").replace(" ", "_")
        out_path = output_folder / f"Ttot_{safe_key}.csv"
        df.to_csv(out_path, index=False)

    n = len(window_periods)
    log(f"Ttot traces exported ({n} windows): {output_folder}")


def _process_psd_segments(
    window_periods: dict[str, list[dict[str, Any]]],
    resample_hz: float,
    segment_seconds: float,
    end_trim_samples: int,
    overlap_fraction: float,
    nfft: int,
    primary_nperseg: int,
    comparison_nperseg: int,
) -> dict[str, Any]:
    """Prepare periods and compute accepted segment-level PSD results."""
    segment_rows: list[dict[str, Any]] = []
    segment_psd_frames: list[pd.DataFrame] = []
    comparison_segment_psd_frames: list[pd.DataFrame] = []
    resampled_trace_frames: list[pd.DataFrame] = []
    rejection_rows: list[dict[str, Any]] = []
    pooled_psd_arrays: list[np.ndarray] = []
    pooled_freq_hz: np.ndarray | None = None
    window_psd_lookup: dict[str, list[np.ndarray]] = {}
    comparison_window_psd_lookup: dict[str, list[np.ndarray]] = {}
    window_drift_flags: dict[str, bool] = {}
    total_candidate_segments = 0

    for window_key, periods in window_periods.items():
        window_psd_lookup.setdefault(window_key, [])
        comparison_window_psd_lookup.setdefault(window_key, [])
        window_drift_flags.setdefault(window_key, False)
        for period_idx, period in enumerate(periods, start=1):
            period_name = period.get("name", f"Period_{period_idx}")
            prepared = _prepare_period_segments(
                period, end_trim_samples, segment_seconds
            )
            if isinstance(prepared, _PeriodRejection):
                rejection_rows.append(
                    _rejection_row(
                        window_key,
                        period_name,
                        prepared.reason,
                        prepared.period_duration,
                        prepared.raw_breaths,
                        np.nan,
                    )
                )
                continue
            trace_df, segment_bounds, period_duration, n_raw_breaths = prepared
            total_candidate_segments += len(segment_bounds)
            for segment_idx, (segment_start, segment_end) in enumerate(
                segment_bounds, start=1
            ):
                resampled_df = _resample_segment(
                    trace_df,
                    segment_start=segment_start,
                    segment_seconds=segment_seconds,
                    resample_hz=resample_hz,
                )
                if resampled_df is None:
                    rejection_rows.append(
                        _rejection_row(
                            window_key,
                            period_name,
                            (
                                "resampling failed (insufficient coverage or "
                                "nonphysical spline output)"
                            ),
                            round(period_duration, 2),
                            n_raw_breaths,
                            segment_idx,
                        )
                    )
                    continue
                resampled_ttot = resampled_df["Ttot_s"].to_numpy(dtype=float)
                drift_r2 = _segment_drift_r2(
                    resampled_df["SegmentTime_s"].to_numpy(dtype=float), resampled_ttot
                )
                drift_dominated = drift_r2 > DEFAULT_PSD_DRIFT_R2_THRESHOLD
                if drift_dominated:
                    window_drift_flags[window_key] = True
                freq_hz, psd = _compute_welch_psd(
                    signal=resampled_ttot,
                    resample_hz=resample_hz,
                    smooth_nperseg=primary_nperseg,
                    overlap_fraction=overlap_fraction,
                    nfft=nfft,
                )
                if freq_hz.size == 0 or psd.size == 0:
                    continue
                if pooled_freq_hz is None:
                    pooled_freq_hz = freq_hz
                comparison_freq_hz, comparison_psd = _compute_welch_psd(
                    signal=resampled_ttot,
                    resample_hz=resample_hz,
                    smooth_nperseg=comparison_nperseg,
                    overlap_fraction=overlap_fraction,
                    nfft=nfft,
                )
                window_psd_lookup[window_key].append(psd)
                comparison_window_psd_lookup[window_key].append(comparison_psd)
                pooled_psd_arrays.append(psd)
                trace_export = resampled_df.copy()
                trace_export.insert(0, "SegmentIndex", segment_idx)
                trace_export.insert(0, "Period", period_name)
                trace_export.insert(0, "Window", window_key)
                resampled_trace_frames.append(trace_export)
                segment_psd_frames.append(
                    _segment_psd_frame(
                        window_key, period_name, segment_idx, freq_hz, psd
                    )
                )
                comparison_segment_psd_frames.append(
                    _segment_psd_frame(
                        window_key,
                        period_name,
                        segment_idx,
                        comparison_freq_hz,
                        comparison_psd,
                    )
                )
                breath_times = trace_df["TimeOfBreath_s"]
                segment_rows.append(
                    {
                        "Window": window_key,
                        "Period": period_name,
                        "SegmentIndex": segment_idx,
                        "SegmentStart_s": segment_start,
                        "SegmentEnd_s": segment_end,
                        "SegmentDuration_s": segment_seconds,
                        "RawBreaths": int(
                            (
                                (breath_times >= segment_start)
                                & (breath_times < segment_end)
                            ).sum()
                        ),
                        "ResampledPoints": int(len(resampled_df)),
                        "ResampleHz": resample_hz,
                        "MeanTtot_s": float(resampled_df["Ttot_s"].mean()),
                        "DriftR2": drift_r2,
                        "DriftDominated": drift_dominated,
                    }
                )
    return {
        "segment_rows": segment_rows,
        "segment_psd_frames": segment_psd_frames,
        "comparison_segment_psd_frames": comparison_segment_psd_frames,
        "resampled_trace_frames": resampled_trace_frames,
        "rejection_rows": rejection_rows,
        "pooled_psd_arrays": pooled_psd_arrays,
        "pooled_freq_hz": pooled_freq_hz,
        "window_psd_lookup": window_psd_lookup,
        "comparison_window_psd_lookup": comparison_window_psd_lookup,
        "window_drift_flags": window_drift_flags,
        "total_candidate_segments": total_candidate_segments,
    }


def _aggregate_psd_windows(
    window_psd_lookup: dict[str, list[np.ndarray]],
    comparison_window_psd_lookup: dict[str, list[np.ndarray]],
    pooled_freq_hz: np.ndarray | None,
    auc_band_hz: float,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame], dict[str, dict[str, float]]]:
    """Create window-level PSD curves and metrics from accepted segment PSDs."""
    per_window_psd_frames: list[pd.DataFrame] = []
    comparison_per_window_psd_frames: list[pd.DataFrame] = []
    per_window_metrics: dict[str, dict[str, float]] = {}
    for window_key, window_psds in window_psd_lookup.items():
        window_curve, comparison_window_curve, metrics = _aggregate_window_psds(
            window_key,
            pooled_freq_hz,
            window_psds,
            comparison_window_psd_lookup[window_key],
            auc_band_hz,
        )
        if (
            window_curve is not None
            and comparison_window_curve is not None
            and metrics is not None
        ):
            per_window_psd_frames.append(window_curve)
            comparison_per_window_psd_frames.append(comparison_window_curve)
            per_window_metrics[window_key] = metrics
    return per_window_psd_frames, comparison_per_window_psd_frames, per_window_metrics


def _export_psd_results(
    output_folder: Path,
    log,
    resample_hz: float,
    segment_seconds: float,
    end_trim_samples: int,
    welch_windows: int,
    overlap_fraction: float,
    nfft: int,
    primary_nperseg: int,
    comparison_nperseg: int,
    auc_band_hz: float,
    segments: dict[str, Any],
    per_window_psd_frames: list[pd.DataFrame],
    comparison_per_window_psd_frames: list[pd.DataFrame],
    per_window_metrics: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Build result tables and write the established CSV and workbook exports."""
    high_warn_hz = _fmax_high_warn_hz(resample_hz)
    suspicious = {
        key: metrics["fmax"]
        for key, metrics in per_window_metrics.items()
        if metrics["fmax"] == 0.0 or metrics["fmax"] > high_warn_hz
    }
    if suspicious:
        lines = ", ".join(f"{key}: {value:.4f} Hz" for key, value in suspicious.items())
        log(
            f"WARNING — fmax at DC or near Nyquist for: {lines}. "
            "Check PSD curve manually."
        )
    segment_summary_df = pd.DataFrame(
        segments["segment_rows"], columns=SEGMENT_SUMMARY_COLUMNS
    )
    per_segment_psd_df = _concat_or_empty(
        segments["segment_psd_frames"], SEGMENT_PSD_COLUMNS
    )
    comparison_per_segment_psd_df = _concat_or_empty(
        segments["comparison_segment_psd_frames"], SEGMENT_PSD_COLUMNS
    )
    resampled_traces_df = _concat_or_empty(
        segments["resampled_trace_frames"], RESAMPLED_TRACE_COLUMNS
    )
    per_window_psd_df = _concat_or_empty(per_window_psd_frames, WINDOW_PSD_COLUMNS)
    comparison_per_window_psd_df = _concat_or_empty(
        comparison_per_window_psd_frames, WINDOW_PSD_COLUMNS
    )
    pooled_psd_df = (
        _psd_curve_table(
            "", "", segments["pooled_freq_hz"], segments["pooled_psd_arrays"]
        )
        if segments["pooled_freq_hz"] is not None and segments["pooled_psd_arrays"]
        else pd.DataFrame(columns=["Frequency_Hz", "PSD"])
    )
    rejection_rows = segments["rejection_rows"]
    rejection_df = (
        pd.DataFrame(rejection_rows)
        if rejection_rows
        else pd.DataFrame(columns=REJECTION_COLUMNS)
    )
    analysis_id = output_folder.parent.name
    rejection_df.insert(0, "AnalysisID", analysis_id)
    segment_summary_df.insert(0, "AnalysisID", analysis_id)
    rejection_df.to_csv(output_folder / "ttot_psd_rejected.csv", index=False)
    log(
        f"Ttot PSD: {len(rejection_df)} periods/segments rejected — "
        "see ttot_psd_rejected.csv"
    )
    _write_csvs(
        output_folder,
        {
            "ttot_psd_segment_summary.csv": segment_summary_df,
            "ttot_psd_per_segment.csv": per_segment_psd_df,
            "ttot_psd_comparison_per_segment.csv": comparison_per_segment_psd_df,
            "ttot_psd_per_window.csv": per_window_psd_df,
            "ttot_psd_comparison_per_window.csv": comparison_per_window_psd_df,
            "ttot_psd_pooled.csv": pooled_psd_df,
            "ttot_resampled_segments.csv": resampled_traces_df,
        },
    )
    log(
        f"Ttot PSD: {len(segment_summary_df)} / {segments['total_candidate_segments']} "
        f"candidate {segment_seconds:.0f}s segments used."
    )
    config = {
        "Metric": PSD_METRIC,
        "AnalysisID": analysis_id,
        "ResampleHz": resample_hz,
        "SegmentDuration_s": segment_seconds,
        "EndTrimSamples": end_trim_samples,
        "WelchSmoothNperseg": primary_nperseg,
        "WelchComparisonDivisor": welch_windows,
        "WelchComparisonNperseg": comparison_nperseg,
        "WelchComparisonNpersegFormula": "round(segment_points / divisor)",
        "WelchOverlapFraction": overlap_fraction,
        "WelchWindow": DEFAULT_PSD_WINDOW,
        "WelchWindowSampling": PSD_WINDOW_SAMPLING,
        "NominalWelchResolution_Hz": resample_hz / primary_nperseg,
        "MeanCentered": True,
        "Detrended": False,
        "NFFT": nfft,
        "AUCBandHz": auc_band_hz,
        "AUCBandStatus": PSD_AUC_BAND_STATUS,
    }
    window_metrics_df = _psd_metrics_summary_table(
        per_window_metrics, resample_hz, primary_nperseg, segments["window_drift_flags"]
    )
    window_metrics_df.insert(0, "AnalysisID", analysis_id)
    window_metrics_df.to_csv(output_folder / "ttot_psd_window_metrics.csv", index=False)
    _export_psd_workbook(
        output_folder=output_folder,
        config=config,
        metrics_df=window_metrics_df,
        rejection_df=rejection_df,
        segment_summary_df=segment_summary_df,
        per_window_psd_df=per_window_psd_df,
        comparison_per_window_psd_df=comparison_per_window_psd_df,
        log=log,
    )
    return {
        "config": config,
        "segment_summary": segment_summary_df,
        "per_segment_psd": per_segment_psd_df,
        "comparison_per_segment_psd": comparison_per_segment_psd_df,
        "per_window_psd": per_window_psd_df,
        "comparison_per_window_psd": comparison_per_window_psd_df,
        "pooled_psd": pooled_psd_df,
        "resampled_traces": resampled_traces_df,
        "per_window_metrics": per_window_metrics,
        "window_metrics": window_metrics_df,
        "rejection_log": rejection_df,
    }


def analyze_ttot_psd(
    window_periods: dict[str, list[dict[str, Any]]],
    output_folder: Path,
    log=print,
    resample_hz: float = DEFAULT_PSD_RESAMPLE_HZ,
    segment_seconds: float = DEFAULT_PSD_SEGMENT_SECONDS,
    end_trim_samples: int = DEFAULT_PSD_END_TRIM_SAMPLES,
    welch_windows: int = DEFAULT_PSD_WELCH_WINDOWS,
    overlap_fraction: float = DEFAULT_PSD_OVERLAP_FRACTION,
    nfft: int = DEFAULT_PSD_NFFT,
    smooth_nperseg: int = DEFAULT_PSD_SMOOTH_NPERSEG,
    auc_band_hz: float = DEFAULT_PSD_AUC_BAND_HZ,
) -> dict[str, Any]:
    """Compute Ttot variability PSD per behavioural window and export results."""
    (
        end_trim_samples,
        nfft,
        welch_windows,
        primary_nperseg,
        comparison_nperseg,
    ) = _validate_psd_settings(
        resample_hz,
        segment_seconds,
        end_trim_samples,
        welch_windows,
        overlap_fraction,
        nfft,
        smooth_nperseg,
        auc_band_hz,
    )
    output_folder.mkdir(parents=True, exist_ok=True)
    segments = _process_psd_segments(
        window_periods,
        resample_hz,
        segment_seconds,
        end_trim_samples,
        overlap_fraction,
        nfft,
        primary_nperseg,
        comparison_nperseg,
    )
    per_window_psd_frames, comparison_per_window_psd_frames, per_window_metrics = (
        _aggregate_psd_windows(
            segments["window_psd_lookup"],
            segments["comparison_window_psd_lookup"],
            segments["pooled_freq_hz"],
            auc_band_hz,
        )
    )
    return _export_psd_results(
        output_folder=output_folder,
        log=log,
        resample_hz=resample_hz,
        segment_seconds=segment_seconds,
        end_trim_samples=end_trim_samples,
        welch_windows=welch_windows,
        overlap_fraction=overlap_fraction,
        nfft=nfft,
        primary_nperseg=primary_nperseg,
        comparison_nperseg=comparison_nperseg,
        auc_band_hz=auc_band_hz,
        segments=segments,
        per_window_psd_frames=per_window_psd_frames,
        comparison_per_window_psd_frames=comparison_per_window_psd_frames,
        per_window_metrics=per_window_metrics,
    )


def _save_psd_summary_figure(fig, output_folder: Path) -> tuple[Path, Path]:
    """Save the PSD summary figure as PNG and SVG and return both paths."""
    output_folder.mkdir(parents=True, exist_ok=True)
    png_path = output_folder / "ttot_psd_summary.png"
    svg_path = output_folder / "ttot_psd_summary.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    return png_path, svg_path


def plot_psd_results(
    psd_results: dict[str, Any],
    output_folder: Path | None = None,
    *,
    show: bool = False,
    log=print,
) -> None:
    """Save a 4-panel PSD QC figure; optionally show it interactively."""
    per_window_psd_df: pd.DataFrame = psd_results.get("per_window_psd", pd.DataFrame())
    per_window_metrics: dict[str, dict[str, float]] = psd_results.get(
        "per_window_metrics", {}
    )
    auc_band = psd_results.get("config", {}).get("AUCBandHz", DEFAULT_PSD_AUC_BAND_HZ)
    segment_seconds = psd_results.get("config", {}).get(
        "SegmentDuration_s", DEFAULT_PSD_SEGMENT_SECONDS
    )

    if per_window_psd_df.empty or not per_window_metrics:
        log("Ttot PSD plot contains no valid per-window PSD results.")
        if output_folder is not None:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(
                0.5,
                0.5,
                "No valid PSD results for this run",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            _save_psd_summary_figure(fig, output_folder)
            plt.close(fig)
        return

    window_keys = list(per_window_metrics.keys())
    fmax_vals = [per_window_metrics[k]["fmax"] for k in window_keys]
    psdmax_vals = [per_window_metrics[k]["PSDmax"] for k in window_keys]
    auc_vals = [per_window_metrics[k]["AUC"] for k in window_keys]
    x = np.arange(len(window_keys))

    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 2)
    ax_psd = fig.add_subplot(grid[0, 0])
    ax_fmax = fig.add_subplot(grid[0, 1])
    ax_psdmax = fig.add_subplot(grid[1, 0])
    ax_auc = fig.add_subplot(grid[1, 1])

    colors = plt.cm.tab10(np.linspace(0, 1, len(window_keys)))

    for color, window_key in zip(colors, window_keys, strict=False):
        subset = per_window_psd_df[per_window_psd_df["Window"] == window_key]
        if subset.empty:
            continue
        n_seg = int(per_window_metrics[window_key].get("n_segments", 0))
        fmax = float(per_window_metrics[window_key].get("fmax", np.nan))
        psdmax = float(per_window_metrics[window_key].get("PSDmax", np.nan))
        ax_psd.plot(
            subset["Frequency_Hz"],
            subset["PSD"],
            color=color,
            alpha=0.8,
            linewidth=1.0,
            label=f"{window_key} (n={n_seg})",
        )
        if np.isfinite(fmax) and np.isfinite(psdmax):
            ax_psd.scatter([fmax], [psdmax], color=color, s=24, zorder=3)

    ax_psd.set_title(
        f"Mean PSD per window - Ttot variability ({segment_seconds:.0f}s segments)"
    )
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("PSD (s^2/Hz)")
    ax_psd.legend(fontsize=6)

    for ax, values, title, ylabel in (
        (ax_fmax, fmax_vals, "fmax per window", "Frequency (Hz)"),
        (ax_psdmax, psdmax_vals, "PSDmax per window", "Power (s^2/Hz)"),
        (ax_auc, auc_vals, f"AUC +/-{auc_band} Hz around fmax", "Area (s^2)"),
    ):
        ax.bar(x, values)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, window_keys, rotation=45, ha="right")

    plt.tight_layout()
    if output_folder is not None:
        png_path, svg_path = _save_psd_summary_figure(fig, output_folder)
        log(f"Ttot PSD summary plot saved: {png_path}")
        log(f"Ttot PSD summary plot saved: {svg_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)
