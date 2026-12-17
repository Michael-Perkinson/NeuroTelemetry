"""Analysis layer for the student-facing photometry fever report.

The GUI pipeline produces ``df_raw`` with ``TimeRel`` in seconds and the
baseline-subtracted ``dFoF_465``/``Temp``/``Activity`` traces. This module turns
that frame into summary values and graph-ready tables. It deliberately works
from one-minute means for summary statistics so SEM and ``n`` are not inflated
by the raw photometry sample rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

DEFAULT_GAP_MIN = 2.5
DEFAULT_PEAK_SIGMA = 5.0
DEFAULT_MIN_PROMINENCE = 0.15
BIN_WIDTHS = (15, 30, 60)
MIN_LAG_PAIRS = 20
BIN_COLUMNS = ["bin_start", "bin_end", "bin_mid", "dff", "temp", "activity", "n"]
MINUTE_COLUMNS = ["time_min", "dff_raw", "temp_raw", "activity", "reference_raw"]
PEAK_PHASE_COLUMNS = [
    "phase",
    "window_start_min",
    "window_end_min",
    "observed_min",
    "peak_count",
    "peak_rate_per_min",
    "mean_amplitude",
]


@dataclass
class PhotometryReport:
    """Summary values plus graph-ready tables for one recording."""

    summary: dict[str, Any]
    series: pd.DataFrame
    bins: dict[int, pd.DataFrame]
    peaks: pd.DataFrame
    lag: pd.DataFrame
    peak_phases: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=PEAK_PHASE_COLUMNS)
    )


def _window_mask(
    time_min: pd.Series, start: float, end: float, *, include_end: bool = False
) -> pd.Series:
    if include_end:
        return (time_min >= start) & (time_min <= end)
    return (time_min >= start) & (time_min < end)


def _stats(values: pd.Series) -> dict[str, float]:
    clean = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna()
    n = int(clean.size)
    if n == 0:
        return {"mean": float("nan"), "sem": float("nan"), "n": 0}
    mean = float(clean.mean())
    sem = float(clean.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"mean": mean, "sem": sem, "n": n}


def _slope(x: pd.Series, y: pd.Series) -> float:
    clean = pd.concat([x, y], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2 or clean.iloc[:, 0].std() == 0:
        return float("nan")
    return float(np.polyfit(clean.iloc[:, 0], clean.iloc[:, 1], 1)[0])


def _finite_corr(
    left: pd.Series, right: pd.Series, min_pairs: int = 3
) -> tuple[float, int]:
    pair = pd.concat([left, right], axis=1)
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    n = int(len(pair))
    if n < min_pairs:
        return float("nan"), n
    if pair.iloc[:, 0].std() == 0 or pair.iloc[:, 1].std() == 0:
        return float("nan"), n
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1])), n


def _edges(start: float, end: float, width: float) -> list[float]:
    if end <= start:
        return []
    values = list(np.arange(start, end, width, dtype=float))
    values.append(float(end))
    return values


def _minute_means(
    frame: pd.DataFrame, start: float, end: float, gap_min: float
) -> pd.DataFrame:
    """Minute means using only samples inside the requested interval and gap."""
    mask = _window_mask(frame["time_min"], start, end) & (
        frame["time_min"].abs() >= gap_min
    )
    part = frame.loc[mask]
    if part.empty:
        return pd.DataFrame(columns=MINUTE_COLUMNS)
    part = part.assign(minute=np.floor(part["time_min"]))
    grouped = part.groupby("minute", as_index=False)[
        ["dff_raw", "temp_raw", "activity", "reference_raw"]
    ].mean()
    grouped["time_min"] = grouped["minute"]
    return grouped[MINUTE_COLUMNS]


def _bin_table(
    frame: pd.DataFrame, width: int, start: float, end: float, gap_min: float
) -> pd.DataFrame:
    """Minute-mean traces in fixed bins, clipped to the requested interval."""
    rows = []
    edges = _edges(start, end, float(width))
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        if hi <= -gap_min or lo >= gap_min:
            pieces = [(lo, hi)]
        else:
            pieces = [(lo, -gap_min)] if lo < -gap_min else []
            if hi > gap_min:
                pieces.append((gap_min, hi))
        for piece_lo, piece_hi in pieces:
            if piece_hi <= piece_lo:
                continue
            part = _minute_means(frame, piece_lo, piece_hi, gap_min)
            if part.empty:
                continue
            rows.append(
                {
                    "bin_start": piece_lo,
                    "bin_end": piece_hi,
                    "bin_mid": (piece_lo + piece_hi) / 2.0,
                    "dff": float(part["dff_raw"].mean()),
                    "temp": float(part["temp_raw"].mean()),
                    "activity": float(part["activity"].mean()),
                    "n": int(len(part)),
                }
            )
    return pd.DataFrame(rows, columns=BIN_COLUMNS)


def _contiguous_runs(times: np.ndarray, max_gap: float) -> list[tuple[int, int]]:
    """Half-open index runs separated by gaps larger than ``max_gap``."""
    if len(times) < 2:
        return [(0, len(times))] if len(times) else []
    breaks: np.ndarray = np.flatnonzero(np.diff(times) > max_gap) + 1
    bounds = np.concatenate([[0], breaks, [len(times)]])
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def _residual_and_peaks(
    frame: pd.DataFrame,
    valid: pd.Series,
    sigma: float,
    peak_sigma: float,
    min_prominence: float,
    residual: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.DataFrame, float, float]:
    """Residual per valid run, and peaks detected inside those runs only."""
    time_min = frame["time_min"].to_numpy(dtype=float)
    dff = frame["dff"].to_numpy(dtype=float)
    compute_residual = residual is None
    if residual is None:
        residual = np.full(len(frame), np.nan)
    valid_idx = np.flatnonzero(valid.to_numpy())
    if len(valid_idx) == 0:
        return residual, pd.DataFrame(), float("nan"), float("nan")

    sample_step = (
        float(np.median(np.diff(time_min[valid_idx]))) if len(valid_idx) > 1 else 1.0
    )
    max_gap = max(1.5 * sample_step, 1e-9)
    runs = _contiguous_runs(time_min[valid_idx], max_gap)
    threshold = peak_sigma * sigma if np.isfinite(sigma) else float("nan")
    prominence = (
        max(threshold, min_prominence) if np.isfinite(threshold) else float("nan")
    )
    rows = []
    for start, end in runs:
        idx = valid_idx[start:end]
        if len(idx) < 5:
            continue
        if compute_residual:
            series = pd.Series(
                dff[idx], index=pd.to_timedelta(time_min[idx], unit="min")
            )
            local = series.rolling("60s", center=True, min_periods=1).mean().to_numpy()
            residual[idx] = dff[idx] - local
        segment_residual = residual[idx]
        if not np.isfinite(threshold):
            continue
        distance = max(1, int(round(0.1 / max(sample_step, 1e-9))))
        peaks, props = find_peaks(
            segment_residual,
            prominence=max(prominence, 0.0),
            height=threshold,
            distance=distance,
        )
        for peak, prom in zip(peaks, props["prominences"], strict=True):
            rows.append(
                {
                    "time_min": float(time_min[idx][peak]),
                    "amplitude": float(segment_residual[peak]),
                    "prominence": float(prom),
                }
            )
    table = pd.DataFrame(rows, columns=["time_min", "amplitude", "prominence"])
    return (
        residual,
        table.sort_values("time_min").reset_index(drop=True),
        threshold,
        prominence,
    )


def _observed_minutes(time_min: np.ndarray) -> float:
    """Observed duration from valid sample count and the median sample step."""
    times = np.unique(np.sort(time_min[np.isfinite(time_min)]))
    if len(times) < 2:
        return 0.0
    step = float(np.median(np.diff(times)))
    if not np.isfinite(step) or step <= 0:
        return 0.0
    return float(len(times) * step)


def _peak_phase_table(
    frame: pd.DataFrame,
    valid: pd.Series,
    peaks: pd.DataFrame,
    pre_min: float,
    post_min: float,
    gap_min: float,
) -> pd.DataFrame:
    """Split already-detected peaks into pre- and post-injection phases.

    Each phase covers only valid samples (inside the analysis window and outside
    the injection gap). Rates divide by the observed valid minutes of that
    phase, so recording outages shorten the denominator instead of counting as
    peak-free time.
    """
    time_min = frame["time_min"]
    peak_times = (
        peaks["time_min"].to_numpy(dtype=float)
        if "time_min" in peaks
        else np.array([], dtype=float)
    )
    amplitudes = (
        peaks["amplitude"].to_numpy(dtype=float)
        if "amplitude" in peaks
        else np.array([], dtype=float)
    )
    rows = []
    for phase, start, end, sample_mask, peak_mask in (
        (
            "pre",
            -pre_min,
            -gap_min,
            valid & (time_min < 0),
            (peak_times >= -pre_min) & (peak_times < -gap_min),
        ),
        (
            "post",
            gap_min,
            post_min,
            valid & (time_min > 0),
            (peak_times >= gap_min) & (peak_times < post_min),
        ),
    ):
        observed = _observed_minutes(
            frame.loc[sample_mask, "time_min"].to_numpy(dtype=float)
        )
        count = int(peak_mask.sum())
        phase_amplitudes = amplitudes[peak_mask]
        rows.append(
            {
                "phase": phase,
                "window_start_min": float(start),
                "window_end_min": float(max(end, start)),
                "observed_min": observed,
                "peak_count": count,
                "peak_rate_per_min": count / observed if observed > 0 else float("nan"),
                "mean_amplitude": (
                    float(np.mean(phase_amplitudes))
                    if phase_amplitudes.size
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows, columns=PEAK_PHASE_COLUMNS)


def _lag_table(minute: pd.DataFrame, gap_min: float, max_lag: int = 30) -> pd.DataFrame:
    """Correlation versus telemetry lag; positive lag means photometry leads."""
    table = minute.copy()
    table = table.set_index(pd.to_timedelta(table["time_min"], unit="min"))
    photo = table["dff"]
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        tele = table[["temp", "activity"]].copy()
        # New index t holds the original value at t + lag.
        tele.index = tele.index - pd.Timedelta(minutes=lag)
        joined = pd.concat([photo, tele], axis=1, join="inner")
        temp_r, temp_n = _finite_corr(
            joined["dff"], joined["temp"], min_pairs=MIN_LAG_PAIRS
        )
        activity_r, activity_n = _finite_corr(
            joined["dff"], joined["activity"], min_pairs=MIN_LAG_PAIRS
        )
        rows.append(
            {
                "lag_min": lag,
                "temp_r": temp_r,
                "temp_n": temp_n,
                "activity_r": activity_r,
                "activity_n": activity_n,
            }
        )
    return pd.DataFrame(rows)


def build_report(
    df_raw: pd.DataFrame,
    pre_min: float = 120.0,
    post_min: float = 360.0,
    gap_min: float = DEFAULT_GAP_MIN,
    peak_sigma: float = DEFAULT_PEAK_SIGMA,
    min_prominence: float = DEFAULT_MIN_PROMINENCE,
    provenance: dict[str, Any] | None = None,
) -> PhotometryReport:
    """Build the report from the controller's aligned raw frame."""
    required = {"TimeRel", "dFoF_465"}
    missing = required - set(df_raw.columns)
    if missing:
        raise ValueError(f"Photometry report is missing columns: {sorted(missing)}")
    if not 0 <= gap_min < pre_min:
        raise ValueError("gap_min must satisfy 0 <= gap_min < pre_min")

    frame = pd.DataFrame(
        {
            "time_min": pd.to_numeric(df_raw["TimeRel"], errors="coerce") / 60.0,
            "dff_raw": pd.to_numeric(df_raw["dFoF_465"], errors="coerce"),
            "temp_raw": pd.to_numeric(
                df_raw.get("Temp", pd.Series(np.nan, index=df_raw.index)),
                errors="coerce",
            ),
            "activity": pd.to_numeric(
                df_raw.get("Activity", pd.Series(np.nan, index=df_raw.index)),
                errors="coerce",
            ),
            "reference_raw": pd.to_numeric(
                df_raw.get("dFoF_405", pd.Series(np.nan, index=df_raw.index)),
                errors="coerce",
            ),
        }
    )
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=["time_min", "dff_raw"])
    frame = (
        frame.groupby("time_min", as_index=False)
        .mean(numeric_only=True)
        .sort_values("time_min")
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ValueError("Photometry report has no finite samples")

    baseline_mask = _window_mask(frame["time_min"], -pre_min, -gap_min) & (
        frame["time_min"].abs() >= gap_min
    )
    baseline_minute = _minute_means(frame, -pre_min, -gap_min, gap_min)
    if baseline_minute.empty:
        raise ValueError("No pre-injection baseline samples are available")
    base_dff = float(baseline_minute["dff_raw"].mean())
    base_temp = float(baseline_minute["temp_raw"].mean())
    baseline_min = _observed_minutes(
        frame.loc[baseline_mask, "time_min"].to_numpy(dtype=float)
    )
    baseline_requested = max(pre_min - gap_min, 0.0)
    baseline_coverage = (
        min(1.0, baseline_min / baseline_requested) if baseline_requested else 0.0
    )
    frame["dff"] = frame["dff_raw"] - base_dff
    frame["temp"] = frame["temp_raw"] - base_temp

    early_end = min(gap_min + 120.0, post_min)
    late_start = 180.0 + gap_min
    early_minute = _minute_means(frame, gap_min, early_end, gap_min)
    late_minute = _minute_means(frame, late_start, post_min, gap_min)
    for minute_part in (early_minute, late_minute):
        minute_part["dff"] = minute_part["dff_raw"] - base_dff
        minute_part["temp"] = minute_part["temp_raw"] - base_temp

    valid = _window_mask(frame["time_min"], -pre_min, post_min) & (
        frame["time_min"].abs() >= gap_min
    )
    valid_residual = valid & frame["time_min"].between(-pre_min, post_min)

    sample_step = (
        float(np.median(np.diff(frame["time_min"].to_numpy())))
        if len(frame) > 1
        else 1.0
    )
    residual, peaks, threshold, prominence = _residual_and_peaks(
        frame, valid_residual, float("nan"), peak_sigma, min_prominence
    )
    finite_residual = residual[np.isfinite(residual)]
    mad = (
        float(np.median(np.abs(finite_residual - np.median(finite_residual))))
        if finite_residual.size
        else float("nan")
    )
    sigma = 1.4826 * mad if np.isfinite(mad) else float("nan")
    residual, peaks, threshold, prominence = _residual_and_peaks(
        frame, valid_residual, sigma, peak_sigma, min_prominence, residual
    )
    frame["residual"] = residual
    observed_min = _observed_minutes(frame.loc[valid, "time_min"].to_numpy())
    peak_rate = len(peaks) / observed_min if observed_min > 0 else float("nan")
    peak_phases = _peak_phase_table(frame, valid, peaks, pre_min, post_min, gap_min)
    pre_phase = peak_phases.iloc[0]
    post_phase = peak_phases.iloc[1]

    early_bins = _bin_table(frame, 10, gap_min, early_end, gap_min)
    corr_temp, _ = _finite_corr(early_bins["dff"], early_bins["temp"])
    corr_activity, _ = _finite_corr(early_bins["dff"], early_bins["activity"])
    dff_late_slope = _slope(late_minute["time_min"], late_minute["dff"])
    reference_late_slope = _slope(late_minute["time_min"], late_minute["reference_raw"])
    reference_drift_flag = bool(
        np.isfinite(dff_late_slope)
        and np.isfinite(reference_late_slope)
        and abs(dff_late_slope) >= 2e-4
        and abs(reference_late_slope) >= 2e-4
        and np.sign(dff_late_slope) != np.sign(reference_late_slope)
    )

    bins = {
        width: _bin_table(frame, width, -pre_min, post_min, gap_min)
        for width in BIN_WIDTHS
    }
    for table in bins.values():
        table["dff"] = table["dff"] - base_dff
        table["temp"] = table["temp"] - base_temp
    lag_minute = _minute_means(frame, -pre_min, post_min, gap_min)
    lag_minute["dff"] = lag_minute["dff_raw"] - base_dff
    lag_minute["temp"] = lag_minute["temp_raw"] - base_temp
    summary: dict[str, Any] = {
        "pre_min": float(pre_min),
        "post_min": float(post_min),
        "gap_min": float(gap_min),
        "base_dff": base_dff,
        "base_temp": base_temp,
        "baseline_min": baseline_min,
        "baseline_coverage": baseline_coverage,
        "observed_min": observed_min,
        "sample_step_s": sample_step * 60.0,
        "peak_sigma": float(peak_sigma),
        "peak_threshold": threshold,
        "peak_min_prominence": prominence,
        "peak_count": int(len(peaks)),
        "peak_rate_per_min": peak_rate,
        "peak_observed_min_pre": float(pre_phase["observed_min"]),
        "peak_count_pre": int(pre_phase["peak_count"]),
        "peak_rate_pre_per_min": float(pre_phase["peak_rate_per_min"]),
        "peak_observed_min_post": float(post_phase["observed_min"]),
        "peak_count_post": int(post_phase["peak_count"]),
        "peak_rate_post_per_min": float(post_phase["peak_rate_per_min"]),
        "peak_amplitude_post_mean": float(post_phase["mean_amplitude"]),
        "sigma": sigma,
        "dff_late_slope_per_min": dff_late_slope,
        "reference_late_slope_per_min": reference_late_slope,
        "reference_drift_flag": reference_drift_flag,
    }
    for name, values in (
        ("dff_early", early_minute["dff"]),
        ("temp_early", early_minute["temp"]),
        ("activity_early", early_minute["activity"]),
        ("dff_late", late_minute["dff"]),
        ("temp_late", late_minute["temp"]),
        ("activity_late", late_minute["activity"]),
    ):
        for key, value in _stats(values).items():
            summary[f"{name}_{key}"] = value
    summary["early_r_temp"] = corr_temp
    summary["early_r_activity"] = corr_activity
    if provenance:
        summary.update(provenance)

    return PhotometryReport(
        summary=summary,
        series=frame[
            [
                "time_min",
                "dff_raw",
                "dff",
                "temp_raw",
                "temp",
                "activity",
                "residual",
            ]
        ].copy(),
        bins=bins,
        peaks=peaks,
        lag=_lag_table(lag_minute, gap_min),
        peak_phases=peak_phases,
    )


def summary_frame(report: PhotometryReport) -> pd.DataFrame:
    """Flatten the summary into a one-row CSV-friendly frame."""
    return pd.DataFrame([report.summary])


def long_summary(report: PhotometryReport) -> pd.DataFrame:
    """Two-column key/value table for the GUI and HTML report."""
    rows = []
    for key, value in report.summary.items():
        if isinstance(value, float):
            if np.isnan(value):
                text = "—"
            elif abs(value) < 0.001 and value != 0:
                text = f"{value:+.4f}"
            else:
                text = f"{value:+.3f}"
        else:
            text = str(value)
        rows.append({"metric": key, "value": text})
    return pd.DataFrame(rows)
