from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import welch
from scipy.signal.windows import hamming

from src.core.respiratory.respiratory_psd_analysis import (
    DEFAULT_PSD_DRIFT_R2_THRESHOLD,
    DEFAULT_PSD_NFFT,
    DEFAULT_PSD_OVERLAP_FRACTION,
    DEFAULT_PSD_RESAMPLE_HZ,
    DEFAULT_PSD_SEGMENT_SECONDS,
    DEFAULT_PSD_SMOOTH_NPERSEG,
    _aggregate_window_psds,
    _build_ttot_trace,
    _compute_welch_psd,
    _get_segment_bounds,
    _psd_metrics_summary_table,
    _resample_segment,
    _segment_drift_r2,
    _trim_period_ends,
    analyze_ttot_psd,
    export_ttot_traces,
    plot_psd_results,
)


def _make_trace_df(duration_s: float, interval_s: float = 1.0) -> pd.DataFrame:
    times: np.ndarray = np.arange(0.0, duration_s + interval_s, interval_s, dtype=float)
    ttot = 1.0 + 0.1 * np.sin(2.0 * np.pi * 0.2 * times)
    return pd.DataFrame({"TimeOfBreath_s": times, "Ttot_s": ttot})


def _make_period(duration_s: float, interval_s: float = 1.0) -> dict[str, object]:
    peak_times = pd.Series(np.arange(0.0, duration_s + interval_s, interval_s))
    return {
        "name": f"Period_0_{duration_s}",
        "start_time": 0.0,
        "end_time": duration_s,
        "peak_times": peak_times,
        "trough_times": peak_times.iloc[:-1],
        "peak_indices": peak_times,
        "trough_indices": peak_times.iloc[:-1],
    }


def _make_drifting_period(duration_s: float) -> dict[str, object]:
    """A period whose breath intervals drift linearly rather than oscillate."""
    n_breaths = int(duration_s / 0.8) + 1
    intervals = np.linspace(0.5, 1.1, n_breaths - 1)
    peak_times = pd.Series(np.concatenate(([0.0], np.cumsum(intervals))))
    return {
        "name": f"DriftPeriod_0_{duration_s}",
        "start_time": 0.0,
        "end_time": float(peak_times.iloc[-1]),
        "peak_times": peak_times,
        "trough_times": peak_times.iloc[:-1],
        "peak_indices": peak_times,
        "trough_indices": peak_times.iloc[:-1],
    }


def test_segment_drift_r2_flags_linear_trend_dominated_segment() -> None:
    time_s = np.arange(0.0, 50.0, 0.1)
    drifting_values = 0.5 + 0.02 * time_s  # pure linear drift, no oscillation

    r2 = _segment_drift_r2(time_s, drifting_values)

    assert r2 > DEFAULT_PSD_DRIFT_R2_THRESHOLD
    assert np.isclose(r2, 1.0, atol=1e-6)


def test_segment_drift_r2_is_low_for_oscillatory_signal_without_drift() -> None:
    time_s = np.arange(0.0, 50.0, 0.1)
    oscillating_values = 1.0 + 0.1 * np.sin(2.0 * np.pi * 0.2 * time_s)

    r2 = _segment_drift_r2(time_s, oscillating_values)

    assert r2 < DEFAULT_PSD_DRIFT_R2_THRESHOLD


def test_segment_drift_r2_handles_constant_signal_without_division_by_zero() -> None:
    time_s = np.arange(0.0, 50.0, 0.1)
    constant_values = np.full_like(time_s, 1.0)

    assert _segment_drift_r2(time_s, constant_values) == 0.0


def test_analyze_ttot_psd_rejects_invalid_custom_settings(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="end trim"):
        analyze_ttot_psd({}, tmp_path, end_trim_samples=-1)
    with pytest.raises(ValueError, match="AUC band"):
        analyze_ttot_psd({}, tmp_path, auc_band_hz=-0.1)
    with pytest.raises(ValueError, match="comparison Welch window"):
        analyze_ttot_psd({}, tmp_path, welch_windows=1, nfft=128)
    with pytest.raises(ValueError, match="primary Welch window"):
        analyze_ttot_psd({}, tmp_path, smooth_nperseg=300, nfft=200)
    with pytest.raises(ValueError, match="overlap fraction"):
        analyze_ttot_psd({}, tmp_path, overlap_fraction=1.0)
    with pytest.raises(ValueError, match="resample rate"):
        analyze_ttot_psd({}, tmp_path, resample_hz=float("nan"))


def test_segments_shorter_than_configured_duration_are_discarded() -> None:
    assert (
        _get_segment_bounds(
            0.0,
            DEFAULT_PSD_SEGMENT_SECONDS - 0.1,
            DEFAULT_PSD_SEGMENT_SECONDS,
        )
        == []
    )


def test_long_periods_split_into_contiguous_configured_segments() -> None:
    bounds = _get_segment_bounds(
        0.0,
        3 * DEFAULT_PSD_SEGMENT_SECONDS,
        DEFAULT_PSD_SEGMENT_SECONDS,
    )

    assert bounds == [
        (0.0, DEFAULT_PSD_SEGMENT_SECONDS),
        (DEFAULT_PSD_SEGMENT_SECONDS, 2 * DEFAULT_PSD_SEGMENT_SECONDS),
        (2 * DEFAULT_PSD_SEGMENT_SECONDS, 3 * DEFAULT_PSD_SEGMENT_SECONDS),
    ]


def test_export_ttot_traces_preserves_period_indices(tmp_path: Path) -> None:
    periods = [
        {"peak_times": pd.Series([0.0, 1.0, 3.0])},
        {"peak_times": pd.Series([10.0, 13.0, 17.0])},
    ]

    export_ttot_traces({"0.0-20.0": periods}, tmp_path)

    exported = pd.read_csv(tmp_path / "Ttot_0.0_20.0.csv")
    assert exported.columns.tolist() == [
        "TimeOfBreath_s",
        "Ttot_s",
        "PeriodIndex",
    ]
    assert exported.to_dict("list") == {
        "TimeOfBreath_s": [0.0, 1.0, 10.0, 13.0],
        "Ttot_s": [1.0, 2.0, 3.0, 4.0],
        "PeriodIndex": [1, 1, 2, 2],
    }


def test_build_ttot_trace_drops_invalid_and_nonmonotonic_peaks() -> None:
    period = {
        "peak_times": pd.Series([0.0, 1.0, 1.0, np.inf, 3.0, 2.0, 4.0]),
    }

    trace_df = _build_ttot_trace(period)

    assert trace_df.to_dict("list") == {
        "TimeOfBreath_s": [0.0, 1.0, 2.0, 3.0],
        "Ttot_s": [1.0, 1.0, 1.0, 1.0],
    }


def test_trim_period_ends_removes_configured_edge_samples() -> None:
    trace_df = _make_trace_df(duration_s=20.0, interval_s=1.0)

    trimmed = _trim_period_ends(trace_df, n_samples=3)

    assert trimmed["TimeOfBreath_s"].tolist() == list(np.arange(3.0, 18.0))


def test_resampled_segments_have_expected_length_and_columns() -> None:
    trace_df = _make_trace_df(duration_s=180.0, interval_s=1.0)

    resampled = _resample_segment(
        trace_df=trace_df,
        segment_start=0.0,
        segment_seconds=DEFAULT_PSD_SEGMENT_SECONDS,
        resample_hz=DEFAULT_PSD_RESAMPLE_HZ,
    )

    assert resampled is not None
    assert resampled.columns.tolist() == [
        "SegmentTime_s",
        "AbsoluteTime_s",
        "Ttot_s",
    ]
    assert len(resampled) == int(DEFAULT_PSD_SEGMENT_SECONDS * DEFAULT_PSD_RESAMPLE_HZ)
    assert resampled["Ttot_s"].isna().sum() == 0
    assert resampled["SegmentTime_s"].iloc[0] == 0.0
    assert np.isclose(
        resampled["SegmentTime_s"].iloc[-1],
        DEFAULT_PSD_SEGMENT_SECONDS - (1.0 / DEFAULT_PSD_RESAMPLE_HZ),
    )


def test_resample_segment_rejects_insufficient_boundary_coverage() -> None:
    trace_df = _make_trace_df(duration_s=40.0, interval_s=1.0)

    assert (
        _resample_segment(
            trace_df=trace_df,
            segment_start=0.0,
            segment_seconds=DEFAULT_PSD_SEGMENT_SECONDS,
            resample_hz=DEFAULT_PSD_RESAMPLE_HZ,
        )
        is None
    )


def test_resample_segment_rejects_nonphysical_cubic_spline_output() -> None:
    trace_df = pd.DataFrame(
        {
            "TimeOfBreath_s": [0.0, 1.0, 1.1, 2.1],
            "Ttot_s": [1.0, 0.1, 1.0, 0.1],
        }
    )

    assert (
        _resample_segment(
            trace_df=trace_df,
            segment_start=0.0,
            segment_seconds=1.1,
            resample_hz=10.0,
        )
        is None
    )


def test_welch_psd_recovers_expected_modulation_frequency() -> None:
    time_s: np.ndarray = np.arange(
        0.0,
        DEFAULT_PSD_SEGMENT_SECONDS,
        1.0 / DEFAULT_PSD_RESAMPLE_HZ,
        dtype=float,
    )
    modulation_hz = 0.2
    signal = np.sin(2.0 * np.pi * modulation_hz * time_s)

    freq_hz, psd = _compute_welch_psd(
        signal=signal,
        resample_hz=DEFAULT_PSD_RESAMPLE_HZ,
        smooth_nperseg=DEFAULT_PSD_SMOOTH_NPERSEG,
        overlap_fraction=DEFAULT_PSD_OVERLAP_FRACTION,
        nfft=DEFAULT_PSD_NFFT,
    )

    peak_freq = float(freq_hz[int(np.argmax(psd))])
    assert np.isclose(peak_freq, modulation_hz, atol=0.03)


def test_welch_psd_uses_symmetric_hamming_configuration() -> None:
    signal = np.linspace(0.0, 1.0, 500) + np.sin(
        2.0 * np.pi * 0.2 * np.arange(500) / DEFAULT_PSD_RESAMPLE_HZ
    )

    freq_hz, psd = _compute_welch_psd(
        signal=signal,
        resample_hz=DEFAULT_PSD_RESAMPLE_HZ,
        smooth_nperseg=100,
        overlap_fraction=0.5,
        nfft=2048,
    )
    centered = signal - signal.mean()
    expected_freq, expected_psd = welch(
        centered,
        fs=DEFAULT_PSD_RESAMPLE_HZ,
        window=hamming(100, sym=True),
        nperseg=100,
        noverlap=50,
        nfft=2048,
        detrend=False,
        scaling="density",
    )

    assert np.array_equal(freq_hz, expected_freq)
    assert np.allclose(psd, expected_psd)

    _, comparison_psd = _compute_welch_psd(
        signal=signal,
        resample_hz=DEFAULT_PSD_RESAMPLE_HZ,
        smooth_nperseg=167,
        overlap_fraction=0.5,
        nfft=2048,
    )
    assert not np.allclose(psd, comparison_psd)


def test_aggregate_window_psds_preserves_segment_average_and_empty_result() -> None:
    frequencies = np.array([0.0, 0.5, 1.0])
    segments = [np.array([1.0, 2.0, 3.0]), np.array([3.0, 4.0, 5.0])]
    comparison_segments = [np.array([2.0, 3.0, 4.0]), np.array([4.0, 5.0, 6.0])]

    curve, comparison_curve, metrics = _aggregate_window_psds(
        "window", frequencies, segments, comparison_segments, auc_band_hz=0.5
    )

    assert curve is not None
    assert comparison_curve is not None
    assert metrics is not None
    assert curve["PSD"].tolist() == [2.0, 3.0, 4.0]
    assert comparison_curve["PSD"].tolist() == [3.0, 4.0, 5.0]
    assert metrics == {"fmax": 1.0, "PSDmax": 4.0, "AUC": 1.75, "n_segments": 2}
    assert _aggregate_window_psds(
        "empty", None, [], [], auc_band_hz=0.5
    ) == (None, None, None)


def test_window_metrics_warn_when_fmax_is_below_nominal_resolution() -> None:
    metrics = _psd_metrics_summary_table(
        {"window": {"fmax": 0.02, "PSDmax": 1.0, "AUC": 0.5, "n_segments": 1}},
        resample_hz=10.0,
        smooth_nperseg=100,
    )

    assert metrics["NominalWelchResolution_Hz"].tolist() == [0.1]
    assert "below nominal Welch resolution" in metrics["QC_Warning"].iloc[0]


def test_analyze_ttot_psd_exports_expected_outputs(local_tmpdir: Path) -> None:
    window_periods = {
        "0.0-180.0": [_make_period(duration_s=180.0, interval_s=1.0)],
    }
    output_folder = local_tmpdir / "PSD"

    results = analyze_ttot_psd(
        window_periods=window_periods,
        output_folder=output_folder,
        log=lambda _msg: None,
    )

    assert len(results["segment_summary"]) == 3
    assert not results["per_segment_psd"].empty
    assert not results["comparison_per_segment_psd"].empty
    assert not results["per_window_psd"].empty
    assert not results["comparison_per_window_psd"].empty
    assert not results["pooled_psd"].empty
    assert not results["resampled_traces"].empty
    assert results["window_metrics"]["n_segments"].tolist() == [3]
    assert results["config"]["WelchComparisonNperseg"] == 167
    assert results["segment_summary"].columns[0] == "AnalysisID"
    assert results["rejection_log"].columns[0] == "AnalysisID"

    expected_files = {
        "ttot_psd_rejected.csv",
        "ttot_psd_segment_summary.csv",
        "ttot_psd_per_segment.csv",
        "ttot_psd_comparison_per_segment.csv",
        "ttot_psd_per_window.csv",
        "ttot_psd_comparison_per_window.csv",
        "ttot_psd_pooled.csv",
        "ttot_resampled_segments.csv",
        "ttot_psd_window_metrics.csv",
        "ttot_psd_summary.xlsx",
    }
    assert expected_files.issubset({p.name for p in output_folder.iterdir()})
    with pd.ExcelFile(output_folder / "ttot_psd_summary.xlsx") as workbook:
        assert "Comparison PSD" in workbook.sheet_names


def test_analyze_ttot_psd_records_rejections_for_short_periods(
    local_tmpdir: Path,
) -> None:
    window_periods = {
        "0.0-40.0": [_make_period(duration_s=40.0, interval_s=1.0)],
    }

    results = analyze_ttot_psd(
        window_periods=window_periods,
        output_folder=local_tmpdir / "PSD",
        log=lambda _msg: None,
    )

    assert results["segment_summary"].empty
    assert results["per_segment_psd"].empty
    assert results["per_window_psd"].empty
    assert results["pooled_psd"].empty
    assert len(results["rejection_log"]) == 1
    assert "period too short" in results["rejection_log"]["RejectionReason"].iloc[0]
    for filename in [
        "ttot_psd_segment_summary.csv",
        "ttot_psd_per_segment.csv",
        "ttot_psd_comparison_per_segment.csv",
        "ttot_psd_per_window.csv",
        "ttot_psd_comparison_per_window.csv",
        "ttot_psd_pooled.csv",
        "ttot_resampled_segments.csv",
    ]:
        assert (local_tmpdir / "PSD" / filename).exists()
    assert results["segment_summary"].columns[0] == "AnalysisID"
    assert results["rejection_log"].columns[0] == "AnalysisID"


def test_analyze_ttot_psd_flags_drift_dominated_segments(local_tmpdir: Path) -> None:
    window_periods = {
        "0.0-200.0": [_make_drifting_period(duration_s=200.0)],
    }

    results = analyze_ttot_psd(
        window_periods=window_periods,
        output_folder=local_tmpdir / "PSD",
        log=lambda _msg: None,
    )

    segment_summary = results["segment_summary"]
    assert not segment_summary.empty
    assert segment_summary["DriftDominated"].any()
    drift_r2 = segment_summary.loc[segment_summary["DriftDominated"], "DriftR2"]
    assert (drift_r2 > DEFAULT_PSD_DRIFT_R2_THRESHOLD).all()

    window_metrics = results["window_metrics"]
    assert "possible drift dominates" in window_metrics["QC_Warning"].iloc[0]


def test_analyze_ttot_psd_does_not_flag_drift_for_non_drifting_signal(
    local_tmpdir: Path,
) -> None:
    window_periods = {
        "0.0-180.0": [_make_period(duration_s=180.0, interval_s=1.0)],
    }

    results = analyze_ttot_psd(
        window_periods=window_periods,
        output_folder=local_tmpdir / "PSD",
        log=lambda _msg: None,
    )

    segment_summary = results["segment_summary"]
    assert not segment_summary["DriftDominated"].any()
    assert "drift" not in results["window_metrics"]["QC_Warning"].iloc[0]


def test_empty_plot_overwrites_stale_summary_images(local_tmpdir: Path) -> None:
    output_folder = local_tmpdir / "PSD"
    output_folder.mkdir()
    png_path = output_folder / "ttot_psd_summary.png"
    svg_path = output_folder / "ttot_psd_summary.svg"
    png_path.write_text("stale")
    svg_path.write_text("stale")

    plot_psd_results(
        {"per_window_psd": pd.DataFrame(), "per_window_metrics": {}},
        output_folder=output_folder,
        log=lambda _msg: None,
    )

    assert png_path.read_bytes() != b"stale"
    assert svg_path.read_text(encoding="utf-8") != "stale"


def test_analyze_ttot_psd_config_fields_and_order_are_stable(
    local_tmpdir: Path,
) -> None:
    results = analyze_ttot_psd(
        window_periods={"0.0-180.0": [_make_period(duration_s=180.0)]},
        output_folder=local_tmpdir / "run_PressureAnalysis" / "PSD",
        log=lambda _msg: None,
    )

    assert list(results["config"].items()) == [
        ("Metric", "Ttot"),
        ("AnalysisID", "run_PressureAnalysis"),
        ("ResampleHz", 10.0),
        ("SegmentDuration_s", 50.0),
        ("EndTrimSamples", 10),
        ("WelchSmoothNperseg", 100),
        ("WelchComparisonDivisor", 3),
        ("WelchComparisonNperseg", 167),
        ("WelchComparisonNpersegFormula", "round(segment_points / divisor)"),
        ("WelchOverlapFraction", 0.5),
        ("WelchWindow", "hamming"),
        ("WelchWindowSampling", "symmetric"),
        ("NominalWelchResolution_Hz", 0.1),
        ("MeanCentered", True),
        ("Detrended", False),
        ("NFFT", 2048),
        ("AUCBandHz", 0.25),
        ("AUCBandStatus", "Exploratory mouse adaptation"),
    ]
    assert list(results) == [
        "config",
        "segment_summary",
        "per_segment_psd",
        "comparison_per_segment_psd",
        "per_window_psd",
        "comparison_per_window_psd",
        "pooled_psd",
        "resampled_traces",
        "per_window_metrics",
        "window_metrics",
        "rejection_log",
    ]


def test_analyze_ttot_psd_log_messages_are_stable(local_tmpdir: Path) -> None:
    messages: list[str] = []
    output_folder = local_tmpdir / "PSD"

    analyze_ttot_psd(
        window_periods={
            "0.0-180.0": [_make_period(duration_s=180.0), _make_period(20.0)],
            "empty": [],
        },
        output_folder=output_folder,
        log=messages.append,
    )

    assert messages == [
        "WARNING — fmax at DC or near Nyquist for: 0.0-180.0: 0.0000 Hz. "
        "Check PSD curve manually.",
        "Ttot PSD: 1 periods/segments rejected — see ttot_psd_rejected.csv",
        "Ttot PSD: 3 / 3 candidate 50s segments used.",
        f"Ttot PSD workbook saved: {output_folder / 'ttot_psd_summary.xlsx'}",
    ]


def test_plot_psd_results_writes_and_logs_summary_images(local_tmpdir: Path) -> None:
    results = analyze_ttot_psd(
        window_periods={"0.0-180.0": [_make_period(duration_s=180.0)]},
        output_folder=local_tmpdir / "PSD",
        log=lambda _msg: None,
    )
    messages: list[str] = []
    output_folder = local_tmpdir / "plots"

    plot_psd_results(results, output_folder, log=messages.append)
    plot_psd_results(
        {"per_window_psd": pd.DataFrame(), "per_window_metrics": {}},
        local_tmpdir / "empty_plots",
        log=messages.append,
    )

    png = output_folder / "ttot_psd_summary.png"
    svg = output_folder / "ttot_psd_summary.svg"
    assert messages == [
        f"Ttot PSD summary plot saved: {png}",
        f"Ttot PSD summary plot saved: {svg}",
        "Ttot PSD plot contains no valid per-window PSD results.",
    ]
    assert png.stat().st_size > 0
    assert "fmax per window" in svg.read_text(encoding="utf-8")
    assert (local_tmpdir / "empty_plots" / "ttot_psd_summary.svg").exists()
