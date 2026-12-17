from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.export.photometry_report_graphs import (
    _envelope,
    export_report_bundle,
)
from src.core.photometry.photometry_report import build_report, long_summary


def _frame() -> pd.DataFrame:
    minutes = np.arange(-120.0, 360.0, 1.0)
    dff = np.where(minutes < 0, 1.0, 2.0)
    temp = np.where(minutes < 0, 36.0, 37.0)
    activity = np.full_like(minutes, 10.0)
    return pd.DataFrame(
        {
            "TimeRel": minutes * 60.0,
            "dFoF_465": dff,
            "Temp": temp,
            "Activity": activity,
        }
    )


def test_build_report_subtracts_baseline_and_splits_windows() -> None:
    report = build_report(_frame(), pre_min=120, post_min=360, gap_min=2.5)
    assert report.summary["dff_early_mean"] == 1.0
    assert report.summary["temp_early_mean"] == 1.0
    assert report.summary["dff_late_mean"] == 1.0
    assert report.summary["activity_early_mean"] == 10.0
    assert report.summary["observed_min"] == 475.0
    assert set(report.bins) == {15, 30, 60}
    assert not report.bins[30].empty
    assert len(report.lag) == 61
    assert "peak_count" in report.summary


def test_build_report_requires_time_and_signal() -> None:
    try:
        build_report(pd.DataFrame({"TimeRel": [0.0]}))
    except ValueError as exc:
        assert "dFoF_465" in str(exc)
    else:
        raise AssertionError("expected missing signal to raise")


def test_export_report_bundle_writes_tables_figures_and_html(tmp_path: Path) -> None:
    report = build_report(_frame(), pre_min=120, post_min=360, gap_min=2.5)
    paths = export_report_bundle(report, tmp_path / "report")
    for key in ("summary_csv", "html", "trace", "binned", "early", "peaks", "lag"):
        assert paths[key].is_file(), key
    assert (tmp_path / "report" / "binned_30min.csv").is_file()
    assert (tmp_path / "report" / "peaks.csv").is_file()
    assert (tmp_path / "report" / "lag.csv").is_file()
    assert "Photometry report" in paths["html"].read_text(encoding="utf-8")
    table = long_summary(report)
    assert {"metric", "value"} <= set(table.columns)


def test_report_bundle_exports_sample_level_aligned_trace_csv(tmp_path: Path) -> None:
    seconds = np.arange(-600.0, 600.0, 30.0)
    minutes = seconds / 60.0
    frame = pd.DataFrame(
        {
            "TimeRel": seconds,
            "dFoF_465": np.where(minutes < 0, 1.0, 2.5),
            "Temp": np.where(minutes < 0, 36.0, 37.5),
            "Activity": np.arange(len(seconds), dtype=float),
        }
    )
    report = build_report(frame, pre_min=10, post_min=10, gap_min=2.5)
    paths = export_report_bundle(report, tmp_path / "report")

    assert paths["aligned_trace_csv"].is_file()
    trace = pd.read_csv(paths["aligned_trace_csv"])
    assert len(trace) == len(seconds)
    assert trace["time_rel_s"].tolist() == seconds.tolist()
    assert trace["time_rel_min"].tolist() == minutes.tolist()
    post_sample = trace.loc[trace["time_rel_s"] == 30.0].iloc[0]
    assert post_sample["dff_465_raw"] == 2.5
    assert post_sample["dff_465_baseline_relative"] == 1.5
    assert post_sample["temp_raw_c"] == 37.5
    assert post_sample["temp_baseline_relative_c"] == 1.5
    assert post_sample["activity"] == 21.0
    assert bool(post_sample["in_injection_gap"])
    assert not bool(post_sample["in_analysis_window"])
    analysed_sample = trace.loc[trace["time_rel_s"] == 300.0].iloc[0]
    assert not bool(analysed_sample["in_injection_gap"])
    assert bool(analysed_sample["in_analysis_window"])
    gap_rows = trace.loc[trace["time_rel_min"].abs() < 2.5]
    assert not gap_rows.empty
    assert gap_rows["in_injection_gap"].all()
    assert not gap_rows["in_analysis_window"].any()
    html = paths["html"].read_text(encoding="utf-8")
    assert 'href="aligned_trace.csv"' in html


def test_lag_positive_means_photometry_leads() -> None:
    minutes = np.arange(-120.0, 360.0, 1.0)
    dff = np.zeros_like(minutes)
    temp = np.zeros_like(minutes)
    dff[minutes == 10] = 1.0
    temp[minutes == 15] = 1.0
    frame = pd.DataFrame(
        {
            "TimeRel": minutes * 60.0,
            "dFoF_465": dff,
            "Temp": temp,
            "Activity": np.zeros_like(minutes),
        }
    )
    report = build_report(frame, pre_min=120, post_min=360, gap_min=2.5)
    lag = report.lag.dropna(subset=["temp_r"])
    best = lag.loc[lag["temp_r"].abs().idxmax()]
    assert int(best["lag_min"]) == 5
    assert best["temp_r"] > 0.9


def test_gap_spike_is_not_reported_as_a_peak() -> None:
    frame = _frame()
    gap_index = (frame["TimeRel"] / 60.0).abs().idxmin()
    frame.loc[gap_index, "dFoF_465"] = 100.0
    report = build_report(frame, pre_min=120, post_min=360, gap_min=2.5)
    if not report.peaks.empty:
        assert (report.peaks["time_min"].abs() >= 2.5).all()


def test_short_post_window_has_no_fictitious_late_bin() -> None:
    report = build_report(_frame(), pre_min=120, post_min=100, gap_min=2.5)
    assert report.summary["dff_late_n"] == 0
    assert report.bins[30]["bin_end"].max() <= 100


def test_gap_must_be_smaller_than_baseline() -> None:
    try:
        build_report(_frame(), pre_min=1, post_min=360, gap_min=2.5)
    except ValueError as exc:
        assert "gap_min" in str(exc)
    else:
        raise AssertionError("expected invalid gap to raise")


def test_reference_drift_flag_tracks_opposite_late_slopes() -> None:
    minutes = np.arange(-120.0, 360.0, 1.0)
    frame = _frame()
    frame["dFoF_465"] = np.where(minutes < 0, 1.0, 1.0 + 0.001 * minutes)
    frame["dFoF_405"] = np.where(minutes < 0, 0.0, -0.001 * minutes)
    report = build_report(frame, pre_min=120, post_min=360, gap_min=2.5)
    assert report.summary["reference_drift_flag"] is True

    frame["dFoF_405"] = np.where(minutes < 0, 0.0, 0.001 * minutes)
    report = build_report(frame, pre_min=120, post_min=360, gap_min=2.5)
    assert report.summary["reference_drift_flag"] is False


def test_gap_only_artifact_does_not_contaminate_baseline_or_early_means() -> None:
    minutes = np.arange(-1200, 3600, dtype=float) / 10.0
    frame = pd.DataFrame(
        {
            "TimeRel": minutes * 60.0,
            "dFoF_465": np.where(np.abs(minutes) < 2.5, 1000.0, 0.0),
        }
    )
    report = build_report(frame, pre_min=120, post_min=360, gap_min=2.5)
    assert report.summary["base_dff"] == 0.0
    assert report.summary["dff_early_mean"] == 0.0
    assert report.summary["dff_late_mean"] == 0.0


def test_empty_early_window_returns_empty_stats_not_keyerror() -> None:
    report = build_report(_frame(), pre_min=120, post_min=1, gap_min=2.5)
    assert report.summary["dff_early_n"] == 0
    assert report.summary["dff_late_n"] == 0
    assert list(report.bins[30].columns) == [
        "bin_start",
        "bin_end",
        "bin_mid",
        "dff",
        "temp",
        "activity",
        "n",
    ]
    assert (report.bins[30]["bin_end"] <= 1).all()


def test_envelope_keeps_nan_and_time_gap_separators() -> None:
    x: np.ndarray = np.arange(5, dtype=float)
    y = np.array([0.0, 0.0, np.nan, 10.0, 10.0])
    out_x, out_y = _envelope(x, y)
    assert np.isnan(out_y).any()

    out_x, out_y = _envelope(
        np.array([0.0, 1.0, 10.0, 11.0]), np.array([0.0, 1.0, 2.0, 3.0])
    )
    assert np.isnan(out_y).any()

    out_x, out_y = _envelope(
        np.arange(8, dtype=float),
        np.arange(8, dtype=float)[::-1],
        max_points=2,
    )
    finite = np.isfinite(out_x)
    assert np.all(np.diff(out_x[finite]) > 0)


def test_fractional_gap_lag_keeps_all_filtered_minute_groups() -> None:
    minutes = np.arange(-1200, 1400, dtype=float) / 10.0
    frame = pd.DataFrame(
        {
            "TimeRel": minutes * 60.0,
            "dFoF_465": np.sin(minutes / 10.0),
            "Temp": np.cos(minutes / 12.0),
            "Activity": np.sin(minutes / 7.0),
        }
    )
    report = build_report(frame, pre_min=120, post_min=140, gap_min=2.5)
    zero = report.lag[report.lag["lag_min"] == 0].iloc[0]
    assert int(zero["temp_n"]) == 256
    assert int(zero["activity_n"]) == 256


def test_report_html_escapes_source_provenance(tmp_path: Path) -> None:
    report = build_report(
        _frame(),
        pre_min=120,
        post_min=360,
        gap_min=2.5,
        provenance={"source_telemetry": "C:/A&B/<img src=x onerror=alert(1)>.csv"},
    )
    paths = export_report_bundle(report, tmp_path / "report")
    text = paths["html"].read_text(encoding="utf-8")
    assert "C:/A&amp;B/" in text
    assert "&lt;img src=x" in text
    assert "<img src=x" not in text


def _noisy_frame(
    spikes: dict[float, float],
    *,
    outage: tuple[float, float] | None = None,
    telemetry: bool = True,
) -> pd.DataFrame:
    """One-second samples with small noise and spikes at exact minute marks."""
    seconds: np.ndarray = np.arange(-120 * 60, 360 * 60, dtype=float)
    minutes = seconds / 60.0
    rng = np.random.default_rng(0)
    dff = rng.normal(0.0, 0.01, size=seconds.size)
    for at, height in spikes.items():
        dff[np.argmin(np.abs(minutes - at))] += height
    frame = pd.DataFrame({"TimeRel": seconds, "dFoF_465": dff})
    if telemetry:
        frame["Temp"] = np.where(minutes < 0, 36.0, 37.0)
        frame["Activity"] = 5.0
    if outage is not None:
        frame = frame[~((minutes >= outage[0]) & (minutes < outage[1]))]
    return frame.reset_index(drop=True)


def _phase(report, name: str) -> pd.Series:
    table = report.peak_phases.set_index("phase")
    return table.loc[name]


def test_peak_phases_split_counts_rates_and_post_amplitude() -> None:
    spikes = {-60.0: 1.0, -30.0: 1.0, 10.0: 2.0, 100.0: 2.0, 200.0: 3.0}
    report = build_report(_noisy_frame(spikes), pre_min=120, post_min=360)
    pre = _phase(report, "pre")
    post = _phase(report, "post")

    assert int(pre["peak_count"]) == 2
    assert int(post["peak_count"]) == 3
    assert report.summary["peak_count"] == 5
    assert pre["observed_min"] == pytest.approx(117.5, abs=0.05)
    assert post["observed_min"] == pytest.approx(357.5, abs=0.05)
    assert pre["peak_rate_per_min"] == pytest.approx(2 / pre["observed_min"])
    assert post["peak_rate_per_min"] == pytest.approx(3 / post["observed_min"])
    expected_post = report.peaks.loc[report.peaks["time_min"] > 0, "amplitude"]
    assert post["mean_amplitude"] == pytest.approx(float(expected_post.mean()))
    assert post["mean_amplitude"] == pytest.approx(7 / 3, rel=0.05)

    summary = report.summary
    assert summary["peak_count_pre"] == 2
    assert summary["peak_count_post"] == 3
    assert summary["peak_rate_pre_per_min"] == pre["peak_rate_per_min"]
    assert summary["peak_rate_post_per_min"] == post["peak_rate_per_min"]
    assert summary["peak_observed_min_pre"] == pre["observed_min"]
    assert summary["peak_observed_min_post"] == post["observed_min"]
    assert summary["peak_amplitude_post_mean"] == post["mean_amplitude"]


def test_peak_phase_rate_uses_observed_not_nominal_minutes() -> None:
    spikes = {50.0: 1.0, 200.0: 1.0}
    report = build_report(
        _noisy_frame(spikes, outage=(100.0, 160.0)), pre_min=120, post_min=360
    )
    post = _phase(report, "post")
    assert int(post["peak_count"]) == 2
    assert post["observed_min"] == pytest.approx(297.5, abs=0.05)
    assert post["peak_rate_per_min"] == pytest.approx(2 / 297.5, rel=1e-3)
    assert post["window_end_min"] - post["window_start_min"] == 357.5


def test_peak_phase_boundaries_exclude_injection_gap() -> None:
    spikes = {-3.0: 1.0, -1.0: 50.0, 1.0: 50.0, 3.0: 1.0}
    report = build_report(_noisy_frame(spikes), pre_min=120, post_min=360)
    assert int(_phase(report, "pre")["peak_count"]) == 1
    assert int(_phase(report, "post")["peak_count"]) == 1
    assert (report.peaks["time_min"].abs() >= 2.5).all()
    assert _phase(report, "pre")["window_end_min"] == -2.5
    assert _phase(report, "post")["window_start_min"] == 2.5


def test_peak_phases_with_no_peaks_report_zero_rate_and_nan_amplitude() -> None:
    report = build_report(_noisy_frame({}), pre_min=120, post_min=360)
    for name in ("pre", "post"):
        phase = _phase(report, name)
        assert int(phase["peak_count"]) == 0
        assert phase["peak_rate_per_min"] == 0.0
        assert np.isnan(phase["mean_amplitude"])
    assert np.isnan(report.summary["peak_amplitude_post_mean"])


def test_missing_post_phase_has_nan_rate_not_zero() -> None:
    report = build_report(_frame(), pre_min=120, post_min=1, gap_min=2.5)
    post = _phase(report, "post")
    assert post["observed_min"] == 0.0
    assert int(post["peak_count"]) == 0
    assert np.isnan(post["peak_rate_per_min"])
    assert np.isnan(report.summary["peak_rate_post_per_min"])


def test_export_writes_workbook_with_every_bin_width(tmp_path: Path) -> None:
    report = build_report(_frame(), pre_min=120, post_min=360, gap_min=2.5)
    paths = export_report_bundle(report, tmp_path / "report")
    workbook = paths["workbook"]
    assert workbook == tmp_path / "report" / "binned_report.xlsx"
    assert workbook.parent == paths["html"].parent
    sheets = pd.read_excel(workbook, sheet_name=None)
    assert list(sheets) == [
        "Bins 15 min",
        "Bins 30 min",
        "Bins 60 min",
        "Peak phases",
        "Notes",
    ]
    for width in (15, 30, 60):
        pd.testing.assert_frame_equal(
            sheets[f"Bins {width} min"],
            report.bins[width],
            check_dtype=False,
        )
    assert list(sheets["Peak phases"]["phase"]) == ["pre", "post"]
    phases_csv = pd.read_csv(paths["peak_phases_csv"])
    assert list(phases_csv.columns) == list(report.peak_phases.columns)
    html = paths["html"].read_text(encoding="utf-8")
    assert "Peaks by injection phase" in html
    assert "binned_report.xlsx" in html
    summary = pd.read_csv(paths["summary_csv"])
    assert {"peak_count_pre", "peak_count_post", "peak_amplitude_post_mean"} <= set(
        summary.columns
    )


def test_workbook_handles_missing_telemetry_and_empty_bins(tmp_path: Path) -> None:
    report = build_report(_noisy_frame({}, telemetry=False), pre_min=120, post_min=360)
    assert report.bins[60]["temp"].isna().all()
    paths = export_report_bundle(report, tmp_path / "report")
    sheet = pd.read_excel(paths["workbook"], sheet_name="Bins 60 min")
    assert sheet["temp"].isna().all()
    assert sheet["activity"].isna().all()
    assert (sheet["n"] > 0).all()

    short = build_report(_frame(), pre_min=120, post_min=1, gap_min=2.5)
    short.bins[15] = short.bins[15].iloc[0:0]
    paths = export_report_bundle(short, tmp_path / "short")
    empty = pd.read_excel(paths["workbook"], sheet_name="Bins 15 min")
    assert empty.empty
    assert list(empty.columns) == list(short.bins[15].columns)
