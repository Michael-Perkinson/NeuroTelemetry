from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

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
