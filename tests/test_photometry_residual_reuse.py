from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.photometry.photometry_report import build_report


def test_build_report_reuses_residual_for_peak_detection(monkeypatch) -> None:
    # Multiple samples per rolling window are essential: one sample per
    # minute gives zero residuals and cannot exercise real peak detection.
    minutes = np.arange(-120.0, 361.0, 0.25)
    signal = np.sin(minutes / 9.0) * 0.02
    signal[np.isin(minutes, [-60.0, -30.0, 10.0, 100.0, 200.0])] += [
        0.5,
        0.8,
        0.6,
        0.9,
        0.7,
    ]
    raw = pd.DataFrame(
        {
            "TimeRel": minutes * 60.0,
            "dFoF_465": signal,
        }
    )

    original_rolling = pd.Series.rolling
    rolling_calls = 0

    def counted_rolling(self, *args, **kwargs):
        nonlocal rolling_calls
        rolling_calls += 1
        return original_rolling(self, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "rolling", counted_rolling)
    report = build_report(
        raw, pre_min=120, post_min=360, gap_min=2.5, min_prominence=0.1
    )

    # The injection gap splits valid data into two runs. Each run gets one
    # rolling residual, not a second rolling pass for peak detection.
    assert rolling_calls == 2
    assert report.summary["sigma"] > 0
    assert report.peaks["time_min"].tolist() == [-60, -30, 10, 100, 200]

    trace = report.series
    valid = (
        (trace["time_min"] >= -120.0)
        & (trace["time_min"] < 360.0)
        & (trace["time_min"].abs() >= 2.5)
    )
    expected = np.full(len(trace), np.nan)
    positions = np.flatnonzero(valid.to_numpy())
    breaks: np.typing.NDArray[np.intp] = (
        np.flatnonzero(np.diff(trace["time_min"].to_numpy()[positions]) > 1.5) + 1
    )
    for run in np.split(positions, breaks):
        if len(run) < 5:
            continue
        times = trace["time_min"].to_numpy()[run]
        values = trace["dff"].to_numpy()[run]
        local = pd.Series(values, index=pd.to_timedelta(times, unit="min"))
        expected[run] = values - np.asarray(
            local.rolling("60s", center=True, min_periods=1).mean()
        )
    np.testing.assert_allclose(trace["residual"], expected, equal_nan=True)
