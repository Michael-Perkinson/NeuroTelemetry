from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.export.photometry_report_graphs import export_report_bundle
from src.core.photometry.photometry_report import build_report


def test_trace_csv_flags_match_analysis_window_boundaries(tmp_path) -> None:
    minutes = np.arange(-12.0, 12.5, 0.5)
    frame = pd.DataFrame(
        {
            "TimeRel": minutes * 60.0,
            "dFoF_465": np.where(minutes < 0, 1.0, 2.0),
            "Temp": np.where(minutes < 0, 36.0, 37.0),
            "Activity": np.full(minutes.size, 5.0),
        }
    )
    report = build_report(frame, pre_min=10, post_min=10, gap_min=2.5)
    paths = export_report_bundle(report, tmp_path / "report")
    trace = pd.read_csv(paths["aligned_trace_csv"])

    assert trace["time_rel_min"].tolist() == minutes.tolist()
    assert trace["in_injection_gap"].tolist() == (np.abs(minutes) < 2.5).tolist()
    assert (
        trace["in_analysis_window"].tolist()
        == ((minutes >= -10) & (minutes < 10) & (np.abs(minutes) >= 2.5)).tolist()
    )

    for boundary in (-2.5, 2.5):
        row = trace.loc[trace["time_rel_min"] == boundary].iloc[0]
        assert not bool(row["in_injection_gap"])
        assert bool(row["in_analysis_window"])
    assert bool(trace.loc[trace["time_rel_min"] == -10.0, "in_analysis_window"].item())
    at_post_endpoint = trace.loc[trace["time_rel_min"] == 10.0, "in_analysis_window"]
    assert not bool(at_post_endpoint.item())
    for outside in (-10.5, 10.5):
        outside_window = trace.loc[
            trace["time_rel_min"] == outside, "in_analysis_window"
        ]
        assert not bool(outside_window.item())
