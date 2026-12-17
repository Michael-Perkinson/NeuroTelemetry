from __future__ import annotations

import numpy as np

from src.core.respiratory.respiratory_psd_analysis import _aggregate_window_psds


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
    assert _aggregate_window_psds("empty", None, [], [], auc_band_hz=0.5) == (
        None,
        None,
        None,
    )
