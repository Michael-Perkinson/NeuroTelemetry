from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.core.respiratory.peak_detection import analyse_peaks, find_peaks_and_shoulders


class TestFindPeaksAndShoulders(unittest.TestCase):
    def test_find_peaks_and_shoulders_detects_pressure_troughs(self) -> None:
        time = pd.Series(np.arange(250, dtype=float) / 500.0)
        pressure: np.ndarray = np.zeros(250, dtype=float)
        pressure[[50, 125, 200]] = -8.0
        dvdt = np.gradient(pressure)

        _, _, _, peaks, shoulders = find_peaks_and_shoulders(time, pressure, dvdt)

        self.assertEqual(peaks.tolist(), [50, 125, 200])
        self.assertEqual(len(shoulders), 3)
        self.assertTrue(
            all(
                shoulder <= peak
                for shoulder, peak in zip(shoulders, peaks, strict=False)
            )
        )

    def test_find_peaks_and_shoulders_filters_shallow_troughs(self) -> None:
        time = pd.Series(np.arange(150, dtype=float) / 500.0)
        pressure: np.ndarray = np.zeros(150, dtype=float)
        pressure[50] = -8.0
        pressure[100] = -0.5
        dvdt = np.gradient(pressure)

        _, _, _, peaks, _ = find_peaks_and_shoulders(time, pressure, dvdt)

        self.assertEqual(peaks.tolist(), [50])


class TestAnalysePeaks(unittest.TestCase):
    def test_analyse_peaks_windows_data_and_returns_peak_times(self) -> None:
        pressure_data = pd.DataFrame(
            {
                "TimeSinceReference": [0.0, 1.0, 2.0, 3.0, 4.0],
                "SmoothedPressure": [0.0, -5.0, 0.0, -5.0, 0.0],
                "dvdt": [0.0, -1.0, 1.0, -1.0, 1.0],
            }
        )

        with patch(
            "src.core.respiratory.peak_detection.find_peaks_and_shoulders",
            return_value=(
                np.array([1.0, 2.0, 3.0]),
                np.array([-5.0, 0.0, -5.0]),
                np.array([-1.0, 1.0, -1.0]),
                np.array([0, 2]),
                [0, 1, 2],
            ),
        ):
            results = analyse_peaks([(1.0, 3.0)], pressure_data)

        start, end, peaks, peak_times, shoulders, shoulder_times = results[0]
        self.assertEqual((start, end), (1.0, 3.0))
        self.assertEqual(peaks.tolist(), [0, 2])
        self.assertEqual(shoulders.tolist(), [0, 1])
        self.assertEqual(peak_times.tolist(), [1.0, 3.0])
        self.assertEqual(shoulder_times.tolist(), [1.0, 2.0])


class TestAnalysePeaksCharacterization(unittest.TestCase):
    def test_analyse_peaks_passes_labelled_window_slices_to_detector(self) -> None:
        pressure_data = pd.DataFrame(
            {
                "TimeSinceReference": [0.0, 1.0, 2.0, 3.0, 4.0, np.nan],
                "Pressure": [9.0] * 6,
                "SmoothedPressure": [0.0, -5.0, 0.0, -5.0, 0.0, 1.0],
                "dvdt": [0.0, -1.0, 1.0, -1.0, 1.0, 0.0],
            },
            index=[20, 21, 22, 23, 24, 25],
        )
        detector = Mock(
            return_value=(None, None, None, np.array([0, 2]), [0, 1]),
        )

        with patch(
            "src.core.respiratory.peak_detection.find_peaks_and_shoulders", detector
        ):
            results = analyse_peaks([(1.0, 3.0)], pressure_data)

        time_arg, smoothed_arg, dvdt_arg = detector.call_args.args
        pd.testing.assert_series_equal(
            time_arg, pressure_data.loc[[21, 22, 23], "TimeSinceReference"]
        )
        np.testing.assert_array_equal(smoothed_arg, [-5.0, 0.0, -5.0])
        np.testing.assert_array_equal(dvdt_arg, [-1.0, 1.0, -1.0])
        _, _, _, peak_times, _, shoulder_times = results[0]
        pd.testing.assert_series_equal(
            peak_times, pressure_data.loc[[21, 23], "TimeSinceReference"]
        )
        pd.testing.assert_series_equal(
            shoulder_times, pressure_data.loc[[21, 22], "TimeSinceReference"]
        )

    def test_analyse_peaks_matches_detector_on_real_waveform(self) -> None:
        time = np.arange(0.0, 20.0, 0.002)
        smoothed = 5.0 * np.sin(2 * np.pi * 2.0 * time)
        pressure_data = pd.DataFrame(
            {
                "TimeSinceReference": time,
                "SmoothedPressure": smoothed,
                "dvdt": np.gradient(smoothed, time),
            }
        )

        results = analyse_peaks([(2.0, 18.0)], pressure_data)

        window = pressure_data[
            (pressure_data["TimeSinceReference"] >= 2.0)
            & (pressure_data["TimeSinceReference"] <= 18.0)
        ]
        _, _, _, peaks, shoulders = find_peaks_and_shoulders(
            window["TimeSinceReference"],
            window["SmoothedPressure"].to_numpy(),
            window["dvdt"].to_numpy(),
        )
        _, _, got_peaks, peak_times, got_shoulders, shoulder_times = results[0]
        np.testing.assert_array_equal(got_peaks, peaks)
        np.testing.assert_array_equal(got_shoulders, shoulders)
        pd.testing.assert_series_equal(
            peak_times, window["TimeSinceReference"].iloc[peaks]
        )
        pd.testing.assert_series_equal(
            shoulder_times, window["TimeSinceReference"].iloc[shoulders]
        )
        self.assertEqual(len(peaks), 32)


if __name__ == "__main__":
    unittest.main()
