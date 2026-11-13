from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.core.photometry.photometry_peaks import analyse_photometry_peaks, bin_peaks


class TestPhotometryPeaks(unittest.TestCase):
    def test_analyse_photometry_peaks_returns_empty_summary_when_no_peaks(self) -> None:
        photometry = pd.DataFrame(
            {
                "TimeSinceReference": [0.0, 1.0, 2.0, 3.0],
                "dFoF_465": [0.0, 0.0, 0.0, 0.0],
            }
        )

        per_peak, peak_times, summary = analyse_photometry_peaks(photometry)

        self.assertTrue(per_peak.empty)
        self.assertEqual(peak_times, [])
        self.assertEqual(summary, {"n_peaks": 0})

    def test_analyse_photometry_peaks_detects_peak_metrics(self) -> None:
        photometry = pd.DataFrame(
            {
                "TimeSinceReference": np.arange(7, dtype=float),
                "dFoF_465": [0.0, 0.2, 0.0, 0.4, 0.0, 0.3, 0.0],
            }
        )

        per_peak, peak_times, summary = analyse_photometry_peaks(
            photometry,
            prominence=0.05,
            amp_thresh=0.01,
        )

        self.assertEqual(peak_times, [1.0, 3.0, 5.0])
        self.assertEqual(per_peak["PeakCount"].tolist(), [1, 2, 3])
        self.assertEqual(summary["n_peaks"], 3)
        self.assertAlmostEqual(float(summary["mean_peak_interval"]), 2.0)

    def test_analyse_photometry_peaks_requires_time_column(self) -> None:
        with self.assertRaisesRegex(ValueError, "TimeSinceReference"):
            analyse_photometry_peaks(pd.DataFrame({"dFoF_465": [0.0, 1.0]}))

    def test_bin_peaks_returns_schema_for_empty_input(self) -> None:
        binned = bin_peaks(pd.DataFrame(), np.array([0.0, 60.0]), injection_sec=0.0)

        self.assertEqual(
            binned.columns.tolist(),
            [
                "BinStart",
                "BinEnd",
                "PeakCount",
                "PeaksPerMinute",
                "MeanAmp",
                "SEMAmp",
                "MeanWidth",
                "SEMWidth",
                "MeanISI",
                "SEMISI",
            ],
        )
        self.assertTrue(binned.empty)

    def test_bin_peaks_handles_missing_peak_interval_column(self) -> None:
        per_peak = pd.DataFrame(
            {
                "PeakTime": [0.0, 1.0],
                "Amplitude": [1.0, 2.0],
                "Width": [2.0, 3.0],
            }
        )

        binned = bin_peaks(per_peak, np.array([0.0, 60.0]), injection_sec=0.0)

        self.assertEqual(int(binned.loc[0, "PeakCount"]), 2)
        self.assertTrue(np.isnan(binned.loc[0, "MeanISI"]))

    def test_bin_peaks_counts_peaks_and_rates_per_bin(self) -> None:
        per_peak = pd.DataFrame(
            {
                "PeakTime": [90.0, 100.0, 130.0],
                "Amplitude": [1.0, 3.0, 5.0],
                "PeakInterval": [10.0, 30.0, np.nan],
                "Width": [2.0, 4.0, 6.0],
            }
        )
        bin_edges = np.array([-30.0, 0.0, 30.0])

        binned = bin_peaks(per_peak, bin_edges, injection_sec=120.0)

        self.assertEqual(binned["PeakCount"].tolist(), [2, 1])
        self.assertEqual(binned["PeaksPerMinute"].tolist(), [4.0, 2.0])
        self.assertAlmostEqual(float(binned.loc[0, "MeanAmp"]), 2.0)
        self.assertAlmostEqual(float(binned.loc[0, "MeanWidth"]), 3.0)


class TestBinPeaksCharacterization(unittest.TestCase):
    def test_bin_peaks_sem_nan_handling_and_within_bin_intervals(self) -> None:
        per_peak = pd.DataFrame(
            {
                "PeakTime": [5.0, 15.0, 25.0, 65.0],
                "Amplitude": [1.0, np.nan, 4.0, 2.0],
                "PeakInterval": [10.0, 10.0, 40.0, np.nan],
                "PeakCount": [1, 2, 3, 4],
                "Width": [0.5, 1.5, 2.5, 3.5],
            }
        )

        binned = bin_peaks(per_peak, np.array([0, 60, 120, 180]), injection_sec=0.0)

        expected = pd.DataFrame(
            {
                "BinStart": [0, 60, 120],
                "BinEnd": [60, 120, 180],
                "PeakCount": [3, 1, 0],
                "PeaksPerMinute": [3.0, 1.0, 0.0],
                "MeanAmp": [2.5, 2.0, np.nan],
                "SEMAmp": [np.std([1.0, 4.0], ddof=1) / np.sqrt(2), np.nan, np.nan],
                "MeanWidth": [1.5, 3.5, np.nan],
                "SEMWidth": [
                    np.std([0.5, 1.5, 2.5], ddof=1) / np.sqrt(3),
                    np.nan,
                    np.nan,
                ],
                "MeanISI": [10.0, np.nan, np.nan],
                "SEMISI": [0.0, np.nan, np.nan],
            }
        )
        pd.testing.assert_frame_equal(binned, expected, check_exact=True)


if __name__ == "__main__":
    unittest.main()
