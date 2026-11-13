import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

from src.core.photometry.photometry_metrics import (
    nan_mean_sem,
    relative_bin_indices,
)

PEAK_BIN_COLUMNS = [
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
]


def _mean_as_float(values: np.ndarray, *, ignore_nan: bool = False) -> float:
    """Return a NumPy mean as a Python float with a clear conversion error."""
    try:
        mean = np.nanmean(values) if ignore_nan else np.mean(values)
        return float(mean)
    except (TypeError, ValueError) as exc:
        raise ValueError("Photometry peak summary contains non-numeric values") from exc


def _no_peaks() -> tuple[pd.DataFrame, list, dict[str, float]]:
    return pd.DataFrame(), [], {"n_peaks": 0}


def analyse_photometry_peaks(
    photometry_data: pd.DataFrame,
    main_signal_col: str = "dFoF_465",
    prominence: float = 0.05,
    amp_thresh: float = 0.01,
) -> tuple[pd.DataFrame, list, dict[str, float]]:
    """
    Detect peaks in photometry signal, extract per-peak metrics (no troughs).
    Returns:
        per_peak_df: PeakTime, Amplitude, PeakInterval (ISI), PeakCount, Width.
        Amplitude is the raw peak value; Width is half-height width in samples
        converted by the median sample interval. ISI is measured after the
        amplitude filter. Summary contains aggregate peak statistics.
    """
    if "TimeSinceReference" not in photometry_data.columns:
        raise ValueError("photometry_data must contain 'TimeSinceReference'")

    target_name = main_signal_col.strip()
    if target_name not in photometry_data.columns.str.strip():
        raise ValueError(f"Missing required column: {main_signal_col}")

    t = photometry_data["TimeSinceReference"].to_numpy()
    y = photometry_data[target_name].to_numpy()

    peaks, _ = find_peaks(y, prominence=prominence)
    if len(peaks) == 0:
        return _no_peaks()

    peak_times = t[peaks]
    peak_vals = y[peaks]

    widths_res = peak_widths(y, peaks, rel_height=0.5)
    widths = widths_res[0] * np.median(np.diff(t))

    keep_mask = peak_vals > amp_thresh
    peak_times = peak_times[keep_mask]
    amplitudes = peak_vals[keep_mask]
    widths = widths[keep_mask]
    isi = np.diff(peak_times)
    isi = np.append(isi, np.nan)

    peak_count = np.arange(1, len(peak_times) + 1)

    per_peak_df = pd.DataFrame(
        {
            "PeakTime": peak_times,
            "Amplitude": amplitudes,
            "PeakInterval": isi,
            "PeakCount": peak_count,
            "Width": widths,
        }
    )

    window_minutes = (
        photometry_data["TimeSinceReference"].max()
        - photometry_data["TimeSinceReference"].min()
    ) / 60.0
    overall_peaks_per_min = (
        len(peak_times) / window_minutes if window_minutes > 0 else np.nan
    )

    summary = {
        "n_peaks": len(per_peak_df),
        "mean_amp": _mean_as_float(amplitudes) if len(amplitudes) else np.nan,
        "mean_width": _mean_as_float(widths) if len(widths) else np.nan,
        "mean_peak_interval": (
            _mean_as_float(isi, ignore_nan=True) if len(isi) else np.nan
        ),
        "overall_peaks_per_min": overall_peaks_per_min,
    }

    return per_peak_df, per_peak_df["PeakTime"].tolist(), summary


def _column_mean_sem(values: pd.DataFrame, column: str) -> tuple[float, float]:
    """Mean/SEM of an optional per-peak column, NaN when absent or empty."""
    if column not in values or len(values) == 0:
        return np.nan, np.nan
    return nan_mean_sem(values[column].to_numpy(dtype=float))


def bin_peaks(
    per_peak_df: pd.DataFrame, bin_edges: np.ndarray, injection_sec: float
) -> pd.DataFrame:
    """
    Bin detected peaks into fixed time windows relative to injection time.
    Reports count, mean amp/width/ISI, and peaks per minute.
    """
    if per_peak_df.empty:
        return pd.DataFrame(columns=pd.Index(PEAK_BIN_COLUMNS))

    bin_indices = relative_bin_indices(
        per_peak_df["PeakTime"], bin_edges, injection_sec
    )

    rows = []
    for i in range(len(bin_edges) - 1):
        mask = bin_indices == i
        sub = per_peak_df.loc[mask]
        mean_amp, sem_amp = _column_mean_sem(sub, "Amplitude")
        mean_width, sem_width = _column_mean_sem(sub, "Width")
        # ISIs within this bin exclude the interval leaving its last peak.
        mean_isi, sem_isi = _column_mean_sem(sub.iloc[:-1], "PeakInterval")

        # Peak count + normalized frequency
        peak_count = len(sub)
        bin_minutes = (bin_edges[i + 1] - bin_edges[i]) / 60.0
        peaks_per_min = peak_count / bin_minutes if bin_minutes > 0 else np.nan

        rows.append(
            [
                bin_edges[i],
                bin_edges[i + 1],
                peak_count,
                peaks_per_min,
                mean_amp,
                sem_amp,
                mean_width,
                sem_width,
                mean_isi,
                sem_isi,
            ]
        )

    return pd.DataFrame(rows, columns=pd.Index(PEAK_BIN_COLUMNS))
