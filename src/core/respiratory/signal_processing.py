import math
from typing import Literal, cast

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter


def calculate_dynamic_bins(
    array_length: int,
    b_ref: int = 600,
    t_ref: int = 1200,
    k: int = 5,
) -> int:
    """Dynamically calculate histogram bin count using logarithmic scaling."""
    bins = int(b_ref * math.log(1 + (array_length * k / t_ref)))
    return min(array_length, bins)


def _butter_filter(
    data: np.ndarray,
    cutoff_hz: float,
    fs: float,
    btype: Literal["low", "high"],
    order: int,
) -> np.ndarray:
    """Apply a one-dimensional Butterworth filter of the requested type."""
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_hz / nyquist

    # butter() returns tuple[ndarray, ndarray], but type hints are incomplete
    b, a = cast(
        tuple[np.ndarray, np.ndarray],
        butter(order, normal_cutoff, btype=btype, analog=False),
    )

    # filtfilt() returns an ndarray but is typed as Any
    return cast(np.ndarray, filtfilt(b, a, data))


def butter_lowpass_filter(
    data: np.ndarray,
    cutoff_hz: float,
    fs: float,
    order: int = 3,
) -> np.ndarray:
    """Apply a low-pass Butterworth filter to 1D data."""
    return _butter_filter(data, cutoff_hz, fs, "low", order)


def butter_highpass_filter(
    data: np.ndarray,
    fs: float,
    cutoff_hz: float,
    order: int = 3,
) -> np.ndarray:
    """Apply a high-pass Butterworth filter to 1D data."""
    return _butter_filter(data, cutoff_hz, fs, "high", order)


def compute_first_derivative(signal: np.ndarray, fs: float) -> np.ndarray:
    """Compute first derivative via Savitzky Golay."""
    return cast(
        np.ndarray,
        savgol_filter(
            signal,
            window_length=35,
            polyorder=2,
            deriv=1,
            delta=1 / fs,
            mode="interp",
        ),
    )


def get_time_bounds(pressure_data: pd.DataFrame) -> tuple[float, float]:
    """Returns the min and max of TimeSinceReference from the pressure data."""
    min_time = pressure_data["TimeSinceReference"].min()
    max_time = pressure_data["TimeSinceReference"].max()
    return min_time, max_time


def filter_df_by_time(
    df: pd.DataFrame,
    start: float,
    end: float,
) -> pd.DataFrame:
    """Filter a dataframe to rows where TimeSinceReference lies within [start, end]."""
    if df.empty or "TimeSinceReference" not in df.columns:
        return df.copy()
    return df[(df["TimeSinceReference"] >= start) & (df["TimeSinceReference"] <= end)]


def compute_time_window(
    photo_min_time: float,
    photo_max_time: float,
    injection_sec: float,
    pre_min: float,
    post_min: float,
) -> tuple[float, float]:
    start_time = injection_sec - pre_min * 60
    end_time = injection_sec + post_min * 60
    return max(photo_min_time, start_time), min(photo_max_time, end_time)


def get_nearest_points(
    target_times: list[float], df: pd.DataFrame, time_col: str, value_col: str
) -> tuple[list[float], list[float]]:
    """Find nearest (time, value) pairs for targets using searchsorted."""
    available_times = df[time_col].values
    values = df[value_col].values

    target_arr = np.asarray(target_times)

    # Find indices where each target would be inserted to maintain order
    insert_indices = np.searchsorted(available_times, target_arr)

    # Clip to valid range
    insert_indices = np.clip(insert_indices, 1, len(available_times) - 1)

    # Compare distances to neighbors to choose closer index
    left_indices = insert_indices - 1
    right_indices = insert_indices

    left_dists = np.abs(available_times[left_indices] - target_arr)
    right_dists = np.abs(available_times[right_indices] - target_arr)

    best_indices = np.where(left_dists <= right_dists, left_indices, right_indices)

    matched_times = available_times[best_indices]
    matched_values = values[best_indices]

    return matched_times.tolist(), matched_values.tolist()
