from typing import cast

import numpy as np
import pandas as pd

from src.core.respiratory.signal_processing import filter_df_by_time

SIGNAL_BIN_COLUMNS = ["BinStart", "BinEnd", "Mean", "SEM"]


def trim_to_window(
    df: pd.DataFrame | None, start: float, end: float
) -> pd.DataFrame | None:
    """Return rows in a time window, preserving empty optional frames."""
    return None if df is None else filter_df_by_time(df, start, end)


def nan_mean_sem(values: np.ndarray) -> tuple[float, float]:
    """Return the NaN-ignoring mean and sample SEM (NaN below two values)."""
    valid_values = values[~np.isnan(values)]
    if len(valid_values) == 0:
        return np.nan, np.nan
    mean = float(np.mean(valid_values))
    if len(valid_values) < 2:
        return mean, np.nan
    return mean, float(np.std(valid_values, ddof=1)) / np.sqrt(len(valid_values))


def relative_bin_indices(
    times: pd.Series, bin_edges: np.ndarray, injection_sec: float
) -> np.ndarray:
    """Zero-based bin index of each time relative to injection (0 = injection)."""
    indices = np.digitize(times.to_numpy() - injection_sec, bin_edges) - 1
    return cast(np.ndarray, indices)


def make_bin_edges(pre_min: int, post_min: int, bin_min: int) -> np.ndarray:
    """Return bin edges in seconds relative to 0 (injection time)."""
    bin_size_sec = bin_min * 60
    bin_start = -pre_min * 60
    bin_end = post_min * 60
    return np.arange(bin_start, bin_end + bin_size_sec, bin_size_sec)


def bin_signal(
    signal_df: pd.DataFrame | None,
    bin_edges: np.ndarray,
    signal_col: str,
    injection_sec: float,
) -> pd.DataFrame:
    """
    Bin signal data into fixed time windows relative to injection time.
    """
    if (
        signal_df is None
        or signal_df.empty
        or "TimeSinceReference" not in signal_df.columns
        or signal_col not in signal_df.columns
    ):
        return pd.DataFrame(columns=SIGNAL_BIN_COLUMNS)

    y = signal_df[signal_col].to_numpy()
    bin_indices = relative_bin_indices(
        signal_df["TimeSinceReference"], bin_edges, injection_sec
    )

    results = [
        [bin_edges[i], bin_edges[i + 1], *nan_mean_sem(y[bin_indices == i])]
        for i in range(len(bin_edges) - 1)
    ]

    return pd.DataFrame(results, columns=SIGNAL_BIN_COLUMNS)


def combine_signal_bins(
    photometry_binned: pd.DataFrame,
    temp_binned: pd.DataFrame | None,
    activity_binned: pd.DataFrame | None,
) -> pd.DataFrame:
    """Combine photometry, temperature, and activity bins by bin bounds.

    Missing optional temperature or activity data is represented by NaN columns
    in the stable output order.
    """
    # Base bins from photometry
    df = photometry_binned.rename(
        columns={
            "Mean": "dFoF_Mean",
            "SEM": "dFoF_SEM",
        }
    ).copy()

    key_cols = ["BinStart", "BinEnd"]

    for prefix, binned in (("Temp", temp_binned), ("Act", activity_binned)):
        mean_col, sem_col = f"{prefix}_Mean", f"{prefix}_SEM"
        if binned is not None and not binned.empty:
            binned = binned.rename(columns={"Mean": mean_col, "SEM": sem_col})[
                key_cols + [mean_col, sem_col]
            ]
            df = df.merge(binned, on=key_cols, how="left")
        else:
            df[mean_col] = np.nan
            df[sem_col] = np.nan

    # Columns now carry bins aligned to injection (negative to positive)
    return df[
        [
            "BinStart",
            "BinEnd",
            "dFoF_Mean",
            "dFoF_SEM",
            "Temp_Mean",
            "Temp_SEM",
            "Act_Mean",
            "Act_SEM",
        ]
    ]
