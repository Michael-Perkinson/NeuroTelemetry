from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.respiratory.respiratory_metrics import (
    calculate_binned_period_metrics,
    calculate_period_respiratory_metrics,
    calculate_period_respiratory_metrics_raw,
    compute_atm_pressure_session_summary,
    compute_atm_pressure_time_bins,
)


def _make_pressure_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TimeSinceReference": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
            "SmoothedPressure": [0.0, 2.0, 0.0, 2.0, 0.0, 2.0],
        }
    )


def test_binned_metrics_allow_missing_optional_channels() -> None:
    peak_times = pd.Series([0.5, 1.5, 2.5], index=[1, 3, 5])
    trough_times = pd.Series([0.0, 1.0, 2.0], index=[0, 2, 4])

    binned = calculate_binned_period_metrics(
        0.0,
        3.0,
        3,
        peak_times,
        trough_times,
        _make_pressure_data(),
        pd.DataFrame(),
        pd.DataFrame(),
    )

    assert binned["Mean_Temperature"].isna().all()
    assert binned["Mean_Activity"].isna().all()


def test_binned_metrics_use_half_open_bins_and_sample_sem_for_channels() -> None:
    peak_times = pd.Series([0.5, 1.5, 2.5], index=[1, 3, 5])
    trough_times = pd.Series([0.0, 1.0, 2.0], index=[0, 2, 4])
    temp = pd.DataFrame(
        {
            "TimeSinceReference": [0.0, 1.0, 2.0, 2.5, 3.0],
            "Temp": [36.0, 37.0, 38.0, np.nan, 99.0],
        }
    )
    activity = pd.DataFrame({"TimeSinceReference": [1.0], "Activity": [4.0]})

    binned = calculate_binned_period_metrics(
        0.0,
        3.0,
        3,
        peak_times,
        trough_times,
        _make_pressure_data(),
        temp,
        activity,
    )

    # The sample at the bin end is excluded, NaNs are ignored, and SEM uses ddof=1.
    assert binned["Mean_Temperature"].tolist() == [37.0]
    np.testing.assert_allclose(binned["SEM_Temperature"], [1.0 / np.sqrt(3.0)])
    assert binned["Mean_Activity"].tolist() == [4.0]
    assert binned["SEM_Activity"].isna().all()


def test_calculate_period_respiratory_metrics_returns_expected_cycle_means() -> None:
    peak_times = pd.Series([0.5, 1.5, 2.5], index=[1, 3, 5])
    trough_times = pd.Series([0.0, 1.0, 2.0], index=[0, 2, 4])

    metrics = calculate_period_respiratory_metrics(
        period_peaks=peak_times,
        peak_indices=peak_times,
        trough_indices=trough_times,
        pressure_data=_make_pressure_data(),
    )

    assert metrics["T_I_mean"] == 0.5
    assert metrics["T_E_mean"] == 0.5
    assert metrics["T_TOT_mean"] == 1.0
    assert metrics["Duty_Cycle_mean"] == 0.5
    assert metrics["Respiratory_Drive_mean"] == 4.0
    assert metrics["Peak_to_Peak_mean"] == 1.0
    assert metrics["Frequency_Hz"] == 1.0
    assert metrics["Pressure Difference"] == 2.0


def test_calculate_period_respiratory_metrics_preserves_population_std() -> None:
    metrics = calculate_period_respiratory_metrics(
        period_peaks=pd.Series([0.5, 1.5, 3.5], index=[1, 3, 5]),
        peak_indices=pd.Series([0.5, 1.5, 3.5], index=[1, 3, 5]),
        trough_indices=pd.Series([0.0, 1.0, 3.0], index=[0, 2, 4]),
        pressure_data=_make_pressure_data(),
        include_std=True,
    )

    assert metrics["T_E_std"] == np.std([0.5, 1.5])
    assert metrics["T_TOT_std"] == np.std([1.0, 2.0])


def test_calculate_period_respiratory_metrics_returns_nan_for_insufficient_cycles() -> (
    None
):
    metrics = calculate_period_respiratory_metrics(
        period_peaks=pd.Series([0.5], index=[1]),
        peak_indices=pd.Series([0.5], index=[1]),
        trough_indices=pd.Series([0.0], index=[0]),
        pressure_data=_make_pressure_data(),
        include_std=True,
    )

    assert np.isnan(metrics["T_I_mean"])
    assert np.isnan(metrics["T_I_std"])
    assert np.isnan(metrics["Frequency_Hz"])


def test_calculate_period_respiratory_metrics_raw_returns_per_cycle_arrays() -> None:
    peak_times = pd.Series([0.5, 1.5, 2.5], index=[1, 3, 5])
    trough_times = pd.Series([0.0, 1.0, 2.0], index=[0, 2, 4])

    raw = calculate_period_respiratory_metrics_raw(
        period_peaks=peak_times,
        peak_indices=peak_times,
        trough_indices=trough_times,
        pressure_data=_make_pressure_data(),
    )

    assert np.asarray(raw["T_I"]).tolist() == [0.5, 0.5, 0.5]
    assert np.asarray(raw["T_E"]).tolist() == [0.5, 0.5]
    assert np.asarray(raw["T_TOT"]).tolist() == [1.0, 1.0]
    assert np.asarray(raw["Duty_Cycle"]).tolist() == [0.5, 0.5]
    assert np.asarray(raw["Drive"]).tolist() == [4.0, 4.0, 4.0]
    assert np.asarray(raw["Pressure_Diff"]).tolist() == [2.0, 2.0, 2.0]
    assert np.asarray(raw["Peak_to_Peak"]).tolist() == [1.0, 1.0]
    assert np.asarray(raw["Freq"]).tolist() == [1.0, 1.0]


def test_compute_atm_pressure_session_summary_handles_present_and_empty_data() -> None:
    atm = pd.DataFrame({"AtmPressure": [100.0, 102.0, 104.0]})

    summary = compute_atm_pressure_session_summary(atm)
    empty_summary = compute_atm_pressure_session_summary(pd.DataFrame())

    assert summary.to_dict("records") == [
        {"Mean": 102.0, "SD": 2.0, "Min": 100.0, "Max": 104.0}
    ]
    assert empty_summary.empty
    assert empty_summary.columns.tolist() == ["Mean", "SD", "Min", "Max"]


def test_compute_atm_pressure_time_bins_uses_pressure_time_axis() -> None:
    pressure_data = pd.DataFrame({"TimeSinceReference": [0.0, 60.0, 120.0]})
    atm_pressure_data = pd.DataFrame(
        {
            "TimeSinceReference": [0.0, 10.0, 70.0, 120.0],
            "AtmPressure": [100.0, 102.0, 110.0, 114.0],
        }
    )

    binned = compute_atm_pressure_time_bins(
        pressure_data=pressure_data,
        atm_pressure_data=atm_pressure_data,
        bin_size_sec=60,
    )

    assert binned["Bin_Start_s"].tolist() == [0.0, 60.0]
    assert binned["Bin_End_s"].tolist() == [60.0, 120.0]
    assert binned["Mean"].tolist() == [101.0, 112.0]
    assert np.allclose(binned["SD"].iloc[0], np.sqrt(2.0))
    assert np.allclose(binned["SD"].iloc[1], np.sqrt(8.0))
    assert binned["Min"].tolist() == [100.0, 110.0]
    assert binned["Max"].tolist() == [102.0, 114.0]
    assert binned["N"].tolist() == [2, 2]


def test_binned_channel_stats_match_direct_masks_for_unsorted_long_frames() -> None:
    rng = np.random.default_rng(7)
    times = rng.uniform(-20.0, 60.0, 400)
    times[::37] = np.nan
    temp = pd.DataFrame({"TimeSinceReference": times, "Temp": rng.normal(37, 1, 400)})
    activity = pd.DataFrame({"TimeSinceReference": times[::-1], "Activity": times})
    peak_times = pd.Series(np.arange(0.25, 30.0, 0.5), index=range(1, 120, 2))
    trough_times = pd.Series(np.arange(0.0, 30.0, 0.5), index=range(0, 120, 2))
    pressure = pd.DataFrame({"SmoothedPressure": np.tile([0.0, 2.0], 60)})

    binned = calculate_binned_period_metrics(
        0.5, 30.5, 4, peak_times, trough_times, pressure, temp, activity
    )

    assert binned["Bin_Start"].tolist() == [0.5 + 4 * i for i in range(7)]
    for column, data, name in (
        ("Temperature", temp, "Temp"),
        ("Activity", activity, "Activity"),
    ):
        for _, row in binned.iterrows():
            t = data["TimeSinceReference"]
            values = data.loc[(t >= row["Bin_Start"]) & (t < row["Bin_End"]), name]
            assert row[f"Mean_{column}"] == values.mean()
            assert row[f"SEM_{column}"] == values.std() / np.sqrt(values.count())


def test_binned_metrics_nan_channel_stats_when_time_column_missing() -> None:
    peak_times = pd.Series([0.5, 1.5, 2.5], index=[1, 3, 5])
    trough_times = pd.Series([0.0, 1.0, 2.0], index=[0, 2, 4])

    binned = calculate_binned_period_metrics(
        0.0,
        3.0,
        3,
        peak_times,
        trough_times,
        _make_pressure_data(),
        pd.DataFrame({"Temp": [1.0, 2.0]}),
        pd.DataFrame({"TimeSinceReference": [0.5], "Other": [1.0]}),
    )

    assert binned[["Mean_Temperature", "SEM_Temperature"]].isna().all().all()
    assert binned[["Mean_Activity", "SEM_Activity"]].isna().all().all()


def test_summarize_respiratory_cycles_pools_per_cycle_values() -> None:
    from src.core.respiratory.respiratory_metrics import summarize_respiratory_cycles

    pressure = pd.DataFrame(
        {"SmoothedPressure": [0.0, 2.0, 0.5, 3.0, 0.0, 2.5, 1.0, 4.0]}
    )
    first = (pd.Series([0.4, 1.3], index=[1, 3]), pd.Series([0.0, 1.0], index=[0, 2]))
    second = (
        pd.Series([2.5, 3.6], index=[5, 7]),
        pd.Series([2.0, 3.1], index=[4, 6]),
    )
    short = (pd.Series([9.0], index=[1]), pd.Series([8.0], index=[0]))

    summary = summarize_respiratory_cycles(
        [first[0], short[0], second[0]], [first[1], short[1], second[1]], pressure
    )

    raws = [
        calculate_period_respiratory_metrics_raw(p, p, t, pressure)
        for p, t in (first, second)
    ]
    expected: dict[str, float] = {}
    for key in ("T_I", "T_E", "T_TOT", "Duty_Cycle", "Drive", "Pressure_Diff"):
        pooled = [float(v) for raw in raws for v in np.atleast_1d(raw[key])]
        expected[f"{key}_mean"] = float(np.mean(pooled))
        expected[f"{key}_std"] = float(np.std(pooled))
    for key in ("Peak_to_Peak",):
        pooled = [float(v) for raw in raws for v in np.atleast_1d(raw[key])]
        expected[f"{key}_mean"] = float(np.mean(pooled))
        expected[f"{key}_std"] = float(np.std(pooled))
    pooled = [float(v) for raw in raws for v in np.atleast_1d(raw["Freq"])]
    expected["Frequency_Hz"] = float(np.mean(pooled))
    expected["Frequency_Hz_std"] = float(np.std(pooled))

    assert list(summary) == list(expected)
    assert summary == expected
    assert all(type(value) is float for value in summary.values())


def test_summarize_respiratory_cycles_without_cycles_returns_nan_schema() -> None:
    from src.core.respiratory.respiratory_metrics import summarize_respiratory_cycles

    summary = summarize_respiratory_cycles([], [], pd.DataFrame())

    assert list(summary) == [
        "T_I_mean",
        "T_I_std",
        "T_E_mean",
        "T_E_std",
        "T_TOT_mean",
        "T_TOT_std",
        "Duty_Cycle_mean",
        "Duty_Cycle_std",
        "Drive_mean",
        "Drive_std",
        "Pressure_Diff_mean",
        "Pressure_Diff_std",
        "Peak_to_Peak_mean",
        "Peak_to_Peak_std",
        "Frequency_Hz",
        "Frequency_Hz_std",
    ]
    assert all(np.isnan(value) for value in summary.values())


def test_atm_summaries_pin_values_and_inclusive_last_bin() -> None:
    atm = pd.DataFrame(
        {
            "TimeSinceReference": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "AtmPressure": [760.0, np.nan, 762.0, 763.0, 764.0, 766.0],
        }
    )
    pressure = pd.DataFrame({"TimeSinceReference": [0.0, 5.0]})

    overall = compute_atm_pressure_session_summary(atm)
    binned = compute_atm_pressure_time_bins(pressure, atm, 2)

    values = pd.Series([760.0, 762.0, 763.0, 764.0, 766.0])
    expected_overall = pd.DataFrame(
        [
            {
                "Mean": float(values.mean()),
                "SD": float(values.std()),
                "Min": 760.0,
                "Max": 766.0,
            }
        ]
    )
    expected_binned = pd.DataFrame(
        {
            "Bin_Start_s": [0.0, 2.0, 4.0],
            "Bin_End_s": [2.0, 4.0, 6.0],
            "Mean": [760.0, 762.5, 765.0],
            "SD": [
                np.nan,
                float(pd.Series([762.0, 763.0]).std()),
                float(pd.Series([764.0, 766.0]).std()),
            ],
            "Min": [760.0, 762.0, 764.0],
            "Max": [760.0, 763.0, 766.0],
            "N": [1, 2, 2],
        }
    )
    pd.testing.assert_frame_equal(overall, expected_overall, check_exact=True)
    pd.testing.assert_frame_equal(binned, expected_binned, check_exact=True)
