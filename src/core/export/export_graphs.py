import os
from collections.abc import Sequence
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.core.logger import log_info, log_warning
from src.core.respiratory.signal_processing import filter_df_by_time


def _values_at_times(
    data: pd.DataFrame, signal_col: str, times: Sequence[float]
) -> pd.Series:
    """Look up signal values at exact time points, dropping missing matches."""
    signal = data[signal_col].set_axis(data["TimeSinceReference"])
    return signal.reindex(pd.Index(times)).dropna()


def _activity_minute_bins(activity_data: pd.DataFrame) -> pd.DataFrame:
    """Average activity into the one-minute bins used by both plot types."""
    minute_bin = (activity_data["TimeSinceReference"] // 60).astype(int).rename("Bin")
    return activity_data["Activity"].groupby(minute_bin).mean().reset_index()


def _has_signal(df: pd.DataFrame, signal_col: str) -> bool:
    """Return whether an optional trace has rows plus time and signal columns."""
    return not df.empty and "TimeSinceReference" in df and signal_col in df


def _main_y_range(main_df: pd.DataFrame, main_signal_col: str):
    """Return the main trace's y-limits and span."""
    ymin, ymax = main_df[main_signal_col].min(), main_df[main_signal_col].max()
    return ymin, ymax, ymax - ymin


def _main_signal_color(main_signal_label: str) -> str:
    return "black" if main_signal_label == "Pressure" else "green"


def _scaled_activity_bars(
    activity_df: pd.DataFrame, yrange: float
) -> tuple[pd.Series, pd.Series]:
    """Return minute bins and bar heights scaled to 30% of the main y-range."""
    activity_binned = _activity_minute_bins(activity_df)
    scale = yrange * 0.3
    heights = (activity_binned["Activity"] / activity_binned["Activity"].max()) * scale
    return activity_binned["Bin"], heights


def _atm_within_main_range(
    atm_pressure_data: pd.DataFrame | None, main_df: pd.DataFrame
) -> pd.DataFrame | None:
    """Clip AtmPressure to the main trace's time span, or None if unavailable."""
    if (
        atm_pressure_data is None
        or atm_pressure_data.empty
        or "AtmPressure" not in atm_pressure_data.columns
    ):
        return None
    return atm_pressure_data[
        (atm_pressure_data["TimeSinceReference"] >= main_df["TimeSinceReference"].min())
        & (
            atm_pressure_data["TimeSinceReference"]
            <= main_df["TimeSinceReference"].max()
        )
    ]


def _write_plot_pair(
    main_df: pd.DataFrame,
    temp_df: pd.DataFrame,
    activity_df: pd.DataFrame,
    peak_times: list[float],
    pre_peak_times: list[float],
    title: str,
    main_signal_col: str,
    main_signal_label: str,
    html_path: str,
    svg_path: str,
    kind: str,
    **overlays,
) -> None:
    """Write the interactive HTML and static SVG versions of one plot."""
    fig_html = create_interactive_plot(
        main_df,
        temp_df,
        activity_df,
        peak_times,
        pre_peak_times,
        title,
        main_signal_col,
        main_signal_label,
        **overlays,
    )
    fig_html.write_html(html_path)
    log_info(f"Saved {kind} HTML: {html_path}")

    create_static_plot(
        main_df,
        temp_df,
        activity_df,
        peak_times,
        pre_peak_times,
        svg_path,
        title,
        main_signal_col,
        main_signal_label,
        **overlays,
    )
    log_info(f"Saved {kind} SVG: {svg_path}")


def export_full_time_range_plot(
    main_data: pd.DataFrame,
    temp_data: pd.DataFrame,
    activity_data: pd.DataFrame,
    valid_peak_times_all: list[float],
    valid_pre_peak_times_all: list[float],
    min_time: float,
    max_time: float,
    behaviour_to_plot: str,
    full_trace_folder: str,
    file_base: str,
    main_signal_col: str,  # e.g. "SmoothedPressure" or "dfof_465"
    main_signal_label: str,  # e.g. "Pressure" or "Photometry"
    atm_pressure_data: pd.DataFrame | None = None,
    behavior_windows: list[tuple[float, float]] | None = None,
):
    main_filtered = filter_df_by_time(main_data, min_time, max_time)
    temp_filtered = filter_df_by_time(temp_data, min_time, max_time)
    activity_filtered = filter_df_by_time(activity_data, min_time, max_time)

    valid_peak_times, valid_pre_peak_times = prepare_peaks_for_range(
        valid_peak_times_all, valid_pre_peak_times_all, min_time, max_time
    )

    title = f"{behaviour_to_plot}: Full Time Range {min_time:.2f} to {max_time:.2f}"
    stem = f"{file_base}_full_trace_{min_time:.2f}_to_{max_time:.2f}"
    _write_plot_pair(
        main_filtered,
        temp_filtered,
        activity_filtered,
        valid_peak_times,
        valid_pre_peak_times,
        title,
        main_signal_col,
        main_signal_label,
        html_path=os.path.join(full_trace_folder, f"{stem}.html"),
        svg_path=os.path.join(full_trace_folder, f"{stem}.svg"),
        kind="full trace",
        atm_pressure_data=atm_pressure_data,
        behavior_windows=behavior_windows,
    )


def prepare_peaks_for_range(
    valid_peak_times_all: list[float],
    valid_pre_peak_times_all: list[float],
    min_time: float,
    max_time: float,
) -> tuple[list[float], list[float]]:
    valid_peak_times = filter_times_to_range(valid_peak_times_all, min_time, max_time)
    valid_pre_peak_times = filter_times_to_range(
        valid_pre_peak_times_all, min_time, max_time
    )

    if not valid_peak_times or not valid_pre_peak_times:
        # If one is empty, don’t trim — return as is
        return valid_peak_times, valid_pre_peak_times

    # Otherwise, trim to same length
    min_len = min(len(valid_peak_times), len(valid_pre_peak_times))
    return valid_peak_times[:min_len], valid_pre_peak_times[:min_len]


def export_behavior_plots_per_window(
    time_windows: list[tuple[float, float]],
    pressure_data: pd.DataFrame,
    temp_data: pd.DataFrame,
    activity_data: pd.DataFrame,
    valid_peak_times_all: list[float],
    valid_pre_peak_times_all: list[float],
    behaviour_to_plot: str,
    html_save_folder: str,
    svg_save_folder: str,
    file_base: str,
    main_signal_col: str,
    main_signal_label: str,
):
    for i, (start_time, end_time) in enumerate(time_windows):
        # Downsample pressure data for faster plotting
        pressure_segment = filter_df_by_time(pressure_data, start_time, end_time)
        temp_segment = filter_df_by_time(temp_data, start_time, end_time)
        activity_segment = filter_df_by_time(activity_data, start_time, end_time)

        peak_times = filter_times_to_range(valid_peak_times_all, start_time, end_time)
        pre_peak_times = filter_times_to_range(
            valid_pre_peak_times_all, start_time, end_time
        )

        if pressure_segment.empty or temp_segment.empty or activity_segment.empty:
            log_warning(f"Skipping plot for window {start_time}-{end_time}: no data.")
            continue

        title = f"{behaviour_to_plot} from {start_time:.2f} to {end_time:.2f}"
        stem = (
            f"{behaviour_to_plot}_behavior_{i}_from_{start_time:.2f}_to_{end_time:.2f}"
        )

        _write_plot_pair(
            pressure_segment,
            temp_segment,
            activity_segment,
            peak_times,
            pre_peak_times,
            title,
            main_signal_col,
            main_signal_label,
            html_path=os.path.join(html_save_folder, f"{stem}.html"),
            svg_path=os.path.join(svg_save_folder, f"{stem}.svg"),
            kind="behavior",
        )

    log_info("Finished exporting all interactive and static plots to folders.")


def create_interactive_plot(
    main_df: pd.DataFrame,
    temp_df: pd.DataFrame,
    activity_df: pd.DataFrame,
    peak_times: list[float],
    pre_peak_times: list[float],
    title: str,
    main_signal_col: str,
    main_signal_label: str,
    atm_pressure_data: pd.DataFrame | None = None,
    behavior_windows: list[tuple[float, float]] | None = None,
) -> go.Figure:
    fig = go.Figure()

    ymin, ymax, yrange = _main_y_range(main_df, main_signal_col)

    main_color = _main_signal_color(main_signal_label)
    fig.add_trace(
        go.Scatter(
            x=main_df["TimeSinceReference"] / 60,
            y=main_df[main_signal_col],
            mode="lines",
            name=main_signal_label,
            line=dict(color=main_color, width=1),
            yaxis="y",
        )
    )

    if _has_signal(temp_df, "Temp"):
        fig.add_trace(
            go.Scatter(
                x=temp_df["TimeSinceReference"] / 60,
                y=temp_df["Temp"],
                mode="lines",
                name="Temperature",
                line=dict(color="red", width=1),
                yaxis="y2",
            )
        )

    if _has_signal(activity_df, "Activity"):
        activity_bins, activity_heights = _scaled_activity_bars(activity_df, yrange)
        fig.add_trace(
            go.Bar(
                x=activity_bins,  # minutes
                y=activity_heights,
                base=ymin,
                width=1,  # 1 min wide
                name="Activity (1-min bins)",
                marker_color="purple",
                opacity=0.5,
                yaxis="y",
            )
        )
        fig.update_layout(bargap=0)

    if peak_times:
        peak_vals = _values_at_times(main_df, main_signal_col, peak_times)
        fig.add_trace(
            go.Scatter(
                x=peak_vals.index / 60,
                y=peak_vals.values,
                mode="markers",
                name="Peaks",
                marker=dict(color="magenta", size=5, symbol="cross"),
                yaxis="y",
            )
        )

    if pre_peak_times:
        pre_vals = _values_at_times(main_df, main_signal_col, pre_peak_times)
        fig.add_trace(
            go.Scatter(
                x=pre_vals.index / 60,
                y=pre_vals.values,
                mode="markers",
                name="Pre-Peaks",
                marker=dict(color="gold", size=5, symbol="triangle-up"),
                yaxis="y",
            )
        )

    atm_filtered = _atm_within_main_range(atm_pressure_data, main_df)
    if atm_filtered is not None:
        fig.add_trace(
            go.Scatter(
                x=atm_filtered["TimeSinceReference"] / 60,
                y=atm_filtered["AtmPressure"],
                mode="lines",
                name="Atm. Pressure",
                line=dict(color="steelblue", width=1, dash="dot"),
                yaxis="y3",
            )
        )

    if behavior_windows:
        for bw_start, bw_end in behavior_windows:
            fig.add_vrect(
                x0=bw_start / 60,
                x1=bw_end / 60,
                fillcolor="rgba(0,200,0,0.08)",
                line_width=0,
                layer="below",
            )

    fig.update_layout(
        title=title,
        xaxis_title="Time (minutes)",
        yaxis=dict(title=main_signal_label, color=main_color, range=[ymin, ymax]),
        yaxis2=dict(
            title="Temperature (°C)", overlaying="y", side="right", color="red"
        ),
        yaxis3=dict(
            title="Atm. Pressure (mmHg)",
            overlaying="y",
            side="right",
            anchor="free",
            position=1.0,
            color="steelblue",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=600,
        hovermode="x unified",
    )

    return fig


def create_static_plot(
    main_df: pd.DataFrame,
    temp_df: pd.DataFrame,
    activity_df: pd.DataFrame,
    peak_times: list[float],
    pre_peak_times: list[float],
    save_path: str,
    title: str,
    main_signal_col: str,
    main_signal_label: str,
    atm_pressure_data: pd.DataFrame | None = None,
    behavior_windows: list[tuple[float, float]] | None = None,
):
    fig, ax1 = plt.subplots(figsize=(12, 6))

    ymin, ymax, yrange = _main_y_range(main_df, main_signal_col)

    main_color = _main_signal_color(main_signal_label)
    ax1.plot(
        main_df["TimeSinceReference"] / 60,
        main_df[main_signal_col],
        color=main_color,
        label=main_signal_label,
    )
    ax1.set_xlabel("Time (minutes)")
    ax1.set_ylabel(main_signal_label, color=main_color)
    ax1.set_ylim(ymin, ymax)

    if _has_signal(activity_df, "Activity"):
        activity_bins, activity_heights = _scaled_activity_bars(activity_df, yrange)
        ax1.bar(
            activity_bins,  # minutes
            activity_heights,
            bottom=ymin,
            color="purple",
            alpha=0.5,
            width=1.0,
            label="Activity (1-min bins)",
            zorder=0,
        )

    if _has_signal(temp_df, "Temp"):
        ax2 = ax1.twinx()
        ax2.plot(
            temp_df["TimeSinceReference"] / 60,
            temp_df["Temp"],
            color="red",
            label="Temperature",
        )
        ax2.set_ylabel("Temperature", color="red")

    if peak_times:
        peak_vals = _values_at_times(main_df, main_signal_col, peak_times)
        ax1.scatter(
            peak_vals.index / 60,
            peak_vals.values,
            color="magenta",
            marker="x",
            s=30,
            label="Peaks",
        )

    if pre_peak_times:
        pre_vals = _values_at_times(main_df, main_signal_col, pre_peak_times)
        ax1.scatter(
            pre_vals.index / 60,
            pre_vals.values,
            color="gold",
            marker="^",
            s=30,
            label="Pre-Peaks",
        )

    atm_filtered = _atm_within_main_range(atm_pressure_data, main_df)
    if atm_filtered is not None:
        ax3 = ax1.twinx()
        ax3.spines["right"].set_position(("axes", 1.12))
        ax3.plot(
            atm_filtered["TimeSinceReference"] / 60,
            atm_filtered["AtmPressure"],
            color="steelblue",
            linestyle="dotted",
            label="Atm. Pressure",
            linewidth=1,
        )
        ax3.set_ylabel("Atm. Pressure (mmHg)", color="steelblue")

    if behavior_windows:
        for bw_start, bw_end in behavior_windows:
            ax1.axvspan(bw_start / 60, bw_end / 60, alpha=0.08, color="green")

    ax1.set_title(title)
    ax1.legend(loc="upper left")
    ax1.grid(True)
    fig.savefig(save_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def filter_times_to_range(
    times: Sequence[float],
    start: float,
    end: float,
) -> list[float]:
    """Return only time values within [start, end]."""
    times_array = np.asarray(times, dtype=np.float64)
    filtered = times_array[(times_array >= start) & (times_array <= end)]
    return cast(list[float], filtered.tolist())
