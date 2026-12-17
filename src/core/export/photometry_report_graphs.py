"""Static figures and a graph-only HTML bundle for the photometry report."""

from __future__ import annotations

from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.photometry.photometry_report import (
    BIN_WIDTHS,
    PhotometryReport,
    long_summary,
)

WORKBOOK_NAME = "binned_report.xlsx"
PEAK_PHASES_NAME = "peak_phases.csv"
PEAK_METHOD_TEXT = (
    "Peaks are the HTML-report detections: residual = dF/F minus a centred "
    "60-second rolling mean within each continuous valid run; a peak needs "
    "residual height and prominence at or above the threshold, where the "
    "threshold is peak_sigma (5) x a global MAD-based sigma of all valid "
    "residuals (prominence floor 0.15). This is not the older non-report "
    "photometry peak pipeline. Rise/decay kinetics are not reported."
)
PHASE_METHOD_TEXT = (
    "Pre = valid samples from -pre_min up to -gap_min; post = valid samples "
    "from +gap_min up to post_min. The injection gap and recording outages are "
    "excluded. peak_rate_per_min = peak_count / observed_min, where "
    "observed_min is the observed valid recording time in that phase (valid "
    "sample count x median sample step), not the nominal window length. "
    "mean_amplitude is the mean peak residual height; blank/NaN when a phase "
    "has no peaks."
)
WORKBOOK_COLUMNS = (
    ("bin_start", "Bin start, minutes from injection (clipped at the gap)."),
    ("bin_end", "Bin end, minutes from injection (exclusive)."),
    ("bin_mid", "Bin midpoint, minutes from injection."),
    ("dff", "Mean of one-minute dF/F 465 means minus the pre-injection baseline."),
    ("temp", "Mean of one-minute core temperature means minus baseline (deg C)."),
    ("activity", "Mean of one-minute activity means (counts)."),
    ("n", "Number of one-minute means with photometry data in the bin (coverage)."),
)


def _bin_sheet_name(width: int) -> str:
    return f"Bins {width} min"


COLORS = {
    "dff": "#1f77b4",
    "temp": "#d62728",
    "activity": "#2ca02c",
    "peaks": "#c0392b",
    "residual": "#486581",
    "early": "#e8f5e9",
    "late": "#fff3e0",
    "baseline": "#e3f2fd",
    "gap": "#e0e0e0",
}


def _style_axis(axis, title: str, ylabel: str) -> None:
    axis.set_title(title, fontsize=10, loc="left")
    axis.set_ylabel(ylabel, fontsize=9)
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.tick_params(labelsize=8)


def _shade(axis, report: PhotometryReport) -> None:
    summary = report.summary
    pre = float(summary["pre_min"])
    post = float(summary["post_min"])
    gap = float(summary["gap_min"])
    early_end = min(gap + 120.0, post)
    late_start = min(180.0 + gap, post)
    axis.axvspan(-pre, -gap, color=COLORS["baseline"], zorder=0)
    axis.axvspan(gap, early_end, color=COLORS["early"], zorder=0)
    if late_start < post:
        axis.axvspan(late_start, post, color=COLORS["late"], zorder=0)
    axis.axvspan(-gap, gap, color=COLORS["gap"], zorder=0)
    axis.axvline(0, color="#333333", linestyle="--", linewidth=0.9)


def _time_axis(axis, report: PhotometryReport) -> None:
    pre = float(report.summary["pre_min"])
    post = float(report.summary["post_min"])
    axis.set_xlim(-pre, post)
    axis.set_xticks(range(int(-pre) // 60 * 60, int(post) + 1, 60))
    axis.set_xlabel("minutes from injection", fontsize=9)


def _envelope(
    x: np.ndarray | pd.Series, y: np.ndarray | pd.Series, max_points: int = 20000
) -> tuple[np.ndarray, np.ndarray]:
    """Peak-preserving display envelope, preserving NaN/outage separators."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not finite.any():
        return np.array([], dtype=float), np.array([], dtype=float)

    valid = np.flatnonzero(finite)
    diffs = np.diff(x_arr[finite])
    median_step = float(np.median(diffs)) if diffs.size else 1.0
    max_gap = max(1.5 * median_step, 1e-9)
    runs: list[list[int]] = []
    current = [int(valid[0])]
    for previous, index in zip(valid[:-1], valid[1:], strict=True):
        if index != previous + 1 or x_arr[index] - x_arr[previous] > max_gap:
            runs.append(current)
            current = []
        current.append(int(index))
    runs.append(current)

    out_x: list[float] = []
    out_y: list[float] = []
    for run in runs:
        if out_x:
            out_x.append(float("nan"))
            out_y.append(float("nan"))
        run_x = x_arr[run]
        run_y = y_arr[run]
        if len(run) <= max_points:
            out_x.extend(run_x.tolist())
            out_y.extend(run_y.tolist())
            continue
        bucket = int(np.ceil(len(run) / max_points))
        for start in range(0, len(run), bucket):
            stop = min(start + bucket, len(run))
            block = run_y[start:stop]
            indices = sorted(
                {
                    start + int(np.argmin(block)),
                    start + int(np.argmax(block)),
                }
            )
            for index in indices:
                out_x.append(float(run_x[index]))
                out_y.append(float(run_y[index]))
    return np.asarray(out_x), np.asarray(out_y)


def _activity_minute_bins(series: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Average activity into one-minute bins for readable bars."""
    indexed = series.assign(
        t=pd.to_timedelta(series["time_min"], unit="min")
    ).set_index("t")["activity"]
    minute = indexed.resample("1min").mean().dropna()
    x = minute.index.total_seconds().to_numpy() / 60.0
    return pd.Series(x), minute.reset_index(drop=True)


def plot_trace(report: PhotometryReport):
    series = report.series
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    x, y = _envelope(series["time_min"], series["dff"])
    axes[0].plot(x, y, color=COLORS["dff"], lw=0.8)
    _style_axis(axes[0], "dF/F 465", "ΔdF/F")
    x, y = _envelope(series["time_min"], series["temp"])
    axes[1].plot(x, y, color=COLORS["temp"], lw=1.0)
    _style_axis(axes[1], "Core temperature", "ΔT (°C)")
    axes[2].bar(
        *_activity_minute_bins(series),
        width=1.0,
        color=COLORS["activity"],
        alpha=0.85,
    )
    _style_axis(axes[2], "Activity", "mean activity counts")
    for axis in axes:
        _shade(axis, report)
    _time_axis(axes[-1], report)
    fig.suptitle("Photometry trace", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_binned(report: PhotometryReport, width: int = 30):
    table = report.bins[width]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(table["bin_mid"], table["dff"], marker="o", ms=3, color=COLORS["dff"])
    _style_axis(axes[0], f"Binned dF/F ({width} min)", "mean ΔdF/F")
    axes[1].plot(
        table["bin_mid"],
        table["temp"],
        marker="o",
        ms=3,
        color=COLORS["temp"],
    )
    _style_axis(axes[1], f"Binned temperature ({width} min)", "ΔT (°C)")
    axes[2].bar(
        table["bin_mid"],
        table["activity"],
        width=width * 0.8,
        color=COLORS["activity"],
        alpha=0.85,
    )
    _style_axis(axes[2], f"Binned activity ({width} min)", "mean counts")
    for axis in axes:
        _shade(axis, report)
    _time_axis(axes[-1], report)
    fig.suptitle(f"Binned view ({width} min)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_early(report: PhotometryReport):
    series = report.series
    gap = float(report.summary["gap_min"])
    end = min(gap + 120.0, float(report.summary["post_min"]))
    part = series[(series["time_min"] >= 0) & (series["time_min"] <= end)]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(
        *_envelope(part["time_min"], part["dff"]),
        color=COLORS["dff"],
        lw=0.9,
    )
    _style_axis(axes[0], "Early dF/F (0–2 h)", "ΔdF/F")
    axes[1].plot(
        *_envelope(part["time_min"], part["temp"]),
        color=COLORS["temp"],
        lw=1.0,
    )
    _style_axis(axes[1], "Early temperature", "ΔT (°C)")
    axes[2].bar(
        *_activity_minute_bins(part),
        width=1.0,
        color=COLORS["activity"],
        alpha=0.85,
    )
    _style_axis(axes[2], "Early activity", "mean activity counts")
    for axis in axes:
        _shade(axis, report)
    axes[-1].set_xlim(0, end)
    axes[-1].set_xlabel("minutes from injection", fontsize=9)
    fig.suptitle("Early window", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_peaks(report: PhotometryReport):
    series = report.series
    peaks = report.peaks
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    x, y = _envelope(series["time_min"], series["dff"])
    axes[0].plot(x, y, color=COLORS["dff"], lw=0.8)
    if not peaks.empty:
        peak_values = np.interp(
            peaks["time_min"],
            series["time_min"],
            series["dff"],
        )
        axes[0].scatter(
            peaks["time_min"],
            peak_values,
            color=COLORS["peaks"],
            s=14,
            zorder=3,
        )
    _style_axis(axes[0], "dF/F and detected peaks", "ΔdF/F")
    x, y = _envelope(series["time_min"], series["residual"])
    axes[1].plot(x, y, color=COLORS["residual"], lw=0.7)
    axes[1].axhline(
        float(report.summary["peak_threshold"]),
        color=COLORS["peaks"],
        linestyle="--",
        linewidth=0.9,
        label=f"height {report.summary['peak_threshold']:.3f}",
    )
    axes[1].legend(fontsize=8, loc="upper right")
    _style_axis(axes[1], "Residual above 60-s local baseline", "residual")
    for axis in axes:
        _shade(axis, report)
    _time_axis(axes[-1], report)
    fig.suptitle("Peak detection", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_lag(report: PhotometryReport):
    table = report.lag
    fig, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(table["lag_min"], table["temp_r"], marker="o", ms=3, label="temperature")
    axis.plot(table["lag_min"], table["activity_r"], marker="o", ms=3, label="activity")
    axis.axhline(0, color="#999999", lw=0.8)
    axis.axvline(0, color="#999999", lw=0.8)
    axis.set_xlabel("lag (min); positive = photometry leads", fontsize=9)
    axis.set_ylabel("Pearson r", fontsize=9)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    axis.set_title("Lag curves", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


FIGURES = (
    ("trace", "Trace view", lambda report: plot_trace(report)),
    ("binned", "Binned view (30 min)", lambda report: plot_binned(report, 30)),
    ("early", "Early window (0–2 h)", lambda report: plot_early(report)),
    ("peaks", "Peak detection (5σ)", lambda report: plot_peaks(report)),
    ("lag", "Lag curves", lambda report: plot_lag(report)),
)


def save_report_figures(report: PhotometryReport, folder: Path) -> dict[str, Path]:
    """Write PNG and SVG versions of every report figure."""
    folder.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, _label, builder in FIGURES:
        figure = builder(report)
        try:
            png = folder / f"{key}.png"
            svg = folder / f"{key}.svg"
            figure.savefig(png, dpi=150, bbox_inches="tight")
            figure.savefig(svg, bbox_inches="tight")
            paths[key] = png
        finally:
            plt.close(figure)
    return paths


def write_report_html(report: PhotometryReport, folder: Path) -> Path:
    """Write a graph-and-table-only HTML index (no prose narrative)."""
    summary_html = long_summary(report).to_html(index=False, classes="table")
    source = report.summary.get("source_telemetry", "")
    provenance_html = (
        f"<p><b>Source:</b> {escape(str(source), quote=True)}</p>" if source else ""
    )
    flag_html = (
        "<p style='color:#b00020'><b>QC flag:</b> late dF/F slope opposes the "
        "405 reference slope. Inspect the 405 channel before interpreting this "
        "as signal.</p>"
        if report.summary.get("reference_drift_flag")
        else ""
    )
    bins_html = report.bins[30].to_html(index=False, classes="table")
    phases_html = report.peak_phases.to_html(
        index=False, classes="table", na_rep="—", float_format=lambda v: f"{v:.4g}"
    )
    peaks_html = report.peaks.head(100).to_html(index=False, classes="table")
    figures = "\n".join(
        f"<h2>{label}</h2><img src='figures/{key}.png' alt='{label}'>"
        for key, label, _builder in FIGURES
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Photometry report</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px; color: #243b53; }}
h1 {{ font-size: 1.5rem; }} h2 {{ font-size: 1.1rem; margin-top: 28px; }}
img {{ max-width: 100%; border: 1px solid #d9e2ec; border-radius: 8px; }}
table {{ border-collapse: collapse; font-size: .85rem; margin: 12px 0; }}
th, td {{ border: 1px solid #d9e2ec; padding: 4px 8px; text-align: right; }}
th {{ background: #f0f4f8; }}
</style></head><body>
<h1>Photometry report</h1>
{provenance_html}
{flag_html}
<h2>Summary</h2>{summary_html}
{figures}
<h2>30-minute bins</h2>{bins_html}
<p>All 15-, 30- and 60-minute bins are in <code>{WORKBOOK_NAME}</code>.</p>
<p>Sample-aligned, unbinned trace values are in
<a href="aligned_trace.csv">aligned_trace.csv</a>.</p>
<h2>Peaks by injection phase</h2>{phases_html}
<p>{escape(PHASE_METHOD_TEXT)}</p>
<p>{escape(PEAK_METHOD_TEXT)}</p>
<h2>Detected peaks</h2>{peaks_html}
</body></html>"""
    path = folder / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


def write_report_workbook(report: PhotometryReport, folder: Path) -> Path:
    """Write the aligned bins at every report width plus the peak phase table."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / WORKBOOK_NAME
    notes = pd.DataFrame(
        [
            *[
                {
                    "item": f"{_bin_sheet_name(width)} sheet",
                    "description": f"Aligned {width}-minute bins.",
                }
                for width in BIN_WIDTHS
            ],
            *[
                {"item": column, "description": text}
                for column, text in WORKBOOK_COLUMNS
            ],
            {
                "item": "Bins",
                "description": "Bins span -pre_min to post_min; bins crossing "
                "the injection gap are split around it and empty bins are "
                "omitted. Blank temp/activity means no telemetry in that bin.",
            },
            {"item": "Peak phases sheet", "description": PHASE_METHOD_TEXT},
            {"item": "Peak detection", "description": PEAK_METHOD_TEXT},
        ]
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for width in BIN_WIDTHS:
            report.bins[width].to_excel(
                writer, sheet_name=_bin_sheet_name(width), index=False
            )
        report.peak_phases.to_excel(writer, sheet_name="Peak phases", index=False)
        notes.to_excel(writer, sheet_name="Notes", index=False)
    return path


def export_report_bundle(report: PhotometryReport, folder: Path) -> dict[str, Path]:
    """Write summary tables, figures and the graph-only HTML report."""
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / "summary.csv"
    report_frame = pd.DataFrame([report.summary])
    report_frame.to_csv(summary_path, index=False)
    (folder / "summary.json").write_text(
        report_frame.to_json(orient="records", indent=2), encoding="utf-8"
    )
    time_min = report.series["time_min"]
    gap_min = float(report.summary.get("gap_min", float("nan")))
    pre_min = float(report.summary.get("pre_min", float("nan")))
    post_min = float(report.summary.get("post_min", float("nan")))
    in_injection_gap = time_min.abs() < gap_min
    in_analysis_window = (
        time_min.between(-pre_min, post_min, inclusive="both") & ~in_injection_gap
    )
    trace_csv = pd.DataFrame(
        {
            "time_rel_s": time_min * 60.0,
            "time_rel_min": time_min,
            "dff_465_raw": report.series["dff_raw"],
            "dff_465_baseline_relative": report.series["dff"],
            "temp_raw_c": report.series["temp_raw"],
            "temp_baseline_relative_c": report.series["temp"],
            "activity": report.series["activity"],
            "in_injection_gap": in_injection_gap,
            "in_analysis_window": in_analysis_window,
        }
    )
    trace_csv_path = folder / "aligned_trace.csv"
    trace_csv.to_csv(trace_csv_path, index=False)
    report.bins[30].to_csv(folder / "binned_30min.csv", index=False)
    report.peaks.to_csv(folder / "peaks.csv", index=False)
    phases_path = folder / PEAK_PHASES_NAME
    report.peak_phases.to_csv(phases_path, index=False)
    workbook = write_report_workbook(report, folder)
    report.lag.to_csv(folder / "lag.csv", index=False)
    figures = save_report_figures(report, folder / "figures")
    html = write_report_html(report, folder)
    return {
        "folder": folder,
        "summary_csv": summary_path,
        "html": html,
        "workbook": workbook,
        "peak_phases_csv": phases_path,
        "aligned_trace_csv": trace_csv_path,
        **figures,
    }
