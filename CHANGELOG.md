# Changelog

## Unreleased

### Output path compatibility

- The GUI checks estimated Windows output-path length before processing. When the
  adjacent output path is too long, it asks for a shorter output parent,
  validates the choice, and re-prompts if needed; selected destinations are
  logged. Controllers fail with a clear message when called directly with an
  overlong path.

### Alignment corrections

- Behaviour alignment now derives the telemetry offset directly from the video
  start. Video start is explicit time zero for both BORIS events and telemetry;
  the redundant probe-start input and its invalid range check have been removed.
- Behaviour windows are now classified as fully covered, partially covered,
  unavailable, or filtered. Only fully covered eligible windows are analysed;
  every decision and the continuous telemetry intervals are recorded in the run
  log/config. Pressure outages longer than one second are filtered independently,
  split coverage, and reserve a one-second filter-edge margin.
- Photometry mode now expresses telemetry timestamps relative to the entered
  photometry start time instead of incorrectly resetting telemetry to its first
  valid sample.
- Batch CSV files no longer require `probe_time`; existing files containing the
  column remain supported and the value is ignored.
- Batch analysis now supports native `.xlsx` configuration files, normalizes
  Excel/ISO timestamps with exact seconds, and accepts an optional shared output
  directory for all per-recording result folders.
- Batch runs reject rows that resolve to the same analysis folder and exit
  non-zero, preventing result folders from mixing or overwriting data.
- Excel export failures now propagate to the controller/batch runner instead of
  allowing a run with no workbook to be marked complete.
- Telemetry interpolation no longer invents endpoint values outside a channel's
  observed time range.

### Maintenance

- Photometry mode has an optional fever-analysis report (ticked by default on a
  fresh GUI settings store; the controller/API default remains off):
  per-session summary CSV/JSON, trace/binned/early/peak/lag figures, and a
  graph-only HTML report. The GUI applies the report windows with a preset and
  opens a non-modal summary/figure viewer after the run. Reports are
  run-stamped; a report failure does not block the core Excel/full-trace
  outputs. Summary statistics use one-minute means, peak detection excludes the
  injection gap and recording outages, and the lag sign follows the documented
  photometry-leads convention. A reference-drift QC flag warns when the late
  dF/F slope opposes the late 405 slope (for example, a flat 465 trace with a
  falling 405 reference producing a spurious dF/F rise).
- The fever report now writes `binned_report.xlsx` beside `report.html`, with
  one sheet per existing bin width (`Bins 15 min`, `Bins 30 min`,
  `Bins 60 min`) holding the aligned dF/F, core-temperature, activity and
  coverage (`n`) bins, plus `Peak phases` and `Notes` sheets. Binning is
  unchanged.
- The fever report splits its existing detected peaks into pre- and
  post-injection phases (`peak_phases.csv`, the HTML report, and new
  `summary.csv`/`summary.json` keys `peak_observed_min_pre`, `peak_count_pre`,
  `peak_rate_pre_per_min`, `peak_observed_min_post`, `peak_count_post`,
  `peak_rate_post_per_min`, `peak_amplitude_post_mean`). Rates divide by the
  observed valid minutes in each phase, excluding the injection gap and
  outages. Peak detection is unchanged; rise/decay kinetics are deferred.
- Photometry timing is cached per photometry file (path key plus filename
  fallback): start time, injection, windows, bin, gap and fever choice. New
  files do not inherit the previous file's injection.
- Shared validation, manifest-writing, output-folder, and logging helpers reduce
  duplicated controller and batch-runner logic.
- Optional temperature/activity channels now remain safe through ingestion,
  metrics, plotting, and export paths when absent or incomplete.
- Batch validation is row-specific and collision diagnostics retain original
  configuration row numbers.
- Analysis APIs and batch inputs now reject non-positive, non-finite, or
  fractional bin/window sizes instead of silently truncating them.
- Photometry manifests record started, complete, no-data, and failed run status
  while retaining schema version 2 compatibility.
- GUI file selection preserves the last valid path when a dialog is cancelled,
  and analysis controls reject non-positive bin/window values before execution.

### Compatibility

- Internal controller/core Python call signatures now use one alignment timestamp.
  In-repository callers have been migrated; external Python integrations must
  update their calls.
- Pressure analysis-config JSON now declares schema version 3 and records window
  coverage; photometry configs use schema version 2. Both include clearer
  `VideoStartTime` or `PhotometryStartTime` fields. The legacy `VideoTime` and
  `AlignTime` aliases remain during transition.

---

## [1.1.0] — 2026-03-30

### Added

- **Atmospheric pressure support**: recordings containing an APR/BARO column (1 Hz) are now parsed automatically. No configuration needed — the column is detected from the file metadata.
- **Atmospheric Pressure Excel sheet**: when APR/BARO data is present, a dedicated sheet is written to the output workbook with:
  - One row of overall session stats (mean, SD, min, max) across the full recording
  - Time-binned stats (mean, SD, min, max, N) at a configurable interval (default 5 minutes)
- **GUI: last directory memory**: the file browser reopens in the last folder used, persisted across sessions.
- **GUI: Reset Saved Settings**: moved from a button in the main window to a `···` dropdown menu at the top left — harder to hit accidentally.
- **Run config logs**: `analysis_config_*.json` files are now written to a `logs/` subfolder inside the analysis folder instead of cluttering the top level.

---

## [1.0.16] — 2025-07-13

The following features were in place at the last tagged release.

### Behaviour-aligned telemetry analysis

- Aligns pressure, temperature, and activity signals to behavioural event files
- Detects respiratory cycles, valid periods, and computes timing metrics (T_I, T_E, T_TOT, duty cycle, frequency, drive)
- Exports per-bin, per-period, per-window, and global summary sheets to Excel
- Exports interactive HTML plots, SVG figures, and breath-by-breath Ttot CSVs

### Injection-aligned photometry analysis

- Aligns photometry signals (dF/F) to an injection or event time
- Bins signals and peaks relative to injection
- Optionally integrates temperature and activity from telemetry implants
- Exports Excel summaries and plots
