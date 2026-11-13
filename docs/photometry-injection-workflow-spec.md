# Provisional specification: injection-aligned photometry workflow

**Status:** draft for discussion, not an implementation or validated analysis protocol. The intended recordings are approximately 9–10 hours around a midday injection. Each mouse receives saline on the first day and LPS on the next; non-pregnant and late-pregnant mice form separate groups. Slow baseline shifts and transients both matter. Statistics are secondary to inspecting individual recordings and matched sessions. Actual sample files and acquisition details were unavailable for this draft; all file and method choices require confirmation.

## Existing capabilities and boundaries

The current README describes injection-aligned photometry with peak detection, relative-time bins, optional temperature/activity channels and Excel/plot exports. The inspected working tree currently has a single-recording GUI: it asks for telemetry and photometry files, photometry start date/time, injection seconds from start, pre/post minutes and bin minutes. The GUI requires both file paths even though temperature and activity channels may be absent. It does not provide subject/group metadata, matched-day management or a paired exploration interface.

The current photometry reader expects CSV with `# t_min` or `t_min` in minutes and retains recognized `dFoF_465`, `dFoF_405` and `Z_465` columns; the analysis uses `dFoF_465`. It removes rows missing any retained column. The telemetry reader uses tab-separated input and the telemetry processor aligns its timestamps to the entered photometry start. The injection is an offset in seconds from that reference. The pipeline trims to the requested window, detects peaks, computes signal and peak bins, and exports a workbook with Binned Data and Raw Data, a full-trace plot and a run configuration. The raw table interpolates available telemetry onto photometry times; this is not evidence of validated synchronization or coverage across gaps. Current peak detection uses fixed prominence and amplitude thresholds, with amplitude defined as the raw peak value and width derived from sample spacing. Binned signal SEM describes samples within a recording, not uncertainty across mice. Existing defaults and preprocessing are not a validated protocol for these long recordings. These observations refer to the current working tree, which may include uncommitted changes.

## Proposed user workflow

1. Create or open an analysis workspace; add recordings as separate sessions and review the detected channels and time coverage before processing. Preserve source files unmodified. Support incremental entry rather than requiring every session to be available at once.
2. Enter and confirm session metadata, injection timing and alignment information. Show a preview of actual coverage relative to injection, including missing channels, gaps and any uncertainty; require correction or explicit acknowledgment of issues before analysis.
3. Select pre/post viewing ranges and analysis settings. View full-session photometry, temperature and activity on a shared injection-relative time axis, with appropriate separate scales and clear units. Zoom from the long-term trend into candidate transients; provide original signal alongside any derived trace, marking injection and gaps.
4. Review automated transient candidates against the trace and adjust documented settings. Inspect baseline and post-injection trends without treating a normalization or smoothing method as automatically correct.
5. Match saline and LPS sessions by mouse and inspect them side by side or overlaid on a common injection-relative axis. Separate non-pregnant and late-pregnant groups; retain individual traces and identify incomplete pairs. Provide optional descriptive group views only after showing contributing mice and coverage.
6. Review QC and exclusions, then export figures, session-level and paired data, and analysis provenance. Reopening the workspace should restore the choices and associations needed to reproduce the view.

## Initial binning and peak-analysis proposal

- Offer 30- and 60-minute bins as starting presets, plus a custom duration. Align bin boundaries to injection time zero (for example, −30 to 0 and 0 to 30 minutes).
- For each bin, display mean or median ΔF/F, peak frequency per minute of valid recording, peak amplitude, temperature and activity summaries, and valid data coverage. Make the selected summary and units explicit. Missing data must not count as zero.
- Show the full unbinned trace with injection and bin boundaries alongside the summaries. Offer an optional change relative to a user-selected pre-injection interval, but always retain the original ΔF/F view.
- Overlay candidate peaks on a zoomable trace and allow adjustment of detection threshold and minimum spacing. Show peak amplitude relative to a defined local baseline as well as the signal value; offer peak width or duration where defined. The definition of a major peak and suitable thresholds remain open until representative data are reviewed.
- Compare saline and LPS sessions for each mouse side by side or overlaid on their respective injection-aligned axes before optional group summaries.

## Metadata and synchronization

Record an explicit mouse identifier, pregnancy group, session identifier, treatment and recording date for every session; record that the observed planned order is saline then LPS, without inferring treatment from date or silently pairing by filename. Allow additional user-supplied study identifiers and notes. Flag duplicate identifiers, conflicting group assignments, unexpected order, missing sessions and ambiguous matches for user review; never silently discard or merge them. Pregnancy classification and its source must be supplied by the researcher, not inferred from signal data.

For each source, record source path/identity, channel mapping and units, recording start date/time and time basis, injection date/time or offset and its reference, synchronization method, any applied offset and evidence or uncertainty. Establish a common injection-relative axis with zero at the documented injection; preserve original timestamps and offsets. Explicitly handle dates crossing midnight, differing starts, time zones or unknown time bases rather than guessing. Preview the overlap and warn about mismatched clocks, nonmonotonic or duplicate times, incomplete windows and missing data. No interpolation across unknown or large gaps should be presented as observed data; any resampling/interpolation and gap policy must be visible and recorded. Sampling rates and synchronization precision must be confirmed from real inputs before specifying numerical tolerances.

## Slow signal and transient exploration

- **Slow component:** show the original photometry trace and an optional, clearly labeled trend or binned summary on a long time scale. Let the researcher specify any smoothing, binning, baseline interval and reference operation, including no normalization. Show actual baseline coverage and flag insufficient or missing coverage. Preserve absolute/uncorrected values so normalization cannot conceal baseline shifts; do not assume a universal baseline or that the trend is biological rather than drift or artifact.
- **Transients:** present candidate peaks on a zoomable trace with their timing relative to injection and interpretable properties such as amplitude, width and rate when defined. Make detection parameters, signal used and amplitude reference explicit; provide a review path for false positives and missed events and preserve those decisions. Show valid observation time alongside event rates; a gap or absent channel is not a zero-event interval. Algorithms, thresholds and relationships between slow and transient components remain to be agreed using representative data.
- **Other channels:** show temperature and activity independently with their own units, timing, coverage and any transformations. Visual co-occurrence is exploratory and does not establish causation.

## Paired exploration and exports

For each confirmed mouse, show both days with treatment labels, injection markers and coverage, plus a clearly identified unmatched state when either session is unavailable. Allow the user to compare corresponding time windows and optionally view within-mouse differences only where both sessions have valid coverage and comparable units/settings. Show which mice contribute to each group/time region and keep groups distinct. Treatment is confounded with day/order in this design; a saline-to-LPS difference alone does not establish a treatment effect. Inferential tests, statistical model selection and causal claims are outside this initial scope.

Proposed exports should include labeled figures; per-session aligned values or appropriately sized derived series; transient candidates and review decisions; coverage/QC and exclusions; and paired summaries with mouse/session identifiers, treatment, group, units, time coordinates and contributing observations. Include source references, software version, alignment, settings and transformations so results can be traced back to inputs. Define export formats and large-recording handling only after representative files and user needs are reviewed. Avoid implying interpolated or binned points are original observations.

## QC and failure handling

Surface missing or unreadable files, absent required mappings, invalid times, inconsistent units, uncertain injection or clock alignment, partial coverage, gaps, artifacts and failed processing. Distinguish unavailable data, excluded data and true zero measurements; retain the reason and any user override. Make warnings visible in the GUI and exports. Do not silently join ambiguous sessions, extrapolate beyond observed coverage, or replace source data. The user remains responsible for inspecting traces, alignment and biological interpretation.

## Open questions before implementation

- What are the actual photometry and telemetry file formats, headers, channel meanings, units, timestamps, sampling rates, sizes and missing-value conventions? Are raw, corrected or normalized photometry channels supplied? Existing parser support does not establish support for the new files.
- How are injection times recorded and clocks synchronized? Are time zones, clock drift, resets, delays or external synchronization markers relevant? What accuracy is required?
- What are the confirmed group labels, mouse/session identifiers, exceptions to the day order, and rules for missing or repeat sessions?
- Which slow-signal and transient definitions, baseline intervals, artifact exclusions and comparison windows are scientifically appropriate? What review controls and numerical criteria should be used?
- Which exports, operating environment, performance expectations and retention/privacy requirements are needed for full-length recordings?

## Phased acceptance (proposed)

1. **Input and alignment:** with representative, consented example files and agreed mappings, demonstrate metadata entry, source/channel preview, explicit injection alignment and coverage/gap warnings, including missing channels and incomplete or ambiguous pairs. Compare displayed alignment against independently known timestamps. Until files arrive, synthetic fixtures can exercise interaction but cannot validate format compatibility or scientific timing.
2. **Single-session inspection:** demonstrate responsive full-session and zoom views, unmodified versus derived traces, explicit baseline/trend settings, candidate transient review and QC for missing or invalid data. Confirm methods and units with the researcher on representative sessions; do not claim scientific validation from synthetic data alone.
3. **Paired exploration and exports:** demonstrate correct matching and separate group views, incomplete-pair handling, coverage-aware comparisons and reproducible exports with provenance and review decisions. Verify exported values against selected displayed data and that exclusions and gaps remain visible.

Acceptance thresholds for timing accuracy, performance and signal methods remain open until the input examples and domain decisions are available. This draft does not promise new file support, clinical use, real-time analysis, statistical inference or validated biological interpretation.
