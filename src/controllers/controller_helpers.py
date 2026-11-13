"""Run bookkeeping shared by the pressure and photometry controllers."""

from datetime import datetime
from pathlib import Path

from src.core.file_utilities import format_directory_listing
from src.core.run_manifest import write_run_config

RUN_STAMP_FORMAT = "%Y%m%d_%H%M%S"


def start_run_clock() -> tuple[datetime, str]:
    """Return the run start time and its file-name stamp."""
    start_time = datetime.now()
    return start_time, start_time.strftime(RUN_STAMP_FORMAT)


def log_total_runtime(log, start_time: datetime) -> None:
    log(f"Total runtime: {(datetime.now() - start_time).total_seconds():.1f}s")


def analysis_folder_for(
    recording_path: Path, suffix: str, analysis_root: Path | None = None
) -> Path:
    """Return ``<root>/<recording stem>_<suffix>``, defaulting to extracted_data."""
    output_root = analysis_root or (recording_path.parent / "extracted_data")
    return output_root / f"{recording_path.stem}_{suffix}"


def data_loading_error_message(
    attempts: list[tuple[str, Path]], extensions: list[str]
) -> str:
    """Describe each attempted input file alongside its directory listing."""
    listings = [
        format_directory_listing(path.parent, extensions) for _, path in attempts
    ]
    sections = [
        f"{label} file attempted:\n{path}\n\n{listing}"
        for (label, path), listing in zip(attempts, listings, strict=True)
    ]
    return "Data loading failed.\n\n" + "\n\n".join(sections)


def mark_run_finished(config_path: Path, metadata: dict, status: str) -> None:
    """Record a terminal non-error status and completion time in the manifest."""
    metadata["AnalysisStatus"] = status
    metadata["CompletedAt"] = datetime.now().isoformat()
    write_run_config(config_path, metadata)


def mark_run_failed(config_path: Path, metadata: dict, error: Exception) -> None:
    """Record a failed status, failure time, and error text in the manifest."""
    metadata["AnalysisStatus"] = "failed"
    metadata["FailedAt"] = datetime.now().isoformat()
    metadata["ErrorMessage"] = str(error)
    write_run_config(config_path, metadata)
