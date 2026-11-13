from __future__ import annotations

import json
from pathlib import Path

from src.controllers.controller_helpers import (
    analysis_folder_for,
    data_loading_error_message,
    mark_run_failed,
    mark_run_finished,
)


def test_analysis_folder_for_defaults_to_extracted_data(tmp_path: Path) -> None:
    recording = tmp_path / "rec.v2.csv"

    assert analysis_folder_for(recording, "PressureAnalysis") == (
        tmp_path / "extracted_data" / "rec.v2_PressureAnalysis"
    )
    assert analysis_folder_for(recording, "PhotometryAnalysis", tmp_path / "out") == (
        tmp_path / "out" / "rec.v2_PhotometryAnalysis"
    )


def test_data_loading_error_message_lists_each_attempt(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.csv").write_text("x")
    first = tmp_path / "a" / "missing.csv"
    second = tmp_path / "nodir" / "missing.txt"

    message = data_loading_error_message(
        [("Telemetry", first), ("Event", second)], ["csv", "txt"]
    )

    assert message.startswith(
        f"Data loading failed.\n\nTelemetry file attempted:\n{first}\n\n"
    )
    assert f"\n\nEvent file attempted:\n{second}\n\n" in message
    assert message.index("Telemetry") < message.index("x.csv") < message.index("Event")


def test_mark_run_status_updates_preserve_manifest_key_order(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    metadata = {"RunDate": "r", "AnalysisStatus": "started", "Extra": 1}

    mark_run_finished(config_path, metadata, "no_eligible_windows")
    finished = json.loads(config_path.read_text(encoding="utf-8"))
    assert list(finished) == ["RunDate", "AnalysisStatus", "Extra", "CompletedAt"]
    assert finished["AnalysisStatus"] == "no_eligible_windows"

    metadata = {"RunDate": "r", "AnalysisStatus": "started"}
    mark_run_failed(config_path, metadata, ValueError("bad input"))
    failed = json.loads(config_path.read_text(encoding="utf-8"))
    assert list(failed) == ["RunDate", "AnalysisStatus", "FailedAt", "ErrorMessage"]
    assert failed["AnalysisStatus"] == "failed"
    assert failed["ErrorMessage"] == "bad input"
