from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Skip (rather than error at collection) where Qt's GUI libraries are unavailable.
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QDateTime, QEventLoop, QSettings, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QGridLayout  # noqa: E402

import src.gui.analysis_window as analysis_window  # noqa: E402
import src.gui.photometry_file_settings as photometry_file_settings  # noqa: E402

QT_APP = QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _ignore_windows_path_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep pytest's long temporary paths from opening the folder chooser."""
    from src.core import output_paths

    monkeypatch.setattr(output_paths, "_windows_path_budget", lambda: None)


@pytest.fixture
def ini_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Route settings to temp files so the user's registry/cache is untouched."""
    ini = tmp_path / "settings.ini"
    monkeypatch.setattr(
        analysis_window,
        "_settings",
        lambda: QSettings(str(ini), QSettings.Format.IniFormat),
    )
    monkeypatch.setattr(
        photometry_file_settings,
        "_cache_path",
        lambda: tmp_path / "photometry_file_settings.json",
    )
    return ini


def _wait_for_analysis(window: analysis_window.AnalysisWindow) -> None:
    thread = window._analysis_thread
    if thread is None:
        return

    loop = QEventLoop()
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    thread.finished.connect(loop.quit)
    timeout.start(30_000)
    loop.exec()
    QT_APP.processEvents()
    assert window._analysis_thread is None


def test_photometry_run_keeps_gui_responsive_and_exports_synthetic_data(
    ini_settings: Path, tmp_path: Path
) -> None:
    telemetry_path = tmp_path / "telemetry.ascii"
    photometry_path = tmp_path / "photometry.csv"
    timestamp = datetime(2025, 1, 1, 10, 0)
    telemetry_rows = [
        "# Col 2:,Temp,x,x,Rate: 1",
        "# Col 3:,Activity,x,x,Rate: 1",
        "Time,Temp,Activity",
    ]
    photo_rows = ["t_min,dFoF_465,dFoF_405,Z_465"]
    for index in range(61):
        sample_time = timestamp + timedelta(seconds=index)
        telemetry_rows.append(
            f"{sample_time:%m/%d/%Y %I:%M:%S %p},{36 + index / 100:.2f},{index % 4}"
        )
    for index in range(-60, 61):
        photo_rows.append(
            ",".join(
                f"{value:.2f}"
                for value in (
                    index / 60,
                    abs(index) % 7 / 10,
                    abs(index) % 5 / 10,
                    abs(index) % 3 / 10,
                )
            )
        )
    telemetry_path.write_text("\n".join(telemetry_rows), encoding="utf-8")
    photometry_path.write_text("\n".join(photo_rows), encoding="utf-8")

    window = analysis_window.AnalysisWindow()
    window.telemetry_path.setText(str(telemetry_path))
    window.secondary_path.setText(str(photometry_path))
    window.photometry_start_time.setDateTime(
        QDateTime.fromString(
            "01/01/2025 10:00:00 AM", analysis_window.QT_DATETIME_FORMAT
        )
    )
    window.injection_sec.setValue(0)
    window.photo_pre_min.setValue(1)
    window.photo_post_min.setValue(1)
    window.photo_bin_min.setValue(1)
    window.photo_gap_min.setValue(0.0)
    window.show()
    QT_APP.processEvents()

    heartbeat = 0
    timer = QTimer()
    timer.setInterval(5)

    def beat() -> None:
        nonlocal heartbeat
        heartbeat += 1

    timer.timeout.connect(beat)
    timer.start()
    window.run_button.click()
    assert not window.run_button.isEnabled()
    _wait_for_analysis(window)
    timer.stop()
    QT_APP.processEvents()

    assert heartbeat > 0
    assert "Analysis complete." in window.log_box.toPlainText()
    analysis_folder = tmp_path / "extracted_data" / "telemetry_PhotometryAnalysis"
    assert list((analysis_folder / "full_trace").glob("*.html"))
    assert list((analysis_folder / "full_trace").glob("*.svg"))
    assert list(analysis_folder.glob("*.xlsx"))
    assert window.run_button.isEnabled()
    assert "Fever analysis failed" not in window.log_box.toPlainText()
    dialog = window._report_dialog
    assert dialog is not None
    dialog.close()
    window.close()


def test_photometry_worker_reports_load_error_and_restores_run_button(
    ini_settings: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    telemetry_path = tmp_path / "telemetry.ascii"
    photometry_path = tmp_path / "photometry.csv"
    telemetry_path.write_text("unused", encoding="utf-8")
    photometry_path.write_text("time,dFoF_465\n0,1\n", encoding="utf-8")
    dialogs: list[str] = []
    monkeypatch.setattr(
        analysis_window.QMessageBox,
        "critical",
        lambda _parent, _title, message: dialogs.append(message),
    )

    window = analysis_window.AnalysisWindow()
    window.telemetry_path.setText(str(telemetry_path))
    window.secondary_path.setText(str(photometry_path))
    window.show()
    QT_APP.processEvents()
    window.run_button.click()
    assert not window.run_button.isEnabled()
    _wait_for_analysis(window)

    reason = "Photometry file must contain a '# t_min' or 't_min' column (minutes)."
    assert reason in window.log_box.toPlainText()
    assert dialogs and reason in dialogs[0]
    assert window.run_button.isEnabled()
    assert window._analysis_thread is None
    window.close()


def test_settings_round_trip_in_declared_order(ini_settings: Path) -> None:
    window = analysis_window.AnalysisWindow()
    assert window.behaviour_input.text() == "Time spent sleeping"
    assert window.atm_bin_size.value() == 300
    assert window.export_atm_summary.isChecked()
    assert window.generate_photometry_report.isChecked()

    window.behaviour_input.setText("Grooming")
    window.bin_size.setValue(42)
    window.export_atm_summary.setChecked(False)
    window.photo_post_min.setValue(9999)
    window.save_settings()

    saved_keys = [
        line.split("=", 1)[0]
        for line in ini_settings.read_text().splitlines()
        if "=" in line
    ]
    assert saved_keys == [
        "behaviour_input",
        "bin_size",
        "atm_bin_size",
        "export_atm_summary",
        "injection_sec",
        "photo_pre_min",
        "photo_post_min",
        "photo_bin_min",
        "photo_gap_min",
        "generate_photometry_report",
    ]

    restored = analysis_window.AnalysisWindow()
    assert restored.behaviour_input.text() == "Grooming"
    assert restored.bin_size.value() == 42
    assert not restored.export_atm_summary.isChecked()
    assert restored.atm_bin_size.isHidden()
    assert restored.photo_post_min.value() == 9999


def test_restore_coerces_string_settings(ini_settings: Path) -> None:
    seed = QSettings(str(ini_settings), QSettings.Format.IniFormat)
    seed.setValue("bin_size", "15")
    seed.setValue("export_atm_summary", "false")
    seed.sync()

    window = analysis_window.AnalysisWindow()

    assert window.bin_size.value() == 15
    assert not window.export_atm_summary.isChecked()
    assert window.photo_pre_min.value() == 30


def test_photometry_settings_are_saved_per_file(
    ini_settings: Path, tmp_path: Path
) -> None:
    first = tmp_path / "2026-01-01 P1 Saline_Data.csv"
    second = tmp_path / "2026-01-02 P1 LPS_Data.csv"
    first.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    second.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")

    window = analysis_window.AnalysisWindow()
    window._current_photometry_path = first
    window.photometry_start_time.setDateTime(
        QDateTime.fromString(
            "01/01/2026 09:15:00 AM", analysis_window.QT_DATETIME_FORMAT
        )
    )
    window.injection_sec.setValue(600)
    window.photo_pre_min.setValue(90)
    window.save_settings()

    restored = analysis_window.AnalysisWindow()
    restored._apply_photometry_file_settings(first)
    assert restored.injection_sec.value() == 600
    assert restored.photo_pre_min.value() == 90
    assert (
        restored.photometry_start_time.dateTime().toString(
            analysis_window.QT_DATETIME_FORMAT
        )
        == "01/01/2026 09:15:00 AM"
    )

    restored.injection_sec.setValue(9999)
    restored._apply_photometry_file_settings(second)
    assert restored.injection_sec.value() == 0


def test_switching_photometry_files_saves_previous_file_settings(
    ini_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "2026-01-03 P2 Saline_Data.csv"
    second = tmp_path / "2026-01-04 P2 LPS_Data.csv"
    first.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    second.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    monkeypatch.setattr(analysis_window, "detect_data_type", lambda _path: "photometry")

    window = analysis_window.AnalysisWindow()
    window.secondary_path.setText(str(first))
    assert window._current_photometry_path == first
    window.injection_sec.setValue(600)

    window.secondary_path.setText(str(second))

    saved = photometry_file_settings.load_photometry_file_settings(first)
    assert saved is not None
    assert saved["injection_sec"] == 600


def test_same_filename_in_different_folders_is_ambiguous(
    ini_settings: Path, tmp_path: Path
) -> None:
    first = tmp_path / "a" / "same.csv"
    second = tmp_path / "b" / "same.csv"
    moved = tmp_path / "moved" / "same.csv"
    for path in (first, second, moved):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")

    base = {
        "photometry_start_time": "01/01/2026 09:15:00 AM",
        "injection_sec": 600,
        "pre_min": 120,
        "post_min": 360,
        "bin_min": 30,
        "gap_min": 2.5,
        "generate_report": True,
    }
    photometry_file_settings.save_photometry_file_settings(first, base)
    photometry_file_settings.save_photometry_file_settings(
        second, {**base, "injection_sec": 900}
    )

    assert photometry_file_settings.load_photometry_file_settings(first) == base
    assert photometry_file_settings.load_photometry_file_settings(moved) is None


def test_invalid_cache_records_are_ignored(ini_settings: Path, tmp_path: Path) -> None:
    path = tmp_path / "2026-03-01 P3 LPS_Data.csv"
    path.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    cache = tmp_path / "photometry_file_settings.json"
    cache.write_text('{"version": 2, "by_path": [], "by_name": {}}', encoding="utf-8")
    assert photometry_file_settings.load_photometry_file_settings(path) is None

    cache.write_text(
        json.dumps(
            {
                "version": 2,
                "by_path": {
                    str(path.resolve()).casefold(): {
                        "photometry_start_time": "not-a-date",
                        "injection_sec": 900,
                        "pre_min": 120,
                        "post_min": 360,
                        "bin_min": 30,
                        "gap_min": 2.5,
                        "generate_report": "false",
                    }
                },
                "by_name": {},
            }
        ),
        encoding="utf-8",
    )
    assert photometry_file_settings.load_photometry_file_settings(path) is None


def test_cache_write_failure_does_not_block_settings_save(
    ini_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "2026-04-01 P4 LPS_Data.csv"
    path.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    window = analysis_window.AnalysisWindow()
    window._current_photometry_path = path
    window.injection_sec.setValue(600)

    def fail(_data):
        raise PermissionError("read-only cache")

    monkeypatch.setattr(photometry_file_settings, "_write_cache", fail)
    window.save_settings()
    assert "Could not save timing for this file" in window.log_box.toPlainText()


def test_clear_settings_survives_close_without_resaving(
    ini_settings: Path, tmp_path: Path
) -> None:
    path = tmp_path / "2026-05-01 P2 LPS_Data.csv"
    path.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    window = analysis_window.AnalysisWindow()
    window._current_photometry_path = path
    window.injection_sec.setValue(777)
    window.save_settings()
    assert photometry_file_settings.load_photometry_file_settings(path) is not None

    window.clear_settings()
    window.close()

    restored = analysis_window.AnalysisWindow()
    restored._apply_photometry_file_settings(path)
    assert restored.injection_sec.value() == 0


def test_reset_then_edit_saves_new_timing_without_reselection(
    ini_settings: Path, tmp_path: Path
) -> None:
    path = tmp_path / "2026-05-02 P2 LPS_Data.csv"
    path.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    window = analysis_window.AnalysisWindow()
    window._current_photometry_path = path
    window.injection_sec.setValue(777)
    window.save_settings()
    window.clear_settings()

    window.injection_sec.setValue(888)
    window.save_settings()
    window.close()

    restored = analysis_window.AnalysisWindow()
    restored._apply_photometry_file_settings(path)
    assert restored.injection_sec.value() == 888


def test_noncanonical_or_out_of_range_cache_is_rejected(
    ini_settings: Path, tmp_path: Path
) -> None:
    path = tmp_path / "2026-06-01 P3 LPS_Data.csv"
    path.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    cache = tmp_path / "photometry_file_settings.json"
    key = str(path.resolve()).casefold()
    base = {
        "photometry_start_time": "2/2/2026 9:30:00 AM",
        "injection_sec": 100000,
        "pre_min": 120,
        "post_min": 360,
        "bin_min": 30,
        "gap_min": 10**400,
        "generate_report": True,
    }
    cache.write_text(
        json.dumps(
            {"version": 2, "by_path": {key: base}, "by_name": {}},
        ),
        encoding="utf-8",
    )
    assert photometry_file_settings.load_photometry_file_settings(path) is None

    cache.write_text(
        json.dumps(
            {
                "version": 2,
                "by_path": {
                    key: {
                        **base,
                        "photometry_start_time": "02/06/2026 09:30:00 AM",
                        "injection_sec": 600,
                        "gap_min": 10**400,
                    }
                },
                "by_name": {},
            }
        ),
        encoding="utf-8",
    )
    assert photometry_file_settings.load_photometry_file_settings(path) is None


def test_stale_lock_file_does_not_block_cache(
    ini_settings: Path, tmp_path: Path
) -> None:
    path = tmp_path / "2026-06-02 P3 LPS_Data.csv"
    path.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    lock = photometry_file_settings._cache_path().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("stale", encoding="utf-8")
    entry = {
        "photometry_start_time": "02/06/2026 09:30:00 AM",
        "injection_sec": 600,
        "pre_min": 120,
        "post_min": 360,
        "bin_min": 30,
        "gap_min": 2.5,
        "generate_report": True,
    }
    photometry_file_settings.save_photometry_file_settings(path, entry)
    assert photometry_file_settings.load_photometry_file_settings(path) == entry


def test_clear_settings_does_not_leave_stale_injection(
    ini_settings: Path, tmp_path: Path
) -> None:
    path = tmp_path / "2026-02-03 P2 LPS_Data.csv"
    path.write_text("t_min,dFoF_465\n0,0\n", encoding="utf-8")
    window = analysis_window.AnalysisWindow()
    window.injection_sec.setValue(1234)
    window._apply_photometry_file_settings(path)
    assert window.injection_sec.value() == 0


def test_unrecognized_secondary_file_hides_panel_and_warns(
    ini_settings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        analysis_window.QMessageBox, "warning", lambda *args: warnings.append(args[1])
    )
    monkeypatch.setattr(
        analysis_window,
        "detect_data_type",
        lambda path: "behaviour" if path.name == "beh.csv" else "unknown",
    )
    behaviour = tmp_path / "beh.csv"
    other = tmp_path / "other.csv"
    telemetry = tmp_path / "tel.csv"
    for path in (behaviour, other, telemetry):
        path.write_text("x")
    window = analysis_window.AnalysisWindow()

    window.telemetry_path.setText(str(telemetry))
    window.secondary_path.setText(str(behaviour))
    assert window.file_mode == "behaviour"
    assert not window.stack.isHidden()
    assert window.run_button.isEnabled()

    window.secondary_path.setText(str(other))
    assert window.file_mode == "unknown"
    assert window.stack.isHidden()
    assert not window.run_button.isEnabled()
    assert warnings == ["Unrecognized File"]


def test_panel_spin_boxes_keep_their_ranges_defaults_and_widths(
    ini_settings: Path,
) -> None:
    window = analysis_window.AnalysisWindow()

    def spin(box) -> tuple[int, int, int, int, int]:
        return (
            box.minimum(),
            box.maximum(),
            box.value(),
            box.minimumWidth(),
            box.maximumWidth(),
        )

    unbounded_width = window.injection_sec.maximumWidth()
    assert spin(window.bin_size) == (1, 10**9, 10, 100, 100)
    assert spin(window.atm_bin_size) == (1, 10**9, 300, 100, 100)
    assert spin(window.injection_sec) == (0, 99999, 0, 0, unbounded_width)
    assert spin(window.photo_pre_min) == (1, 1000, 30, 0, unbounded_width)
    assert spin(window.photo_post_min) == (1, 10000, 360, 0, unbounded_width)
    assert spin(window.photo_bin_min) == (1, 1000, 30, 0, unbounded_width)
    grid = window.photometry_panel.layout()
    assert isinstance(grid, QGridLayout)
    positions = {}
    for i in range(grid.count()):
        item = grid.itemAt(i)
        assert item is not None
        widget = item.widget()
        if widget is not None:
            positions[widget] = grid.getItemPosition(i)
    assert positions[window.injection_sec] == (2, 1, 1, 1)
    assert positions[window.photo_pre_min] == (2, 3, 1, 1)
    assert positions[window.photo_post_min] == (3, 1, 1, 1)
    assert positions[window.photo_bin_min] == (3, 3, 1, 1)
