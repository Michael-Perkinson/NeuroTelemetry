import re
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")

from PySide6.QtCore import (
    QDate,
    QDateTime,
    QObject,
    QSettings,
    Qt,
    QThread,
    Signal,
    Slot,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QDateTimeEdit,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.controllers.photometry_controller import (
    load_photometry_data,
    run_photometry_pipeline,
)
from src.controllers.pressure_controller import (
    load_pressure_data,
    run_pressure_pipeline,
)
from src.core.file_utilities import detect_data_type
from src.core.output_paths import (
    AnalysisOutputLocation,
    choose_analysis_root_if_needed,
)
from src.gui.photometry_file_settings import (
    clear_photometry_file_settings,
    load_photometry_file_settings,
    save_photometry_file_settings,
)

QT_DATETIME_FORMAT = "dd/MM/yyyy hh:mm:ss AP"

# (QSettings key, widget attribute, default) in save/restore order.
PERSISTED_WIDGETS = (
    ("behaviour_input", "behaviour_input", "Time spent sleeping"),
    ("bin_size", "bin_size", 10),
    ("atm_bin_size", "atm_bin_size", 300),
    ("export_atm_summary", "export_atm_summary", True),
    ("injection_sec", "injection_sec", 0),
    ("photo_pre_min", "photo_pre_min", 30),
    ("photo_post_min", "photo_post_min", 360),
    ("photo_bin_min", "photo_bin_min", 30),
    ("photo_gap_min", "photo_gap_min", 2.5),
    ("generate_photometry_report", "generate_photometry_report", True),
)


def _settings() -> QSettings:
    return QSettings("NeuroTelemetry", "AnalysisWindow")


def _spin_box(minimum: int, maximum: int, value: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setValue(value)
    return box


@dataclass(frozen=True)
class _AnalysisRequest:
    mode: str
    telemetry_path: Path
    secondary_path: Path
    analysis_root: Path | None
    photometry_start_time: str
    injection_sec: int
    photo_pre_min: int
    photo_post_min: int
    photo_bin_min: int
    photo_gap_min: float
    generate_photometry_report: bool
    behaviour_to_plot: str
    video_time: str
    bin_size_sec: int
    atm_bin_size_sec: int
    export_atm_summary: bool


class _AnalysisWorker(QObject):
    log_message = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str, str)
    finished = Signal()

    def __init__(self, request: _AnalysisRequest) -> None:
        super().__init__()
        self.request = request

    @Slot()
    def run(self) -> None:
        try:
            request = self.request
            if request.mode == "photometry":
                self.log_message.emit("Loading telemetry and photometry...")
                photometry_df, telemetry_df = load_photometry_data(
                    request.secondary_path, request.telemetry_path
                )
                self.log_message.emit("Running photometry analysis...")
                result = run_photometry_pipeline(
                    telemetry_df=telemetry_df,
                    photometry_df=photometry_df,
                    photometry_start_time=request.photometry_start_time,
                    injection_sec=request.injection_sec,
                    pre_min=request.photo_pre_min,
                    post_min=request.photo_post_min,
                    bin_min=request.photo_bin_min,
                    telemetry_path=request.telemetry_path,
                    log_callback=self.log_message.emit,
                    analysis_root=request.analysis_root,
                    gap_min=request.photo_gap_min,
                    generate_report=request.generate_photometry_report,
                )
            elif request.mode == "behaviour":
                self.log_message.emit("Loading telemetry and behaviour data...")
                telemetry_df, behaviour_df = load_pressure_data(
                    request.telemetry_path, request.secondary_path
                )
                self.log_message.emit("Running behaviour analysis...")
                result = run_pressure_pipeline(
                    telemetry_df=telemetry_df,
                    event_df=behaviour_df,
                    behaviour_to_plot=request.behaviour_to_plot,
                    video_time=request.video_time,
                    bin_size_sec=request.bin_size_sec,
                    output_path=request.telemetry_path,
                    atm_bin_size_sec=request.atm_bin_size_sec,
                    export_atm_summary=request.export_atm_summary,
                    log_callback=self.log_message.emit,
                    analysis_root=request.analysis_root,
                    event_path=request.secondary_path,
                )
            else:
                raise ValueError("Unknown file type. Must be Behaviour or Photometry.")
        except Exception as exc:
            self.failed.emit(str(exc), traceback.format_exc())
        else:
            self.succeeded.emit(result)
        finally:
            self.finished.emit()


def _title_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("font-weight: bold; font-size: 14pt;")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class AnalysisWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setStyleSheet("""
            QWidget { background-color: #2b2b2b; color: white; font-size: 10pt; }
            QLineEdit[readOnly="true"] { background: #1e1e1e; }
        """)

        self._analysis_thread: QThread | None = None
        self._analysis_worker: _AnalysisWorker | None = None
        self._report_dialog = None
        self._current_photometry_path: Path | None = None
        self._photometry_cache_dirty = False
        self._loading_photometry_settings = False

        self.main_layout = QVBoxLayout()
        self.setLayout(self.main_layout)

        # Input Files title row with discreet settings menu tucked on the right
        self._settings_menu = QMenu(self)
        self._settings_menu.addAction("Reset Saved Settings", self.clear_settings)
        menu_btn = QPushButton("···")
        menu_btn.setFixedSize(20, 14)
        menu_btn.setStyleSheet(
            "color: #999; font-size: 9pt; border: none; background: transparent;"
        )
        menu_btn.setMenu(self._settings_menu)
        input_header = QHBoxLayout()
        input_header.setContentsMargins(20, 15, 4, 5)
        input_header.addWidget(menu_btn)
        input_header.addWidget(_title_label("Input Files"))
        self.main_layout.addLayout(input_header)
        self.telemetry_path = self.create_file_selector("Telemetry Data File")
        self.secondary_path = self.create_file_selector("Behaviour or Photometry File")

        self.stack = QStackedWidget()
        self.behaviour_panel = self.build_behaviour_panel()
        self.photometry_panel = self.build_photometry_panel()
        self.stack.addWidget(self.behaviour_panel)  # index 0
        self.stack.addWidget(self.photometry_panel)  # index 1
        self.main_layout.addWidget(self.stack)
        self.stack.setVisible(False)
        self.file_mode = "unknown"
        self._connect_photometry_settings_signals()

        self.run_button = QPushButton("Run Analysis")
        self.run_button.clicked.connect(self.run_analysis)
        self.main_layout.addWidget(self.run_button)
        self.run_button.setEnabled(False)

        self.add_global_section_title("Log")
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet("background-color: #1e1e1e; color: white;")
        self.main_layout.addWidget(self.log_box)

        self.telemetry_path.textChanged.connect(self._refresh_run_enabled)
        self.secondary_path.textChanged.connect(self.on_secondary_file_changed)

        self.restore_settings()

    # UI builders

    def add_global_section_title(self, text):
        """Adds a title into the main layout (global section)."""
        layout = QHBoxLayout()
        layout.setContentsMargins(20, 15, 0, 5)
        layout.addWidget(_title_label(text))
        self.main_layout.addLayout(layout)

    def create_file_selector(self, label):
        layout = QHBoxLayout()
        layout.setContentsMargins(20, 0, 0, 0)
        lbl = QLabel(label)
        lbl.setFixedWidth(220)
        entry = QLineEdit()
        entry.setReadOnly(True)
        entry.setProperty("readOnly", True)
        btn = QPushButton("Browse")
        btn.setFixedWidth(80)
        entry.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        btn.clicked.connect(lambda: self.select_file(entry))
        layout.addWidget(lbl)
        layout.addWidget(entry)
        layout.addWidget(btn)
        self.main_layout.addLayout(layout)
        return entry

    def create_spin_box(self, default):
        box = _spin_box(1, 10**9, default)
        box.setFixedWidth(100)
        return box

    def build_behaviour_panel(self):
        panel = QWidget()
        grid = QGridLayout(panel)
        grid.setHorizontalSpacing(15)
        grid.setVerticalSpacing(10)
        grid.setContentsMargins(10, 5, 10, 5)

        # Centered title: row 0, col 0, span across 2 columns
        grid.addWidget(_title_label("Behaviour Mode"), 0, 0, 1, 2)

        # Absolute timestamp corresponding to video elapsed time zero
        video_lbl = QLabel("Video Start Date/Time")
        self.video_time = self.make_datetime_edit()
        grid.addWidget(video_lbl, 1, 0)
        grid.addWidget(self.video_time, 1, 1)

        # Behaviour input
        beh_lbl = QLabel("Behaviour to Plot")
        self.behaviour_input = QLineEdit("Time spent sleeping")
        grid.addWidget(beh_lbl, 2, 0)
        grid.addWidget(self.behaviour_input, 2, 1)

        # Respiratory bin size
        bin_lbl = QLabel("Respiratory Bin Size (s)")
        self.bin_size = self.create_spin_box(10)
        grid.addWidget(bin_lbl, 3, 0)
        grid.addWidget(self.bin_size, 3, 1)

        # Atm. pressure summary export toggle (appears before its bin size)
        self.export_atm_summary = QCheckBox(
            "Export Atmospheric Pressure Session Summary"
        )
        self.export_atm_summary.setChecked(True)
        grid.addWidget(self.export_atm_summary, 4, 0, 1, 2)

        # Atm. pressure bin size (hidden when checkbox is unchecked)
        self.atm_bin_lbl = QLabel("Atm. Pressure Bin Size (s)")
        self.atm_bin_size = self.create_spin_box(300)
        grid.addWidget(self.atm_bin_lbl, 5, 0)
        grid.addWidget(self.atm_bin_size, 5, 1)

        self.export_atm_summary.toggled.connect(self._toggle_atm_bin_visibility)

        return panel

    def build_photometry_panel(self):
        panel = QWidget()
        grid = QGridLayout(panel)
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(12)
        grid.setContentsMargins(10, 5, 10, 5)

        # Centered title spanning all 4 columns
        grid.addWidget(_title_label("Photometry Mode"), 0, 0, 1, 4)

        # Photometry start time (keep as datetime)
        start_lbl = QLabel("Photometry Start Time")
        self.photometry_start_time = self.make_datetime_edit()
        grid.addWidget(start_lbl, 1, 0)
        grid.addWidget(self.photometry_start_time, 1, 1, 1, 3)

        # Injection + Pre/Post + Bin (line edits instead of spinboxes)
        grid.addWidget(QLabel("Injection Time (s from start)"), 2, 0)
        self.injection_sec = _spin_box(0, 99999, 0)
        grid.addWidget(self.injection_sec, 2, 1)

        grid.addWidget(QLabel("Pre (min)"), 2, 2)
        self.photo_pre_min = _spin_box(1, 1000, 30)
        grid.addWidget(self.photo_pre_min, 2, 3)

        grid.addWidget(QLabel("Post (min)"), 3, 0)
        self.photo_post_min = _spin_box(1, 10000, 360)
        grid.addWidget(self.photo_post_min, 3, 1)

        grid.addWidget(QLabel("Bin (min)"), 3, 2)
        self.photo_bin_min = _spin_box(1, 1000, 30)  # bins shouldn't be 0
        grid.addWidget(self.photo_bin_min, 3, 3)

        grid.addWidget(QLabel("Injection gap (min)"), 4, 0)
        self.photo_gap_min = QDoubleSpinBox()
        self.photo_gap_min.setRange(0.0, 30.0)
        self.photo_gap_min.setDecimals(1)
        self.photo_gap_min.setSingleStep(0.5)
        self.photo_gap_min.setValue(2.5)
        grid.addWidget(self.photo_gap_min, 4, 1)

        self.generate_photometry_report = QCheckBox(
            "Fever analysis (optional): report graphs + summary"
        )
        self.generate_photometry_report.setChecked(True)
        grid.addWidget(self.generate_photometry_report, 4, 2, 1, 2)

        self.photometry_preset = QPushButton(
            "Apply fever defaults: 120 pre / 360 post / 30 bin / 2.5 gap"
        )
        self.photometry_preset.clicked.connect(self._apply_photometry_preset)
        grid.addWidget(self.photometry_preset, 5, 0, 1, 4)

        return panel

    def _apply_photometry_preset(self) -> None:
        """Set the student-facing defaults used by the Vgat report."""
        self.photo_pre_min.setValue(120)
        self.photo_post_min.setValue(360)
        self.photo_bin_min.setValue(30)
        self.photo_gap_min.setValue(2.5)

    # Helpers

    def _toggle_atm_bin_visibility(self, checked: bool):
        self.atm_bin_lbl.setVisible(checked)
        self.atm_bin_size.setVisible(checked)

    def clear_settings(self):
        if self._current_photometry_path is not None:
            try:
                clear_photometry_file_settings(self._current_photometry_path)
            except Exception as exc:
                self.log(f"Could not clear saved timing for this file: {exc}")
            self._photometry_cache_dirty = False
        _settings().clear()
        self.log("Saved settings cleared (including timing for this file).")

    def _connect_photometry_settings_signals(self) -> None:
        self.photometry_start_time.dateTimeChanged.connect(
            self._mark_photometry_settings_dirty
        )
        for widget in (
            self.injection_sec,
            self.photo_pre_min,
            self.photo_post_min,
            self.photo_bin_min,
            self.photo_gap_min,
        ):
            widget.valueChanged.connect(self._mark_photometry_settings_dirty)
        self.generate_photometry_report.toggled.connect(
            self._mark_photometry_settings_dirty
        )

    def _mark_photometry_settings_dirty(self, *_args: object) -> None:
        if not self._loading_photometry_settings and self._current_photometry_path:
            self._photometry_cache_dirty = True

    def save_settings(self):
        s = _settings()
        for key, attribute, _default in PERSISTED_WIDGETS:
            widget = getattr(self, attribute)
            if isinstance(widget, QLineEdit):
                s.setValue(key, widget.text())
            elif isinstance(widget, QCheckBox):
                s.setValue(key, widget.isChecked())
            else:
                s.setValue(key, widget.value())
        self._save_current_photometry_settings()

    def restore_settings(self):
        s = _settings()
        for key, attribute, default in PERSISTED_WIDGETS:
            widget = getattr(self, attribute)
            value = s.value(key, default, type=type(default))
            if isinstance(widget, QLineEdit):
                widget.setText(cast(str, value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(cast(bool, value))
            else:
                widget.setValue(cast(int, value))

    def closeEvent(self, event):
        if self._analysis_thread is not None and self._analysis_thread.isRunning():
            event.ignore()
            self.log("Analysis is still running; wait for it to finish before closing.")
            return
        self.save_settings()
        super().closeEvent(event)

    def make_datetime_edit(self):
        dt = QDateTimeEdit()
        dt.setDisplayFormat(QT_DATETIME_FORMAT)
        dt.setDateTime(QDateTime.currentDateTime())
        dt.setCalendarPopup(True)
        return dt

    def select_file(self, target_entry):
        s = _settings()
        last_dir = cast(str, s.value("last_directory", "", type=str))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select File",
            dir=last_dir,
            filter="CSV and ASCII Files (*.csv *.ascii *.txt);;All Files (*)",
        )
        if path:
            s.setValue("last_directory", str(Path(path).parent))
            target_entry.setText(path)
        # QLineEdit.textChanged invokes the secondary-file handler. On cancel,
        # preserve the last valid selection and avoid a false warning.

    def _refresh_run_enabled(self) -> None:
        telemetry_text = self.telemetry_path.text().strip()
        secondary_text = self.secondary_path.text().strip()
        telemetry_exists = bool(telemetry_text) and Path(telemetry_text).is_file()
        secondary_exists = bool(secondary_text) and Path(secondary_text).is_file()
        self.run_button.setEnabled(
            telemetry_exists
            and secondary_exists
            and self.file_mode in {"behaviour", "photometry"}
        )

    def on_secondary_file_changed(self):
        self._save_current_photometry_settings()
        path_text = self.secondary_path.text().strip()
        path = Path(path_text)
        if not path_text or not path.is_file():
            self.stack.setVisible(False)
            self.file_mode = "unknown"
            self._refresh_run_enabled()
            return

        ftype = detect_data_type(path)
        mapping = {
            "behaviour": self.behaviour_panel,
            "photometry": self.photometry_panel,
        }
        panel = mapping.get(ftype)
        if panel:
            self.stack.setCurrentWidget(panel)
        self.stack.setVisible(bool(panel))
        self.file_mode = ftype if panel else "unknown"
        if self.file_mode == "photometry":
            self._current_photometry_path = path
            self._apply_photometry_file_settings(path)
        else:
            self._current_photometry_path = None
        self._refresh_run_enabled()
        if not panel:
            QMessageBox.warning(
                self,
                "Unrecognized File",
                "Could not detect file type.\n"
                "Please choose a valid Behaviour or Photometry file.",
            )

    def _apply_photometry_file_settings(self, path: Path) -> None:
        """Load per-file timing, or clear stale timing for a new file."""
        saved = load_photometry_file_settings(path)
        self._loading_photometry_settings = True
        try:
            if saved is not None:
                when = QDateTime.fromString(
                    str(saved["photometry_start_time"]), QT_DATETIME_FORMAT
                )
                if when.isValid():
                    self.photometry_start_time.setDateTime(when)
                    self.injection_sec.setValue(int(saved["injection_sec"]))
                    self.photo_pre_min.setValue(int(saved["pre_min"]))
                    self.photo_post_min.setValue(int(saved["post_min"]))
                    self.photo_bin_min.setValue(int(saved["bin_min"]))
                    self.photo_gap_min.setValue(float(saved["gap_min"]))
                    self.generate_photometry_report.setChecked(
                        bool(saved["generate_report"])
                    )
                    self.log(f"Loaded saved photometry settings for {path.name}.")
                    return
            self.injection_sec.setValue(0)
            match = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
            if match:
                date = QDate.fromString(match.group(1), "yyyy-MM-dd")
                if date.isValid():
                    current = self.photometry_start_time.dateTime()
                    self.photometry_start_time.setDateTime(
                        QDateTime(date, current.time())
                    )
            self.log(
                "No valid saved timing for this file: set Photometry Start Time "
                "and Injection Time; they will be saved for this file."
            )
        finally:
            self._loading_photometry_settings = False
            self._photometry_cache_dirty = False

    def _save_current_photometry_settings(self) -> None:
        path = self._current_photometry_path
        if path is None or not path.is_file() or not self._photometry_cache_dirty:
            return
        try:
            save_photometry_file_settings(
                path,
                {
                    "photometry_start_time": (
                        self.photometry_start_time.dateTime().toString(
                            QT_DATETIME_FORMAT
                        )
                    ),
                    "injection_sec": self.injection_sec.value(),
                    "pre_min": self.photo_pre_min.value(),
                    "post_min": self.photo_post_min.value(),
                    "bin_min": self.photo_bin_min.value(),
                    "gap_min": self.photo_gap_min.value(),
                    "generate_report": self.generate_photometry_report.isChecked(),
                },
            )
            self._photometry_cache_dirty = False
        except Exception as exc:
            self.log(f"Could not save timing for this file: {exc}")

    def log(self, msg):
        ts = datetime.now().strftime("[%H:%M:%S]")
        self.log_box.appendPlainText(f"{ts} {msg}")

    # Analysis

    def _choose_analysis_root(
        self, telemetry_path: Path, suffix: str
    ) -> tuple[Path | None, bool]:
        def choose_folder() -> str:
            return QFileDialog.getExistingDirectory(
                self,
                "Choose a shorter parent folder for analysis results",
                str(Path.home()),
            )

        def warn_too_long(location: AnalysisOutputLocation) -> None:
            QMessageBox.warning(
                self,
                "Output folder path is still too long",
                "The selected parent folder would still produce an output path "
                "that exceeds the safe Windows path length. Choose a shorter folder "
                "or cancel the analysis.\n\n"
                f"Proposed analysis folder:\n{location.folder}",
            )

        return choose_analysis_root_if_needed(
            telemetry_path, suffix, choose_folder, warn_too_long
        )

    def run_analysis(self) -> None:
        if self._analysis_thread is not None:
            return

        self.save_settings()
        self.run_button.setEnabled(False)
        try:
            telemetry_path = Path(self.telemetry_path.text())
            if not telemetry_path.is_file():
                raise FileNotFoundError("Telemetry file does not exist.")

            secondary_path = Path(self.secondary_path.text())
            if not secondary_path.is_file():
                raise FileNotFoundError("Second file does not exist.")

            suffix_by_mode = {
                "photometry": "PhotometryAnalysis",
                "behaviour": "PressureAnalysis",
            }
            suffix = suffix_by_mode.get(self.file_mode)
            if suffix is None:
                raise ValueError("Unknown file type. Must be Behaviour or Photometry.")
            analysis_root, cancelled = self._choose_analysis_root(
                telemetry_path, suffix
            )
            if cancelled:
                self.log("Analysis cancelled before processing.")
                self._refresh_run_enabled()
                self.log("=" * 40)
                return

            request = _AnalysisRequest(
                mode=self.file_mode,
                telemetry_path=telemetry_path,
                secondary_path=secondary_path,
                analysis_root=analysis_root,
                photometry_start_time=(
                    self.photometry_start_time.dateTime().toString(QT_DATETIME_FORMAT)
                ),
                injection_sec=self.injection_sec.value(),
                photo_pre_min=self.photo_pre_min.value(),
                photo_post_min=self.photo_post_min.value(),
                photo_bin_min=self.photo_bin_min.value(),
                photo_gap_min=self.photo_gap_min.value(),
                generate_photometry_report=self.generate_photometry_report.isChecked(),
                behaviour_to_plot=self.behaviour_input.text(),
                video_time=self.video_time.dateTime().toString(QT_DATETIME_FORMAT),
                bin_size_sec=self.bin_size.value(),
                atm_bin_size_sec=self.atm_bin_size.value(),
                export_atm_summary=self.export_atm_summary.isChecked(),
            )
        except Exception as exc:
            self._handle_analysis_failure(str(exc), traceback.format_exc())
            self._refresh_run_enabled()
            self.log("=" * 40)
            return

        thread = QThread(self)
        worker = _AnalysisWorker(request)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.log_message.connect(self.log)
        worker.succeeded.connect(self._handle_analysis_success)
        worker.failed.connect(self._handle_analysis_failure)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._analysis_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._analysis_thread = thread
        self._analysis_worker = worker
        thread.start()

    @Slot(object)
    def _handle_analysis_success(self, result: object) -> None:
        if result is None:
            self.log("Analysis finished without results.")
            return
        self.log("Analysis complete.")
        if isinstance(result, dict) and result.get("report_error"):
            self.log(f"Fever analysis failed: {result['report_error']}")
        if isinstance(result, dict) and result.get("report") is not None:
            from src.gui.photometry_report_dialog import PhotometryReportDialog

            dialog = PhotometryReportDialog(result, self)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            dialog.show()
            self._report_dialog = dialog

    @Slot(str, str)
    def _handle_analysis_failure(self, message: str, details: str) -> None:
        self.log(f"Error: {message}")
        self.log(details)
        QMessageBox.critical(self, "Error", message)

    @Slot()
    def _analysis_thread_finished(self) -> None:
        self._analysis_worker = None
        self._analysis_thread = None
        self._refresh_run_enabled()
        self.log("=" * 40)
