"""In-app viewer for the generated photometry report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.photometry.photometry_report import long_summary


class PhotometryReportDialog(QDialog):
    """Summary table plus static figures, with links to the exported bundle."""

    def __init__(self, result: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Fever analysis report")
        self.resize(1000, 760)
        self.report_result = result
        report = result.get("report")
        paths = result.get("report_paths") or {}
        if report is None:
            message = QLabel("No photometry report was generated.")
            layout = QVBoxLayout(self)
            layout.addWidget(message)
            return

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._summary_tab(report), "Summary")
        self.tabs.addTab(self._figures_tab(paths), "Figures")
        self.tabs.addTab(self._table_tab(report.bins[30]), "30-min bins")
        self.tabs.addTab(self._table_tab(report.peaks), "Peaks")

        buttons = QHBoxLayout()
        open_folder = QPushButton("Open report folder")
        open_folder.clicked.connect(lambda: self._open_path(paths.get("folder")))
        open_html = QPushButton("Open report.html")
        open_html.clicked.connect(lambda: self._open_path(paths.get("html")))
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        buttons.addWidget(open_folder)
        buttons.addWidget(open_html)
        buttons.addStretch(1)
        buttons.addWidget(close)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(buttons)

    def _summary_tab(self, report) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        if report.summary.get("reference_drift_flag"):
            warning = QLabel(
                "QC flag: late dF/F slope opposes the 405 reference slope. "
                "Inspect the 405 channel before interpreting this as signal."
            )
            warning.setWordWrap(True)
            warning.setStyleSheet(
                "background:#7f1d1d; color:white; padding:8px; border-radius:6px;"
            )
            layout.addWidget(warning)
        table = QTableWidget()
        frame = long_summary(report)
        table.setRowCount(len(frame))
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["metric", "value"])
        for row, record in enumerate(frame.itertuples(index=False)):
            table.setItem(row, 0, QTableWidgetItem(str(record.metric)))
            table.setItem(row, 1, QTableWidgetItem(str(record.value)))
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(table)
        return widget

    def _figures_tab(self, paths: dict[str, Path]) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        figures = [
            ("trace", "Trace view"),
            ("binned", "Binned view (30 min)"),
            ("early", "Early window (0–2 h)"),
            ("peaks", "Peak detection (5σ)"),
            ("lag", "Lag curves"),
        ]
        available = [(key, label) for key, label in figures if key in paths]
        if not available:
            layout.addWidget(QLabel("No figures were saved."))
            return widget
        inner = QTabWidget()
        for key, label in available:
            label_widget = QLabel()
            pixmap = QPixmap(str(paths[key]))
            if not pixmap.isNull():
                label_widget.setPixmap(
                    pixmap.scaledToWidth(
                        920, Qt.TransformationMode.SmoothTransformation
                    )
                )
            label_widget.setAlignment(Qt.AlignmentFlag.AlignTop)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(label_widget)
            inner.addTab(scroll, label)
        layout.addWidget(inner)
        return widget

    def _table_tab(self, frame) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        table = QTableWidget()
        table.setRowCount(len(frame))
        table.setColumnCount(len(frame.columns))
        table.setHorizontalHeaderLabels([str(column) for column in frame.columns])
        for row in range(len(frame)):
            for column, name in enumerate(frame.columns):
                value = frame.iloc[row][name]
                table.setItem(row, column, QTableWidgetItem(f"{value}"))
        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(table)
        return widget

    def _open_path(self, path: Path | None) -> None:
        if path is None:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
