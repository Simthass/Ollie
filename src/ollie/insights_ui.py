"""Read-only filtered event summary in the desktop window."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import history, insights
from .desktop import Jobs


class InsightsDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Ollie — Sound history")
        self.resize(560, 440)
        self.jobs = Jobs()
        layout = QVBoxLayout(self)
        form = QHBoxLayout()
        self.hours = QComboBox()
        for text, hours in (("Last 24 hours", 24), ("Last 7 days", 168), ("Last 30 days", 720)):
            self.hours.addItem(text, hours)
        self.source = QComboBox()
        self.source.addItem("All sources", None)
        for value in history.SOURCES:
            self.source.addItem(value, value)
        self.sound = QLineEdit(placeholderText="Exact sound (optional)")
        self.refresh = QPushButton("Apply")
        self.refresh.clicked.connect(self.load)
        for widget in (self.hours, self.source, self.sound, self.refresh):
            form.addWidget(widget)
        layout.addLayout(form)
        self.note = QLabel("")
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Sound", "Source", "Detections"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        layout.addWidget(self.table)
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.collect)
        self.timer.start()
        self.load()

    def load(self):
        hours, source, sound = (
            self.hours.currentData(),
            self.source.currentData(),
            self.sound.text(),
        )
        if self.jobs.submit(
            "report", lambda: insights.summarize(insights.query(hours, source, sound or None))
        ):
            self.refresh.setEnabled(False)
            self.note.setText("Loading saved events…")

    def collect(self):
        result = self.jobs.take()
        if result is None:
            return
        _, report, error = result
        self.refresh.setEnabled(True)
        if error is not None:
            self.note.setText(error)
            self.table.setRowCount(0)
            return
        self.note.setText(
            f"{report['total']} saved detections. Counts are not ground-truth accuracy."
        )
        self.table.setRowCount(len(report["sounds"]))
        for row, entry in enumerate(report["sounds"]):
            for col, value in enumerate((entry["sound"], entry["source"], entry["count"])):
                self.table.setItem(row, col, QTableWidgetItem(str(value)))

    def done(self, result):
        if self.jobs.future is not None:
            self.note.setText("Wait for the current query to finish.")
            return
        self.timer.stop()
        self.jobs.close()
        super().done(result)
