"""Review saved detections directly from the desktop."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import feedback
from .desktop import Jobs, event_row


class ReviewDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Ollie — Review detections")
        self.resize(650, 420)
        self.jobs = Jobs()
        self.events = []
        layout = QVBoxLayout(self)
        self.note = QLabel(
            "Review detections from the last 24 hours. No model changes are made."
        )
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Time", "Sound", "Source", "Score", "Review"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemSelectionChanged.connect(self.controls)
        layout.addWidget(self.table)
        row = QHBoxLayout()
        self.buttons = []
        for verdict in feedback.VERDICTS:
            button = QPushButton(verdict.capitalize())
            button.clicked.connect(lambda checked=False, v=verdict: self.mark(v))
            row.addWidget(button)
            self.buttons.append(button)
        self.refresh = QPushButton("Refresh")
        self.refresh.clicked.connect(self.load)
        row.addWidget(self.refresh)
        layout.addLayout(row)
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.collect)
        self.timer.start()
        self.load()

    def controls(self):
        idle = self.jobs.future is None
        self.refresh.setEnabled(idle)
        for button in self.buttons:
            button.setEnabled(idle and 0 <= self.table.currentRow() < len(self.events))

    def load(self):
        self.submit(feedback.reviewed)

    def mark(self, verdict):
        row = self.table.currentRow()
        if not 0 <= row < len(self.events):
            return
        event_id = self.events[row]["id"]

        def task():
            feedback.mark(event_id, verdict)
            return feedback.reviewed()

        self.submit(task)

    def submit(self, task):
        if self.jobs.submit("review", task):
            self.note.setText("Working…")
        self.controls()

    def collect(self):
        result = self.jobs.take()
        if result is None:
            return
        _, events, error = result
        self.events = events if error is None else []
        self.table.setRowCount(len(self.events))
        for row, event in enumerate(self.events):
            for col, value in enumerate((*event_row(event), event["verdict"] or "Unreviewed")):
                self.table.setItem(row, col, QTableWidgetItem(value))
        self.table.clearSelection()
        self.note.setText(
            error or f"{len(self.events)} recent detections. Select one to review."
        )
        self.controls()

    def done(self, result):
        if self.jobs.future is not None:
            return
        self.timer.stop()
        self.jobs.close()
        super().done(result)
