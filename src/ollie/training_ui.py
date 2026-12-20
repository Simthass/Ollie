"""Explicit, three-example personal sound learning from the desktop."""

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from .desktop import Jobs
from .detection import SAMPLES
from .training import Training


class TrainingDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Ollie — Teach a sound")
        self.resize(480, 350)
        self.training = Training()
        self.jobs = Jobs()
        layout = QVBoxLayout(self)
        instructions = QLabel(
            "Collect three separate examples of the same sound. Stop any listener "
            "before recording. Only embeddings are saved, never raw audio."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.name = QLineEdit(placeholderText="Sound name, e.g. Front door")
        layout.addWidget(self.name)
        self.progress = QProgressBar(maximum=SAMPLES)
        layout.addWidget(self.progress)
        self.record = QPushButton("Record a 2-second example")
        self.file = QPushButton("Choose WAV example")
        self.reset = QPushButton("Discard examples")
        self.replace = QCheckBox("Allow replacing an existing profile")
        self.save = QPushButton("Save personal sound")
        for widget in (self.record, self.file, self.reset, self.replace, self.save):
            layout.addWidget(widget)
        self.note = QLabel("Make the sound once when recording starts.")
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.record.clicked.connect(self.capture)
        self.file.clicked.connect(self.select_file)
        self.reset.clicked.connect(self.discard)
        self.save.clicked.connect(self.save_sound)
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.collect)
        self.timer.start()
        self.controls()

    def controls(self):
        idle = self.jobs.future is None
        collecting = idle and self.training.count < SAMPLES
        self.record.setEnabled(collecting)
        self.file.setEnabled(collecting)
        self.reset.setEnabled(idle)
        self.save.setEnabled(idle and self.training.count == SAMPLES)

    def submit(self, kind, fn, message):
        if self.jobs.submit(kind, fn):
            self.note.setText(message)
        self.controls()

    def capture(self):
        self.submit("sample", self.training.record, "Recording — make the sound now.")

    def select_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose example", "", "WAV audio (*.wav)")
        if path:
            self.submit("sample", lambda: self.training.from_file(Path(path)), "Analyzing WAV…")

    def discard(self):
        self.training = Training()
        self.progress.setValue(0)
        self.note.setText("Examples discarded.")
        self.controls()

    def save_sound(self):
        name, replace = self.name.text(), self.replace.isChecked()
        self.submit("save", lambda: self.training.save(name, replace=replace), "Saving…")

    def collect(self):
        result = self.jobs.take()
        if result is None:
            return
        kind, _, error = result
        if error is not None:
            self.note.setText(error)
        elif kind == "save":
            self.discard()
            self.note.setText(
                "Saved. Restart a personal or combined listener to use the sound."
            )
        else:
            self.progress.setValue(self.training.count)
            self.note.setText(f"Accepted example {self.training.count} of {SAMPLES}.")
        self.controls()

    def done(self, result):
        if self.jobs.future is not None:
            self.note.setText("Wait for the current recording or analysis to finish.")
            return
        self.timer.stop()
        self.jobs.close()
        super().done(result)
