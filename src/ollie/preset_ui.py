"""Named AI watch presets in a small desktop dialog."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from . import presets
from .desktop import Jobs


class PresetDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Ollie — Listening presets")
        self.resize(420, 360)
        self.jobs = Jobs()
        layout = QVBoxLayout(self)
        self.items = QListWidget()
        self.save_button = QPushButton("Save current watch rules")
        self.use_button = QPushButton("Apply selected preset")
        self.remove_button = QPushButton("Delete selected preset")
        self.note = QLabel("Presets change watch rules only. Restart listener after applying.")
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        for widget in (
            self.items,
            self.save_button,
            self.use_button,
            self.remove_button,
            self.note,
        ):
            layout.addWidget(widget)
        self.items.currentItemChanged.connect(self.controls)
        self.save_button.clicked.connect(self.save)
        self.use_button.clicked.connect(self.use)
        self.remove_button.clicked.connect(self.remove)
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.collect)
        self.timer.start()
        self.submit(lambda: None)

    def controls(self):
        idle = self.jobs.future is None
        self.save_button.setEnabled(idle)
        select = idle and self.items.currentItem() is not None
        self.use_button.setEnabled(select)
        self.remove_button.setEnabled(select)

    def submit(self, action):
        def operation():
            action()
            return presets.names()

        if self.jobs.submit("preset", operation):
            self.note.setText("Working…")
        self.controls()

    def save(self):
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name")
        if ok:
            self.submit(lambda: presets.save(name))

    def use(self):
        item = self.items.currentItem()
        if item is None:
            return
        name = item.text()
        if QMessageBox.question(self, "Apply preset", "Replace the active AI watch rules?") == (
            QMessageBox.StandardButton.Yes
        ):
            self.submit(lambda: presets.use(name))

    def remove(self):
        item = self.items.currentItem()
        if item is None:
            return
        name = item.text()
        if QMessageBox.question(self, "Delete preset", f"Delete preset {name}?") == (
            QMessageBox.StandardButton.Yes
        ):
            self.submit(lambda: presets.remove(name))

    def collect(self):
        result = self.jobs.take()
        if result is None:
            return
        _, names, error = result
        if error is None:
            self.items.clear()
            self.items.addItems(names)
        self.note.setText(error or "Updated. Restart listener to apply active rules.")
        self.controls()

    def done(self, result):
        if self.jobs.future is not None:
            return
        self.timer.stop()
        self.jobs.close()
        super().done(result)
