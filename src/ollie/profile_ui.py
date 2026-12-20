"""Local personal and classic profile library."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from . import profile_library, profiles
from .desktop import Jobs


class ProfileDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Ollie — Sound profiles")
        self.resize(450, 420)
        self.jobs = Jobs()
        layout = QVBoxLayout(self)
        self.kind = QComboBox()
        self.kind.addItem("Personal AI sounds", True)
        self.kind.addItem("Classic sounds", False)
        self.items = QListWidget()
        self.rename_button = QPushButton("Rename selected")
        self.delete_button = QPushButton("Delete selected")
        self.refresh_button = QPushButton("Refresh")
        self.note = QLabel("Restart listener after changes.")
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        for widget in (
            self.kind,
            self.items,
            self.rename_button,
            self.delete_button,
            self.refresh_button,
            self.note,
        ):
            layout.addWidget(widget)
        self.kind.currentIndexChanged.connect(self.load)
        self.items.currentItemChanged.connect(self.controls)
        self.rename_button.clicked.connect(self.rename)
        self.delete_button.clicked.connect(self.delete)
        self.refresh_button.clicked.connect(self.load)
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.collect)
        self.timer.start()
        self.load()

    def controls(self):
        idle = self.jobs.future is None
        self.kind.setEnabled(idle)
        self.refresh_button.setEnabled(idle)
        selected = idle and self.items.currentItem() is not None
        self.rename_button.setEnabled(selected)
        self.delete_button.setEnabled(selected)

    def submit(self, operation, kind):
        def task():
            operation()
            return profile_library.names(kind)

        if self.jobs.submit("library", task):
            self.note.setText("Working…")
        self.controls()

    def load(self):
        self.submit(lambda: None, self.kind.currentData())

    def rename(self):
        item = self.items.currentItem()
        if item is None:
            return
        old, kind = item.text(), self.kind.currentData()
        new, ok = QInputDialog.getText(self, "Rename sound", "New name", text=old)
        if ok:
            self.submit(lambda: profile_library.rename(old, new, kind), kind)

    def delete(self):
        item = self.items.currentItem()
        if item is None:
            return
        name, kind = item.text(), self.kind.currentData()
        if QMessageBox.question(self, "Delete profile", f"Delete the profile {name}?") == (
            QMessageBox.StandardButton.Yes
        ):
            self.submit(lambda: profiles.forget(name, personal=kind), kind)

    def collect(self):
        result = self.jobs.take()
        if result is None:
            return
        _, names, error = result
        self.items.clear()
        if error is not None:
            self.note.setText(error)
        else:
            self.items.addItems(names)
            self.note.setText("Restart listener after changes.")
        self.controls()

    def done(self, result):
        if self.jobs.future is not None:
            return
        self.timer.stop()
        self.jobs.close()
        super().done(result)
