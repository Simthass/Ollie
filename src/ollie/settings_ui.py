"""Desktop editor for AI sound rules and persistent microphone selection."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
)

from . import rules, settings
from .desktop import Jobs


class SettingsDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Ollie — Settings")
        self.resize(520, 600)
        self.jobs = Jobs()
        self.labels = []
        self.saved = {}
        self.inputs = []
        self.rules_ready = False
        self.input_ready = False
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Microphone"))
        row = QHBoxLayout()
        self.device = QComboBox()
        self.device_refresh = QPushButton("Refresh")
        self.device_save = QPushButton("Save input")
        row.addWidget(self.device, 1)
        row.addWidget(self.device_refresh)
        row.addWidget(self.device_save)
        layout.addLayout(row)
        self.device_note = QLabel("")
        self.device_note.setWordWrap(True)
        layout.addWidget(self.device_note)
        layout.addWidget(QLabel("Watched AI sounds"))
        self.search = QLineEdit(placeholderText="Search sound labels")
        self.search.textChanged.connect(self.filter)
        layout.addWidget(self.search)
        self.sounds = QListWidget()
        self.sounds.currentTextChanged.connect(self.select)
        layout.addWidget(self.sounds, 1)
        form = QFormLayout()
        self.threshold = QDoubleSpinBox(minimum=0.0001, maximum=1, decimals=4, singleStep=0.05)
        self.cooldown = QDoubleSpinBox(minimum=0, maximum=86400, decimals=2)
        self.mode = QComboBox()
        self.mode.addItems(rules.MODES)
        self.notify = QCheckBox("Desktop alert")
        form.addRow("Score threshold", self.threshold)
        form.addRow("Cooldown (seconds)", self.cooldown)
        form.addRow("Filter", self.mode)
        form.addRow("", self.notify)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.save = QPushButton("Save watched sound")
        self.remove = QPushButton("Remove from watch list")
        self.reload = QPushButton("Reload rules")
        for button in (self.save, self.remove, self.reload):
            row.addWidget(button)
        layout.addLayout(row)
        self.note = QLabel("Restart the listener after changing input or rules.")
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.device_refresh.clicked.connect(self.load_inputs)
        self.device_save.clicked.connect(self.save_input)
        self.reload.clicked.connect(self.load_rules)
        self.save.clicked.connect(lambda: self.edit(False))
        self.remove.clicked.connect(lambda: self.edit(True))
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.collect)
        self.timer.start()
        self.first = True
        self.load_rules()

    def submit(self, kind, fn):
        if self.jobs.submit(kind, fn):
            self.note.setText("Working…")
        self.controls()

    def load_rules(self):
        self.submit("rules", settings.rule_list)

    def load_inputs(self):
        self.submit("input", settings.input_list)

    def save_input(self):
        identity = self.device.currentData()
        self.submit("input", lambda: settings.choose_input(identity))

    def edit(self, remove):
        name = self.selected()
        if not name:
            return
        rule = (
            None
            if remove
            else rules.Rule(
                threshold=self.threshold.value(),
                cooldown=self.cooldown.value(),
                desktop=self.notify.isChecked(),
                mode=self.mode.currentText(),
            )
        )
        self.submit("rules", lambda: settings.edit_rule(name, rule))

    def selected(self):
        item = self.sounds.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def filter(self):
        from PySide6.QtWidgets import QListWidgetItem

        old = self.selected()
        self.sounds.clear()
        query = self.search.text().casefold().split()
        for name in self.labels:
            if all(word in name.casefold() for word in query):
                item = QListWidgetItem(("✓ " if name in self.saved else "") + name)
                item.setData(Qt.ItemDataRole.UserRole, name)
                self.sounds.addItem(item)
                if name == old:
                    self.sounds.setCurrentItem(item)
        if self.sounds.currentItem() is None and self.sounds.count():
            self.sounds.setCurrentRow(0)
        self.controls()

    def select(self):
        name = self.selected()
        rule = self.saved.get(name, rules.Rule())
        self.threshold.setValue(rule.threshold)
        self.cooldown.setValue(rule.cooldown)
        self.mode.setCurrentText(rule.mode)
        self.notify.setChecked(rule.desktop)
        self.controls()

    def controls(self):
        idle = self.jobs.future is None
        selected = self.selected()
        for widget in (self.threshold, self.cooldown, self.mode, self.notify, self.save):
            widget.setEnabled(idle and self.rules_ready and selected is not None)
        self.remove.setEnabled(idle and self.rules_ready and selected in self.saved)
        self.reload.setEnabled(idle)
        self.device_refresh.setEnabled(idle)
        self.device_save.setEnabled(idle and self.input_ready)
        self.device.setEnabled(idle and self.input_ready)

    def collect(self):
        result = self.jobs.take()
        if result is None:
            return
        kind, value, error = result
        if error is not None:
            self.note.setText(error)
            if kind == "rules":
                self.rules_ready = False
            else:
                self.input_ready = False
                self.device_note.setText(error)
        elif kind == "rules":
            self.labels, self.saved = value
            self.rules_ready = True
            self.filter()
            self.note.setText("Restart the listener to apply rule changes.")
        else:
            self.inputs, saved = value
            self.device.clear()
            self.device.addItem("System default", None)
            for item in self.inputs:
                self.device.addItem(f"{item.name} ({item.host_api})", item.identity)
            index = self.device.findData(saved)
            self.device.setCurrentIndex(max(0, index))
            self.device_note.setText(
                "Saved input unavailable. Select an input to replace it."
                if saved is not None and index < 0
                else "Restart listener to apply input changes."
            )
            self.input_ready = True
            self.note.setText("Input settings loaded.")
        self.controls()
        if self.first:
            self.first = False
            self.load_inputs()

    def done(self, result):
        if self.jobs.future is not None:
            self.note.setText("Wait for the current operation to finish.")
            return
        self.timer.stop()
        self.jobs.close()
        super().done(result)
