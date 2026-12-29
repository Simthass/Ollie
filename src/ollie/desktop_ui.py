"""Qt widgets, imported only when the optional desktop command is invoked."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSystemTrayIcon,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import desktop_state as state
from .desktop import Jobs, event_row
from .snooze import display

COLORS = {
    "active": "#65d9a1",
    "failed": "#ff998c",
    "unavailable": "#ffce80",
}
TITLES = {
    "active": "Service running",
    "inactive": "Service stopped",
    "missing": "Service not installed",
    "failed": "Service failed",
    "unavailable": "Service unavailable",
    "activating": "Service starting",
    "deactivating": "Service stopping",
    "reloading": "Service reloading",
}
STYLE = """
QMainWindow, QDialog { background: #171a1b; color: #ededeb; }
QWidget { font-size: 13px; color: #ededeb; }
QFrame#panel { background: #222627; border: 1px solid #383e40; border-radius: 12px; }
QLabel#brand { font-size: 30px; font-weight: 700; }
QLabel#status { font-size: 22px; font-weight: 600; }
QLabel#mutedText { color: #b4baba; }
QPushButton { background: #373d3f; border: 1px solid #4a5254; border-radius: 7px;
              padding: 8px 14px; }
QPushButton:hover { background: #454e50; }
QPushButton#primary { background: #a5e3be; color: #14251c; border-color: #a5e3be;
                     font-weight: 600; }
QPushButton:disabled, QPushButton#primary:disabled {
    background: #25292a; border-color: #343839; color: #858b8d;
}
QTableWidget, QTextEdit { background: #222627; alternate-background-color: #262b2c;
                           border: 1px solid #383e40; border-radius: 7px; }
QHeaderView::section { background: #303637; color: #c2c8c8; border: 0; padding: 7px; }
QTableWidget::item { padding: 5px; }
QScrollBar:vertical { background: #25292a; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #697476; min-height: 24px; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QMenu { background: #262a2b; border: 1px solid #4a5254; }
QMenu::item { padding: 7px 18px; }
QMenu::item:selected { background: #454e50; }
QMenu::item:disabled { color: #858b8d; }
"""


def icon(color: str = "#c2c8c8") -> QIcon:
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    for x, height in ((8, 9), (16, 20), (24, 32), (32, 20), (40, 9)):
        painter.drawLine(x, 24 - height // 2, x, 24 + height // 2)
    painter.end()
    return QIcon(pixmap)


def label(text: str, name: str = "") -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    widget.setObjectName(name)
    return widget


class Window(QMainWindow):
    def __init__(self, app: QApplication) -> None:
        super().__init__()
        self.app = app
        self.jobs = Jobs()
        self.current: state.Snapshot | None = None
        self.quitting = False
        self.dialog: QDialog | None = None
        self.setWindowTitle("Ollie")
        self.setWindowIcon(icon())
        self.resize(640, 630)
        self.setMinimumSize(470, 540)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)

        heading = QHBoxLayout()
        heading.addWidget(label("Ollie", "brand"))
        heading.addStretch()
        self.setup_button = QPushButton("Check setup")
        self.setup_button.clicked.connect(lambda: self.submit("diagnostics", state.check_setup))
        settings_button = QPushButton("Settings")
        settings_button.clicked.connect(self.open_settings)
        teach_button = QPushButton("Teach sound")
        teach_button.clicked.connect(self.open_training)
        heading.addWidget(teach_button)
        heading.addWidget(settings_button)
        heading.addWidget(self.setup_button)
        layout.addLayout(heading)

        panel = QFrame(objectName="panel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 16, 16, 16)
        self.status = label("Checking service…", "status")
        self.detail = label("", "mutedText")
        panel_layout.addWidget(self.status)
        panel_layout.addWidget(self.detail)
        controls = QHBoxLayout()
        self.start_button = QPushButton("Start listening", objectName="primary")
        self.stop_button = QPushButton("Stop listening")
        self.start_button.clicked.connect(lambda: self.command("start"))
        self.stop_button.clicked.connect(lambda: self.command("stop"))
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        controls.addStretch()
        panel_layout.addLayout(controls)
        layout.addWidget(panel)

        self.mute_box = QCheckBox("Mute desktop notifications")
        self.history_box = QCheckBox("Save sound event history")
        self.mute_box.clicked.connect(self.toggle_mute)
        self.history_box.clicked.connect(self.toggle_history)
        mute_row = QHBoxLayout()
        mute_row.addWidget(self.mute_box)
        self.snooze_button = QPushButton("Snooze")
        self.snooze_menu = QMenu(self)
        self.add_snooze_items(self.snooze_menu)
        self.snooze_button.setMenu(self.snooze_menu)
        mute_row.addWidget(self.snooze_button)
        layout.addLayout(mute_row)
        self.quiet_note = label("", "mutedText")
        layout.addWidget(self.quiet_note)
        self.snooze_note = label("", "mutedText")
        layout.addWidget(self.snooze_note)
        layout.addWidget(self.history_box)
        layout.addWidget(label("Muting does not stop microphone capture.", "mutedText"))

        recent_heading = QHBoxLayout()
        recent_heading.addWidget(label("Recent sound events"))
        recent_heading.addStretch()
        insights_button = QPushButton("View history")
        insights_button.clicked.connect(self.open_insights)
        review_button = QPushButton("Review")
        review_button.clicked.connect(self.open_review)
        recent_heading.addWidget(review_button)
        recent_heading.addWidget(insights_button)
        layout.addLayout(recent_heading)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Time", "Sound", "Source", "Score"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(145)
        layout.addWidget(self.table, 1)
        self.history_note = label("Checking local history…", "mutedText")
        layout.addWidget(self.history_note)
        self.message = label("", "mutedText")
        layout.addWidget(self.message)
        footer = QHBoxLayout()
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        footer.addWidget(self.refresh_button)
        profiles_button = QPushButton("Sound profiles")
        profiles_button.clicked.connect(self.open_profiles)
        footer.addWidget(profiles_button)
        presets_button = QPushButton("Presets")
        presets_button.clicked.connect(self.open_presets)
        footer.addWidget(presets_button)
        footer.addStretch()
        quit_button = QPushButton("Quit desktop")
        quit_button.clicked.connect(self.quit)
        footer.addWidget(quit_button)
        layout.addLayout(footer)

        self.tray = QSystemTrayIcon(icon(), self)
        self.menu = QMenu(self)
        self.open_action = self.menu.addAction("Open Ollie", self.open)
        self.menu.addSeparator()
        self.start_action = self.menu.addAction(
            "Start listening", lambda: self.command("start")
        )
        self.stop_action = self.menu.addAction("Stop listening", lambda: self.command("stop"))
        self.mute_action = self.menu.addAction("Mute desktop notifications")
        self.mute_action.setCheckable(True)
        self.mute_action.triggered.connect(self.toggle_mute)
        self.tray_snooze = self.menu.addMenu("Snooze notifications")
        self.add_snooze_items(self.tray_snooze)
        self.menu.addSeparator()
        self.menu.addAction("Quit desktop", self.quit)
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self.tray_clicked)
        self.tray.setToolTip("Ollie — checking service")

        self.poll = QTimer(self, interval=100)
        self.poll.timeout.connect(self.collect)
        self.poll.start()
        self.refresh_timer = QTimer(self, interval=4000)
        self.refresh_timer.timeout.connect(self.refresh)
        self.refresh_timer.start()
        self.refresh()

    def add_snooze_items(self, menu) -> None:
        for minutes in (15, 30, 60, 120):
            menu.addAction(
                f"{minutes} minutes", lambda checked=False, m=minutes: self.snooze_for(m)
            )
        menu.addAction("End snooze", lambda: self.snooze_for(None))
        menu.addAction("Quiet hours…", self.edit_quiet)

    def edit_quiet(self) -> None:
        from PySide6.QtCore import QTime
        from PySide6.QtWidgets import QFormLayout, QTimeEdit

        from . import quiet

        dialog = QDialog(self)
        dialog.setWindowTitle("Daily quiet hours")
        form = QFormLayout(dialog)
        enabled = QCheckBox("Enable daily quiet hours")
        start = QTimeEdit(QTime(22, 0))
        end = QTimeEdit(QTime(7, 0))
        start.setDisplayFormat("HH:mm")
        end.setDisplayFormat("HH:mm")
        try:
            saved = quiet.load()
            if saved:
                enabled.setChecked(True)
                start.setTime(QTime.fromString(saved.start, "HH:mm"))
                end.setTime(QTime.fromString(saved.end, "HH:mm"))
        except (OSError, ValueError):
            form.addRow(label("Settings unreadable. Save to repair or disable."))
        form.addRow(enabled)
        form.addRow("Start (local time)", start)
        form.addRow("End (local time)", end)
        save = QPushButton("Save")
        save.clicked.connect(dialog.accept)
        form.addRow(save)
        self.refresh_timer.stop()
        accepted = dialog.exec()
        self.refresh_timer.start()
        if accepted:
            begin = start.time().toString("HH:mm") if enabled.isChecked() else None
            finish = end.time().toString("HH:mm") if enabled.isChecked() else None
            self.submit("quiet hours", lambda: state.set_quiet(begin, finish))

    def snooze_for(self, minutes) -> None:
        self.submit("snooze", lambda: state.snooze_for(minutes))

    def open_review(self) -> None:
        from .feedback_ui import ReviewDialog

        ReviewDialog(self).exec()

    def open_insights(self) -> None:
        from .insights_ui import InsightsDialog

        InsightsDialog(self).exec()

    def open_presets(self) -> None:
        from .preset_ui import PresetDialog

        PresetDialog(self).exec()

    def open_profiles(self) -> None:
        from .profile_ui import ProfileDialog

        ProfileDialog(self).exec()

    def open_training(self) -> None:
        from .training_ui import TrainingDialog

        TrainingDialog(self).exec()

    def open_settings(self) -> None:
        from .settings_ui import SettingsDialog

        SettingsDialog(self).exec()

    def open(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def tray_clicked(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.open()

    def sync_tray(self) -> None:
        available = QSystemTrayIcon.isSystemTrayAvailable()
        if available and not self.tray.isVisible():
            self.tray.show()
        elif not available and self.tray.isVisible():
            self.tray.hide()
            if not self.quitting:
                self.open()

    def refresh(self) -> None:
        self.sync_tray()
        self.submit("refresh", state.snapshot)

    def command(self, action: str) -> None:
        self.submit(action, lambda: state.control(action))

    def toggle_mute(self, checked: bool) -> None:
        self.submit("notification preference", lambda: state.mute(checked))

    def toggle_history(self, checked: bool) -> None:
        self.submit("history preference", lambda: state.recording(checked))

    def submit(self, kind, operation) -> None:
        if self.quitting or not self.jobs.submit(kind, operation):
            self.update_controls()
            return
        if kind != "refresh":
            self.message.setText("Working…")
        self.update_controls()

    def update_controls(self) -> None:
        ready = self.jobs.future is None and not self.quitting
        current = self.current
        start = bool(ready and current and current.listener.can_start)
        stop = bool(ready and current and current.listener.can_stop)
        self.start_button.setEnabled(start)
        self.start_action.setEnabled(start)
        self.stop_button.setEnabled(stop)
        self.stop_action.setEnabled(stop)
        prefs = bool(ready and current and current.muted is not None)
        self.mute_box.setEnabled(prefs)
        self.mute_action.setEnabled(prefs)
        self.history_box.setEnabled(prefs)
        self.snooze_button.setEnabled(ready)
        self.tray_snooze.setEnabled(ready)
        if current and current.muted is not None:
            self.mute_box.setChecked(current.muted)
            self.mute_action.setChecked(current.muted)
            self.history_box.setChecked(bool(current.recording))
        self.refresh_button.setEnabled(ready)
        self.setup_button.setEnabled(ready)

    def collect(self) -> None:
        result = self.jobs.take()
        if result is None:
            return
        kind, value, error = result
        if error is not None:
            self.message.setText(f"{kind.capitalize()} failed: {error}")
            # Never keep presenting stale service state after a failed command.
            self.current = None
            self.status.setText("Refresh needed")
            self.detail.setText("Service and preference status could not be confirmed.")
            self.tray.setIcon(icon())
            self.tray.setToolTip("Ollie — refresh needed")
            self.table.setRowCount(0)
            self.history_note.setText("History status could not be confirmed.")
        elif kind == "diagnostics":
            self.show_report(value)
            self.message.setText("Setup check completed.")
        else:
            self.current = value
            self.render(value)
            if kind != "refresh":
                self.message.setText("Updated.")
        self.update_controls()
        if self.quitting:
            self.finish_quit()
        elif error is not None and kind != "refresh":
            self.refresh()

    def render(self, current: state.Snapshot) -> None:
        service = current.listener
        title = TITLES.get(service.state, service.state.capitalize())
        color = COLORS.get(service.state, "#c2c8c8")
        self.status.setText(title)
        self.status.setStyleSheet(f"color: {color};")
        health = current.health
        detail = service.detail
        if health:
            detail += f" · Capture: {health['state']}"
            if "gaps" in health:
                detail += f" · {health['frames']} frames, {health['gaps']} gaps"
        self.detail.setText(detail)
        self.tray.setIcon(icon(color))
        mute = (
            "notifications unknown"
            if current.muted is None
            else "muted"
            if current.muted
            else "notifications on"
        )
        if current.snooze_error:
            self.snooze_note.setText(f"Snooze unavailable: {current.snooze_error}")
            mute = "snooze unknown"
        elif current.snoozed_until is not None:
            self.snooze_note.setText(f"Snoozed until {display(current.snoozed_until)}")
            mute = "snoozed"
        else:
            self.snooze_note.setText("")
        self.quiet_note.setText(current.quiet_status)
        self.tray.setToolTip(f"Ollie — {title} · {mute} · {current.quiet_status}")
        self.table.setRowCount(len(current.events))
        for row, event in enumerate(current.events):
            for col, value in enumerate(event_row(event)):
                self.table.setItem(row, col, QTableWidgetItem(value))
        if current.preference_error:
            text = f"Preferences unavailable: {current.preference_error}"
        elif current.history_error:
            text = f"History unavailable: {current.history_error}"
        elif not current.recording:
            text = "History is off. Previously saved events may remain."
        elif not current.events:
            text = "No recent sound events yet."
        else:
            text = "Latest 20 events · scores are not probabilities."
        self.history_note.setText(text)

    def show_report(self, result: dict) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Ollie — Setup check")
        dialog.resize(540, 420)
        layout = QVBoxLayout(dialog)
        counts = result["summary"]
        layout.addWidget(
            label(
                f"{counts['pass']} passed · {counts['warn']} warnings · {counts['fail']} failed"
            )
        )
        report = QTextEdit(readOnly=True)
        entries = []
        for check in result["checks"]:
            entries.append(
                f"{check['status'].upper()}  {check['name']}\n{check['detail']}"
                + (f"\n{check['action']}" if check["action"] else "")
            )
        report.setPlainText("\n\n".join(entries))
        layout.addWidget(report)
        button = QPushButton("Close")
        button.clicked.connect(dialog.close)
        layout.addWidget(button)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.dialog = dialog
        dialog.show()

    def closeEvent(self, event) -> None:
        event.ignore()
        if self.tray.isVisible() and QSystemTrayIcon.isSystemTrayAvailable():
            self.hide()
        else:
            self.quit()

    def quit(self) -> None:
        self.quitting = True
        self.refresh_timer.stop()
        self.update_controls()
        if self.jobs.future is None:
            self.finish_quit()
        else:
            self.message.setText("Finishing the current operation before closing…")
            self.open()

    def finish_quit(self) -> None:
        self.poll.stop()
        self.tray.hide()
        self.jobs.close()
        self.app.quit()


def launch(*, tray_only: bool = False) -> int:
    app = QApplication(["ollie"])
    app.setApplicationName("Ollie")
    app.setDesktopFileName("ollie")
    app.setStyleSheet(STYLE)
    app.setQuitOnLastWindowClosed(False)
    window = Window(app)
    if not tray_only or not window.tray.isVisible():
        window.show()
    return app.exec()
