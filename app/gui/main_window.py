"""Main window: sidebar navigation between the Train and Use pages."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QStackedWidget,
    QVBoxLayout, QWidget,
)

from app import config
from app.core import rvc_backend
from app.gui.train_page import TrainPage
from app.gui.use_page import UsePage

STYLE = """
* { font-size: 13px; color: #e6edf3; }
QMainWindow, QWidget { background: #0d1117; }
#sidebar { background: #161b22; border-right: 1px solid #30363d; }
#appTitle { font-size: 18px; font-weight: 700; padding: 18px 14px 4px 14px; }
#appSub { color: #8b949e; padding: 0 14px 16px 14px; font-size: 11px; }
#navButton { text-align: left; padding: 12px 16px; border: none; border-radius: 8px;
             margin: 2px 8px; font-size: 14px; background: transparent; }
#navButton:hover { background: #21262d; }
#navButton:checked { background: #1f6feb; font-weight: 600; }
#pageTitle { font-size: 22px; font-weight: 700; }
#muted { color: #8b949e; }
#stage { font-weight: 600; color: #58a6ff; }
QGroupBox { border: 1px solid #30363d; border-radius: 10px; margin-top: 14px; padding: 12px 10px 10px 10px;
            background: #161b22; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #c9d1d9; }
QGroupBox QWidget { background: transparent; }
QPushButton { background: #21262d; border: 1px solid #30363d; border-radius: 6px; padding: 7px 12px; }
QPushButton:hover { background: #30363d; }
QPushButton:disabled { color: #6e7681; background: #161b22; }
QPushButton#primary { background: #238636; border-color: #2ea043; font-weight: 600; padding: 8px 18px; }
QPushButton#primary:hover { background: #2ea043; }
QPushButton#primary:disabled { background: #1a3d24; color: #7d8590; }
QPushButton#danger { background: #8e1519; border-color: #da3633; }
QPushButton#recordButton { background: #b62324; border-color: #da3633; font-weight: 600; }
QPushButton#recordButton[active="true"] { background: #f85149; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QListWidget {
    background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 5px; }
QComboBox QAbstractItemView { background: #161b22; selection-background-color: #1f6feb; }
QListWidget::item:selected { background: #1f6feb; }
QProgressBar { border: 1px solid #30363d; border-radius: 6px; text-align: center; background: #0d1117; }
QProgressBar::chunk { background: #1f6feb; border-radius: 5px; }
QProgressBar#levelMeter::chunk { background: #3fb950; }
QTabWidget::pane { border: 1px solid #30363d; border-radius: 8px; top: -1px; background: #161b22; }
QTabBar::tab { background: #0d1117; padding: 9px 18px; border: 1px solid #30363d; border-bottom: none;
               border-top-left-radius: 8px; border-top-right-radius: 8px; margin-right: 2px; }
QTabBar::tab:selected { background: #161b22; font-weight: 600; }
QTabWidget QWidget { background: #161b22; }
QTabWidget QPlainTextEdit, QTabWidget QComboBox, QTabWidget QDoubleSpinBox { background: #0d1117; }
#sidebar QLabel, #sidebar QPushButton#navButton:!checked { background: transparent; }
QScrollBar:vertical { background: #0d1117; width: 10px; margin: 0; border: none; }
QScrollBar::handle:vertical { background: #30363d; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #484f58; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QScrollBar:horizontal { background: #0d1117; height: 10px; border: none; }
QScrollBar::handle:horizontal { background: #30363d; border-radius: 5px; min-width: 30px; }
QSplitter::handle { background: #0d1117; width: 6px; }
QScrollArea { background: transparent; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{config.APP_NAME}")
        self.resize(1280, 820)
        self.setStyleSheet(STYLE)

        self.train_page = TrainPage()
        self.use_page = UsePage()
        self.train_page.models_changed.connect(self.use_page.refresh_models)

        self.stack = QStackedWidget()
        self.stack.addWidget(self.train_page)
        self.stack.addWidget(self.use_page)

        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(190)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 12)
        t = QLabel("🎙 Voice Cloner"); t.setObjectName("appTitle")
        s = QLabel("RVC v2 · English & বাংলা"); s.setObjectName("appSub")
        sl.addWidget(t)
        sl.addWidget(s)
        group = QButtonGroup(self)
        for i, label in enumerate(("🧠  Train", "🔊  Use")):
            b = QPushButton(label)
            b.setObjectName("navButton")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, i=i: self.stack.setCurrentIndex(i))
            group.addButton(b)
            sl.addWidget(b)
            if i == 0:
                b.setChecked(True)
        sl.addStretch(1)
        warn = QLabel("" if rvc_backend.applio_installed() else "⚠ Engine missing:\nrun ./setup.sh")
        warn.setStyleSheet("color:#d29922; padding: 8px 14px;")
        sl.addWidget(warn)
        ver = QLabel(f"v{config.APP_VERSION}"); ver.setObjectName("appSub")
        sl.addWidget(ver)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(side)
        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setContentsMargins(18, 12, 18, 12)
        cl.addWidget(self.stack)
        lay.addWidget(content, 1)
        self.setCentralWidget(central)

    def closeEvent(self, event):
        if self.train_page.is_busy():
            r = QMessageBox.question(self, "Training in progress",
                                     "Training is running. Stop it and quit?\n"
                                     "(You can resume later from the last checkpoint.)")
            if r != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self.train_page.shutdown()
        self.use_page.shutdown()
        event.accept()
