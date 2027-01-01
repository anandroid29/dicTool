"""CutCorr session commands."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton
from strainx.ui.theme import C_BG, C_BORDER, C_CARD, C_TEXT, C_TEXT2


class ModePage(QWidget):
    def __init__(self, wizard):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addStretch(2)
        menu = QWidget()
        menu.setFixedWidth(440)
        commands = QVBoxLayout(menu)
        commands.setSpacing(0)
        name = QLabel("CutCorr")
        name.setStyleSheet(f"color:{C_TEXT}; font-size:25px; font-weight:600; padding-bottom:20px")
        commands.addWidget(name)
        for title, fn in (("Single analysis", lambda: wizard.select_mode("single")),
                          ("Parameter sweep", lambda: wizard.select_mode("parametric")),
                          ("Open HDF5…", wizard.open_hdf5)):
            button = QPushButton(title)
            button.clicked.connect(fn)
            button.setStyleSheet(
                f"QPushButton{{text-align:left;padding:13px 8px;border:none;border-top:1px solid {C_BORDER};"
                f"border-radius:0;background:{C_BG};color:{C_TEXT};font-size:14px;}}"
                f"QPushButton:hover,QPushButton:focus{{background:{C_CARD};border-left:2px solid {C_TEXT2};}}")
            commands.addWidget(button)
        layout.addWidget(menu, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(3)
