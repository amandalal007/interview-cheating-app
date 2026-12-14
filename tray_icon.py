#!/usr/bin/env python3
"""
tray_icon.py — system tray icon with controls.

Controls: Start Listening, Pause Listening, Show/Hide Overlay, Toggle Context, Quit.
Quit tears down the pipeline + overlay + tray cleanly (via a supplied quit_fn).
"""

from __future__ import annotations

from PyQt6.QtGui import QAction, QIcon
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon

from logging_setup import get_logger

LOG = get_logger("tray")


class TrayIcon(QSystemTrayIcon):
    def __init__(self, app, overlay, callbacks: dict):
        # Transparent 1x1 icon (avoids missing-icon warnings; replace with
        # a real .png if you like).
        super().__init__(QIcon(), app)
        self.overlay = overlay
        self.cb = callbacks  # dict: start, pause, toggle_overlay, toggle_ctx, quit
        self._listening = True
        self._build_menu()
        self.setToolTip("AI Meeting Assistant")
        self.activated.connect(self._on_activate)
        self.show()

    def _build_menu(self):
        menu = QMenu()
        self.act_start = QAction("Start Listening", menu)
        self.act_pause = QAction("Pause Listening", menu)
        self.act_toggle = QAction("Show/Hide Overlay", menu)
        self.act_ctx = QAction("Toggle Context Panel", menu)
        self.act_quit = QAction("Quit", menu)

        self.act_start.triggered.connect(lambda: self.cb["start"]())
        self.act_pause.triggered.connect(lambda: self._toggle_pause())
        self.act_toggle.triggered.connect(lambda: self.cb["toggle_overlay"]())
        self.act_ctx.triggered.connect(lambda: self.cb["toggle_ctx"]())
        self.act_quit.triggered.connect(lambda: self.cb["quit"]())

        menu.addAction(self.act_start)
        menu.addAction(self.act_pause)
        menu.addSeparator()
        menu.addAction(self.act_toggle)
        menu.addAction(self.act_ctx)
        menu.addSeparator()
        menu.addAction(self.act_quit)
        self.setContextMenu(menu)

    def _toggle_pause(self):
        self._listening = not self._listening
        self.cb["pause"](not self._listening)  # True = paused
        label = "Start Listening" if self._listening else "Resume Listening"
        self.act_pause.setText("Pause Listening" if self._listening else "Resume Listening")
        self.show_message("Assistant", label)

    def _on_activate(self, reason):
        # Click tray icon -> toggle overlay.
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.cb["toggle_overlay"]()

    def show_message(self, title: str, msg: str):
        try:
            self.showMessage(title, msg)
        except Exception:
            pass
