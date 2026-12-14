#!/usr/bin/env python3
"""
overlay_qt.py — PyQt6 borderless, always-on-top, semi-transparent overlay.

Features:
  * Draggable by grabbing empty area; resizable from edges (native frame on X11).
  * Green text on dark bg, 0.8 opacity, subtle rounded corners.
  * Markdown rendering with Pygments code highlighting.
  * Streaming-aware: begin_answer / append_answer_chunk / finish_answer let the
    Gemini client type live into the newest bubble.
  * Fade-in animation when new Q&A content arrives.
  * Red error indicator (top-right dot) on Whisper/Gemini failure.
  * Collapsible context panel to paste job/role details.
"""

from __future__ import annotations

import html as _html
from typing import Callable

from PyQt6.QtCore import Qt, QPropertyAnimation, QSize, QTimer, pyqtProperty, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QTextCursor
from PyQt6.QtWidgets import (
    QApplication, QFrame, QLabel, QPlainTextEdit, QTextEdit,
    QVBoxLayout, QWidget,
)

import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name, guess_lexer
from pygments.util import ClassNotFound

from logging_setup import get_logger

LOG = get_logger("overlay")


class Overlay(QWidget):
    # Thread-safe signals: the pipeline runs in a background thread and must
    # not touch Qt widgets directly. Emitting a signal marshals the call onto
    # the GUI thread automatically.
    _answer_sig = pyqtSignal(str)
    _qa_sig = pyqtSignal(str, str)
    _status_sig = pyqtSignal(str)
    _error_sig = pyqtSignal()

    def __init__(self, on_context_change: Callable[[str], None] | None = None):
        super().__init__()
        self.on_context_change = on_context_change
        self._history: list[tuple[str, str]] = []
        self._max_history = 4
        self._stream_buf = ""            # in-progress streamed answer for newest bubble
        self._build_ui()
        self._opacity = 0.8
        # Route signals to the actual GUI-thread implementations.
        self._answer_sig.connect(self._apply_answer)
        self._qa_sig.connect(self._apply_qa)
        self._status_sig.connect(self._apply_status)
        self._error_sig.connect(self._apply_error)

    # ---------- UI ----------
    def _build_ui(self):
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowOpacity(0.8)

        self.frame = QFrame(self)
        self.frame.setStyleSheet(
            "QFrame{background:rgba(10,14,10,205);border-radius:14px;"
            "border:1px solid rgba(57,255,20,60);}"
        )
        self.frame.setMinimumSize(360, 130)

        lay = QVBoxLayout(self.frame)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        self.err_dot = QLabel(self.frame)
        self.err_dot.setFixedSize(12, 12)
        self.err_dot.setStyleSheet(
            "QLabel{background:red;border-radius:6px;}"
        )
        self.err_dot.hide()
        lay.addWidget(self.err_dot, alignment=Qt.AlignmentFlag.AlignRight)

        self.status = QLabel("Starting…", self.frame)
        self.status.setStyleSheet(
            "QLabel{color:#7fdc7f;font-family:'DejaVu Sans Mono';font-size:11px;}"
        )
        lay.addWidget(self.status)

        self.answer = QTextEdit(self.frame)
        self.answer.setReadOnly(True)
        self.answer.setStyleSheet(
            "QTextEdit{background:transparent;color:#39FF14;"
            "border:none;font-family:'DejaVu Sans Mono';}"
        )
        self.answer.setFont(QFont("DejaVu Sans Mono", 12))
        lay.addWidget(self.answer, stretch=1)

        self.context = QPlainTextEdit(self.frame)
        self.context.setPlaceholderText(
            "Paste job description / role context (optional)…"
        )
        self.context.setStyleSheet(
            "QPlainTextEdit{background:rgba(0,0,0,120);color:#9bff9b;"
            "border:1px solid rgba(57,255,20,40);border-radius:8px;}"
        )
        self.context.setMaximumHeight(90)
        self.context.textChanged.connect(self._ctx_changed)
        self.context.hide()
        lay.addWidget(self.context)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.frame)

        self._fade_anim = None

    # ---------- Public API (thread-safe: emit signals) ----------
    def set_answer(self, markdown_text: str):
        self._answer_sig.emit(markdown_text)

    def add_qa(self, question: str, answer: str):
        """Append a finished Q&A exchange (legacy one-shot path)."""
        self._qa_sig.emit(question, answer)

    def set_status(self, text: str):
        self._status_sig.emit(text)

    def show_error(self):
        self._error_sig.emit()

    # ---------- Streaming API (called on GUI thread via _Bridge signals) ----------
    def begin_answer(self, question: str) -> None:
        """Open a new bubble with the question and an empty (streaming) answer."""
        self._stream_buf = ""
        self._history.insert(0, (question, ""))
        self._rerender_history(fade=False)
        self.set_status("Thinking…")

    def append_answer_chunk(self, piece: str) -> None:
        """Append a streamed fragment to the newest bubble."""
        if not piece:
            return
        self._stream_buf += piece
        if self._history:
            q, _ = self._history[0]
            self._history[0] = (q, self._stream_buf)
        self._rerender_history(fade=False)

    def finish_answer(self, full_text: str) -> None:
        """Overwrite with the authoritative full text and mark the bubble final."""
        if self._history:
            q, _ = self._history[0]
            self._history[0] = (q, full_text)
        self._stream_buf = ""
        self._rerender_history(fade=False)
        self.set_status("Listening…")

    # ---------- GUI-thread implementations ----------
    def _apply_answer(self, markdown_text: str):
        html = self._render_markdown(markdown_text)
        self.answer.setHtml(html)
        self.answer.moveCursor(QTextCursor.MoveOperation.Start)
        self._fade_in()

    def _apply_qa(self, question: str, answer: str):
        self._history.insert(0, (question, answer))
        self._rerender_history(fade=True)

    def _apply_status(self, text: str):
        self.status.setText(text)

    def _apply_error(self):
        self.err_dot.show()
        QTimer.singleShot(2500, self.err_dot.hide)

    def toggle_context(self):
        self.context.setVisible(not self.context.isVisible())
        if self.context.isVisible():
            self.context.setFocus()

    def position_bottom_right(self, margin: int = 20):
        screen = QApplication.primaryScreen().availableGeometry()
        x = screen.width() - self.width() - margin
        y = screen.height() - self.height() - margin
        self.move(x, y)

    # ---------- Internals ----------
    def _rerender_history(self, fade: bool = False) -> None:
        """Rebuild the scrollback HTML from self._history (newest first)."""
        blocks = []
        for i, (q, a) in enumerate(self._history):
            q_html = _html.escape(q)
            if a:
                a_html = self._render_markdown(a)
            else:
                a_html = '<span style="color:#3a6b3a;font-style:italic;">…</span>'
            dim = "" if i == 0 else "opacity:0.6;"
            blocks.append(
                f'<div style="{dim}margin-bottom:10px;">'
                f'<div style="color:#5fa5ff;font-size:11px;margin-bottom:2px;">▸ {q_html}</div>'
                f'<div>{a_html}</div></div>'
            )
        sep = '<hr style="border:none;border-top:1px solid rgba(57,255,20,25);"/>'
        self.answer.setHtml(sep.join(blocks))
        self.answer.moveCursor(QTextCursor.MoveOperation.Start)
        if fade:
            self._fade_in()

    def _ctx_changed(self):
        if self.on_context_change:
            self.on_context_change(self.context.toPlainText())

    def _fade_in(self):
        self._anim = QPropertyAnimation(self, b"window_opacity")
        self._anim.setDuration(350)
        self._anim.setStartValue(0.35)
        self._anim.setEndValue(0.8)
        self._anim.start()

    def get_window_opacity(self) -> float:
        return self._opacity

    def set_window_opacity(self, v: float):
        self._opacity = v
        self.setWindowOpacity(v)

    window_opacity = pyqtProperty(
        float, get_window_opacity, set_window_opacity
    )

    @staticmethod
    def _render_markdown(text: str) -> str:
        import re
        try:
            md = markdown.markdown(text, extensions=["fenced_code", "tables"])
        except Exception:
            md = f"<pre>{_html.escape(text)}</pre>"

        def _hl(m: "re.Match") -> str:
            cls = m.group(1) or ""
            code = m.group(2)
            lang = ""
            mm = re.search(r"language-(\w+)", cls)
            if mm:
                lang = mm.group(1).lower()
            try:
                lexer = get_lexer_by_name(lang) if lang else guess_lexer(code)
                code_hl = highlight(code, lexer, HtmlFormatter(nowrap=True, style="monokai"))
            except ClassNotFound:
                code_hl = _html.escape(code)
            return (
                '<pre style="background:#0b0f0b;color:#c8ffc8;border-radius:6px;'
                'padding:6px;font-family:monospace;white-space:pre-wrap;">'
                + code_hl + "</pre>"
            )

        md = re.sub(
            r'<pre><code class="([^"]*)">(.*?)</code></pre>',
            _hl, md, flags=re.S,
        )
        md = re.sub(
            r"<pre><code>(.*?)</code></pre>",
            lambda m: _hl(type("M", (), {"group": lambda self, n: "" if n == 1 else m.group(1)})()),
            md, flags=re.S,
        )
        return md

    # ---------- Dragging ----------
    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag = ev.globalPosition().toPoint()

    def mouseMoveEvent(self, ev):
        if getattr(self, "_drag", None) is None:
            return
        if ev.buttons() & Qt.MouseButton.LeftButton:
            self.move(self.pos() + ev.globalPosition().toPoint() - self._drag)
            self._drag = ev.globalPosition().toPoint()

    def mouseReleaseEvent(self, ev):
        self._drag = None