"""置顶、点击穿透的双语字幕窗。

窗口本身不接收鼠标事件，不会挡住网页播放器的控制条；
位置、宽度、字号全部由控制面板决定。
"""
from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import Qt, QRect, QRectF
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QWidget

PAD_X = 18
PAD_Y = 12
LINE_GAP = 6
RADIUS = 14
FONT_FAMILY = "Microsoft YaHei UI"

# 组合不同枚举类的标志位时统一转成 int，避免不同版本 PySide6 的枚举运算差异
_WRAP_CENTER = (
    Qt.TextFlag.TextWordWrap.value | Qt.AlignmentFlag.AlignHCenter.value
)
_WRAP_CENTER_MIDDLE = _WRAP_CENTER | Qt.AlignmentFlag.AlignVCenter.value


class SubtitleOverlay(QWidget):
    def __init__(self, cfg: dict) -> None:
        super().__init__(None)
        self._cfg = cfg
        self._en = ""
        self._zh = ""
        self._items: list[tuple[str, QFont, QColor, int]] = []

        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self._enable_click_through()

    # ---------- 对外接口 ----------

    def set_subtitle(self, en: str, zh: str) -> None:
        show_source = bool(self._cfg.get("subtitle", {}).get("show_source", True))
        self._en = en.strip() if (show_source and en) else ""
        self._zh = (zh or "").strip()
        if not self._en and not self._zh:
            return
        self._rebuild()
        if not self.isVisible():
            self.show()
        self.update()

    def clear(self) -> None:
        self._en = ""
        self._zh = ""
        self._items = []
        self.hide()

    def refresh_style(self) -> None:
        """配置变化后重新计算尺寸。"""
        if self._en or self._zh:
            self._rebuild()
            self.update()

    # ---------- 内部实现 ----------

    def _enable_click_through(self) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            gwl_exstyle = -20
            ws_ex_layered = 0x00080000
            ws_ex_transparent = 0x00000020
            ws_ex_toolwindow = 0x00000080
            ws_ex_noactivate = 0x08000000
            user32 = ctypes.windll.user32

            if ctypes.sizeof(ctypes.c_void_p) == 8:
                get_style = user32.GetWindowLongPtrW
                set_style = user32.SetWindowLongPtrW
                get_style.restype = ctypes.c_longlong
                set_style.restype = ctypes.c_longlong
                set_style.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong]
                get_style.argtypes = [ctypes.c_void_p, ctypes.c_int]
            else:
                get_style = user32.GetWindowLongW
                set_style = user32.SetWindowLongW

            style = get_style(hwnd, gwl_exstyle)
            set_style(
                hwnd,
                gwl_exstyle,
                style
                | ws_ex_layered
                | ws_ex_transparent
                | ws_ex_toolwindow
                | ws_ex_noactivate,
            )
        except Exception:
            # 穿透失败时不致命，只是字幕窗会挡住点击
            pass

    def _rebuild(self) -> None:
        sub = self._cfg.get("subtitle", {})
        font_size = int(sub.get("font_size", 30))
        width_ratio = float(sub.get("width_ratio", 0.72))
        bottom_margin = int(sub.get("bottom_margin", 90))

        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        width = max(480, min(1600, int(avail.width() * width_ratio)))
        inner = width - PAD_X * 2

        zh_font = QFont(FONT_FAMILY)
        zh_font.setPixelSize(font_size)
        en_font = QFont(FONT_FAMILY)
        en_font.setPixelSize(max(12, int(font_size * 0.62)))

        items: list[tuple[str, QFont, QColor, int]] = []
        total = PAD_Y * 2

        if self._en:
            height = QFontMetrics(en_font).boundingRect(
                QRect(0, 0, inner, 100000),
                _WRAP_CENTER,
                self._en,
            ).height()
            items.append((self._en, en_font, QColor(190, 196, 206, 235), height))
            total += height

        if self._zh:
            height = QFontMetrics(zh_font).boundingRect(
                QRect(0, 0, inner, 100000),
                _WRAP_CENTER,
                self._zh,
            ).height()
            if items:
                total += LINE_GAP
            items.append((self._zh, zh_font, QColor(255, 255, 255, 255), height))
            total += height

        self._items = items
        x = avail.x() + (avail.width() - width) // 2
        y = avail.y() + avail.height() - bottom_margin - total
        self.setGeometry(x, y, width, total)

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt 命名)
        if not self._items:
            return
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)

        rect = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        path = QPainterPath()
        path.addRoundedRect(rect, RADIUS, RADIUS)
        painter.fillPath(path, QColor(10, 10, 12, 172))
        painter.setPen(QPen(QColor(255, 255, 255, 26), 1))
        painter.drawPath(path)

        inner_w = self.width() - PAD_X * 2
        y = PAD_Y
        for text, font, color, height in self._items:
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(
                QRect(PAD_X, y, inner_w, height),
                _WRAP_CENTER_MIDDLE,
                text,
            )
            y += height + LINE_GAP
