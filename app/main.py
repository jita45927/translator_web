"""程序入口：创建控制面板与字幕窗。"""
from __future__ import annotations

import os
import sys

# 国内环境默认用 HuggingFace 镜像下载识别模型
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from PySide6.QtWidgets import QApplication

from .config import load_config
from .ui.control import ControlWindow
from .ui.overlay import SubtitleOverlay


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("实时字幕翻译")

    cfg = load_config()
    overlay = SubtitleOverlay(cfg)
    window = ControlWindow(cfg, overlay)
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
