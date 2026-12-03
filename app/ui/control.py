"""控制面板：模式切换、参数设置、启停与日志。"""
from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..audio.capture import list_loopback_devices
from ..config import save_config
from ..core.pipeline import Pipeline


class Bridge(QObject):
    """把后台线程的回调转成 Qt 信号，交给主线程处理。"""

    subtitle = Signal(str, str)
    status = Signal(str)
    log = Signal(str)
    level = Signal(float)


class ControlWindow(QMainWindow):
    def __init__(self, cfg: dict, overlay) -> None:
        super().__init__()
        self.cfg = cfg
        self.overlay = overlay
        self.pipeline: Pipeline | None = None

        self.bridge = Bridge()
        self.bridge.subtitle.connect(self.overlay.set_subtitle)
        self.bridge.status.connect(self._on_status)
        self.bridge.log.connect(self._append_log)
        self.bridge.level.connect(self._on_level)

        self.setWindowTitle("实时字幕翻译")
        self.resize(660, 800)
        self._build_ui()
        self._load_config_to_ui()
        self._refresh_devices()
        self._apply_mode_state()

    # ---------- 界面搭建 ----------

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("实时字幕翻译")
        title.setStyleSheet("font-size:20px;font-weight:600;")
        self.status_label = QLabel("● 待机")
        self.status_label.setStyleSheet("color:#8a8f98;font-size:14px;")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.status_label)
        layout.addLayout(header)

        self.start_btn = QPushButton("开始翻译")
        self.start_btn.setMinimumHeight(46)
        self.start_btn.setStyleSheet(
            "QPushButton{background:#2f7cf6;color:#fff;border:none;border-radius:8px;"
            "font-size:17px;font-weight:600;}"
            "QPushButton:hover{background:#3f8bff;}"
            "QPushButton:pressed{background:#2569d6;}"
        )
        self.start_btn.clicked.connect(self._toggle_run)
        layout.addWidget(self.start_btn)

        # 翻译引擎
        engine_box = QGroupBox("翻译引擎")
        engine_layout = QVBoxLayout(engine_box)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("模式"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("本地模型（Ollama）", "local")
        self.mode_combo.addItem("在线 API（OpenAI 兼容）", "api")
        self.mode_combo.currentIndexChanged.connect(self._apply_mode_state)
        mode_row.addWidget(self.mode_combo, 1)
        engine_layout.addLayout(mode_row)

        self.local_form = QFormLayout()
        self.local_url = QLineEdit()
        self.local_model = QLineEdit()
        self.local_form.addRow("服务地址", self.local_url)
        self.local_form.addRow("模型名称", self.local_model)
        engine_layout.addLayout(self.local_form)

        self.api_form = QFormLayout()
        self.api_url = QLineEdit()
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.Password)
        self.api_model = QLineEdit()
        self.api_form.addRow("Base URL", self.api_url)
        self.api_form.addRow("API Key", self.api_key)
        self.api_form.addRow("模型名称", self.api_model)
        engine_layout.addLayout(self.api_form)
        layout.addWidget(engine_box)

        # 语音识别
        asr_box = QGroupBox("语音识别")
        asr_form = QFormLayout(asr_box)
        self.asr_model = QComboBox()
        self.asr_model.setEditable(True)
        for name in ("small.en", "base.en", "medium.en", "large-v3"):
            self.asr_model.addItem(name)
        self.asr_device = QComboBox()
        self.asr_device.addItem("自动（优先显卡）", "auto")
        self.asr_device.addItem("显卡（CUDA）", "cuda")
        self.asr_device.addItem("CPU", "cpu")
        asr_form.addRow("识别模型", self.asr_model)
        asr_form.addRow("运算设备", self.asr_device)
        layout.addWidget(asr_box)

        # 音频输入
        audio_box = QGroupBox("音频输入（扬声器回环）")
        audio_layout = QVBoxLayout(audio_box)
        device_row = QHBoxLayout()
        self.device_combo = QComboBox()
        refresh_btn = QPushButton("刷新")
        refresh_btn.setFixedWidth(64)
        refresh_btn.clicked.connect(self._refresh_devices)
        device_row.addWidget(self.device_combo, 1)
        device_row.addWidget(refresh_btn)
        audio_layout.addLayout(device_row)
        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.level_bar.setTextVisible(False)
        self.level_bar.setFixedHeight(8)
        self.level_bar.setStyleSheet(
            "QProgressBar{background:#20242b;border-radius:4px;}"
            "QProgressBar::chunk{background:#39c07a;border-radius:4px;}"
        )
        audio_layout.addWidget(self.level_bar)
        layout.addWidget(audio_box)

        # 字幕显示
        sub_box = QGroupBox("字幕显示")
        sub_form = QFormLayout(sub_box)
        self.font_size = QSpinBox()
        self.font_size.setRange(16, 64)
        self.font_size.setSuffix(" px")
        self.font_size.valueChanged.connect(self._save_and_refresh_style)
        self.bottom_margin = QSpinBox()
        self.bottom_margin.setRange(0, 800)
        self.bottom_margin.setSuffix(" px")
        self.bottom_margin.valueChanged.connect(self._save_and_refresh_style)
        self.width_ratio = QSpinBox()
        self.width_ratio.setRange(40, 95)
        self.width_ratio.setSuffix(" %")
        self.width_ratio.valueChanged.connect(self._save_and_refresh_style)
        self.show_source = QCheckBox("同时显示英文原文")
        self.show_source.toggled.connect(self._save_and_refresh_style)
        sub_form.addRow("字号", self.font_size)
        sub_form.addRow("距底部", self.bottom_margin)
        sub_form.addRow("宽度", self.width_ratio)
        sub_form.addRow("", self.show_source)

        preview_row = QHBoxLayout()
        preview_btn = QPushButton("预览字幕样式")
        preview_btn.clicked.connect(self._preview)
        preview_row.addWidget(preview_btn)
        sub_form.addRow("", preview_row)
        layout.addWidget(sub_box)

        # 日志
        log_box = QGroupBox("运行日志")
        log_layout = QVBoxLayout(log_box)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.document().setMaximumBlockCount(500)
        self.log_view.setFixedHeight(130)
        log_layout.addWidget(self.log_view)
        layout.addWidget(log_box)

        layout.addStretch(1)
        self.setCentralWidget(root)

    # ---------- 配置读写 ----------

    def _load_config_to_ui(self) -> None:
        cfg = self.cfg
        # 加载期间屏蔽信号，避免 setValue 触发回写把尚未加载的项覆盖成默认值
        widgets = (
            self.mode_combo,
            self.font_size,
            self.bottom_margin,
            self.width_ratio,
            self.show_source,
        )
        for widget in widgets:
            widget.blockSignals(True)
        try:
            idx = self.mode_combo.findData(cfg.get("mode", "local"))
            self.mode_combo.setCurrentIndex(max(0, idx))

            self.local_url.setText(cfg["local"].get("base_url", ""))
            self.local_model.setText(cfg["local"].get("model", ""))
            self.api_url.setText(cfg["api"].get("base_url", ""))
            self.api_key.setText(cfg["api"].get("api_key", ""))
            self.api_model.setText(cfg["api"].get("model", ""))

            self.asr_model.setCurrentText(cfg["asr"].get("model", "small.en"))
            device_idx = self.asr_device.findData(cfg["asr"].get("device", "auto"))
            self.asr_device.setCurrentIndex(max(0, device_idx))

            sub = cfg["subtitle"]
            self.font_size.setValue(int(sub.get("font_size", 30)))
            self.bottom_margin.setValue(int(sub.get("bottom_margin", 90)))
            self.width_ratio.setValue(int(float(sub.get("width_ratio", 0.72)) * 100))
            self.show_source.setChecked(bool(sub.get("show_source", True)))
        finally:
            for widget in widgets:
                widget.blockSignals(False)
        self._apply_mode_state()

    def _collect_config(self) -> None:
        cfg = self.cfg
        cfg["mode"] = self.mode_combo.currentData()
        cfg["local"]["base_url"] = self.local_url.text().strip()
        cfg["local"]["model"] = self.local_model.text().strip()
        cfg["api"]["base_url"] = self.api_url.text().strip()
        cfg["api"]["api_key"] = self.api_key.text().strip()
        cfg["api"]["model"] = self.api_model.text().strip()

        cfg["asr"]["model"] = self.asr_model.currentText().strip()
        cfg["asr"]["device"] = self.asr_device.currentData()

        cfg["audio"]["device_name"] = self.device_combo.currentData() or ""

        cfg["subtitle"]["font_size"] = self.font_size.value()
        cfg["subtitle"]["bottom_margin"] = self.bottom_margin.value()
        cfg["subtitle"]["width_ratio"] = self.width_ratio.value() / 100.0
        cfg["subtitle"]["show_source"] = self.show_source.isChecked()

    def _save_and_refresh_style(self) -> None:
        self._collect_config()
        save_config(self.cfg)
        self.overlay.refresh_style()

    def _apply_mode_state(self) -> None:
        is_api = self.mode_combo.currentData() == "api"
        for i in range(self.local_form.rowCount()):
            for role in (QFormLayout.LabelRole, QFormLayout.FieldRole):
                item = self.local_form.itemAt(i, role)
                if item and item.widget():
                    item.widget().setEnabled(not is_api)
        for i in range(self.api_form.rowCount()):
            for role in (QFormLayout.LabelRole, QFormLayout.FieldRole):
                item = self.api_form.itemAt(i, role)
                if item and item.widget():
                    item.widget().setEnabled(is_api)

    def _refresh_devices(self) -> None:
        current = self.device_combo.currentData() if self.device_combo.count() else ""
        if not current:
            current = self.cfg["audio"].get("device_name", "")

        self.device_combo.clear()
        self.device_combo.addItem("默认扬声器（回环）", "")
        try:
            names = sorted(set(list_loopback_devices()))
        except Exception as exc:
            names = []
            self._append_log(str(exc))
        for name in names:
            self.device_combo.addItem(name, name)

        idx = self.device_combo.findData(current)
        self.device_combo.setCurrentIndex(idx if idx >= 0 else 0)

    # ---------- 启停 ----------

    def _toggle_run(self) -> None:
        if self.pipeline is None:
            self._start()
        else:
            self._stop()

    def _start(self) -> None:
        self._collect_config()
        save_config(self.cfg)

        if self.cfg["mode"] == "api":
            if not self.cfg["api"]["base_url"] or not self.cfg["api"]["api_key"]:
                self._append_log("在线 API 模式需要填写 Base URL 和 API Key")
                return

        self.pipeline = Pipeline(
            self.cfg,
            on_subtitle=lambda en, zh: self.bridge.subtitle.emit(en, zh),
            on_status=lambda text: self.bridge.status.emit(text),
            on_log=lambda text: self.bridge.log.emit(text),
            on_level=lambda value: self.bridge.level.emit(value),
        )
        self.pipeline.start()
        self.start_btn.setText("停止翻译")
        self.start_btn.setStyleSheet(
            "QPushButton{background:#d9534f;color:#fff;border:none;border-radius:8px;"
            "font-size:17px;font-weight:600;}"
            "QPushButton:hover{background:#e4635f;}"
            "QPushButton:pressed{background:#c9433f;}"
        )
        self._append_log("已启动")

    def _stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
        self.overlay.clear()
        self.level_bar.setValue(0)
        self.start_btn.setText("开始翻译")
        self.start_btn.setStyleSheet(
            "QPushButton{background:#2f7cf6;color:#fff;border:none;border-radius:8px;"
            "font-size:17px;font-weight:600;}"
            "QPushButton:hover{background:#3f8bff;}"
            "QPushButton:pressed{background:#2569d6;}"
        )
        self._append_log("已停止")

    # ---------- 回调 ----------

    def _on_status(self, text: str) -> None:
        colors = {
            "待机": "#8a8f98",
            "已停止": "#8a8f98",
            "监听中": "#39c07a",
            "识别中": "#e8b339",
            "翻译中": "#e8b339",
            "启动中": "#e8b339",
            "采集已中断": "#d9534f",
        }
        color = colors.get(text, "#8a8f98")
        self.status_label.setText(f"● {text}")
        self.status_label.setStyleSheet(f"color:{color};font-size:14px;")

    def _on_level(self, value: float) -> None:
        self.level_bar.setValue(int(max(0.0, min(1.0, value)) * 100))

    def _append_log(self, text: str) -> None:
        self.log_view.append(text)

    def _preview(self) -> None:
        self._collect_config()
        self.overlay.set_subtitle(
            "This is a preview of the bilingual subtitle overlay.",
            "这是双语字幕窗的预览效果，可调整字号与位置。",
        )
        QTimer.singleShot(6000, self.overlay.clear)

    # ---------- 窗口事件 ----------

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt 命名)
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
        self._collect_config()
        save_config(self.cfg)
        self.overlay.clear()
        super().closeEvent(event)
