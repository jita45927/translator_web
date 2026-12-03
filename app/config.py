"""配置读写：JSON 持久化，读取时与默认值深合并。"""
from __future__ import annotations

import copy
import json
import os

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(APP_DIR, "config.json")

DEFAULTS = {
    # 翻译模式：local（本地 Ollama） / api（OpenAI 兼容接口）
    "mode": "local",
    "asr": {
        "model": "small.en",
        "device": "auto",  # auto / cuda / cpu
        "language": "en",
    },
    "api": {
        "base_url": "https://api.deepseek.com/v1",
        "api_key": "",
        "model": "deepseek-chat",
    },
    "local": {
        "base_url": "http://127.0.0.1:11434",
        "model": "qwen3:4b",
    },
    "audio": {
        # 空字符串表示使用默认扬声器的回环设备
        "device_name": "",
    },
    "subtitle": {
        "font_size": 30,
        "bottom_margin": 90,
        "width_ratio": 0.72,
        "show_source": True,
    },
    "vad": {
        "silence_ms": 480,
        "min_speech_ms": 350,
        "max_segment_ms": 8000,
    },
    "tts": {
        # 预留开关，当前版本未实现合成
        "enabled": False,
    },
}


def _merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config() -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                _merge(cfg, json.load(f))
        except Exception:
            # 配置损坏时退回默认值，不影响启动
            pass
    return cfg


def save_config(cfg: dict) -> None:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
