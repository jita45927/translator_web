"""TTS 预留接口（当前版本不合成语音）。

后续要接入"中文配音"，只需：
1. 实现一个 TTSSink 子类，在 speak() 里调用 Piper / Kokoro 等本地引擎；
2. 根据 segment.gender（"male" / "female"）选择对应的男声或女声模型；
3. 在 Pipeline 里把 NullTTSSink 换成你的实现。

gender 字段由音频基频估算得到，可能为 None（无法判断）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpeechSegment:
    text_en: str
    text_zh: str
    pcm: np.ndarray  # 原始英文音频，16kHz 单声道 float32
    sample_rate: int
    gender: str | None  # "male" / "female" / None
    ended_at: float  # 句子结束时间戳（time.monotonic）


class TTSSink:
    def speak(self, segment: SpeechSegment) -> None:
        raise NotImplementedError


class NullTTSSink(TTSSink):
    """不发声的空实现。"""

    def speak(self, segment: SpeechSegment) -> None:
        return None
