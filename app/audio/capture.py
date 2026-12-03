"""WASAPI 回环采集：抓取扬声器正在播放的声音。

不安装虚拟声卡，直接录制"播放设备"的回环流。
输出统一为 16kHz 单声道 float32，供 VAD 与识别使用。
"""
from __future__ import annotations

import threading

import numpy as np
import soundcard as sc
import soxr


class CaptureError(RuntimeError):
    """音频采集相关异常。"""


def list_loopback_devices() -> list[str]:
    """列出所有可做回环采集的播放设备名称。"""
    try:
        devices = sc.all_microphones(include_loopback=True)
    except Exception as exc:  # 没有音频设备或驱动异常
        raise CaptureError(f"无法枚举音频设备：{exc}") from exc
    return [d.name for d in devices if getattr(d, "isloopback", False)]


def _resolve_device(device_name: str):
    """把设备名解析为 soundcard 麦克风对象；空值走默认扬声器的回环。"""
    if device_name:
        try:
            return sc.get_microphone(id=device_name, include_loopback=True)
        except Exception:
            pass
    try:
        speaker = sc.default_speaker()
        return sc.get_microphone(id=str(speaker.name), include_loopback=True)
    except Exception as exc:
        raise CaptureError(f"找不到可用的回环设备：{exc}") from exc


class LoopbackCapture:
    """持续读取回环音频，产出 16kHz 单声道 float32 块。"""

    def __init__(
        self,
        device_name: str = "",
        blocksize: int = 1024,
        source_rate: int = 48000,
        target_rate: int = 16000,
    ) -> None:
        self.device_name = device_name
        self.blocksize = blocksize
        self.source_rate = source_rate
        self.target_rate = target_rate
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def stream(self):
        """生成器：逐块产出 16kHz 单声道音频。"""
        mic = _resolve_device(self.device_name)
        resampler = soxr.ResampleStream(
            self.source_rate, self.target_rate, 1, dtype="float32"
        )
        try:
            recorder = mic.recorder(
                samplerate=self.source_rate, channels=2, blocksize=self.blocksize
            )
        except Exception as exc:
            raise CaptureError(f"打开回环设备失败：{exc}") from exc

        with recorder as rec:
            while not self._stop.is_set():
                try:
                    data = rec.record(numframes=self.blocksize)
                except Exception as exc:
                    raise CaptureError(f"读取音频流中断：{exc}") from exc
                if data is None or len(data) == 0:
                    continue
                mono = data.mean(axis=1) if data.ndim > 1 else data
                mono = np.ascontiguousarray(mono, dtype=np.float32)
                out = resampler.resample_chunk(mono, last=False)
                if out is not None and out.size:
                    yield out
