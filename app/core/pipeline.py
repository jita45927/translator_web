"""管线：采集 → 断句 → 识别 → 翻译 → 输出字幕。

两条后台线程：
- 采集线程：读回环音频、做 VAD 断句，把句子塞进队列；
- 处理线程：逐句识别并翻译，回调给界面。
"""
from __future__ import annotations

import copy
import queue
import threading
import time

import numpy as np

from ..audio.capture import CaptureError, LoopbackCapture
from ..audio.gender import estimate_gender
from ..audio.segmenter import Segmenter
from ..asr.engine import WhisperASR
from ..mt.translator import build_translator
from ..tts.base import NullTTSSink, SpeechSegment


class Pipeline:
    def __init__(
        self,
        cfg: dict,
        on_subtitle,
        on_status,
        on_log,
        on_level,
    ) -> None:
        self.cfg = copy.deepcopy(cfg)
        self._on_subtitle = on_subtitle
        self._on_status = on_status
        self._on_log = on_log
        self._on_level = on_level

        self._stop_event = threading.Event()
        self._queue: queue.Queue = queue.Queue(maxsize=6)
        self._capture: LoopbackCapture | None = None
        self._threads: list[threading.Thread] = []
        self.tts_sink = NullTTSSink()  # 预留：后续替换为真实 TTS 实现

    # ---------- 生命周期 ----------

    def start(self) -> None:
        self._stop_event.clear()
        self._threads = [
            threading.Thread(target=self._capture_loop, name="capture", daemon=True),
            threading.Thread(target=self._process_loop, name="process", daemon=True),
        ]
        for t in self._threads:
            t.start()
        self._on_status("启动中")

    def stop(self) -> None:
        self._stop_event.set()
        if self._capture is not None:
            self._capture.stop()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        self._on_status("已停止")

    # ---------- 采集线程 ----------

    def _capture_loop(self) -> None:
        audio_cfg = self.cfg.get("audio", {})
        vad_cfg = self.cfg.get("vad", {})
        segmenter = Segmenter(
            silence_ms=int(vad_cfg.get("silence_ms", 480)),
            min_speech_ms=int(vad_cfg.get("min_speech_ms", 350)),
            max_segment_ms=int(vad_cfg.get("max_segment_ms", 8000)),
        )
        try:
            self._capture = LoopbackCapture(
                device_name=audio_cfg.get("device_name", "")
            )
            self._on_log("开始采集：" + (audio_cfg.get("device_name") or "默认扬声器回环"))
            self._on_status("监听中")

            last_level = 0.0
            for chunk in self._capture.stream():
                if self._stop_event.is_set():
                    break

                now = time.monotonic()
                if now - last_level > 0.08:
                    last_level = now
                    rms = float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0
                    self._on_level(min(1.0, rms * 6.0))

                for segment in segmenter.push(chunk):
                    self._enqueue(segment)

            for segment in segmenter.flush():
                self._enqueue(segment)
        except CaptureError as exc:
            self._on_log(f"采集错误：{exc}")
        except Exception as exc:  # 兜底，避免线程静默退出
            self._on_log(f"采集线程异常：{exc}")
        finally:
            if not self._stop_event.is_set():
                self._on_status("采集已中断")
                self._on_level(0.0)

    def _enqueue(self, audio: np.ndarray) -> None:
        try:
            self._queue.put_nowait(audio)
        except queue.Full:
            # 落后太多时丢掉最旧的句子，避免延迟无限累积
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(audio)
            except queue.Full:
                pass

    # ---------- 处理线程 ----------

    def _process_loop(self) -> None:
        asr_cfg = self.cfg.get("asr", {})
        asr = WhisperASR(
            model_name=asr_cfg.get("model", "small.en"),
            device=asr_cfg.get("device", "auto"),
            language=asr_cfg.get("language", "en"),
            logger=self._on_log,
        )
        translator = None

        # 首次启动需要下载/加载模型，先提示再加载
        self._on_status("加载识别模型")
        try:
            asr.load()
        except Exception as exc:
            self._on_log(f"识别模型加载失败：{exc}")
            self._on_status("已停止")
            return

        # 模型加载期间可能积压了旧音频，丢弃以免字幕滞后
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        while not self._stop_event.is_set():
            try:
                audio = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue

            t0 = time.monotonic()
            try:
                self._on_status("识别中")
                text = asr.transcribe(audio)
            except Exception as exc:
                self._on_log(f"识别失败：{exc}")
                self._on_status("监听中")
                continue

            if not text:
                self._on_status("监听中")
                continue

            asr_ms = (time.monotonic() - t0) * 1000.0
            # 先出英文，让用户不必等翻译
            self._on_subtitle(text, "")

            self._on_status("翻译中")
            if translator is None:
                translator = build_translator(self.cfg)

            try:
                zh = translator.translate(text)
            except Exception as exc:
                self._on_log(f"翻译失败：{exc}")
                self._on_status("监听中")
                continue

            mt_ms = (time.monotonic() - t0) * 1000.0 - asr_ms
            self._on_subtitle(text, zh)
            self._on_log(f"识别 {asr_ms/1000:.2f}s · 翻译 {mt_ms/1000:.2f}s")

            gender = None
            if self.cfg.get("tts", {}).get("enabled"):
                # 只有将来启用配音时才需要，平时不浪费算力
                gender = estimate_gender(audio, 16000)
            self.tts_sink.speak(
                SpeechSegment(
                    text_en=text,
                    text_zh=zh,
                    pcm=audio,
                    sample_rate=16000,
                    gender=gender,
                    ended_at=time.monotonic(),
                )
            )
            self._on_status("监听中")
