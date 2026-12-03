"""基于 WebRTC VAD 的流式断句。

把连续的 16kHz 音频切成"一句话"，交给识别器。
策略：连续 3 帧语音才开始，句尾静音超过阈值即切分，超长强制切断。
"""
from __future__ import annotations

import collections

import numpy as np
import webrtcvad


class Segmenter:
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        silence_ms: int = 480,
        min_speech_ms: int = 350,
        max_segment_ms: int = 8000,
        aggressiveness: int = 2,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_len = int(sample_rate * frame_ms / 1000)
        self.min_frames = max(1, int(min_speech_ms // frame_ms))
        self.max_frames = max(1, int(max_segment_ms // frame_ms))
        self.silence_frames_limit = max(1, int(silence_ms // frame_ms))
        self.start_frames = 3  # 连续 90ms 语音才认为开始
        self.pre_frames_limit = 7  # 约 210ms 预录，避免吞掉句首

        self.vad = webrtcvad.Vad(aggressiveness)
        self._pending = np.zeros(0, dtype=np.float32)
        self._pre = collections.deque(maxlen=self.pre_frames_limit)
        self._buf: list[np.ndarray] = []
        self._active = False
        self._speech_run = 0
        self._silence_run = 0

    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        """输入任意长度音频，返回本次新完成的句子列表。"""
        if chunk is None or chunk.size == 0:
            return []
        self._pending = np.concatenate(
            [self._pending, np.asarray(chunk, dtype=np.float32)]
        )
        done: list[np.ndarray] = []
        while self._pending.size >= self.frame_len:
            frame = self._pending[: self.frame_len]
            self._pending = self._pending[self.frame_len :]
            segment = self._feed(frame)
            if segment is not None:
                done.append(segment)
        return done

    def flush(self) -> list[np.ndarray]:
        """停止时把缓冲里剩下的语音吐出来。"""
        if self._active and self._buf:
            segment = self._finalize()
            return [segment] if segment is not None else []
        self._reset()
        return []

    def _is_speech(self, frame: np.ndarray) -> bool:
        pcm = np.clip(frame, -1.0, 1.0)
        return self.vad.is_speech(
            (pcm * 32767.0).astype(np.int16).tobytes(), self.sample_rate
        )

    def _feed(self, frame: np.ndarray):
        speech = self._is_speech(frame)

        if not self._active:
            self._pre.append(frame)
            if speech:
                self._speech_run += 1
                if self._speech_run >= self.start_frames:
                    self._active = True
                    self._buf = list(self._pre)
                    self._pre.clear()
                    self._silence_run = 0
            else:
                self._speech_run = 0
            return None

        self._buf.append(frame)
        if speech:
            self._silence_run = 0
        else:
            self._silence_run += 1

        if len(self._buf) >= self.max_frames:
            return self._finalize()
        if self._silence_run >= self.silence_frames_limit:
            return self._finalize()
        return None

    def _finalize(self):
        audio = (
            np.concatenate(self._buf)
            if self._buf
            else np.zeros(0, dtype=np.float32)
        )
        tail = min(self._silence_run, len(self._buf))
        if tail:
            audio = audio[: len(audio) - tail * self.frame_len]

        self._reset()

        if audio.size < int(self.min_frames * self.frame_len * 0.5):
            return None
        return audio

    def _reset(self) -> None:
        self._buf = []
        self._active = False
        self._speech_run = 0
        self._silence_run = 0
        self._pre.clear()
