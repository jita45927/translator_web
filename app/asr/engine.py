"""faster-whisper 识别引擎，GPU/CPU 自适应。

GTX 1070（Pascal 架构）的 fp16 吞吐极差，因此 CUDA 下固定用 float32；
CPU 下用 int8 量化。
"""
from __future__ import annotations

import os
import sys

# 国内环境默认走 HuggingFace 镜像，用户已显式设置则不覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# xet 传输在部分镜像上会长时间卡住，改用普通下载
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np


def _register_nvidia_dll_dirs() -> None:
    """如果通过 pip 安装了 nvidia-* 运行库，把它们加进 DLL 搜索路径。"""
    if sys.platform != "win32":
        return
    import site
    import glob

    roots = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    found = []
    for root in roots:
        pattern = os.path.join(root, "nvidia", "*", "bin")
        for path in glob.glob(pattern):
            found.append(path)
            try:
                os.add_dll_directory(path)
            except Exception:
                pass
    if found:
        # 同时写进 PATH，保证 DLL 之间的相互依赖也能被找到
        os.environ["PATH"] = os.pathsep.join(found) + os.pathsep + os.environ.get("PATH", "")


class ASRError(RuntimeError):
    """识别相关异常。"""


class WhisperASR:
    def __init__(
        self,
        model_name: str = "small.en",
        device: str = "auto",
        language: str = "en",
        logger=None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.language = language
        self.log = logger or (lambda _msg: None)
        self._model = None
        self.active_device = ""

    def load(self) -> None:
        if self._model is not None:
            return
        _register_nvidia_dll_dirs()
        from faster_whisper import WhisperModel

        if self.device == "cpu":
            candidates = [("cpu", "int8")]
        else:
            # 即使是手动指定显卡，失败时也退回 CPU，避免整个程序不可用
            candidates = [("cuda", "float32"), ("cpu", "int8")]

        last_error: Exception | None = None
        for dev, compute_type in candidates:
            try:
                model = WhisperModel(
                    self.model_name, device=dev, compute_type=compute_type
                )
                # CUDA 的库是懒加载的，必须真正推理一次才能确认可用
                self._model = model
                self._warmup()
                self.active_device = dev
                self.log(f"识别模型已加载：{self.model_name} / {dev} / {compute_type}")
                return
            except Exception as exc:
                self._model = None
                last_error = exc
                if dev == "cuda":
                    self.log(
                        f"显卡推理不可用（{exc}）。如需 GPU 加速，请安装 CUDA 12 与 cuDNN 9"
                    )
                else:
                    self.log(f"加载 {dev} 失败：{exc}")

        raise ASRError(f"识别模型加载失败：{last_error}")

    def _warmup(self) -> None:
        """用 1 秒静音跑一次推理，强制加载后端依赖库。"""
        dummy = np.zeros(16000, dtype=np.float32)
        segments, _ = self._model.transcribe(
            dummy,
            language=self.language,
            beam_size=1,
            vad_filter=False,
            without_timestamps=True,
        )
        list(segments)

    def transcribe(self, pcm: np.ndarray) -> str:
        if self._model is None:
            self.load()
        audio = np.ascontiguousarray(pcm, dtype=np.float32)
        try:
            segments, _info = self._model.transcribe(
                audio,
                language=self.language,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,  # 断句已在前面做过了
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            texts = [seg.text.strip() for seg in segments if seg.text.strip()]
            return " ".join(texts).strip()
        except Exception as exc:
            if self.active_device == "cuda" and self.device != "cpu":
                # 运行中显卡库异常，降级到 CPU 重试一次
                self.log(f"显卡推理中断，切换到 CPU：{exc}")
                self.device = "cpu"
                self._model = None
                self.load()
                return self.transcribe(pcm)
            raise
