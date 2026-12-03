"""翻译层：在线 API（OpenAI 兼容）与本地 Ollama 双模式。

两种模式共用同一个 translate(text) -> str 接口，
上层管线不关心用的是哪一个。
"""
from __future__ import annotations

import json

import requests

SYSTEM_PROMPT = (
    "你是专业的英译中字幕翻译。把用户给出的英文翻译成简体中文。"
    "要求：只输出译文本身，不要解释、不要加引号、不要附带英文原文；"
    "保持口语自然、简洁，适合作为视频字幕；专有名词使用通用中文译名。"
)


class TranslationError(RuntimeError):
    """翻译相关异常。"""


class BaseTranslator:
    name = "base"

    def translate(self, text: str) -> str:
        raise NotImplementedError


def _clean(text: str) -> str:
    return text.strip().strip('"').strip("“”").strip()


class APITranslator(BaseTranslator):
    """任意 OpenAI 兼容的 /chat/completions 接口。"""

    name = "api"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 20):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or "deepseek-chat"
        self.timeout = timeout

    def translate(self, text: str) -> str:
        if not self.base_url or not self.api_key:
            raise TranslationError("API 地址或密钥未填写")
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "temperature": 0.2,
            "max_tokens": 512,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = requests.post(
                url, headers=headers, data=json.dumps(payload), timeout=self.timeout
            )
        except Exception as exc:
            raise TranslationError(f"请求失败：{exc}") from exc
        if resp.status_code != 200:
            raise TranslationError(f"接口返回 {resp.status_code}：{resp.text[:200]}")
        try:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise TranslationError(f"返回格式异常：{exc}") from exc
        return _clean(content)


class OllamaTranslator(BaseTranslator):
    """本地 Ollama，默认关闭思考模式以保证低延迟。"""

    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: int = 30):
        self.base_url = (base_url or "http://127.0.0.1:11434").rstrip("/")
        self.model = model or "qwen3:4b"
        self.timeout = timeout

    def translate(self, text: str) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2, "num_predict": 256},
        }
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            if resp.status_code == 400:
                # 部分模型不支持 think 参数，去掉后重试一次
                payload.pop("think", None)
                resp = requests.post(url, json=payload, timeout=self.timeout)
        except Exception as exc:
            raise TranslationError(f"无法连接 Ollama：{exc}") from exc
        if resp.status_code == 404:
            raise TranslationError(
                f"Ollama 中找不到模型 {self.model}，请先执行：ollama pull {self.model}"
            )
        if resp.status_code != 200:
            raise TranslationError(
                f"Ollama 返回 {resp.status_code}：{resp.text[:200]}"
            )
        try:
            data = resp.json()
            content = data["message"]["content"]
        except Exception as exc:
            raise TranslationError(f"返回格式异常：{exc}") from exc
        return _clean(content)


def build_translator(cfg: dict) -> BaseTranslator:
    mode = cfg.get("mode", "local")
    if mode == "api":
        api = cfg.get("api", {})
        return APITranslator(
            api.get("base_url", ""), api.get("api_key", ""), api.get("model", "")
        )
    local = cfg.get("local", {})
    return OllamaTranslator(local.get("base_url", ""), local.get("model", ""))
