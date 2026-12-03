"""用基频（F0）粗估说话人性别，供将来配音选男声/女声。

只是启发式判断：取出句子里有声帧的基频中位数，
低于 165Hz 判为男声，否则女声；有效帧太少则返回 None。
"""
from __future__ import annotations

import numpy as np

MALE_THRESHOLD_HZ = 165.0


def estimate_gender(pcm: np.ndarray, sample_rate: int = 16000) -> str | None:
    if pcm is None or pcm.size < sample_rate * 0.3:
        return None

    frame = int(sample_rate * 0.04)  # 40ms
    hop = int(sample_rate * 0.02)  # 20ms
    low_lag = max(1, int(sample_rate / 320))  # 320Hz 上限
    high_lag = min(frame - 1, int(sample_rate / 70))  # 70Hz 下限

    f0s: list[float] = []
    for start in range(0, max(1, pcm.size - frame), hop):
        piece = pcm[start : start + frame]
        if piece.size < frame:
            break
        if float(np.sqrt(np.mean(piece**2))) < 0.01:
            continue

        piece = piece - piece.mean()
        corr = np.correlate(piece, piece, mode="full")[frame - 1 :]
        if corr[0] <= 0:
            continue
        corr = corr / corr[0]
        if high_lag <= low_lag:
            continue

        peak = low_lag + int(np.argmax(corr[low_lag:high_lag]))
        if corr[peak] < 0.3:  # 相关性太低，视为噪声帧
            continue
        f0s.append(sample_rate / peak)

    if len(f0s) < 3:
        return None
    return "male" if float(np.median(f0s)) < MALE_THRESHOLD_HZ else "female"
