"""合成步态信号生成器——用于算法自检和无硬件时的演示。

合成数据必须明确标注为 SYNTHETIC，不得当作实测结果。
"""
from __future__ import annotations

import numpy as np

from es18p import Frame


def synth_gait_frames(
    *,
    n_steps: int = 12,
    period_ms: int = 50,
    stance_ms: int = 350,
    cadence_spm: int = 110,
    peak_g: float = 30000.0,
    body_weight_g: float = 70000.0,
    noise_g: float = 300.0,
    seed: int = 42,
) -> list[Frame]:
    """生成左右交替的 M 形足底压力曲线（跟峰-中谷-掌峰）。

    返回帧列表，p00..p17 为压力值（g），可直接喂 extract_gait。
    """
    rng = np.random.default_rng(seed)
    stride_ms = 60000.0 / cadence_spm  # 同脚相邻着地间隔
    step_ms = stride_ms / 2.0
    total_ms = int(n_steps * step_ms + stride_ms)
    t = np.arange(0, total_ms, period_ms, dtype=np.float64)

    frames: list[Frame] = []
    stance_frac = stance_ms / stride_ms

    for foot, foot_byte in (("left", 0x01), ("right", 0x02)):
        phase_offset = 0.0 if foot == "left" else step_ms
        # 每次着地的起始时刻
        starts = np.arange(-phase_offset, total_ms + stride_ms, stride_ms)
        total = np.zeros_like(t)
        for s in starts:
            u = (t - s) / stance_ms
            in_stance = (u >= 0) & (u <= 1)
            # 双峰 M 形：跟峰 u=0.15，掌峰 u=0.80，中间谷
            m = (
                0.75 * np.exp(-((u - 0.15) / 0.13) ** 2)
                + 1.0 * np.exp(-((u - 0.80) / 0.16) ** 2)
                + 0.18
            )
            total[in_stance] += peak_g * m[in_stance]
        total += rng.normal(0, noise_g, size=t.size)
        total = np.maximum(total, 0)
        total[total < 0.01 * body_weight_g] = 0.0

        # 分布到 18 点：前掌 6 点占 0.5，足弓 6 点占 0.08，足跟 6 点占 0.42
        weights = np.array([0.5 / 6] * 6 + [0.08 / 6] * 6 + [0.42 / 6] * 6)
        for i, ts in enumerate(t):
            p = total[i] * weights * (1 + rng.normal(0, 0.05, 18))
            p = np.maximum(p, 0)
            frames.append(
                Frame(
                    timestamp_ms=float(ts),
                    foot=foot,
                    values=p,
                )
            )

    frames.sort(key=lambda f: f.timestamp_ms)
    return frames


def synth_raw_bytes(*, n_frames: int = 20, period_ms: int = 50, seed: int = 7) -> bytes:
    """生成原始 0xAA 二进制帧流，用于验证解析/校验/帧同步。"""
    from es18p import HEADER, FOOT_LEFT, FOOT_RIGHT, checksum

    rng = np.random.default_rng(seed)
    out = bytearray()
    for i in range(n_frames):
        foot = FOOT_LEFT if i % 2 == 0 else FOOT_RIGHT
        vals = rng.integers(0, 2000, size=18)
        frame = bytearray([HEADER, foot])
        for v in vals:
            frame.extend(int(v).to_bytes(2, "big"))
        frame.append(checksum(bytes(frame)))
        out.extend(frame)
    return bytes(out)
