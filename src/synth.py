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
    """生成左右交替的足底压力曲线，各分区**不同相位**。

    关键：足跟区峰值在支撑早期（u≈0.15）、前掌区在晚期（u≈0.80）、足弓居中。
    这样 CoP 才会真的从足跟迁移到前掌——若像早期版本那样所有点同相位，
    CoP 轨迹恒在中心不动，`cop_ap_travel` 和触地模式都没法自检。

    分区权重按 POINT_ROW 分配：足跟 4 点共 0.42、足弓 6 点共 0.12、前掌 8 点共 0.46，
    合计 1.0，保证 18 点总和仍等于该时刻的总体力。

    返回帧列表，p00..p17 为压力值（g），可直接喂 extract_gait。

    步频定义：cadence_spm 是**每分钟步数**。一步 = 相邻两次着地（左右交替）
    的间隔；一个步态周期 (stride) = 同一只脚两次着地 = 2 步。
    所以 step_ms = 60000/cadence，stride_ms = 2 × step_ms。
    旧版把 stride 直接当 60000/cadence，生成的数据实际步频是标称值的两倍。
    """
    rng = np.random.default_rng(seed)
    step_ms = 60000.0 / cadence_spm
    stride_ms = 2.0 * step_ms
    total_ms = int(n_steps * step_ms + stride_ms)
    t = np.arange(0, total_ms, period_ms, dtype=np.float64)

    # 分区 -> (相位中心, 宽度, 组总权重, 组内点数)
    from es18p import POINT_ROW

    def point_weight(p: int) -> tuple[float, float, float]:
        r = POINT_ROW[p]
        if r <= 1:      # 足跟
            return 0.15, 0.13, 0.42 / 4
        if r <= 3:      # 足弓
            return 0.48, 0.20, 0.12 / 6
        return 0.80, 0.16, 0.46 / 8  # 前掌

    frames: list[Frame] = []
    for foot, phase_offset in (("left", 0.0), ("right", step_ms)):
        starts = np.arange(-phase_offset, total_ms + stride_ms, stride_ms)
        mat = np.zeros((t.size, 18))
        for s in starts:
            u = (t - s) / stance_ms
            ins = (u >= 0) & (u <= 1)
            if not ins.any():
                continue
            uu = np.clip(u, 0.0, 1.0)
            for p in range(18):
                mu, sigma, w = point_weight(p)
                mat[:, p] += np.where(ins, peak_g * w * (np.exp(-((uu - mu) / sigma) ** 2) + 0.10), 0.0)

        # 噪声只加在**有载荷**的帧上：真实传感器在摆动相输出 0（死区截断），
        # 若对空载帧也叠加噪声，18 通道噪声求和后整流恒为正，
        # 总力会在 2000 g 上下乱跳，足以反复越过释放阈值 -> 支撑相被拉成好几秒。
        noise = rng.normal(0, noise_g, size=mat.shape) * (mat > 0)
        rowsum_clean = mat.sum(axis=1)
        mat = np.maximum(mat + noise, 0)
        mat[rowsum_clean < 0.01 * body_weight_g] = 0.0

        for i, ts in enumerate(t):
            frames.append(Frame(timestamp_ms=float(ts), foot=foot, values=mat[i]))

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
