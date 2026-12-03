"""ES-18P 足底压力传感器数据解析与标定换算。

协议来源：《ES-18P通信协议手册》V1.5。纯函数式，无 I/O 副作用。

关键事实（来自手册，勿"修正"）：
- 0xAA 帧共 39 字节：帧头 + 脚位(0x01左/0x02右) + 18×大端 uint16 + 校验和
- 校验和 = byte[0..37] 算术和低 8 位
- 帧内**无时间戳**，timestamp_ms 由上位机按 SETT 周期分配
- 24 点采集映射为 18 点上传（P0←[22], P1←[23], ...）
- 压力换算用的是 1/r，不是 r；逐点标定存的是 1/r0
- 电阻输出模式 SETO=R 输出的是 r×10（测量电阻），不是 1/r
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

FRAME_LEN = 39
HEADER = 0xAA
FOOT_LEFT = 0x01
FOOT_RIGHT = 0x02
N_POINTS = 18

# 压力换算系数（手册 4.1）：y = K/r - B。K 与 r 的单位由厂家标定表决定。
DEFAULT_GAIN = 452137.0
DEFAULT_OFFSET = 800.0

# 24 点逻辑下标 -> 18 点上传序列（手册 7.2）。用于从 24 通道原始数据重建 P0..P17。
SOURCE_INDEX_24_TO_18 = (22, 23, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5)

# 按 P 编号的足部分区（串口版上位机手册 6.3）
REGION_SLICES = {
    "forefoot": slice(0, 6),   # p00..p05 前掌及趾区
    "midfoot": slice(6, 12),   # p06..p11 中足弓区
    "hindfoot": slice(12, 18),  # p12..p17 足跟及后掌区
}

# 逐点标定死区（手册 4.5）：0 < y < 20 输出 0；曲线模式死区为 3 g
DEADBAND_PER_POINT_G = 20.0
DEADBAND_CURVE_G = 3.0

# 串扰抑制参数（手册 4.6）
CROSSTALK_PEAK_MIN_G = 120.0
CROSSTALK_RATIO = 0.06
CROSSTALK_ABS_MAX_G = 100.0


@dataclass(frozen=True)
class Frame:
    """一帧解析结果。timestamp_ms 由上层分配——帧内不含时间。"""

    timestamp_ms: int
    foot: str  # "left" / "right"
    values: np.ndarray  # 18 点原始 uint16
    checksum_ok: bool = True

    @property
    def is_left(self) -> bool:
        return self.foot == "left"


def checksum(frame: bytes) -> int:
    """byte[0..37] 算术和低 8 位（手册 7.4）。"""
    # 调用方常在追加校验位之前对前缀求校验，故下限是 FRAME_LEN-1
    if len(frame) < FRAME_LEN - 1:
        raise ValueError(f"frame too short: {len(frame)} < {FRAME_LEN - 1}")
    return sum(frame[: FRAME_LEN - 1]) & 0xFF


def parse_frame(buf: bytes, timestamp_ms: int, *, verify: bool = True) -> Frame:
    """解析单个 39 字节帧。校验失败抛 ValueError。"""
    if len(buf) != FRAME_LEN:
        raise ValueError(f"expected {FRAME_LEN} bytes, got {len(buf)}")
    if buf[0] != HEADER:
        raise ValueError(f"bad header 0x{buf[0]:02X}")
    if buf[1] not in (FOOT_LEFT, FOOT_RIGHT):
        raise ValueError(f"bad foot byte 0x{buf[1]:02X}")
    if verify and checksum(buf) != buf[FRAME_LEN - 1]:
        raise ValueError(f"checksum mismatch: got {buf[FRAME_LEN - 1]:02X}, want {checksum(buf):02X}")
    values = np.frombuffer(buf, dtype=">u2", count=N_POINTS, offset=2).astype(np.float64)
    return Frame(timestamp_ms, "left" if buf[1] == FOOT_LEFT else "right", values)


def find_frames(stream: bytes, *, verify: bool = True) -> list[bytes]:
    """从字节流中提取所有合法帧。同步条件：0xAA 且下一字节 0x01/0x02（手册 7.3）。

    非平凡点：0xAA 可能出现在压力值里，因此必须同时校验 foot 字节和 checksum。
    """
    out: list[bytes] = []
    i = 0
    n = len(stream)
    while i + FRAME_LEN <= n:
        if stream[i] == HEADER and stream[i + 1] in (FOOT_LEFT, FOOT_RIGHT):
            candidate = stream[i : i + FRAME_LEN]
            if not verify or checksum(candidate) == candidate[FRAME_LEN - 1]:
                out.append(candidate)
                i += FRAME_LEN  # 跳过整帧，避免帧内 0xAA 误命中
                continue
        i += 1
    return out


def parse_stream(stream: bytes, period_ms: int, *, verify: bool = True) -> list[Frame]:
    """解析字节流并按 SETT 周期分配时间戳（手册 7.5 / 上位机手册 6.4）。

    注意：真实上位机在接收线程打戳，突发多帧按 period_ms 回推间隔避免撞车；
    这里按流中顺序等间隔分配，适用于离线解析已保存的纯数据流。
    """
    return [
        parse_frame(raw, i * period_ms, verify=verify)
        for i, raw in enumerate(find_frames(stream, verify=verify))
    ]


def resistance_kohm(raw: np.ndarray) -> np.ndarray:
    """SETO=R 模式：帧内值 = r×10，除以 10 得测量电阻 r（kΩ）。"""
    return np.asarray(raw, dtype=np.float64) / 10.0


def pressure_curve(r_kohm: np.ndarray, gain: float = DEFAULT_GAIN, offset: float = DEFAULT_OFFSET) -> np.ndarray:
    """曲线模式（未 SETZ=A）：y = gain × (1/r) − offset，死区 3 g。"""
    y = np.asarray(gain) / np.asarray(r_kohm) - offset
    y[(y > 0) & (y < DEADBAND_CURVE_G)] = 0.0
    return np.maximum(y, 0.0)


def pressure_per_point(
    r_kohm: np.ndarray,
    r0_kohm: np.ndarray,
    gain: float = DEFAULT_GAIN,
    scale: float = 1.0,
    suppress_crosstalk: bool = True,
) -> np.ndarray:
    """逐点标定模式（SETZ=A 后）：y = gain × (1/r − 1/r0) × scale。

    scale 对应 SETK 压力修正系数。死区 20 g。可选固件侧串扰抑制的数值等价实现。
    """
    r = np.asarray(r_kohm, dtype=np.float64)
    r0 = np.asarray(r0_kohm, dtype=np.float64)
    y = gain * (1.0 / r - 1.0 / r0) * scale
    y[(y > 0) & (y < DEADBAND_PER_POINT_G)] = 0.0
    y = np.maximum(y, 0.0)

    if suppress_crosstalk and y.size:
        # 条件1：曲线模式下绝对值仍在全局无载线以下 -> 视为耦合，置 0
        below_global = (gain / r - DEFAULT_OFFSET) < 0
        y[below_global & (y > 0)] = 0.0
        # 条件2：整帧峰值 >= 120g 时，其余点 < 峰值 6% 且 < 100g -> 置 0
        peak = float(np.max(y))
        if peak >= CROSSTALK_PEAK_MIN_G:
            small = (y < peak * CROSSTALK_RATIO) & (y < CROSSTALK_ABS_MAX_G)
            y[small] = 0.0
    return y


def fit_calibration(r_kohm: Iterable[float], force_g: Iterable[float]):
    """用厂家压力曲线表拟合 y = K/r − B，返回 (gain, offset, r2, residual)。

    标定表来源：足底压力传感器压力曲线.xlsx（20 组 R/kΩ ↔ F/g）。
    """
    r = np.asarray(list(r_kohm), dtype=np.float64)
    f = np.asarray(list(force_g), dtype=np.float64)
    inv_r = 1.0 / r
    a, b = np.polyfit(inv_r, f, 1)
    pred = a * inv_r + b
    ss_res = float(np.sum((f - pred) ** 2))
    ss_tot = float(np.sum((f - f.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(a), float(b), r2, np.asarray(f - pred)


def region_pressure(p: np.ndarray) -> dict[str, float]:
    """按足部分区汇总压力（g）：前掌 / 足弓 / 足跟 / 全脚。"""
    return {
        "forefoot": float(np.sum(p[REGION_SLICES["forefoot"]])),
        "midfoot": float(np.sum(p[REGION_SLICES["midfoot"]])),
        "hindfoot": float(np.sum(p[REGION_SLICES["hindfoot"]])),
        "total": float(np.sum(p)),
    }


def center_of_pressure(p: np.ndarray) -> tuple[float, float]:
    """压力中心（P 编号空间，非物理坐标）。

    手册只给测点编号映射，不给各点物理 (x,y) 坐标；这里用 P0..P17 的
    网格序号作近似坐标。如需厘米级 COP，须用尺寸图补测点物理坐标。
    返回 (longitudinal, lateral)：纵向 0=前掌端 1=足跟端，横向归一到 [0,1]。
    """
    p = np.asarray(p, dtype=np.float64)
    # 手册映射顺序：P0..P5 前掌, P6..P11 足弓, P12..P17 足跟 -> 纵向 0..1
    long_coord = np.repeat([0.0, 0.5, 1.0], 6)
    # 18 点按 6 组×3 列的排列近似横向位置
    lat_coord = np.tile([0.0, 0.5, 1.0], 6)
    total = float(np.sum(p))
    if total <= 0:
        return (float("nan"), float("nan"))
    return (float(np.dot(p, long_coord) / total), float(np.dot(p, lat_coord) / total))
