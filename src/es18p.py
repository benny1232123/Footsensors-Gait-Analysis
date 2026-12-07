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

# 24 点逻辑下标 -> 18 点上传序列（通信协议手册 7.2）。用于从 24 通道原始数据重建 P0..P17。
SOURCE_INDEX_24_TO_18 = (22, 23, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5)

# ---- 24 点阵列的物理布局（关键，勿按 P 序号顺序切段）----
# 阵列是 4 列 × 6 行、**列优先**编号：idx = col * 6 + row，因此 row = idx % 6，col = idx // 6。
# 依据两条：
#   1) 手册 7.2 的映射表本身是跳序的（P0←[22] P2←[12] P10←[8] …），
#      24 点里 0,1,18,19,20,21 六个被跳过（正好是外侧足弓与内侧足跟/足弓处不贴点）。
#   2) 实测反推（data/test_2139_2141.csv，15890 帧）：按本布局分组后，
#      各点「支撑期峰值相对时刻」随 row 严格单调递增——
#      row0=0.35（足跟触地最早）… row5=0.63（前掌蹬离最晚），18/18 点无例外。
#      若改按 idx//4 解释，同组内峰值时刻跨越 0.36~0.62，自相矛盾。
# row0 = 足跟端，row5 = 前掌/趾端；col0..col3 为横向（哪侧待按压试验确认）。
POINT_ROW = tuple(idx % 6 for idx in SOURCE_INDEX_24_TO_18)   # 0=足跟 … 5=前掌
POINT_COL = tuple(idx // 6 for idx in SOURCE_INDEX_24_TO_18)  # 0..3 横向
N_ROWS = 6
N_COLS = 4

# 按 row 分区的足部解剖区。点数 4/6/8 —— 足跟点最少（该处阵列本就稀疏），
# 与"前掌承重面积大"一致。
REGION_POINTS = {
    "hindfoot": tuple(p for p in range(N_POINTS) if POINT_ROW[p] <= 1),
    "midfoot": tuple(p for p in range(N_POINTS) if 2 <= POINT_ROW[p] <= 3),
    "forefoot": tuple(p for p in range(N_POINTS) if POINT_ROW[p] >= 4),
}
# 兼容旧调用方：按 P 序号切段的写法已废弃，保留属性名指向点元组。
REGION_SLICES = REGION_POINTS

# 逐点标定死区（手册 4.5）：0 < y < 20 输出 0；曲线模式死区为 3 g
DEADBAND_PER_POINT_G = 20.0
DEADBAND_CURVE_G = 3.0

# 串扰抑制参数（手册 4.6）
CROSSTALK_PEAK_MIN_G = 120.0
CROSSTALK_RATIO = 0.06
CROSSTALK_ABS_MAX_G = 100.0


@dataclass(frozen=True)
class Frame:
    """一帧解析结果。timestamp_ms 由上层分配——帧内不含时间。

    values 的量纲随来源而定：
      - 原始二进制/电阻模式：uint16 原始值（SETO=R 时是 r×10，单位 0.1 kΩ）
      - 上位机导出的 Excel/CSV：已按 SETZ=A 逐点标定换算好的**克力 (gf)**

    interpolated=True 表示该帧是 quality.bridge_short_gaps 线性插值补出来的，
    不是真实采样；任何事件时刻（IC/TO）都必须追溯到非插值帧。
    """

    timestamp_ms: int
    foot: str  # "left" / "right"
    values: np.ndarray  # 18 点：原始 uint16 或已标定 gf
    checksum_ok: bool = True
    interpolated: bool = False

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


def parse_stream(
    stream: bytes, period_ms: int, *, verify: bool = True, timestamp_basis: str = "per_foot"
) -> list[Frame]:
    """解析字节流并分配时间戳。

    timestamp_basis:
      - "per_foot"（默认）：SETT 是**单脚**采样周期（实测 SETT=20 时同脚间隔 19 ms），
        于是双脚交替上传时同一条流里相邻帧只隔 period/2。按脚各计一个计数器，
        时间轴才与设备采样时刻一致。
      - "stream"：按全流顺序 i*period 分配（旧行为）。仅当流中只有一只脚、
        或确认 SETT 是"每条记录"的周期时才用。

    注意：真实上位机在接收线程打戳，丢包后本函数无法还原真实时刻；
    离线解析已保存的纯数据流时，这个时间轴是**标称**的，丢包会使其压缩。
    """
    raws = find_frames(stream, verify=verify)
    if timestamp_basis not in ("per_foot", "stream"):
        raise ValueError(f"timestamp_basis 只能是 per_foot / stream，收到 {timestamp_basis!r}")
    counters = {"left": 0, "right": 0}
    out: list[Frame] = []
    for i, raw in enumerate(raws):
        foot = "left" if raw[1] == FOOT_LEFT else "right"
        if timestamp_basis == "per_foot":
            ts = counters[foot] * period_ms
            counters[foot] += 1
        else:
            ts = i * period_ms
        out.append(parse_frame(raw, ts, verify=verify))
    return out


def resistance_kohm(raw: np.ndarray) -> np.ndarray:
    """SETO=R 模式：帧内值 = r×10，除以 10 得测量电阻 r（kΩ）。"""
    return np.asarray(raw, dtype=np.float64) / 10.0


def pressure_curve(r_kohm: np.ndarray, gain: float = DEFAULT_GAIN, offset: float = DEFAULT_OFFSET) -> np.ndarray:
    """曲线模式（未 SETZ=A）：y = gain × (1/r) − offset，死区 3 g。

    r ≤ 0 是无效测量（未接、断线、短路），按无载输出 0，不做除零。
    输出量纲为克力 (gf)，不是压强 (Pa)——本设备不提供受力面积，无法换算 Pa。
    """
    r = np.asarray(r_kohm, dtype=np.float64)
    ok = r > 0
    safe = np.where(ok, r, 1.0)
    y = np.where(ok, gain / safe - offset, 0.0)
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
    r 或 r0 ≤ 0 视为无效测量，该点输出 0（不做除零）。
    """
    r = np.asarray(r_kohm, dtype=np.float64)
    r0 = np.asarray(r0_kohm, dtype=np.float64)
    ok = (r > 0) & (r0 > 0)
    safe_r = np.where(ok, r, 1.0)
    safe_r0 = np.where(ok, r0, 1.0)
    y = np.where(ok, gain * (1.0 / safe_r - 1.0 / safe_r0) * scale, 0.0)
    y[(y > 0) & (y < DEADBAND_PER_POINT_G)] = 0.0
    y = np.maximum(y, 0.0)

    if suppress_crosstalk and y.size:
        # 条件1：曲线模式下绝对值仍在全局无载线以下 -> 视为耦合，置 0
        below_global = (gain / safe_r - DEFAULT_OFFSET) < 0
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


def trapz_gap_safe(t, v, *, gap_limit: float | None = None) -> float:
    """分段梯形积分：跳过超过 gap_limit 的相邻间隔，不跨缺口伪造面积。

    为什么不用 np.trapezoid：它会跨过 200–500 ms 的缺口按直线补面积，
    等于把"没有数据的时段"当成"力按线性变化"，系统性污染冲量与负荷类指标。
    这里只累加有相邻采样的区间，缺口处直接断开——结果是**低估**而不是虚构，
    调用方应同时记录缺口大小，判断低估是否可接受。
    """
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if t.size < 2:
        return 0.0
    d = np.diff(t)
    if gap_limit is None:
        pos = d[d > 0]
        gap_limit = 3.0 * float(np.median(pos)) if pos.size else float("inf")
    ok = (d > 0) & (d <= gap_limit)
    if not ok.any():
        return 0.0
    return float(np.sum((v[1:] + v[:-1]) / 2.0 * d * ok))


def region_pressure(p: np.ndarray) -> dict[str, float]:
    """按足部分区汇总压力（g）：前掌 / 足弓 / 足跟 / 全脚。

    分区依据 24 点阵列的行号（见 POINT_ROW），不是 P 序号的连续切段。
    """
    p = np.asarray(p, dtype=np.float64)
    out = {name: float(np.sum(p[list(pts)])) for name, pts in REGION_POINTS.items()}
    out["total"] = float(np.sum(p))
    return out


def arch_index(p: np.ndarray) -> float:
    """足弓指数（Cavanagh & Rodgers 1986 定义）：中足 / 全足。

    人体测量学判读：<0.21 高足弓；0.21–0.26 正常；>0.26 扁平足。
    注意：本设备中足以 row2–row3 近似，与足印法（足印长度三等分的中间段）
    不是同一测量口径，数值只能做**同设备纵向对比**，不可直接套外部常模。
    """
    r = region_pressure(p)
    return r["midfoot"] / r["total"] if r["total"] > 0 else float("nan")


def center_of_pressure(p: np.ndarray) -> tuple[float, float]:
    """压力中心（归一化坐标）。

    用 24 点阵列的真实行/列号计算，不再用"P 序号均分"的近似（那会把跳序的
    P 编号当成有序空间布局，导致 CoP 系统性偏移）。
    返回 (longitudinal, lateral)：纵向 0=前掌端 1=足跟端，横向归一到 [0,1]。
    未换算为毫米——手册只给测点编号，不给各点物理坐标；临床判读需先补测
    点位间距（见尺寸图），否则只能做同被试/同设备的相对比较。
    """
    p = np.asarray(p, dtype=np.float64)
    total = float(np.sum(p))
    if total <= 0:
        return (float("nan"), float("nan"))
    long_coord = 1.0 - np.asarray(POINT_ROW, dtype=np.float64) / (N_ROWS - 1)  # row0(足跟)->1
    lat_coord = np.asarray(POINT_COL, dtype=np.float64) / (N_COLS - 1)
    return (float(np.dot(p, long_coord) / total), float(np.dot(p, lat_coord) / total))
