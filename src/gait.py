"""步态事件检测与参数提取。

设计原则（基于论文调研）：
1. 压力鞋垫**直接可测**：时间参数（支撑/摆动/步时/步频/双支撑）、压力分布、
   峰值压力、压力时间积分 PTI、CoP 轨迹。
2. 压力鞋垫**不能直接测**：步长、步幅、步宽——这些是空间参数，需要 IMU
   （ZUPT）或光学动捕/测力台。本模块对这些参数明确返回 None 并给出理由，
   禁止用"总力积分"之类的伪公式糊弄——那是加速度二次积分的活，力对时间
   积分得到的是冲量，不是位移。
3. 双脚时间戳：标准版左右脚独立打戳。跨脚时间参数（step time / 双支撑）
   在标准版上有 SETT 级不确定性；SyncTS 版才严格同步。报告里标注来源。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from config import GaitConfig
from es18p import Frame, center_of_pressure, region_pressure


@dataclass
class Contact:
    """一次足接触（支撑相）。"""

    foot: str
    start_ms: float
    end_ms: float
    peak_total_g: float
    peak_forefoot_g: float
    peak_hindfoot_g: float
    heel_off_ms: float | None = None  # 跟离地（压力中心前移）
    toe_off_ms: float | None = None   # 与前掌峰值对齐的近似离地时刻
    cop_start: tuple[float, float] = (float("nan"), float("nan"))
    cop_end: tuple[float, float] = (float("nan"), float("nan"))
    pti_g_ms: float = 0.0  # 压力时间积分

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


@dataclass
class GaitResult:
    """所有提取结果。None 表示物理上不可从纯压力数据得到。"""

    contacts: list[Contact] = field(default_factory=list)
    temporal: dict[str, float | None] = field(default_factory=dict)
    pressure: dict[str, float | None] = field(default_factory=dict)
    spatial: dict[str, float | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n_contacts": len(self.contacts),
            "temporal": self.temporal,
            "pressure": self.pressure,
            "spatial": self.spatial,
            "notes": self.notes,
            "contacts": [
                {
                    "foot": c.foot,
                    "start_ms": c.start_ms,
                    "end_ms": c.end_ms,
                    "duration_ms": c.duration_ms,
                    "heel_off_ms": c.heel_off_ms,
                    "peak_total_g": c.peak_total_g,
                    "pti_g_ms": c.pti_g_ms,
                }
                for c in self.contacts
            ],
        }


def detect_contacts(
    frames: list[Frame], config: GaitConfig = GaitConfig(), *, pressures: list[np.ndarray] | None = None
) -> list[Contact]:
    """按脚分别检测支撑相。滞回阈值避免阈值附近抖动导致重复触发。

    pressures 为逐帧压力值（g）。None 时直接用 Frame.values 当作已标定的压力。
    """
    if pressures is not None and len(pressures) != len(frames):
        raise ValueError("pressures length != frames length")

    per_foot: dict[str, list[tuple[int, Frame, np.ndarray]]] = {"left": [], "right": []}
    for i, f in enumerate(frames):
        p = np.asarray(pressures[i] if pressures is not None else f.values, dtype=np.float64)
        per_foot[f.foot].append((i, f, p))

    contacts: list[Contact] = []
    for foot, seq in per_foot.items():
        if not seq:
            continue
        contact_th = config.contact_frac_bw * config.body_weight_kg * 1000.0  # BW 比例 -> g
        release_th = config.release_frac_bw * config.body_weight_kg * 1000.0
        active = False
        start_idx = 0
        for local_idx, (_, f, p) in enumerate(seq):
            total = float(np.sum(p))
            if not active and total > contact_th:
                active = True
                start_idx = local_idx
            elif active and total < release_th:
                seg = seq[start_idx : local_idx + 1]  # 含离地帧；用逐脚局部索引
                if seg:
                    c = _build_contact(foot, seg, config)
                    if c is not None:
                        contacts.append(c)
                active = False

    contacts.sort(key=lambda c: c.start_ms)
    return contacts


def _build_contact(
    foot: str, seg: list[tuple[int, Frame, np.ndarray]], config: GaitConfig
) -> Contact | None:
    """从一段连续接触帧构造 Contact，含有效性过滤。"""
    durations = [f.timestamp_ms for _, f, _ in seg]
    t0, t1 = min(durations), max(durations)
    if not (config.min_stance_ms <= (t1 - t0) <= config.max_stance_ms):
        return None

    totals = np.array([float(np.sum(p)) for _, _, p in seg])
    fore = np.array([region_pressure(p)["forefoot"] for _, _, p in seg])
    hind = np.array([region_pressure(p)["hindfoot"] for _, _, p in seg])
    times = np.array([f.timestamp_ms for _, f, _ in seg], dtype=np.float64)

    peak_total = float(np.max(totals))
    peak_fore = float(np.max(fore))
    peak_hind = float(np.max(hind))

    # heel-off：足跟压力显著下降、前掌压力上升，取比值首次低于阈值的时刻。
    heel_off_ms = None
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = hind / np.maximum(fore, 1.0)
    idx = np.where(ratio < config.heel_forefoot_ratio)[0]
    if idx.size:
        heel_off_ms = float(times[idx[0]])

    # toe-off 近似：前掌峰值时刻（真正的 toe-off 需更高采样率或足尖独立测点）
    toe_off_ms = float(times[int(np.argmax(fore))]) if fore.size else None

    # CoP 首末必须取**有效承重帧**：接触段按设计含阈值穿越帧，离地瞬间只剩
    # 足跟残余压力（或全零），直接用 seg[0]/seg[-1] 会把 cop_end 拉到足跟端，
    # 使"从足跟移向前掌"的轨迹方向反转。
    load_ok = totals >= 0.10 * peak_total
    valid = [s for s, k in zip(seg, load_ok) if k] or seg
    cop0 = center_of_pressure(valid[0][2])
    cop1 = center_of_pressure(valid[-1][2])

    # PTI：梯形积分，单位 g·ms
    pti = float(np.trapezoid(totals, times)) if times.size > 1 else 0.0

    return Contact(
        foot=foot,
        start_ms=t0,
        end_ms=t1,
        peak_total_g=peak_total,
        peak_forefoot_g=peak_fore,
        peak_hindfoot_g=peak_hind,
        heel_off_ms=heel_off_ms,
        toe_off_ms=toe_off_ms,
        cop_start=cop0,
        cop_end=cop1,
        pti_g_ms=pti,
    )


def extract_gait(
    frames: list[Frame],
    config: GaitConfig = GaitConfig(),
    *,
    pressures: list[np.ndarray] | None = None,
    timestamp_version: str = "standard",
) -> GaitResult:
    """主入口：从帧序列提取全部参数。

    timestamp_version:
      - "standard" : 左右脚独立打戳（默认），跨脚参数有 SETT 级误差
      - "syncts"   : 同周期左右脚共用时间戳，跨脚参数可信
    """
    result = GaitResult()

    # 空间参数：无论是否有足够步数都要声明不可测，避免调用方误以为漏算
    result.spatial["step_length_m"] = None
    result.spatial["stride_length_m"] = None
    result.spatial["step_width_m"] = None
    result.spatial["walking_speed_mps"] = None
    result.notes.append(
        "步长/步幅/步宽/步速：纯压力鞋垫无法直接测量。压力对时间积分是冲量(g·ms)，"
        "不是位移。需外加 IMU(ZUPT) 或光学动捕/测力台，或用 10MWT 秒表测速度。"
    )
    if timestamp_version == "standard":
        result.temporal["step_time_mean_ms"] = None
        result.temporal["double_support_mean_ms"] = None
        result.notes.append(
            "标准版左右脚独立打戳：step time / 双支撑时间不可靠，已置 None；"
            "如需请用 SyncTS 同步时间戳版上位机重新采集"
        )

    result.contacts = detect_contacts(frames, config, pressures=pressures)

    if len(result.contacts) < config.min_valid_strides:
        result.notes.append(
            f"有效接触 {len(result.contacts)} 次 < {config.min_valid_strides}，统计不输出"
        )
        return result

    by_foot = {
        "left": [c for c in result.contacts if c.foot == "left"],
        "right": [c for c in result.contacts if c.foot == "right"],
    }

    # --- 时间参数（压力鞋垫的直接测量域）---
    stance_ms = [c.duration_ms for c in result.contacts]
    result.temporal["stance_time_mean_ms"] = float(np.mean(stance_ms))
    result.temporal["stance_time_std_ms"] = float(np.std(stance_ms, ddof=1)) if len(stance_ms) > 1 else 0.0

    # stride time：同脚相邻 contact 起点间隔
    stride_times: list[float] = []
    for foot in ("left", "right"):
        seq = by_foot[foot]
        for a, b in zip(seq, seq[1:]):
            dt = b.start_ms - a.start_ms
            if 0 < dt <= config.max_stride_ms:
                stride_times.append(dt)
    if stride_times:
        result.temporal["stride_time_mean_ms"] = float(np.mean(stride_times))
        result.temporal["stride_time_cv_pct"] = (
            float(np.std(stride_times, ddof=1) / np.mean(stride_times) * 100) if len(stride_times) > 1 else 0.0
        )
        result.temporal["cadence_spm"] = 60000.0 / float(np.mean(stride_times))

    # swing time：步周期 - 支撑时间（按同脚配对）
    swing_times: list[float] = []
    for foot in ("left", "right"):
        seq = by_foot[foot]
        for a, b in zip(seq, seq[1:]):
            dt = b.start_ms - a.start_ms
            if 0 < dt <= config.max_stride_ms:
                swing = dt - a.duration_ms
                if config.min_swing_ms <= swing <= config.max_swing_ms:
                    swing_times.append(swing)
    if swing_times:
        result.temporal["swing_time_mean_ms"] = float(np.mean(swing_times))
        result.temporal["duty_factor_pct"] = (
            result.temporal["stance_time_mean_ms"]
            / (result.temporal["stance_time_mean_ms"] + result.temporal["swing_time_mean_ms"])
            * 100
        )

    # step time 与双支撑：跨脚，依赖时间戳同步性
    if timestamp_version == "syncts":
        all_c = sorted(result.contacts, key=lambda c: c.start_ms)
        step_times = [b.start_ms - a.start_ms for a, b in zip(all_c, all_c[1:]) if a.foot != b.foot]
        step_times = [t for t in step_times if 0 < t <= config.max_stride_ms]
        if step_times:
            result.temporal["step_time_mean_ms"] = float(np.mean(step_times))
        doubles = [
            min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms)
            for a, b in zip(all_c, all_c[1:])
            if a.foot != b.foot
        ]
        doubles = [d for d in doubles if d > 0]
        if doubles:
            result.temporal["double_support_mean_ms"] = float(np.mean(doubles))
    # 左右对称性（支撑时间比）
    l_stance = [c.duration_ms for c in by_foot["left"]]
    r_stance = [c.duration_ms for c in by_foot["right"]]
    if l_stance and r_stance:
        result.temporal["stance_symmetry_ratio"] = float(np.mean(l_stance) / np.mean(r_stance))

    # heel-off 比例
    heel_offs = [c.heel_off_ms - c.start_ms for c in result.contacts if c.heel_off_ms is not None]
    if heel_offs:
        result.temporal["heel_off_fraction_mean"] = float(
            np.mean(np.array(heel_offs) / np.array([c.duration_ms for c in result.contacts if c.heel_off_ms is not None]))
        )

    # --- 压力参数 ---
    result.pressure["peak_total_g_mean"] = float(np.mean([c.peak_total_g for c in result.contacts]))
    result.pressure["peak_forefoot_g_mean"] = float(np.mean([c.peak_forefoot_g for c in result.contacts]))
    result.pressure["peak_hindfoot_g_mean"] = float(np.mean([c.peak_hindfoot_g for c in result.contacts]))
    result.pressure["pti_g_ms_mean"] = float(np.mean([c.pti_g_ms for c in result.contacts]))
    cop_excursions = []
    for c in result.contacts:
        if np.isfinite(c.cop_start[0]) and np.isfinite(c.cop_end[0]):
            cop_excursions.append(abs(c.cop_end[0] - c.cop_start[0]))
    if cop_excursions:
        result.pressure["cop_longitudinal_excursion_norm"] = float(np.mean(cop_excursions))
    result.pressure["cop_units"] = "P-index normalized (0=forefoot, 1=hindfoot); cm needs physical coords"

    return result


def combine_by_cycle(contacts: list[Contact], config: GaitConfig = GaitConfig()) -> list[dict]:
    """按左右脚交替配对成步态周期（仅 syncts 时间戳下有意义）。"""
    c = sorted(contacts, key=lambda x: x.start_ms)
    cycles = []
    for a, b in zip(c, c[1:]):
        if a.foot == b.foot:
            continue
        cycles.append(
            {
                "first_foot": a.foot,
                "cycle_start_ms": a.start_ms,
                "cycle_end_ms": b.end_ms,
                "stance_first_ms": a.duration_ms,
                "stance_second_ms": b.duration_ms,
                "step_time_ms": b.start_ms - a.start_ms,
            }
        )
    return cycles
