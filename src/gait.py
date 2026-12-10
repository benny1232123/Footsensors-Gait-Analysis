"""步态事件检测与参数提取。

设计原则（基于论文调研）：
1. 压力鞋垫**直接可测**：时间参数（支撑/摆动/步时/步频/双支撑）、压力分布、
   峰值压力、力-时间积分、CoP 轨迹。
2. 压力鞋垫**不能直接测**：步长、步幅、步宽——这些是空间参数，需要 IMU
   （ZUPT）或光学动捕/测力台。本模块对这些参数明确返回 None 并给出理由，
   禁止用"总力积分"之类的伪公式糊弄——力对时间积分得到的是冲量，不是位移。
3. 双脚时间戳：标准版左右脚独立打戳。跨脚时间参数（step time / 双支撑）
   在标准版上有 SETT 级不确定性；SyncTS 版才严格同步。报告里标注来源。

术语（定义问题曾在此踩坑，写死在注释里防再犯）：
- 一个**步态周期 (stride)** = 同一只脚两次着地之间的间隔 (IC→IC)，含 2 **步**。
- **步频 (cadence)** = 每分钟**步数** = 2 × 60 / stride_time。用 stride 直接取倒数
  得到的是"周期数/分"，只有真步频的一半。
- **TO (toe-off)** = 该脚卸载的时刻，本设备上只能取"最后一个承重帧"。
  前掌压力峰值**不是** TO（前掌峰值出现在支撑相中段），旧版把它们等同是错的。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config import GaitConfig
from es18p import Frame, center_of_pressure, region_pressure, trapz_gap_safe


@dataclass
class Contact:
    """一次足接触（支撑相）。

    压力类字段单位一律是**克力 (gf)**，不是压强。本设备不提供各点受力面积，
    无法换算 Pa；接触面积只能报"承重点数"，不能报 cm²。
    """

    foot: str
    start_ms: float
    end_ms: float
    peak_total_g: float
    peak_forefoot_g: float
    peak_hindfoot_g: float
    heel_off_ms: float | None = None          # 跟/掌力比翻转时刻
    forefoot_peak_ms: float | None = None     # 前掌峰值时刻（≠ TO）
    toe_off_ms: float | None = None           # 卸载时刻（最后一个承重帧）
    cop_start: tuple[float, float] = (float("nan"), float("nan"))
    cop_end: tuple[float, float] = (float("nan"), float("nan"))
    force_time_integral_gf_ms: float = 0.0    # 全脚合力对时间积分（冲量）
    n_frames: int = 0
    n_interpolated: int = 0                   # 其中由空隙插值补出的帧数
    max_gap_ms: float = 0.0                   # 段内最大帧间隔（用于识别跨缺口积分）
    cycle_pos: int = -1                       # 该脚第几次接触；断号说明有接触被剔除
    truncated_start: bool = False              # 序列起点即已承重 -> 真实起始未知
    truncated_end: bool = False                # 序列终点仍在承重 -> 真实卸载未知

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms

    @property
    def is_complete(self) -> bool:
        return not (self.truncated_start or self.truncated_end)

    @property
    def interpolated_frac(self) -> float:
        return self.n_interpolated / self.n_frames if self.n_frames else 0.0

    @property
    def pti_g_ms(self) -> float:
        """旧字段名兼容：**全脚合力**的时间积分（g·ms），不是逐点压强积分。"""
        return self.force_time_integral_gf_ms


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
            "units": {
                "force": "gf (gram-force) — 不是压强 Pa；设备不给受力面积",
                "force_time_integral": "gf·ms — 全脚合力对时间积分（冲量），不是逐点 PTI",
                "cop": "归一网格坐标，AP 0=前掌 1=足跟；mm 需点位间距",
            },
            "notes": self.notes,
            "contacts": [
                {
                    "foot": c.foot,
                    "start_ms": c.start_ms,
                    "end_ms": c.end_ms,
                    "duration_ms": c.duration_ms,
                    "heel_off_ms": c.heel_off_ms,
                    "forefoot_peak_ms": c.forefoot_peak_ms,
                    "toe_off_ms": c.toe_off_ms,
                    "peak_total_gf": c.peak_total_g,
                    "force_time_integral_gf_ms": c.force_time_integral_gf_ms,
                    "n_frames": c.n_frames,
                    "n_interpolated": c.n_interpolated,
                    "max_gap_ms": c.max_gap_ms,
                    "cycle_pos": c.cycle_pos,
                    "truncated_start": c.truncated_start,
                    "truncated_end": c.truncated_end,
                }
                for c in self.contacts
            ],
        }


def detect_contacts(
    frames: list[Frame], config: GaitConfig = GaitConfig(), *, pressures: list[np.ndarray] | None = None
) -> list[Contact]:
    """按脚分别检测支撑相。滞回阈值 + 连续帧防抖。

    防抖（config.event_hysteresis_frames）：连续 N 帧越过接触阈值才判为着地，
    连续 N 帧低于释放阈值才判为离地。N=1 退化为"单帧越阈即触发"，噪声大时
    会在阈值附近反复起停，把一次支撑相切碎。

    pressures 为逐帧压力值（g）。None 时直接用 Frame.values 当作已标定的压力。
    """
    if pressures is not None and len(pressures) != len(frames):
        raise ValueError("pressures length != frames length")

    per_foot: dict[str, list[tuple[int, Frame, np.ndarray]]] = {"left": [], "right": []}
    for i, f in enumerate(frames):
        if f.foot not in per_foot:
            raise ValueError(f"未知脚位 {f.foot!r}，只能是 left / right")
        p = np.asarray(pressures[i] if pressures is not None else f.values, dtype=np.float64)
        per_foot[f.foot].append((i, f, p))

    hyst = max(1, int(config.event_hysteresis_frames))
    contacts: list[Contact] = []
    for foot, seq in per_foot.items():
        if not seq:
            continue
        contact_th = config.contact_frac_bw * config.body_weight_kg * 1000.0  # %BW -> gf
        release_th = config.release_frac_bw * config.body_weight_kg * 1000.0
        active = False
        above = 0
        below = 0
        start_idx = 0
        cycle_pos = 0

        def emit(seg: list[tuple[int, Frame, np.ndarray]], t_start: bool, t_end: bool) -> None:
            nonlocal cycle_pos
            if not seg:
                cycle_pos += 1
                return
            c = _build_contact(foot, seg, config, cycle_pos=cycle_pos,
                               truncated_start=t_start, truncated_end=t_end)
            cycle_pos += 1
            if c is not None:
                contacts.append(c)

        for local_idx, (_, f, p) in enumerate(seq):
            total = float(np.sum(p))
            if not active:
                above = above + 1 if total > contact_th else 0
                if above >= hyst:
                    active = True
                    start_idx = max(0, local_idx - hyst + 1)
                    below = 0
            else:
                below = below + 1 if total < release_th else 0
                if below >= hyst:
                    # 低于释放阈的连续 below 帧属于卸载之后，不并入接触段
                    end_idx = max(start_idx + 1, local_idx - hyst + 1)
                    emit(seq[start_idx:end_idx], start_idx == 0, False)
                    active = False
                    above = below = 0

        if active:  # 序列结束仍在承重：卸载时刻未知
            emit(seq[start_idx:], start_idx == 0, True)

    contacts.sort(key=lambda c: c.start_ms)
    return contacts


def _build_contact(
    foot: str,
    seg: list[tuple[int, Frame, np.ndarray]],
    config: GaitConfig,
    *,
    cycle_pos: int = -1,
    truncated_start: bool = False,
    truncated_end: bool = False,
) -> Contact | None:
    """从一段连续接触帧构造 Contact，含有效性过滤。"""
    times = np.array([f.timestamp_ms for _, f, _ in seg], dtype=np.float64)
    t0, t1 = float(times.min()), float(times.max())
    if not (config.min_stance_ms <= (t1 - t0) <= config.max_stance_ms):
        return None

    totals = np.array([float(np.sum(p)) for _, _, p in seg])
    fore = np.array([region_pressure(p)["forefoot"] for _, _, p in seg])
    hind = np.array([region_pressure(p)["hindfoot"] for _, _, p in seg])

    peak_total = float(np.max(totals))
    peak_fore = float(np.max(fore))
    peak_hind = float(np.max(hind))

    # heel-off：足跟相对载荷下降、前掌上升的翻转时刻。
    # 必须**从足跟峰值之后**开始找：前掌先着地 (forefoot strike) 时接触起点
    # 的跟/掌比本来就低于阈值，从 0 开始搜会把着地瞬间误判成 heel-off。
    heel_off_ms = None
    if hind.size >= 3 and peak_hind > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = hind / np.maximum(fore, 1.0)
        after_heel_peak = np.arange(times.size) > int(np.argmax(hind))
        cand = np.where(after_heel_peak & (ratio < config.heel_forefoot_ratio))[0]
        if cand.size:
            heel_off_ms = float(times[cand[0]])

    forefoot_peak_ms = float(times[int(np.argmax(fore))]) if fore.size else None

    # TO = 最后一个承重帧。末帧被截断时卸载时刻不可知，置 None，不猜。
    toe_off_ms = None if truncated_end else float(times[-1])

    # CoP 首末必须取**有效承重帧**且**非插值帧**：接触段按设计含阈值穿越帧，
    # 离地瞬间只剩足跟残余压力（或全零），直接用 seg[0]/seg[-1] 会把 cop_end
    # 拉到足跟端，使"从足跟移向前掌"的轨迹方向反转。插值帧不是真实采样，
    # 不能作为事件时刻。
    interp = np.array([f.interpolated for _, f, _ in seg], dtype=bool)
    load_ok = (totals >= 0.10 * peak_total) & ~interp
    valid = [s for s, k in zip(seg, load_ok) if k] or [s for s in seg if not s[1].interpolated] or seg
    cop0 = center_of_pressure(valid[0][2])
    cop1 = center_of_pressure(valid[-1][2])

    # 力-时间积分：分段梯形，跨缺口断开（不伪造面积）。这是**全脚合力**的积分，
    # 不是逐点压强时间积分；缺口处会低估，同时记录段内最大间隔供调用方判断。
    d = np.diff(times)
    max_gap = float(d.max()) if d.size else 0.0
    integ = trapz_gap_safe(times, totals)

    return Contact(
        foot=foot,
        start_ms=t0,
        end_ms=t1,
        peak_total_g=peak_total,
        peak_forefoot_g=peak_fore,
        peak_hindfoot_g=peak_hind,
        heel_off_ms=heel_off_ms,
        forefoot_peak_ms=forefoot_peak_ms,
        toe_off_ms=toe_off_ms,
        cop_start=cop0,
        cop_end=cop1,
        force_time_integral_gf_ms=integ,
        n_frames=len(seg),
        n_interpolated=int(interp.sum()),
        max_gap_ms=max_gap,
        cycle_pos=cycle_pos,
        truncated_start=truncated_start,
        truncated_end=truncated_end,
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

    统计口径（三项，曾各自用不同样本集合，现统一）：
      - 支撑时间：所有**完整**接触（首尾未截断）
      - 步态周期/步频/摆动/支撑相占比：**同一组**相邻同脚接触对（且 cycle_pos 连续）
      - 有效周期数 < min_valid_strides 时，周期类指标不输出，支撑时间仍输出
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
    complete = [c for c in result.contacts if c.is_complete]

    result.temporal["n_contacts_total"] = len(result.contacts)
    result.temporal["n_contacts_used"] = len(complete)
    n_trunc = len(result.contacts) - len(complete)
    if n_trunc:
        result.notes.append(
            f"{n_trunc} 次首/尾截断接触（序列起点即承重或终点仍承重）未计入统计："
            "其起点或终点不在数据内，时长必然低估。"
        )
    n_interp = sum(1 for c in result.contacts if c.n_interpolated)
    if n_interp:
        result.notes.append(
            f"{n_interp} 次接触含插值帧（`--bridge-gaps` 补出的帧）。"
            "IC/TO 已限定在真实采样帧上；插值帧占比高的接触判读时需降权。"
        )

    if not complete:
        result.notes.append("无完整接触，未输出任何时间参数")
        return result

    by_foot = {
        "left": [c for c in complete if c.foot == "left"],
        "right": [c for c in complete if c.foot == "right"],
    }

    # --- 支撑时间：全部完整接触 ---
    stance_ms = [c.duration_ms for c in complete]
    result.temporal["stance_time_mean_ms"] = float(np.mean(stance_ms))
    result.temporal["stance_time_std_ms"] = float(np.std(stance_ms, ddof=1)) if len(stance_ms) > 1 else 0.0
    # 分布上端：转身（尤其原地碾转）会产生超长接触，只看均值看不出来
    stance_p95 = float(np.percentile(stance_ms, 95))
    stance_max = float(np.max(stance_ms))
    stance_med = float(np.median(stance_ms))
    result.temporal["stance_time_median_ms"] = stance_med
    result.temporal["stance_time_p95_ms"] = stance_p95
    result.temporal["stance_time_max_ms"] = stance_max
    if stance_med > 0 and stance_max > stance_med * config.turn_stance_ratio:
        long_c = [c for c in complete if c.duration_ms > stance_med * config.turn_stance_ratio]
        t0 = frames[0].timestamp_ms if frames else 0
        result.temporal["long_contact_count"] = len(long_c)
        result.temporal["long_contact_start_s"] = [
            round((c.start_ms - t0) / 1000.0, 2) for c in sorted(long_c, key=lambda c: c.start_ms)
        ]
        result.notes.append(
            f"{len(long_c)} 次接触时长超过中位数 {stance_med:.0f} ms 的 {config.turn_stance_ratio:g} 倍"
            f"（最长 {stance_max:.0f} ms，起点见 `long_contact_start_s`）。这类超长接触通常是转身碾转或停步，"
            "会拉高支撑时间均值、抬高支撑相占比；报时间参数时宜剔除或改走直线段。"
        )

    # --- 周期对：同一只脚、cycle_pos 连续（跳号说明中间有接触被剔除）---
    stride_times: list[float] = []
    pair_stance: list[float] = []
    pair_swing: list[float] = []
    pair_duty: list[float] = []
    n_break = 0
    for foot in ("left", "right"):
        seq = by_foot[foot]
        for a, b in zip(seq, seq[1:]):
            if b.cycle_pos != a.cycle_pos + 1:
                n_break += 1
                continue
            dt = b.start_ms - a.start_ms
            if not (0 < dt <= config.max_stride_ms):
                continue
            stride_times.append(dt)
            pair_stance.append(a.duration_ms)
            swing = dt - a.duration_ms
            if config.min_swing_ms <= swing <= config.max_swing_ms:
                pair_swing.append(swing)
            pair_duty.append(a.duration_ms / dt * 100.0)

    if n_break:
        result.notes.append(
            f"{n_break} 处相邻接触间隔被剔除的接触打断（时长越界或首尾截断），"
            "已跳过这些跨断点的伪周期，不计入步态周期。"
        )

    if len(stride_times) >= config.min_valid_strides:
        stride_mean = float(np.mean(stride_times))
        result.temporal["stride_time_mean_ms"] = stride_mean
        result.temporal["stride_time_cv_pct"] = (
            float(np.std(stride_times, ddof=1) / stride_mean * 100) if len(stride_times) > 1 else 0.0
        )
        # 步频 = 每分钟步数；1 个步态周期 = 2 步，故乘 2
        result.temporal["cadence_spm"] = 2.0 * 60000.0 / stride_mean
        result.temporal["n_valid_strides"] = len(stride_times)
        result.notes.append(
            "步频 = 2 × 60 / 同脚步态周期（1 个周期 = 2 步）。"
            "旧版取 60/周期 得到的是周期数/分，恰好是真步频的一半。"
        )
        if pair_swing:
            result.temporal["swing_time_mean_ms"] = float(np.mean(pair_swing))
        if pair_duty:
            # 支撑相占比按"每次周期的 stance/stride"逐对计算再平均，
            # 而不是用两个不同样本集合的均值相除
            result.temporal["duty_factor_pct"] = float(np.mean(pair_duty))
    else:
        result.notes.append(
            f"有效步态周期 {len(stride_times)} 个 < {config.min_valid_strides}，"
            "周期/步频/摆动/支撑相占比不输出（接触数够不等于周期数够）"
        )

    # step time 与双支撑：跨脚，依赖时间戳同步性
    if timestamp_version == "syncts":
        all_c = sorted(complete, key=lambda c: c.start_ms)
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

    # heel-off 比例：分母用同一批"有 heel_off 的接触"的时长
    hf = [c for c in complete if c.heel_off_ms is not None]
    if hf:
        result.temporal["heel_off_fraction_mean"] = float(
            np.mean([(c.heel_off_ms - c.start_ms) / c.duration_ms for c in hf])
        )

    # --- 压力参数 ---
    result.pressure["peak_total_gf_mean"] = float(np.mean([c.peak_total_g for c in complete]))
    result.pressure["peak_forefoot_gf_mean"] = float(np.mean([c.peak_forefoot_g for c in complete]))
    result.pressure["peak_hindfoot_gf_mean"] = float(np.mean([c.peak_hindfoot_g for c in complete]))
    result.pressure["force_time_integral_gf_ms_mean"] = float(
        np.mean([c.force_time_integral_gf_ms for c in complete])
    )
    cop_excursions = []
    for c in complete:
        if np.isfinite(c.cop_start[0]) and np.isfinite(c.cop_end[0]):
            cop_excursions.append(abs(c.cop_end[0] - c.cop_start[0]))
    if cop_excursions:
        result.pressure["cop_longitudinal_excursion_norm"] = float(np.mean(cop_excursions))
    # 兼容旧键名，值同义（不要在新代码里用）
    result.pressure["peak_total_g_mean"] = result.pressure["peak_total_gf_mean"]
    result.pressure["peak_forefoot_g_mean"] = result.pressure["peak_forefoot_gf_mean"]
    result.pressure["peak_hindfoot_g_mean"] = result.pressure["peak_hindfoot_gf_mean"]
    result.pressure["pti_g_ms_mean"] = result.pressure["force_time_integral_gf_ms_mean"]

    return result


def combine_by_cycle(contacts: list[Contact], config: GaitConfig = GaitConfig()) -> list[dict]:
    """按左右脚交替配对成步态周期（仅 syncts 时间戳下有意义）。

    只接受"相邻两次接触、不同脚、且起点间隔在合理范围"的组合；
    中间跨过缺失接触时不配对，避免造出跨越数秒的伪周期。
    """
    c = sorted((x for x in contacts if x.is_complete), key=lambda x: x.start_ms)
    cycles = []
    for a, b in zip(c, c[1:]):
        if a.foot == b.foot:
            continue
        dt = b.start_ms - a.start_ms
        if not (0 < dt <= config.max_stride_ms):
            continue
        cycles.append(
            {
                "first_foot": a.foot,
                "cycle_start_ms": a.start_ms,
                "cycle_end_ms": b.end_ms,
                "stance_first_ms": a.duration_ms,
                "stance_second_ms": b.duration_ms,
                "step_time_ms": dt,
            }
        )
    return cycles
