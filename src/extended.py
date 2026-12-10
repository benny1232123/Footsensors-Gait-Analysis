"""扩展参数提取：在基础时间参数之外，把 18 点压力鞋垫能力范围内的指标全部算出来。

设计原则：
1. 每个指标都要能追溯到一个明确的定义/口径，不用"看着像"的经验公式。
2. 数值单位尽量给物理量（g、g·s、归一坐标），不给无量纲黑箱分。
3. 凡是用到归一坐标（未标定成毫米）的指标，显式标注 `*_units`，避免被当成
   临床可判读的厘米值。
4. 仍然不给步长/步幅/步宽/步速——理由见 gait.py 模块头。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config import GaitConfig
from es18p import (
    N_COLS,
    N_ROWS,
    POINT_COL,
    POINT_ROW,
    Frame,
    arch_index,
    center_of_pressure,
    region_pressure,
    trapz_gap_safe,
)
from gait import Contact, detect_contacts

G_TO_N = 9.80665 / 1000.0  # g -> N


@dataclass
class ExtendedResult:
    walk: dict = field(default_factory=dict)
    static: dict = field(default_factory=dict)
    per_point: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "walk": self.walk,
            "static": self.static,
            "per_point": self.per_point,
            "units": {
                "force": "gf (gram-force)，不是压强 Pa",
                "region_force_time_integral": "gf·s，按区求和后的力-时间积分（每接触均值）",
                "loading_rate": "N/s，20%→80% 峰值上升段斜率",
                "contact_extent": "承重点数（>20 gf 的点数），不是 cm²",
                "cop": "归一网格坐标；mm 需点位间距",
            },
            "notes": self.notes,
        }


def _split_foot(frames: list[Frame]) -> dict[str, list[Frame]]:
    out: dict[str, list[Frame]] = {"left": [], "right": []}
    for f in frames:
        out[f.foot].append(f)
    return out


# ---------------------------------------------------------------- 触地模式

def classify_foot_strike(seg: list[Frame], config: GaitConfig) -> tuple[str, float | None]:
    """判断足着地模式：rearfoot / midfoot / forefoot strike。

    口径：足跟区与前掌区**各自首次超过 10% 体重**的时刻之差 dt = t_前掌 − t_足跟。
      dt > +30 ms  -> 足跟先着地（rearfoot strike，最常见）
      |dt| ≤ 30 ms -> 全掌同时（midfoot strike）
      dt < −30 ms  -> 前掌先着地（forefoot strike）

    30 ms 的容差与采样周期同量级（20 ms）——再细分没有意义，只会放大噪声。
    这不是 Lieberman 的 foot strike angle（那需要矢状面标记点），是压力时序代理指标。
    """
    if len(seg) < 4:
        return "unknown", None
    th = 0.10 * config.body_weight_kg * 1000.0
    heel = np.array([region_pressure(f.values)["hindfoot"] for f in seg])
    fore = np.array([region_pressure(f.values)["forefoot"] for f in seg])
    ih = np.where(heel > th)[0]
    iff = np.where(fore > th)[0]
    if ih.size == 0 or iff.size == 0:
        return "unknown", None
    dt = float(seg[iff[0]].timestamp_ms - seg[ih[0]].timestamp_ms)
    if dt > 30:
        return "rearfoot", dt
    if dt < -30:
        return "forefoot", dt
    return "midfoot", dt


# ---------------------------------------------------------------- CoP

def _cop_series(seg: list[Frame]) -> np.ndarray:
    return np.array([center_of_pressure(f.values) for f in seg], dtype=np.float64)


def cop_dynamics(seg: list[Frame], config: GaitConfig | None = None) -> dict:
    """单次支撑内的 CoP 轨迹指标（归一坐标）。

    纵向坐标：1=足跟端，0=前掌端。所以正常步态 CoP 从接近 1 走向接近 0，
    `cop_ap_travel` 为正（足跟 → 前掌）。

    必须先剔除**离地帧**：接触段按设计含首尾的阈值穿越帧，离地瞬间只剩足跟
    残余压力（或全零），CoP 会跳到 1.0 / NaN，把轨迹起点终点彻底搞反。
    这里改用「总力 >= 10% 段内峰值」筛选有效承重帧。
    """
    cfg = config or GaitConfig()
    if len(seg) < 3:
        return {}
    totals = np.array([float(f.values.sum()) for f in seg])
    if totals.max() <= 0:
        return {}
    keep = totals >= 0.10 * totals.max()
    seg = [f for f, k in zip(seg, keep) if k]
    if len(seg) < 3:
        return {}

    cops = _cop_series(seg)
    ok = np.isfinite(cops).all(axis=1)
    cops, times = cops[ok], np.array([f.timestamp_ms for f in seg], dtype=np.float64)[ok]
    if len(cops) < 3:
        return {}
    dt = np.diff(times) / 1000.0
    d = np.diff(cops, axis=0)
    step = np.hypot(d[:, 0], d[:, 1])
    path = float(np.sum(step))
    dur = float(times[-1] - times[0]) / 1000.0
    lateral_swing = float(np.max(cops[:, 1]) - np.min(cops[:, 1])) if np.isfinite(cops[:, 1]).all() else float("nan")
    return {
        "cop_ap_travel_norm": float(cops[0, 0] - cops[-1, 0]),  # 足跟->前掌，正值
        "cop_ap_range_norm": float(np.nanmax(cops[:, 0]) - np.nanmin(cops[:, 0])),
        "cop_ml_range_norm": lateral_swing,
        "cop_path_norm": path,
        "cop_mean_speed_norm_per_s": path / dur if dur > 0 else float("nan"),
        "cop_units": "normalized grid (AP 0=forefoot..1=heel, ML 0..1); mm needs point spacing",
    }


# ---------------------------------------------------------------- 静态平衡

def static_balance(seg: list[Frame], config: GaitConfig | None = None) -> dict:
    """静态站立/单腿站立稳定性指标。输入必须是"静止"段（受试者站着不动）。

    给的是压力分布类指标，不是力台级的 COP 精度——本设备 18 点、无物理坐标，
    AP/ML 只是归一网格坐标，不能直接套 Romberg 的外部常模。

    先做**有效性判定**：双足站立时双脚合力应接近体重（≈1 BW）。若明显低于
    `static_min_load_bw`，说明体重没压在鞋垫上（坐姿、半倚、或只轻放脚），
    此时负重分配与 CoP 稳定性都不成立，必须显式标出，不能静默给数。
    """
    config = config or GaitConfig()
    out: dict = {}
    by_foot = _split_foot(seg)
    totals = {k: float(np.mean([f.values.sum() for f in v])) for k, v in by_foot.items() if v}
    bw_g = config.body_weight_kg * 1000.0
    if len(totals) == 2 and sum(totals.values()) > 0:
        s = sum(totals.values())
        out["weight_distribution_left_pct"] = totals["left"] / s * 100
        out["weight_distribution_right_pct"] = totals["right"] / s * 100
        out["weight_asymmetry_pct"] = abs(totals["left"] - totals["right"]) / s * 100
        frac = s / bw_g
        out["static_load_fraction_bw"] = float(frac)
        out["static_segment_valid"] = bool(frac >= config.static_min_load_bw)
        if not out["static_segment_valid"]:
            out["static_validity_note"] = (
                f"双脚合力仅 {frac:.2f} BW，低于 {config.static_min_load_bw:.2f} BW 门槛："
                "该段大概不是双足站立（坐姿/半倚/只轻放脚），负重与 CoP 稳定性结论不成立"
            )

    for foot, seq in by_foot.items():
        if len(seq) < 20:
            continue
        cops = _cop_series(seq)
        ok = np.isfinite(cops).all(axis=1)
        cops, times = cops[ok], np.array([f.timestamp_ms for f in seq], dtype=np.float64)[ok]
        if len(cops) < 20:
            continue
        dur = (times[-1] - times[0]) / 1000.0
        d = np.diff(cops, axis=0)
        path = float(np.sum(np.hypot(d[:, 0], d[:, 1])))
        # 95% 置信椭圆面积（归一坐标^2）
        cov = np.cov(cops.T)
        eig = np.linalg.eigvalsh(cov)
        ellipse = float(np.pi * np.sqrt(max(eig[0], 0) * max(eig[1], 0)) * 5.991)  # chi2(2,0.95)
        out[f"{foot}_cop_ap_rms_norm"] = float(np.std(cops[:, 0]))
        out[f"{foot}_cop_ml_rms_norm"] = float(np.std(cops[:, 1]))
        out[f"{foot}_cop_path_norm_per_s"] = path / dur if dur > 0 else float("nan")
        out[f"{foot}_cop_ellipse95_norm2"] = ellipse
        out[f"{foot}_cop_mean_ap_norm"] = float(np.mean(cops[:, 0]))
        # 静态负重前后分区（站立时前后压力分配）
        regs = np.array([[region_pressure(f.values)[k] for k in ("forefoot", "midfoot", "hindfoot")] for f in seq])
        m = regs.mean(axis=0)
        if m.sum() > 0:
            out[f"{foot}_static_forefoot_pct"] = float(m[0] / m.sum() * 100)
            out[f"{foot}_static_midfoot_pct"] = float(m[1] / m.sum() * 100)
            out[f"{foot}_static_hindfoot_pct"] = float(m[2] / m.sum() * 100)
        out[f"{foot}_arch_index_static"] = float(m[1] / m.sum()) if m.sum() > 0 else float("nan")
    out["cop_units"] = "normalized grid; mm needs physical point spacing"
    return out


# ---------------------------------------------------------------- 步行段

def _frame_period_ms(frames: list[Frame]) -> float:
    """同脚帧间隔中位数，用于识别"跨缺口的斜率/积分"。

    必须**按脚分别取中位数**再合并：交错流里相邻两帧常常是不同脚，
    直接用全流间隔会得到约一半的值（10 ms vs 19 ms），缺口阈值随之收紧一半，
    正常抖动被当成缺口跳过，积分系统性低估。
    """
    meds = []
    for foot in ("left", "right"):
        ts = np.array([f.timestamp_ms for f in frames if f.foot == foot], dtype=np.float64)
        if ts.size < 2:
            continue
        d = np.diff(np.sort(ts))
        d = d[d > 0]
        if d.size:
            meds.append(float(np.median(d)))
    return float(np.median(meds)) if meds else 0.0


def _contact_seg(frames: list[Frame], foot: str, c: Contact) -> list[Frame]:
    return [f for f in frames if f.foot == foot and c.start_ms <= f.timestamp_ms <= c.end_ms]


def walking_metrics(
    frames: list[Frame], config: GaitConfig = GaitConfig(), *, contacts: list[Contact] | None = None
) -> ExtendedResult:
    """步行段的全部可测指标。

    只统计**完整接触**（首尾未被截断），且对每个指标显式说明样本口径。
    """
    res = ExtendedResult()
    cs_all = contacts if contacts is not None else detect_contacts(frames, config)
    cs = [c for c in cs_all if c.is_complete]
    if not cs:
        res.notes.append("无完整接触，未输出步行指标")
        return res

    period = _frame_period_ms(frames)
    gap_limit = 3.0 * period if period > 0 else float("inf")

    by_foot = {"left": [c for c in cs if c.foot == "left"], "right": [c for c in cs if c.foot == "right"]}

    # --- 每只脚：触地模式、CoP ---
    for foot, seq_c in by_foot.items():
        if not seq_c:
            continue
        modes: list[str] = []          # 含 unknown：未知也是一种结果，不能从分母里消失
        dts: list[float] = []
        ap: list[float] = []
        ml: list[float] = []
        speeds: list[float] = []
        for c in seq_c:
            seg = _contact_seg(frames, foot, c)
            if len(seg) < 4:
                modes.append("unknown")
                continue
            mode, dt = classify_foot_strike(seg, config)
            modes.append(mode)
            if dt is not None:
                dts.append(dt)
            cd = cop_dynamics(seg, config)
            if cd:
                ap.append(cd["cop_ap_travel_norm"])
                ml.append(cd["cop_ml_range_norm"])
                speeds.append(cd["cop_mean_speed_norm_per_s"])
        if modes:
            vals, counts = np.unique(modes, return_counts=True)
            res.walk[f"{foot}_foot_strike_counts"] = dict(zip(vals.tolist(), counts.tolist()))
            res.walk[f"{foot}_foot_strike_mode"] = str(vals[int(np.argmax(counts))])
            res.walk[f"{foot}_foot_strike_unknown_frac"] = float(modes.count("unknown") / len(modes))
            if dts:
                res.walk[f"{foot}_heel_fore_time_diff_median_ms"] = float(np.median(dts))
        if ap:
            res.walk[f"{foot}_cop_ap_travel_norm_mean"] = float(np.mean(ap))
            res.walk[f"{foot}_cop_ml_range_norm_mean"] = float(np.mean(ml))
            res.walk[f"{foot}_cop_speed_norm_per_s_mean"] = float(np.mean(speeds))
        res.walk[f"{foot}_n_contacts_used"] = len(seq_c)

    # --- 分区压力占比 / 足弓指数 / 峰值 / 承重点数 ---
    for foot in ("left", "right"):
        seg = [f for f in frames if f.foot == foot]
        if not seg:
            continue
        regs = np.array([[region_pressure(f.values)[k] for k in ("forefoot", "midfoot", "hindfoot")] for f in seg])
        # 只在承重帧上统计（避免摆动相稀释）；这是"承重帧等权"，不是时间加权
        loaded = regs.sum(axis=1) > 0.10 * config.body_weight_kg * 1000.0
        if loaded.sum() < 5:
            continue
        r = regs[loaded]
        m = r.mean(axis=0)
        tot = m.sum()
        res.walk[f"{foot}_load_forefoot_pct"] = float(m[0] / tot * 100)
        res.walk[f"{foot}_load_midfoot_pct"] = float(m[1] / tot * 100)
        res.walk[f"{foot}_load_hindfoot_pct"] = float(m[2] / tot * 100)
        res.walk[f"{foot}_arch_index_loaded"] = float(m[1] / tot)
        res.walk[f"{foot}_peak_region_gf"] = {
            "forefoot": float(r[:, 0].max()),
            "midfoot": float(r[:, 1].max()),
            "hindfoot": float(r[:, 2].max()),
        }
        res.walk[f"{foot}_peak_total_bw"] = float(max(f.values.sum() for f in seg) / (config.body_weight_kg * 1000.0))
        # 承重**点数**（>20 gf）。设备不给各点受力面积，因此不能报 cm²。
        extents = [int((f.values > 20).sum()) for f in seg if f.values.sum() > 0.10 * config.body_weight_kg * 1000.0]
        if extents:
            res.walk[f"{foot}_loaded_point_count_mean"] = float(np.mean(extents))
            res.walk[f"{foot}_loaded_point_count_max"] = int(max(extents))

    # --- 分区力-时间积分（gf·s，每接触均值；跨缺口断开不伪造面积）---
    for foot in ("left", "right"):
        seq_c = by_foot[foot]
        if not seq_c:
            continue
        acc = {"forefoot": 0.0, "midfoot": 0.0, "hindfoot": 0.0}
        n = 0
        for c in seq_c:
            seg = [f for f in _contact_seg(frames, foot, c) if not f.interpolated]
            if len(seg) < 3:
                continue
            t = np.array([f.timestamp_ms for f in seg], dtype=np.float64) / 1000.0
            for k in acc:
                v = np.array([region_pressure(f.values)[k] for f in seg])
                acc[k] += trapz_gap_safe(t, v, gap_limit=gap_limit / 1000.0)
            n += 1
        if n:
            res.walk[f"{foot}_region_force_time_integral_gf_s_mean"] = {k: v / n for k, v in acc.items()}
            res.walk[f"{foot}_force_integral_n_contacts"] = n

    # --- 负荷率（接触后力上升段斜率）---
    for foot in ("left", "right"):
        rates = []
        for c in by_foot[foot]:
            seg = [f for f in _contact_seg(frames, foot, c) if not f.interpolated]
            if len(seg) < 5 or c.max_gap_ms > gap_limit:
                continue  # 缺口处的"上升"是插值/跳变，不是真实负荷率
            t = np.array([f.timestamp_ms for f in seg], dtype=np.float64) / 1000.0
            tot = np.array([f.values.sum() for f in seg])
            pk = int(np.argmax(tot))
            if pk < 2:
                continue
            up_t, up_f = t[: pk + 1], tot[: pk + 1]
            lo, hi = 0.2 * up_f.max(), 0.8 * up_f.max()
            i_lo = np.where(up_f >= lo)[0]
            i_hi = np.where(up_f >= hi)[0]
            if i_lo.size == 0 or i_hi.size == 0:
                continue
            dt = up_t[i_hi[0]] - up_t[i_lo[0]]
            if dt > 0:
                rates.append((up_f[i_hi[0]] - up_f[i_lo[0]]) / dt * G_TO_N)
        if rates:
            res.walk[f"{foot}_loading_rate_N_per_s_median"] = float(np.median(rates))
            res.walk[f"{foot}_loading_rate_n"] = len(rates)

    # --- 变异性：稳定步用**同一组**周期对（stride 与对应 stance 一一对应）---
    for foot in ("left", "right"):
        seq_c = by_foot[foot]
        if len(seq_c) < 4:
            continue
        pairs = []
        for a, b in zip(seq_c, seq_c[1:]):
            if b.cycle_pos != a.cycle_pos + 1:
                continue
            dt = b.start_ms - a.start_ms
            if 0 < dt <= config.max_stride_ms:
                pairs.append((a.duration_ms, dt))
        res.walk[f"{foot}_stance_cv_pct"] = (
            float(np.std([p[0] for p in pairs], ddof=1) / np.mean([p[0] for p in pairs]) * 100)
            if len(pairs) > 1 else None
        )
        if len(pairs) >= 2:
            med = float(np.median([p[1] for p in pairs]))
            keep = [(st, sd) for st, sd in pairs if sd <= med * 1.5]
            if len(keep) >= 2:
                res.walk[f"{foot}_stride_cv_stable_pct"] = float(
                    np.std([p[1] for p in keep], ddof=1) / np.mean([p[1] for p in keep]) * 100
                )
                res.walk[f"{foot}_n_stable_strides"] = len(keep)

    # --- 左右对称性（多指标）---
    lc, rc = by_foot["left"], by_foot["right"]
    if lc and rc:
        res.walk["sym_stance_ratio_L_over_R"] = float(
            np.mean([c.duration_ms for c in lc]) / np.mean([c.duration_ms for c in rc])
        )
        res.walk["sym_peak_force_ratio_L_over_R"] = float(
            np.mean([c.peak_total_g for c in lc]) / np.mean([c.peak_total_g for c in rc])
        )
        # 用**每接触均值**而非累加：累加会随接触次数变化，左脚多走两步就"更重"
        l_mean = float(np.mean([c.force_time_integral_gf_ms for c in lc]))
        r_mean = float(np.mean([c.force_time_integral_gf_ms for c in rc]))
        if r_mean > 0:
            res.walk["sym_force_integral_ratio_L_over_R"] = l_mean / r_mean

    res.notes.append(
        "足着地模式为压力时序代理指标（足跟/前掌首次超阈时间差 ±30ms），"
        "非 Lieberman foot strike angle，判读时按后跟着地/全掌/前掌三类看，不要给小数角度。"
        "unknown（<4 帧或单区始终未超阈）保留在计数里，不当作已分类样本。"
    )
    res.notes.append(
        "足弓指数用 row2–row3 近似足印法的中间三等分段，口径不同，只能同设备纵向对比，"
        "不可直接套 Cavanagh 的外部常模（<0.21 高足弓 / >0.26 扁平足）。"
    )
    res.notes.append(
        "承重范围由\"承重点数\"表示：设备不提供各点受力面积，无法换算 cm²。"
        "分区占比是承重帧等权平均，不是时间加权；PTI 才是时间加权量。"
    )
    return res


# ---------------------------------------------------------------- 自动分段

SEGMENT_NOTE = (
    "分段判据是**单脚总力**的窗口 CV（左右各算一条曲线，周期间歇加载才是步行的特征）："
    "站立时每只脚恒定承担体重的一半，CV 小；交替承重时每只脚在 0 与约 1 BW 之间来回，CV 大。"
    "双脚合力在步行时反而**接近恒定**（地面反力之和约等于体重），拿它做判据会把行走判成静止。"
    "标签 walk 的真实含义是周期性加载：原地踏步、前进行走、上下踏步都会落入同一类，"
    "仅凭足底压力无法区分是否发生位移——要区分请补 IMU 或视频标注。"
)


def _resample_on_grid(seq: list[Frame], grid: np.ndarray) -> np.ndarray:
    """把单脚总力插值到给定时间栅格；不外推，无覆盖处为 NaN。"""
    out = np.full(grid.shape, np.nan, dtype=np.float64)
    if len(seq) < 2:
        return out
    t = np.array([f.timestamp_ms for f in seq], dtype=np.float64)
    v = np.array([float(f.values.sum()) for f in seq], dtype=np.float64)
    order = np.argsort(t)
    t, v = t[order], v[order]
    inside = (grid >= t[0]) & (grid <= t[-1])
    if inside.any():
        out[inside] = np.interp(grid[inside], t, v)
    return out


def force_series(frames: list[Frame], grid_ms: float = 20.0) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """返回 (时间栅格, 各脚总力序列, 双脚合力序列)。

    交错数据流里直接按帧取 f.values.sum()，得到的是"某一时刻某一只脚"的力，
    两只脚根本不重叠。要得到合力必须**各自插值到同一栅格再相加**（F09）。
    但要注意：步行时合力约等于体重、几乎恒定，它不能用来看"是否在走"。
    """
    by_foot = _split_foot(frames)
    ts_all = np.array([f.timestamp_ms for f in frames], dtype=np.float64)
    if ts_all.size == 0:
        return np.array([]), {}, np.array([])
    t0, t1 = float(ts_all.min()), float(ts_all.max())
    grid = np.arange(t0, t1 + grid_ms, grid_ms, dtype=np.float64)
    per_foot = {foot: _resample_on_grid(seq, grid) for foot, seq in by_foot.items()}
    combined = np.zeros(grid.shape, dtype=np.float64)
    covered = np.zeros(grid.shape, dtype=bool)
    for series in per_foot.values():
        ok = np.isfinite(series)
        combined[ok] += series[ok]
        covered |= ok
    combined[~covered] = np.nan
    return grid, per_foot, combined


def combined_total_series(frames: list[Frame], grid_ms: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """双脚合力序列（各自的力插值到同一栅格后相加）。"""
    grid, _, combined = force_series(frames, grid_ms=grid_ms)
    return grid, combined


def _cv(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size < 2 or x.mean() <= 0:
        return 0.0
    return float(x.std() / x.mean())


def segment_by_activity(
    frames: list[Frame], window_s: float = 2.0, walk_cv: float = 0.50, static_cv: float = 0.30
) -> list[dict]:
    """按**单脚总力**的变异系数把数据自动切成「周期性加载」与「静止」段。

    判据：滑窗内左右脚各自总力 CV 的平均值
      CV > walk_cv   -> walk（周期性加载：每只脚在 0 / ~1BW 之间交替）
      CV < static_cv -> static（站立时每只脚恒定承担约一半体重）
      两者之间       -> 过渡，标为 mixed 不给结论

    为什么不用双脚合力：步行时合力 ≈ 体重且几乎恒定，CV 反而很小，
    会把行走判成静止（这是本函数第一次改口径时踩到的坑）。

    为什么要自动切：一份采集里常混着站立、转身、停顿。整段直接算参数会把
    停顿当成超长支撑相，把步频算成个位数（本次实测就踩过这个坑）。

    局限：区分不了原地踏步与前进行走（见 SEGMENT_NOTE）。
    """
    if len(frames) < 10:
        return []
    grid, per_foot, combined = force_series(frames)
    if grid.size == 0:
        return []
    t0 = grid[0]
    dur = (grid[-1] - t0) / 1000.0
    if dur < window_s:
        return []

    labels: list[dict] = []
    n_win = int(dur // window_s)
    for w in range(n_win):
        a, b = w * window_s * 1000.0, (w + 1) * window_s * 1000.0
        mask = (grid - t0 >= a) & (grid - t0 < b)
        if mask.sum() < 10:
            continue
        cvs = [_cv(s[mask]) for s in per_foot.values() if np.isfinite(s[mask]).sum() >= 10]
        if not cvs:
            continue
        cv = float(np.mean(cvs))
        label = "walk" if cv > walk_cv else ("static" if cv < static_cv else "mixed")
        labels.append(
            {
                "label": label,
                "cv": round(cv, 3),
                "cv_combined": round(_cv(combined[mask]), 3),
                "start_s": a / 1000.0,
                "end_s": b / 1000.0,
            }
        )

    # 合并相邻同标签窗口（CV 保留窗口均值，便于回看判据落在哪一侧）
    out: list[dict] = []
    for item in labels:
        if out and out[-1]["label"] == item["label"] and abs(out[-1]["end_s"] - item["start_s"]) < 1e-6:
            n = (out[-1]["end_s"] - out[-1]["start_s"]) / window_s
            out[-1]["cv"] = round((out[-1]["cv"] * n + item["cv"]) / (n + 1), 3)
            out[-1]["cv_combined"] = round((out[-1]["cv_combined"] * n + item["cv_combined"]) / (n + 1), 3)
            out[-1]["end_s"] = item["end_s"]
        else:
            out.append(dict(item))
    # 只保留 >= 4 s 的段
    return [s for s in out if s["end_s"] - s["start_s"] >= 4.0]


def slice_by_seconds(frames: list[Frame], start_s: float, end_s: float) -> list[Frame]:
    """按「相对首帧的秒数」切段。"""
    if not frames:
        return []
    t0 = frames[0].timestamp_ms
    return [f for f in frames if start_s * 1000 <= (f.timestamp_ms - t0) < end_s * 1000]


def slice_by_ranges(frames: list[Frame], ranges: list[tuple[float, float]]) -> list[Frame]:
    """按多个「相对首帧的秒数」区间取帧，段间空洞直接丢掉（不重设时间戳）。

    用途：宿舍/室内场地不够 10 m 时走 5 m 往返，转身段必须排除。
    只取每趟单程的中段、拼起来分析，比整段算更接近稳态步态。

    段间大空洞会让跨段接触成为首尾截断接触（自动不计入统计），
    跨段的同脚间隔也远超 max_stride_ms 而被跳过，所以拼接是安全的。
    """
    if not frames:
        return []
    t0 = frames[0].timestamp_ms
    picked: list[Frame] = []
    for start_s, end_s in ranges:
        picked.extend(
            f for f in frames if start_s * 1000 <= (f.timestamp_ms - t0) < end_s * 1000
        )
    picked.sort(key=lambda f: (f.timestamp_ms, f.foot))
    return picked


def per_point_summary(frames: list[Frame], config: GaitConfig = GaitConfig()) -> dict:
    """逐点统计：均值、峰值、承重帧平均、峰值时刻、横向/纵向坐标。"""
    out: dict = {}
    by_foot = _split_foot(frames)
    for foot, seq in by_foot.items():
        if not seq:
            continue
        arr = np.array([f.values for f in seq])  # (n, 18)
        loaded = arr.sum(axis=1) > 0.10 * config.body_weight_kg * 1000.0
        if loaded.sum() < 5:
            continue
        a = arr[loaded]
        totals = a.sum(axis=1)
        pts = {}
        for p in range(a.shape[1]):
            col = a[:, p]
            if col.max() <= 0:
                continue
            # 峰值出现的相对时刻（该点在承重帧内的重心位置）
            w = col / col.sum() if col.sum() > 0 else col
            pts[f"p{p:02d}"] = {
                "row": int(POINT_ROW[p]),
                "col": int(POINT_COL[p]),
                "mean_g": float(col.mean()),
                "peak_g": float(col.max()),
                "load_share_pct": float(col.sum() / totals.sum() * 100) if totals.sum() > 0 else 0.0,
                "temporal_centroid": float(np.dot(w, np.arange(len(col))) / len(col)),
            }
        out[foot] = pts
    out["_layout"] = {
        "n_rows": N_ROWS,
        "n_cols": N_COLS,
        "row_direction": "row0 = heel, row5 = forefoot/toe",
    }
    return out
