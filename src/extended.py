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
        return {"walk": self.walk, "static": self.static, "per_point": self.per_point, "notes": self.notes}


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

def static_balance(seg: list[Frame]) -> dict:
    """静态站立/单腿站立稳定性指标。输入必须是"静止"段（受试者站着不动）。

    给的是压力分布类指标，不是力台级的 COP 精度——本设备 18 点、无物理坐标，
    AP/ML 只是归一网格坐标，不能直接套 Romberg 的外部常模。
    """
    out: dict = {}
    by_foot = _split_foot(seg)
    totals = {k: float(np.mean([f.values.sum() for f in v])) for k, v in by_foot.items() if v}
    if len(totals) == 2 and sum(totals.values()) > 0:
        s = sum(totals.values())
        out["weight_distribution_left_pct"] = totals["left"] / s * 100
        out["weight_distribution_right_pct"] = totals["right"] / s * 100
        out["weight_asymmetry_pct"] = abs(totals["left"] - totals["right"]) / s * 100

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

def walking_metrics(
    frames: list[Frame], config: GaitConfig = GaitConfig(), *, contacts: list[Contact] | None = None
) -> ExtendedResult:
    """步行段的全部可测指标。"""
    res = ExtendedResult()
    cs = contacts if contacts is not None else detect_contacts(frames, config)
    if not cs:
        res.notes.append("无有效接触，未输出步行指标")
        return res

    by_foot = {"left": [c for c in cs if c.foot == "left"], "right": [c for c in cs if c.foot == "right"]}
    lookup = {round(c.start_ms, 3): c for c in cs}

    # --- 每只脚：触地模式、CoP、负荷率 ---
    for foot, seq_c in by_foot.items():
        if not seq_c:
            continue
        modes: list[str] = []
        dts: list[float] = []
        ap: list[float] = []
        ml: list[float] = []
        speeds: list[float] = []
        for c in seq_c:
            seg = [f for f in frames if f.foot == foot and c.start_ms <= f.timestamp_ms <= c.end_ms]
            if len(seg) < 4:
                continue
            mode, dt = classify_foot_strike(seg, config)
            if mode != "unknown":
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
            res.walk[f"{foot}_foot_strike_mode"] = str(vals[np.argmax(counts)])
            res.walk[f"{foot}_foot_strike_counts"] = dict(zip(vals.tolist(), counts.tolist()))
            res.walk[f"{foot}_heel_fore_time_diff_median_ms"] = float(np.median(dts)) if dts else None
        if ap:
            res.walk[f"{foot}_cop_ap_travel_norm_mean"] = float(np.mean(ap))
            res.walk[f"{foot}_cop_ml_range_norm_mean"] = float(np.mean(ml))
            res.walk[f"{foot}_cop_speed_norm_per_s_mean"] = float(np.mean(speeds))

    # --- 分区压力占比 / 足弓指数 / 峰值 ---
    for foot in ("left", "right"):
        seg = [f for f in frames if f.foot == foot]
        if not seg:
            continue
        regs = np.array([[region_pressure(f.values)[k] for k in ("forefoot", "midfoot", "hindfoot")] for f in seg])
        # 只在承重帧上统计（避免摆动相稀释）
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
        res.walk[f"{foot}_peak_region_g"] = {
            "forefoot": float(r[:, 0].max()),
            "midfoot": float(r[:, 1].max()),
            "hindfoot": float(r[:, 2].max()),
        }
        # 峰值力 vs 体重（用于看是否有异常集中）
        res.walk[f"{foot}_peak_total_bw"] = float(max(f.values.sum() for f in seg) / (config.body_weight_kg * 1000.0))
        # 接触面积（>20 g 的点数占比）
        areas = [int((f.values > 20).sum()) for f in seg if f.values.sum() > 0.10 * config.body_weight_kg * 1000.0]
        if areas:
            res.walk[f"{foot}_contact_area_pts_mean"] = float(np.mean(areas))
            res.walk[f"{foot}_contact_area_pts_max"] = int(max(areas))

    # --- 分区 PTI（压力时间积分，g·s） ---
    for foot in ("left", "right"):
        seq_c = by_foot[foot]
        if len(seq_c) < 2:
            continue
        pti = {"forefoot": 0.0, "midfoot": 0.0, "hindfoot": 0.0}
        n = 0
        for c in seq_c:
            seg = [f for f in frames if f.foot == foot and c.start_ms <= f.timestamp_ms <= c.end_ms]
            if len(seg) < 3:
                continue
            t = np.array([f.timestamp_ms for f in seg], dtype=np.float64) / 1000.0
            for k in pti:
                v = np.array([region_pressure(f.values)[k] for f in seg])
                pti[k] += float(np.trapezoid(v, t))
            n += 1
        if n:
            res.walk[f"{foot}_pti_g_s_mean"] = {k: v / n for k, v in pti.items()}

    # --- 负荷率（接触后力上升段的斜率） ---
    for foot in ("left", "right"):
        rates = []
        for c in by_foot[foot]:
            seg = [f for f in frames if f.foot == foot and c.start_ms <= f.timestamp_ms <= c.end_ms]
            if len(seg) < 5:
                continue
            t = np.array([f.timestamp_ms for f in seg], dtype=np.float64) / 1000.0
            tot = np.array([f.values.sum() for f in seg])
            # 只在**峰值之前的上升段**内取 20%→80% 区间。
            # 支撑期是"升-峰-降"，若在整段上取首末索引会落到下降段，斜率变负。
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

    # --- 变异性（去掉长停顿后的稳定步行子序列） ---
    for foot in ("left", "right"):
        seq_c = by_foot[foot]
        if len(seq_c) < 4:
            continue
        st = np.array([c.duration_ms for c in seq_c])
        strides = np.array([b.start_ms - a.start_ms for a, b in zip(seq_c, seq_c[1:])])
        # 只保留 <= 1.5× 中位数的间隔，剔除中途停站的伪步
        keep = strides <= np.median(strides) * 1.5
        st_stable = st[: len(keep)][keep] if keep.size == strides.size else st
        res.walk[f"{foot}_stance_cv_pct"] = float(np.std(st, ddof=1) / np.mean(st) * 100) if len(st) > 1 else None
        if keep.sum() >= 2:
            res.walk[f"{foot}_stride_cv_stable_pct"] = float(
                np.std(strides[keep], ddof=1) / np.mean(strides[keep]) * 100
            )
            res.walk[f"{foot}_n_stable_strides"] = int(keep.sum())

    # --- 左右对称性（多指标） ---
    lc, rc = by_foot["left"], by_foot["right"]
    if lc and rc:
        res.walk["sym_stance_ratio_L_over_R"] = float(
            np.mean([c.duration_ms for c in lc]) / np.mean([c.duration_ms for c in rc])
        )
        res.walk["sym_peak_force_ratio_L_over_R"] = float(
            np.mean([c.peak_total_g for c in lc]) / np.mean([c.peak_total_g for c in rc])
        )
        l_pti = sum(c.pti_g_ms for c in lc)
        r_pti = sum(c.pti_g_ms for c in rc)
        if r_pti > 0:
            res.walk["sym_pti_ratio_L_over_R"] = float(l_pti / r_pti)

    res.notes.append(
        "足着地模式为压力时序代理指标（足跟/前掌首次超阈时间差 ±30ms），"
        "非 Lieberman foot strike angle，判读时按后跟着地/全掌/前掌三类看，不要给小数角度。"
    )
    res.notes.append(
        "足弓指数用 row2–row3 近似足印法的中间三等分段，口径不同，只能同设备纵向对比，"
        "不可直接套 Cavanagh 的外部常模（<0.21 高足弓 / >0.26 扁平足）。"
    )
    return res


# ---------------------------------------------------------------- 自动分段

def segment_by_activity(
    frames: list[Frame], window_s: float = 2.0, walk_cv: float = 0.50, static_cv: float = 0.30
) -> list[dict]:
    """按总力变异系数把数据自动切成「步行」与「静止」段。

    判据：滑动窗口内双脚总力的 CV。
      CV > walk_cv   -> 步行（力随踩踏大幅起伏）
      CV < static_cv -> 静止（站立时力基本恒定）
      两者之间       -> 过渡，标为 mixed 不给结论

    为什么要自动切：一份采集里常混着站立、转身、停顿。整段直接算参数会把
    停顿当成超长支撑相，把步频算成个位数（本次实测就踩过这个坑）。
    """
    if len(frames) < 10:
        return []
    ts = np.array([f.timestamp_ms for f in frames], dtype=np.float64)
    tot = np.array([float(f.values.sum()) for f in frames])
    t0 = ts[0]
    dur = (ts[-1] - t0) / 1000.0
    if dur < window_s:
        return []

    labels: list[tuple[float, float, str]] = []
    n_win = int(dur // window_s)
    for w in range(n_win):
        a, b = w * window_s * 1000.0, (w + 1) * window_s * 1000.0
        mask = (ts - t0 >= a) & (ts - t0 < b)
        if mask.sum() < 10:
            continue
        v = tot[mask]
        cv = float(v.std() / v.mean()) if v.mean() > 0 else 0.0
        label = "walk" if cv > walk_cv else ("static" if cv < static_cv else "mixed")
        labels.append((a / 1000.0, b / 1000.0, label))

    # 合并相邻同标签窗口
    out: list[dict] = []
    for a, b, lab in labels:
        if out and out[-1]["label"] == lab and abs(out[-1]["end_s"] - a) < 1e-6:
            out[-1]["end_s"] = b
        else:
            out.append({"label": lab, "start_s": a, "end_s": b})
    # 只保留 >= 4 s 的段
    return [s for s in out if s["end_s"] - s["start_s"] >= 4.0]


def slice_by_seconds(frames: list[Frame], start_s: float, end_s: float) -> list[Frame]:
    """按「相对首帧的秒数」切段。"""
    if not frames:
        return []
    t0 = frames[0].timestamp_ms
    return [f for f in frames if start_s * 1000 <= (f.timestamp_ms - t0) < end_s * 1000]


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
