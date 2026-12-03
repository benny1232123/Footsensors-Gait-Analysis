"""链路质量检查与短空隙桥接：判断一次采集的数据还能不能用来算参数。

为什么需要这个
--------------
ES-18P 的 0xAA 帧内**不含时间戳**，时间戳由接收端（PC 上位机 / 手机 APP）
在解析后补打。于是丢包的后果取决于打戳方式，两种方式坏在不同的地方：

A. 按到达时间打戳
   本机实测行为（设定 SETT=20 ms，实测中位间隔 9 ms，且抖动大 → 不是等间隔）。
   丢包会在时间轴上留下**真实空隙**，压力曲线出现"假归零"。
   事件检测看到压力掉到 0 就判离地 → 一次支撑相被切成两次，
   支撑时间偏短、接触次数虚高。

B. 按 SETT 等间隔打戳
   手册 6.4 描述的行为（接收线程按周期为每条记录分配 timestamp_ms）。
   丢包不体现在时间轴上，但后面所有帧的时间戳整体前移 →
   时间轴被**压缩**，支撑时间/周期系统性偏短，且从数据本身看不出来。

所以户外/长距离采集后，第一件事不是跑参数，而是先看链路质量：
`link_quality` 给出每秒有效帧、空隙占比、打戳模式；
`bridge_short_gaps` 把**短**空隙用线性插值补齐，压掉假离地，
但不动长空隙（长空隙是真的丢了一段，插值只会伪造数据）。
"""
from __future__ import annotations

import numpy as np

from es18p import Frame

FEET = ("left", "right")


# ---------------------------------------------------------------- 质量评估

def link_quality(frames: list[Frame], *, expected_period_ms: float | None = None) -> dict:
    """统计每只脚的帧率、帧间隔分布、空隙占比，并推断打戳方式。"""
    per_foot: dict[str, dict] = {}
    cvs: list[float] = []

    for foot in FEET:
        seq = [f for f in frames if f.foot == foot]
        if len(seq) < 3:
            per_foot[foot] = {"frames": len(seq), "status": "insufficient_data"}
            continue
        ts = np.sort(np.array([f.timestamp_ms for f in seq], dtype=np.float64))
        d = np.diff(ts)
        d = d[d > 0]
        if d.size == 0:
            per_foot[foot] = {"frames": len(seq), "status": "duplicate_timestamps"}
            continue

        med = float(np.median(d))
        cv = float(d.std(ddof=1) / med) if d.size > 1 and med > 0 else 0.0
        span_ms = float(ts[-1] - ts[0])
        # 空隙阈值：中位间隔的 3 倍，且至少超出中位 60 ms。
        # 取两者较大值，避免采样周期很小时把正常抖动误判成空隙。
        gap_th = max(3.0 * med, med + 60.0)
        gaps = d[d > gap_th]

        per_foot[foot] = {
            "frames": int(len(seq)),
            "duration_s": round(span_ms / 1000.0, 1),
            "median_interval_ms": round(med, 1),
            "p95_interval_ms": round(float(np.percentile(d, 95)), 1),
            "max_interval_ms": round(float(d.max()), 1),
            "interval_cv": round(cv, 3),
            "effective_fps": round(1000.0 / med, 1) if med > 0 else None,
            "gap_threshold_ms": round(gap_th, 1),
            "gap_count": int(gaps.size),
            "gap_total_ms": round(float(gaps.sum()), 0),
            "gap_share_pct": round(float(gaps.sum()) / span_ms * 100.0, 2) if span_ms > 0 else None,
        }
        cvs.append(cv)

    # 打戳方式：同脚帧间隔的变异系数小 = 等间隔打戳（B），大 = 按到达时间（A）
    stamp_mode = "unknown"
    if cvs:
        median_cv = float(np.median(cvs))
        stamp_mode = "periodic" if median_cv < 0.10 else "arrival"

    # 与设定周期的一致性
    meds = [v["median_interval_ms"] for v in per_foot.values() if "median_interval_ms" in v]
    observed_ms = float(np.median(meds)) if meds else None
    period_matches = None
    if expected_period_ms and observed_ms:
        period_matches = abs(observed_ms - expected_period_ms) <= 0.3 * expected_period_ms

    # 判定
    gap_share = max(
        (v.get("gap_share_pct") or 0.0) for v in per_foot.values()
    ) if per_foot else 0.0
    if gap_share > 20.0:
        verdict = "unusable"
    elif gap_share > 5.0:
        verdict = "degraded"
    else:
        verdict = "ok"

    notes: list[str] = []
    if stamp_mode == "arrival":
        notes.append(
            "打戳方式=按到达时间：丢包会在时间轴留下真实空隙，压力曲线出现假归零，"
            "可能把一次支撑相切成两次（支撑时间偏短、接触次数虚高）。"
            "建议加 --bridge-gaps 把短空隙插值补齐。"
        )
    elif stamp_mode == "periodic":
        notes.append(
            "打戳方式=等间隔（按 SETT）：丢包不体现在时间轴上，但时间轴被压缩，"
            "支撑时间/周期会系统性偏短，且无法从数据本身发现。"
        )
    if period_matches is False:
        notes.append(
            f"实测中位间隔 {observed_ms:.1f} ms 与设定周期 {expected_period_ms:.0f} ms 不符"
            f"（偏差 {abs(observed_ms - expected_period_ms) / expected_period_ms * 100:.0f}%）。"
            "参数按真实时间戳计算，不受影响；但需注意上位机并未按设定周期打戳。"
        )
    if gap_share > 5.0:
        notes.append(
            f"最大空隙占比 {gap_share:.1f}%，超过 5% 阈值：本次数据部分支撑相可能不完整。"
        )

    return {
        "expected_period_ms": expected_period_ms,
        "observed_median_interval_ms": round(observed_ms, 1) if observed_ms else None,
        "period_matches_setting": period_matches,
        "stamp_mode": stamp_mode,
        "verdict": verdict,
        "per_foot": per_foot,
        "notes": notes,
    }


# ---------------------------------------------------------------- 空隙桥接

def bridge_short_gaps(
    frames: list[Frame],
    *,
    max_gap_ms: float = 80.0,
    factor: float = 2.5,
) -> tuple[list[Frame], dict]:
    """把**短**空隙用线性插值补齐，返回新帧列表与统计。

    只处理 `max_gap_ms` 以内的空隙。更长的空隙是真的丢了一段（或真实离地），
    插值只会伪造数据，一律保留原样并计数。
    插值对两端都是 0（摆动期）或两端都有压力（支撑期内小丢包）都安全：
    线性过渡本身不会虚构出峰值。
    """
    out: list[Frame] = []
    stats = {
        "max_gap_ms": max_gap_ms,
        "bridged_gaps": 0,
        "inserted_frames": 0,
        "bridged_total_ms": 0.0,
        "left_as_is_gaps": 0,
    }

    for foot in FEET:
        seq = sorted((f for f in frames if f.foot == foot), key=lambda f: f.timestamp_ms)
        if len(seq) < 3:
            out.extend(seq)
            continue

        d = np.diff(np.array([f.timestamp_ms for f in seq], dtype=np.float64))
        d = d[d > 0]
        med = float(np.median(d)) if d.size else 0.0
        bridge_th = max(factor * med, med + 30.0) if med > 0 else 0.0

        out.append(seq[0])
        for a, b in zip(seq, seq[1:]):
            gap = b.timestamp_ms - a.timestamp_ms
            if med > 0 and gap > bridge_th and gap <= max_gap_ms:
                n = max(1, int(round(gap / med)) - 1)
                for k in range(1, n + 1):
                    w = k / (n + 1.0)
                    out.append(
                        Frame(
                            timestamp_ms=a.timestamp_ms + w * gap,
                            foot=foot,
                            values=a.values + w * (b.values - a.values),
                        )
                    )
                stats["bridged_gaps"] += 1
                stats["inserted_frames"] += n
                stats["bridged_total_ms"] += gap
            elif med > 0 and gap > max_gap_ms:
                stats["left_as_is_gaps"] += 1
            out.append(b)

    out.sort(key=lambda f: f.timestamp_ms)
    stats["bridged_total_ms"] = round(stats["bridged_total_ms"], 0)
    stats["note"] = (
        "短空隙已线性插值；超过 max_gap_ms 的空隙保留原样（插值会伪造数据）。"
        "桥接后接触检测更少被假离地切断。"
    )
    return out, stats
