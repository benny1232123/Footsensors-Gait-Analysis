"""链路质量检查与短空隙桥接：判断一次采集的数据还能不能用来算参数。

为什么需要这个
--------------
ES-18P 的 0xAA 帧内**不含时间戳**，时间戳由接收端（PC 上位机 / 手机 APP）
在解析后补打。于是丢包的后果取决于打戳方式，两种方式坏在不同的地方：

A. 按到达时间打戳
   本机实测行为（设定 SETT=20 ms，实测同脚中位间隔 19 ms、抖动大）。
   丢包会在时间轴上留下**真实空隙**，压力曲线出现"假归零"。
   事件检测看到压力掉到 0 就判离地 → 一次支撑相被切成两次，
   支撑时间偏短、接触次数虚高。

B. 按 SETT 等间隔打戳
   手册 6.4 描述的行为（接收线程按周期为每条记录分配 timestamp_ms）。
   丢包不体现在时间轴上，但后面所有帧的时间戳整体前移 →
   时间轴被**压缩**，支撑时间/周期系统性偏短，且从数据本身看不出来。

口径说明（F06 修正）：
- "帧间隔中位数的倒数"是**中位帧率**，不是平均记录速率；平均速率按
  (n−1)/时间跨度 算，两者并列给出。
- 间隔的变异系数用 **std/mean**，用 std/median 会在偏态分布下虚高。
- 一个"长间隔"可能是丢包、可能是设备暂停（改配置约 1100 ms 静默）、
  也可能是该脚真的离地（摆动相本来就该有帧，所以离地不是理由）。
  **不能直接把长间隔叫丢包**；只有在已知采样周期时才能估计"少了几帧"，
  且该估计标明是估计值。
"""
from __future__ import annotations

import numpy as np

from es18p import Frame

FEET = ("left", "right")


# ---------------------------------------------------------------- 质量评估

def link_quality(frames: list[Frame], *, expected_period_ms: float | None = None) -> dict:
    """统计每只脚的帧率、帧间隔分布、长间隔占比，并推断打戳方式。"""
    per_foot: dict[str, dict] = {}
    cvs: list[float] = []

    for foot in FEET:
        seq = [f for f in frames if f.foot == foot]
        if len(seq) < 3:
            per_foot[foot] = {"frames": len(seq), "status": "insufficient_data"}
            continue
        ts = np.array([f.timestamp_ms for f in seq], dtype=np.float64)
        # 排序前先审计：直接 sort 会把乱序和重复时间戳悄悄抹平
        n_out_of_order = int(np.sum(np.diff(ts) < 0))
        ts_sorted = np.sort(ts)
        n_dup = int(len(ts_sorted) - len(np.unique(ts_sorted)))
        d = np.diff(ts_sorted)
        pos = d[d > 0]
        if pos.size == 0:
            per_foot[foot] = {
                "frames": len(seq),
                "status": "duplicate_timestamps",
                "n_duplicate_ts": n_dup,
                "n_out_of_order": n_out_of_order,
            }
            continue

        med = float(np.median(pos))
        mean = float(np.mean(pos))
        cv = float(pos.std(ddof=1) / mean) if pos.size > 1 and mean > 0 else 0.0
        span_ms = float(ts_sorted[-1] - ts_sorted[0])

        # 长间隔阈值：中位间隔的 3 倍，且至少超出中位 60 ms。
        gap_th = max(3.0 * med, med + 60.0)
        gaps = pos[pos > gap_th]
        missed = None
        if expected_period_ms:
            missed = int(np.sum(np.round(gaps / expected_period_ms) - 1))

        per_foot[foot] = {
            "frames": int(len(seq)),
            "duration_s": round(span_ms / 1000.0, 1),
            "mean_rate_hz_from_span": round((len(seq) - 1) / (span_ms / 1000.0), 1) if span_ms > 0 else None,
            "fps_from_median_interval": round(1000.0 / med, 1) if med > 0 else None,
            "median_interval_ms": round(med, 1),
            "mean_interval_ms": round(mean, 1),
            "p95_interval_ms": round(float(np.percentile(pos, 95)), 1),
            "max_interval_ms": round(float(pos.max()), 1),
            "interval_cv": round(cv, 3),
            "long_interval_threshold_ms": round(gap_th, 1),
            "long_interval_count": int(gaps.size),
            "long_interval_total_ms": round(float(gaps.sum()), 0),
            "long_interval_share_pct": round(float(gaps.sum()) / span_ms * 100.0, 2) if span_ms > 0 else None,
            "estimated_missed_frames": missed,
            "n_duplicate_ts": n_dup,
            "n_out_of_order": n_out_of_order,
        }
        cvs.append(cv)

    # 打戳方式：同脚帧间隔的变异系数小 = 等间隔打戳（B），大 = 按到达时间（A）
    stamp_mode = "unknown"
    if cvs:
        median_cv = float(np.median(cvs))
        stamp_mode = "periodic" if median_cv < 0.10 else "arrival"

    # 与设定周期的一致性（用中位间隔比，不用均值：均值被长间隔拉高）
    meds = [v["median_interval_ms"] for v in per_foot.values() if "median_interval_ms" in v]
    observed_ms = float(np.median(meds)) if meds else None
    period_matches = None
    if expected_period_ms and observed_ms:
        period_matches = abs(observed_ms - expected_period_ms) <= 0.3 * expected_period_ms

    # 判定
    gap_share = max(
        (v.get("long_interval_share_pct") or 0.0) for v in per_foot.values()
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
            f"最大长间隔占比 {gap_share:.1f}%，超过 5% 阈值：部分支撑相可能不完整。"
        )
    total_missed = sum(
        v.get("estimated_missed_frames") or 0 for v in per_foot.values()
    )
    if total_missed:
        notes.append(
            f"按设定周期估算共缺失约 {total_missed} 帧。这只是**估计**："
            "长间隔也可能来自设备暂停（改配置时静默约 1100 ms）或连接中断，"
            "不能一律归因于丢包；是否影响参数由 bridge 后的接触段完整性决定。"
        )
    bad_order = sum(v.get("n_out_of_order", 0) for v in per_foot.values())
    dup = sum(v.get("n_duplicate_ts", 0) for v in per_foot.values())
    if bad_order or dup:
        notes.append(
            f"时间戳异常：乱序 {bad_order} 处、重复 {dup} 帧。"
            "重复时间戳会让同脚两帧落在同一时刻，跨脚配对与积分都需注意。"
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

    只处理 `max_gap_ms` 以内的空隙。更长的空隙是真的丢了一段（或设备暂停），
    插值只会伪造数据，一律保留原样并计数。

    补出的帧带 `interpolated=True`，下游据此把 IC/TO 限定在真实采样帧上
    （见 gait._build_contact）。不标记来源直接参与统计，等于让伪造的斜率
    改变事件时刻——这是 F07 指出的问题。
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
                            interpolated=True,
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
        "短空隙已线性插值，插值帧标记 interpolated=True，不作为 IC/TO 时刻；"
        "超过 max_gap_ms 的空隙保留原样（插值会伪造数据）。"
    )
    return out, stats
