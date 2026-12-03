"""自检：协议解析、标定换算、事件检测、空间参数拒绝逻辑。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import GaitConfig
from es18p import (
    DEFAULT_GAIN,
    DEFAULT_OFFSET,
    POINT_COL,
    POINT_ROW,
    REGION_POINTS,
    SOURCE_INDEX_24_TO_18,
    checksum,
    center_of_pressure,
    find_frames,
    fit_calibration,
    parse_frame,
    parse_stream,
    pressure_curve,
    pressure_per_point,
    resistance_kohm,
)
from gait import extract_gait
from synth import synth_gait_frames, synth_raw_bytes


def test_frame_checksum_and_parse():
    raw = bytearray([0xAA, 0x01])
    raw.extend((100).to_bytes(2, "big"))
    for _ in range(17):
        raw.extend((0).to_bytes(2, "big"))
    raw.append(checksum(bytes(raw)))
    f = parse_frame(bytes(raw), 1234)
    assert f.foot == "left" and f.values[0] == 100 and f.timestamp_ms == 1234


def test_checksum_rejects_corruption():
    raw = bytearray(synth_raw_bytes(n_frames=1))
    raw[5] ^= 0xFF
    with pytest.raises(ValueError, match="checksum"):
        parse_frame(bytes(raw), 0)


def test_find_frames_skips_false_header_in_payload():
    stream = synth_raw_bytes(n_frames=10)
    frames = find_frames(stream)
    assert len(frames) == 10
    # 每帧 39 字节
    assert all(len(f) == 39 for f in frames)


def test_parse_stream_assigns_timestamps():
    frames = parse_stream(synth_raw_bytes(n_frames=5), 50)
    assert [f.timestamp_ms for f in frames] == [0, 50, 100, 150, 200]


def test_resistance_mode_divides_by_10():
    raw = np.array([100, 250, 1000], dtype=float)
    np.testing.assert_allclose(resistance_kohm(raw), [10, 25, 100])


def test_curve_mode_uses_inverse_resistance():
    # r=10kΩ -> 452137/10-800 = 44413.7 g
    y = pressure_curve(np.array([10.0]))
    np.testing.assert_allclose(y, [DEFAULT_GAIN / 10 - DEFAULT_OFFSET])
    # 死区：r 使 y=2g -> 输出 0
    r_dead = DEFAULT_GAIN / (DEFAULT_OFFSET + 2)
    assert pressure_curve(np.array([r_dead]))[0] == 0.0


def test_per_point_calibration_zero_at_no_load():
    r0 = np.full(18, 10.0)
    y = pressure_per_point(r0.copy(), r0, suppress_crosstalk=False)
    np.testing.assert_allclose(y, np.zeros(18))


def test_calibration_fit_r2():
    r = np.array([307, 170, 107, 85.7, 71.1, 54.1, 42.5, 35.8, 29.2, 25.7, 22.6, 20.4, 18.6, 15.4, 13.1, 11.3, 9.8, 8.9, 8.0], dtype=float)
    f = np.array([1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 25000, 30000, 35000, 40000, 45000, 50000], dtype=float)
    gain, offset, r2, _ = fit_calibration(r, f)
    assert r2 > 0.98, f"r2={r2}"
    # 注意：厂家标定表拟合出的 offset 为负值，与手册名义公式 -800 不符
    assert gain > 0
    assert np.isfinite(offset)


def test_24_to_18_mapping_is_permutation_subset():
    assert len(SOURCE_INDEX_24_TO_18) == 18
    assert len(set(SOURCE_INDEX_24_TO_18)) == 18
    assert max(SOURCE_INDEX_24_TO_18) == 23


def test_point_layout_matches_manual_mapping():
    """24 点阵列是 4 列×6 行、列优先编号（idx = col*6 + row）。

    回归点：曾误按 P 序号连续切段（P0-5 前掌 / P6-11 中足 / P12-17 足跟），
    但手册 7.2 的映射本身是跳序的，那样切会把足跟点算进前掌。
    """
    for p, idx in enumerate(SOURCE_INDEX_24_TO_18):
        assert POINT_ROW[p] == idx % 6
        assert POINT_COL[p] == idx // 6
        assert 0 <= POINT_ROW[p] <= 5
        assert 0 <= POINT_COL[p] <= 3
    # 三个解剖区互不重叠且覆盖全部 18 点
    all_pts = set(REGION_POINTS["hindfoot"]) | set(REGION_POINTS["midfoot"]) | set(REGION_POINTS["forefoot"])
    assert all_pts == set(range(18))
    assert len(REGION_POINTS["hindfoot"]) + len(REGION_POINTS["midfoot"]) + len(REGION_POINTS["forefoot"]) == 18


def test_cop_normalized_range():
    # 只在 row>=4（前掌端）加载 -> 纵向接近 0
    p = np.zeros(18)
    for i in range(18):
        if POINT_ROW[i] >= 4:
            p[i] = 100
    cop = center_of_pressure(p)
    assert cop[0] < 0.2, f"forefoot-only cop_ap={cop[0]}"
    # 只在 row<=1（足跟端）加载 -> 纵向接近 1
    p = np.zeros(18)
    for i in range(18):
        if POINT_ROW[i] <= 1:
            p[i] = 100
    cop = center_of_pressure(p)
    assert cop[0] > 0.8, f"hindfoot-only cop_ap={cop[0]}"


def test_gait_extract_temporal_params_synthetic():
    frames = synth_gait_frames(n_steps=12, period_ms=50, stance_ms=350, cadence_spm=110)
    result = extract_gait(frames, GaitConfig(), timestamp_version="syncts")
    assert len(result.contacts) >= 8, f"contacts={len(result.contacts)}"
    # 合成 stance=350ms，50ms 采样 -> 误差应在 2 帧内
    assert abs(result.temporal["stance_time_mean_ms"] - 350) < 100
    # 合成 cadence=110 spm -> stride time ≈ 545ms
    assert abs(result.temporal["stride_time_mean_ms"] - 545) < 60
    assert 100 < result.temporal["cadence_spm"] < 120


def test_spatial_params_refused():
    frames = synth_gait_frames(n_steps=10)
    result = extract_gait(frames)
    for k in ("step_length_m", "stride_length_m", "step_width_m", "walking_speed_mps"):
        assert result.spatial[k] is None
    assert any("步长" in n for n in result.notes)


def test_excel_import_keeps_zero_frames_for_swing(tmp_path):
    """全 0 帧是 swing 证据；若按上位机回放逻辑丢弃会导致检测不到离地。"""
    import pandas as pd

    from cli import load_excel

    rows = []
    for i in range(20):
        active = 5 <= i <= 12
        rows.append(
            {
                "id": i,
                "timestamp_ms": i * 50,
                "foot": "左脚",
                **{f"p{j:02d}": 1000 if active else 0 for j in range(18)},
            }
        )
    path = tmp_path / "t.xlsx"
    pd.DataFrame(rows).to_excel(path, index=False)
    frames = load_excel(path)
    assert len(frames) == 20, "零帧被丢弃"
    assert sum(f.values.sum() == 0 for f in frames) == 12


def test_standard_timestamp_disables_cross_foot_params():
    frames = synth_gait_frames(n_steps=10)
    result = extract_gait(frames, timestamp_version="standard")
    assert result.temporal["step_time_mean_ms"] is None
    assert result.temporal["double_support_mean_ms"] is None


# ---------------------------------------------------------------- 扩展指标

def test_synth_cop_travels_heel_to_forefoot():
    """合成数据足跟早峰、前掌晚峰 -> CoP 纵向位移必须为正（足跟->前掌）。"""
    from extended import cop_dynamics

    frames = synth_gait_frames(n_steps=6, period_ms=20)
    seq = [f for f in frames if f.foot == "left"]
    # 取第一次接触段
    totals = np.array([f.values.sum() for f in seq])
    active = totals > 0.05 * 70000
    start = int(np.argmax(active))
    end = start
    while end < len(seq) and active[end]:
        end += 1
    seg = seq[start:end]
    assert len(seg) > 10
    cd = cop_dynamics(seg, GaitConfig())
    assert cd["cop_ap_travel_norm"] > 0.1, f"CoP 未从足跟移向前掌: {cd}"


def test_synth_foot_strike_is_rearfoot():
    """合成曲线足跟 u=0.15 先达阈、前掌 u=0.80 后达阈 -> 应判后跟着地。"""
    from extended import classify_foot_strike

    frames = synth_gait_frames(n_steps=6, period_ms=20)
    seq = [f for f in frames if f.foot == "left"]
    totals = np.array([f.values.sum() for f in seq])
    active = totals > 0.05 * 70000
    start = int(np.argmax(active))
    end = start
    while end < len(seq) and active[end]:
        end += 1
    mode, dt = classify_foot_strike(seq[start:end], GaitConfig())
    assert mode == "rearfoot", f"mode={mode} dt={dt}"
    assert dt is not None and dt > 0


def test_loading_rate_is_positive():
    """回归点：曾在支撑期整段上取 20%/80% 首末索引，落到下降段，斜率算成负数。"""
    from extended import walking_metrics

    frames = synth_gait_frames(n_steps=8, period_ms=20, stance_ms=350, cadence_spm=110)
    res = walking_metrics(frames, GaitConfig())
    for foot in ("left", "right"):
        key = f"{foot}_loading_rate_N_per_s_median"
        if key in res.walk:
            assert res.walk[key] > 0, f"{key}={res.walk[key]} 应为正"


def test_segment_by_activity_finds_walk_and_static():
    """步行 + 恒定站立拼接，应切出至少一个 walk 段和一个 static 段。"""
    from es18p import Frame
    from extended import segment_by_activity

    walk = synth_gait_frames(n_steps=24, period_ms=20)
    t_end = max(f.timestamp_ms for f in walk)
    static = [
        Frame(timestamp_ms=t_end + 20 * (i + 1), foot="left", values=np.full(18, 400.0))
        for i in range(300)
    ] + [
        Frame(timestamp_ms=t_end + 20 * (i + 1), foot="right", values=np.full(18, 400.0))
        for i in range(300)
    ]
    frames = sorted(walk + static, key=lambda f: f.timestamp_ms)
    segs = segment_by_activity(frames, window_s=2.0)
    labels = {s["label"] for s in segs}
    assert "walk" in labels, segs
    assert "static" in labels, segs


def test_region_points_cover_all_and_ordered():
    """足跟、足弓、前掌三组必须无重叠、覆盖 18 点，且行号顺序递增。"""
    hind = set(REGION_POINTS["hindfoot"])
    mid = set(REGION_POINTS["midfoot"])
    fore = set(REGION_POINTS["forefoot"])
    assert not (hind & mid) and not (hind & fore) and not (mid & fore)
    assert hind | mid | fore == set(range(18))
    assert all(POINT_ROW[p] <= 1 for p in hind)
    assert all(2 <= POINT_ROW[p] <= 3 for p in mid)
    assert all(POINT_ROW[p] >= 4 for p in fore)


# ---------------------------------------------------------------- 链路质量

def _mk(ts: float, foot: str, val: float = 1000.0):
    from es18p import Frame

    return Frame(timestamp_ms=float(ts), foot=foot, values=np.full(18, float(val)))


def test_link_quality_flags_arrival_stamps_and_gaps():
    """抖动大 + 存在空隙 -> stamp_mode=arrival，且空隙被计入。"""
    from quality import link_quality

    frames = []
    for foot in ("left", "right"):
        for i in range(90):
            # 9 ms 标称、±3 ms 抖动，模拟 BLE notify 到达时间打戳
            frames.append(_mk(i * 9 + (i % 7) * 1.0, foot))
        # 中间插一个 300 ms 空隙
        frames.append(_mk(90 * 9 + 300, foot))
        frames.append(_mk(90 * 9 + 309, foot))
    q = link_quality(frames, expected_period_ms=20)
    assert q["stamp_mode"] == "arrival", q["stamp_mode"]
    assert q["per_foot"]["left"]["gap_count"] >= 1, q["per_foot"]["left"]
    assert q["verdict"] in ("degraded", "unusable"), q["verdict"]
    assert q["period_matches_setting"] is False


def test_link_quality_detects_periodic_stamps():
    """严格等间隔 -> stamp_mode=periodic（丢包会压缩时间轴，需另外告警）。"""
    from quality import link_quality

    frames = [_mk(i * 20, f) for f in ("left", "right") for i in range(60)]
    q = link_quality(frames, expected_period_ms=20)
    assert q["stamp_mode"] == "periodic", q["stamp_mode"]
    assert q["period_matches_setting"] is True
    assert any("等间隔" in n for n in q["notes"])


def test_bridge_short_gaps_inserts_interpolated_frames():
    """10 ms 采样中间缺 100 ms -> 应插入 9 帧线性插值。"""
    from quality import bridge_short_gaps

    frames = [_mk(i * 10, "left", 0.0) for i in range(5)]
    frames.append(_mk(140, "left", 1000.0))
    out, st = bridge_short_gaps(frames, max_gap_ms=200)
    assert st["bridged_gaps"] == 1, st
    assert st["inserted_frames"] == 9, st
    assert len(out) == len(frames) + 9
    # 插值帧的压力应落在两端之间
    mid = [f for f in out if 40 < f.timestamp_ms < 140]
    assert len(mid) == 9
    assert all(0.0 < f.values[0] < 1000.0 for f in mid)


def test_bridge_leaves_long_gaps_alone():
    """超过 max_gap_ms 的空隙是真丢了一段，不许插值伪造数据。"""
    from quality import bridge_short_gaps

    frames = [_mk(i * 10, "left", 0.0) for i in range(5)]
    frames.append(_mk(540, "left", 1000.0))
    out, st = bridge_short_gaps(frames, max_gap_ms=200)
    assert st["inserted_frames"] == 0, st
    assert st["left_as_is_gaps"] == 1, st
    assert len(out) == len(frames)
