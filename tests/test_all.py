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
    """SETT 是**单脚**周期：双脚交替时同一条流里相邻帧只隔 period/2。"""
    frames = parse_stream(synth_raw_bytes(n_frames=4), 50)  # 交替 左/右/左/右
    assert [f.timestamp_ms for f in frames] == [0, 0, 50, 50]
    # 只有一只脚时两种口径一致
    one = parse_stream(synth_raw_bytes(n_frames=1), 50)
    assert [f.timestamp_ms for f in one] == [0]


def test_parse_stream_stream_basis_is_legacy_order():
    frames = parse_stream(synth_raw_bytes(n_frames=5), 50, timestamp_basis="stream")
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
    # 步频 110 spm -> 一步 = 545 ms，一个步态周期 = 2 步 ≈ 1090 ms
    assert abs(result.temporal["stride_time_mean_ms"] - 1090) < 120, result.temporal["stride_time_mean_ms"]
    # 步频必须按"每步"算：2 × 60 / stride
    assert 100 < result.temporal["cadence_spm"] < 120, result.temporal["cadence_spm"]


def test_cadence_is_steps_per_minute_not_cycles():
    """回归点（F01）：60/stride 得到的是周期数/分，恰好是真步频的一半。"""
    frames = synth_gait_frames(n_steps=16, period_ms=25, stance_ms=350, cadence_spm=120)
    r = extract_gait(frames, GaitConfig())
    stride = r.temporal["stride_time_mean_ms"]
    assert abs(r.temporal["cadence_spm"] - 2 * 60000 / stride) < 1e-6
    assert abs(r.temporal["cadence_spm"] - 120) < 12, r.temporal["cadence_spm"]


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
    assert q["per_foot"]["left"]["long_interval_count"] >= 1, q["per_foot"]["left"]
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
    # 插值帧必须带标记，否则下游无法把 IC/TO 限定在真实采样帧上
    inserted = [f for f in out if f.interpolated]
    assert len(inserted) == 9, "插值帧未标记"
    assert all(not f.interpolated for f in out if f in frames)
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


# ---------------------------------------------------------------- 定义问题回归（F01–F12）

def _seq(values, foot="left", start=0, step=50):
    from es18p import Frame

    return [
        Frame(timestamp_ms=start + i * step, foot=foot, values=np.full(18, float(v)))
        for i, v in enumerate(values)
    ]


def _loaded(n, foot="left", start=0, step=50, val=1000.0):
    return _seq([val] * n, foot=foot, start=start, step=step)


def _zero(n, foot="left", start=0, step=50):
    return _seq([0.0] * n, foot=foot, start=start, step=step)


def test_debounce_requires_consecutive_frames():
    """F02：连续帧防抖此前配置存在但没接线，单帧越阈即可触发事件。"""
    from dataclasses import replace

    from gait import detect_contacts

    spike = _zero(6) + _loaded(1, start=300) + _zero(6, start=350)
    cfg1 = replace(GaitConfig(), event_hysteresis_frames=1, min_stance_ms=0, max_stance_ms=10000)
    cfg2 = replace(GaitConfig(), event_hysteresis_frames=2, min_stance_ms=0, max_stance_ms=10000)
    assert len(detect_contacts(spike, cfg1)) == 1
    assert len(detect_contacts(spike, cfg2)) == 0, "单帧尖峰不应触发接触"


def test_heel_off_not_triggered_at_contact_start_on_forefoot_strike():
    """F03：前掌先着地时，起点跟/掌比本来就低，不能判成 heel-off。"""
    from es18p import REGION_POINTS
    from gait import detect_contacts

    fore, hind = list(REGION_POINTS["forefoot"]), list(REGION_POINTS["hindfoot"])
    frames = []
    for i in range(12):
        v = np.zeros(18)
        v[fore] = 2000.0                 # 前掌从第一帧起就承重
        if i >= 3:
            v[hind] = 1500.0             # 足跟第 4 帧才上，之后保持
        from es18p import Frame

        frames.append(Frame(timestamp_ms=i * 20, foot="left", values=v))
    cs = detect_contacts(frames)
    assert len(cs) == 1
    c = cs[0]
    assert c.start_ms == 0.0
    # 旧逻辑会在这里返回 0.0（着地瞬间即判 heel-off）
    assert c.heel_off_ms is None or c.heel_off_ms > c.start_ms + 40


def test_toe_off_is_last_loaded_frame_and_unknown_when_truncated():
    """F03：TO 是卸载时刻（最后一个承重帧），不是前掌峰值时刻。"""
    from gait import detect_contacts

    frames = _zero(4) + _loaded(8, start=200) + _zero(4, start=600)
    c = detect_contacts(frames)[0]
    assert c.toe_off_ms == c.end_ms == 550.0
    assert c.forefoot_peak_ms is not None
    assert c.forefoot_peak_ms != c.toe_off_ms

    truncated = _loaded(10, start=0)
    c2 = detect_contacts(truncated)[0]
    assert c2.truncated_end and c2.toe_off_ms is None, "末帧被截断时 TO 不可知，不能猜"


def test_excel_missing_middle_channel_raises(tmp_path):
    """F04：缺中间通道时顺序顶替 + 末尾补零会让整条腿的读数错位。"""
    import pandas as pd

    from cli import load_excel

    cols = {"timestamp_ms": [0, 50], "foot": ["left", "left"]}
    for j in range(18):
        if j == 7:      # 故意缺 p07
            continue
        cols[f"p{j:02d}"] = [100, 100]
    path = tmp_path / "bad.xlsx"
    pd.DataFrame(cols).to_excel(path, index=False)
    with pytest.raises(ValueError, match="缺少压力通道"):
        load_excel(path)


def test_excel_nan_and_unknown_foot_raise(tmp_path):
    """F04：NaN 不许静默填 0；未知脚位不许默认右脚。"""
    import pandas as pd

    from cli import load_excel

    def frame(**over):
        d = {"timestamp_ms": 0, "foot": "left"}
        d.update({f"p{j:02d}": 100.0 for j in range(18)})
        d.update(over)
        return d

    p1 = tmp_path / "nan.xlsx"
    pd.DataFrame([frame(p03=np.nan)]).to_excel(p1, index=False)
    with pytest.raises(ValueError, match="缺失"):
        load_excel(p1)
    # 显式允许才填 0
    assert load_excel(p1, on_missing_channel="zero")[0].values[3] == 0.0

    p2 = tmp_path / "foot.xlsx"
    pd.DataFrame([frame(foot="footA")]).to_excel(p2, index=False)
    with pytest.raises(ValueError, match="未知脚位"):
        load_excel(p2)


def test_quality_interval_cv_uses_std_over_mean():
    """F06：CV 分母是均值，用中位数会在偏态分布下虚高。"""
    from quality import link_quality

    ivs = [20] * 20 + [200]
    frames = []
    t = 0.0
    frames.append(_mk(0, "left"))
    for d in ivs:
        t += d
        frames.append(_mk(t, "left"))
    q = link_quality(frames)["per_foot"]["left"]
    arr = np.array(ivs, dtype=float)
    assert abs(q["interval_cv"] - float(arr.std(ddof=1) / arr.mean())) < 1e-3


def test_quality_counts_duplicates_and_disorder():
    """F06：排序会把乱序和重复抹平，必须先计数再排序。"""
    from quality import link_quality

    frames = [_mk(0, "left"), _mk(50, "left"), _mk(20, "left"), _mk(50, "left"), _mk(100, "left")]
    q = link_quality(frames)["per_foot"]["left"]
    assert q["n_out_of_order"] == 1
    assert q["n_duplicate_ts"] == 1


def test_contact_records_interpolated_frames_and_keeps_ic_to_real():
    """F07：插值帧要计数，且 IC/TO 必须落在真实采样帧上。"""
    from gait import detect_contacts
    from quality import bridge_short_gaps

    base = (
        _zero(2, step=20)
        + _loaded(5, start=40, step=20)
        + _loaded(5, start=200, step=20)
        + _zero(2, start=300, step=20)
    )
    bridged, st = bridge_short_gaps(base, max_gap_ms=200)
    assert st["inserted_frames"] == 3, st
    cs = detect_contacts(bridged)
    assert len(cs) == 1
    c = cs[0]
    assert c.n_interpolated == 3
    assert c.start_ms == 40.0 and c.end_ms == 280.0
    assert c.toe_off_ms == 280.0


def test_truncated_contacts_excluded_from_stats():
    """F08：起点/终点不在数据内的接触，时长必然低估，不能进统计。"""
    from gait import extract_gait

    all_loaded = _loaded(12, start=0)
    r = extract_gait(all_loaded, GaitConfig())
    assert r.temporal["n_contacts_total"] == 1
    assert r.temporal["n_contacts_used"] == 0
    assert "stance_time_mean_ms" not in r.temporal


def test_cycle_break_skips_stride_across_rejected_contact():
    """F08：中间有接触被剔除时，不能跨过它配对出伪周期。"""
    from dataclasses import replace

    from gait import extract_gait

    frames = (
        _zero(3)
        + _loaded(5, start=150)          # 250 ms，保留
        + _zero(3, start=400)
        + _loaded(20, start=550)         # 1000 ms > 500，被剔除
        + _zero(3, start=1550)
        + _loaded(5, start=1700)
        + _zero(3, start=1950)
    )
    cfg = replace(GaitConfig(), max_stance_ms=500, min_valid_strides=1)
    r = extract_gait(frames, cfg)
    assert r.temporal["n_contacts_used"] == 2
    assert "stride_time_mean_ms" not in r.temporal
    assert any("打断" in n for n in r.notes)


def test_combined_force_sums_both_feet():
    """F09：交错流里单帧求和只是"某只脚"，合力必须双脚插值到同一栅格再相加。"""
    from extended import combined_total_series

    l = _loaded(20, foot="left", step=20)
    r = _loaded(20, foot="right", step=20, start=10)
    grid, tot = combined_total_series(sorted(l + r, key=lambda f: f.timestamp_ms), grid_ms=20)
    mid = tot[np.isfinite(tot)]
    assert len(mid) > 5
    # 每只脚 18 点 × 1000 = 18000；合力应接近 36000，而不是 18000
    assert np.allclose(mid[2:-2], 36000.0, rtol=1e-6), mid[:5]


def test_unknown_foot_strike_is_counted():
    """F10：unknown 不能从分类计数里消失，否则占比分母被动变化。"""
    from extended import walking_metrics

    from es18p import REGION_POINTS

    hind = list(REGION_POINTS["hindfoot"])
    frames = []
    for i in range(24):
        v = np.zeros(18)
        if 4 <= i <= 16:              # 只有足跟承重 -> 前掌始终未超阈 -> unknown
            v[hind] = 3000.0
        from es18p import Frame

        frames.append(Frame(timestamp_ms=i * 50, foot="left", values=v))
    res = walking_metrics(frames, GaitConfig())
    counts = res.walk["left_foot_strike_counts"]
    assert counts.get("unknown", 0) >= 1, counts


def test_symmetry_uses_per_contact_mean_not_sum():
    """F10：累加冲量随接触次数变化，左右对比必须用每接触均值。"""
    from extended import walking_metrics

    left = (
        _zero(3)
        + _loaded(6, start=150)
        + _zero(3, start=450)
        + _loaded(6, start=600)
        + _zero(3, start=900)
    )
    right = (
        _zero(3, foot="right")
        + _loaded(6, foot="right", start=150)
        + _zero(3, foot="right", start=450)
    )
    frames = sorted(left + right, key=lambda f: f.timestamp_ms)
    res = walking_metrics(frames, GaitConfig())
    # 左右每次接触的力-时间积分相同（波形一样），比值必须 ≈ 1，而不是 2
    assert abs(res.walk["sym_force_integral_ratio_L_over_R"] - 1.0) < 0.05


def test_json_output_has_no_nan():
    """F12：NaN 不是合法 JSON，输出前必须清洗。"""
    import json

    from cli import _json_safe

    payload = {"a": float("nan"), "b": [float("inf"), 1.0], "c": np.float64("nan")}
    txt = json.dumps(_json_safe(payload), allow_nan=False)
    assert "NaN" not in txt
    assert json.loads(txt) == {"a": None, "b": [None, 1.0], "c": None}


def test_pressure_curve_survives_zero_resistance():
    """F12：r=0 会除零，必须按无载处理。"""
    from es18p import pressure_curve, pressure_per_point

    y = pressure_curve(np.array([0.0, 10.0]))
    assert y[0] == 0.0 and y[1] > 0
    z = pressure_per_point(np.array([0.0, 10.0]), np.array([10.0, 10.0]), suppress_crosstalk=False)
    assert z[0] == 0.0


def _static_frames(per_foot_g: float, n: int = 40):
    """构造双足静态段：每只脚合计 per_foot_g，足跟 40% / 前掌 60%。"""
    from es18p import Frame

    hind = list(REGION_POINTS["hindfoot"])
    fore = list(REGION_POINTS["forefoot"])
    frames = []
    for i in range(n):
        for foot, off in (("left", 0), ("right", 10)):
            v = np.zeros(18)
            v[hind] = per_foot_g * 0.4 / len(hind)
            v[fore] = per_foot_g * 0.6 / len(fore)
            frames.append(Frame(timestamp_ms=i * 20 + off, foot=foot, values=v))
    return frames


def test_static_segment_rejects_sitting_posture():
    """静态段若只有小部分体重压在鞋垫上（坐姿），必须标为无效而不是照常给数。

    实测踩坑：40–98 s 被当作"站立"，双脚合力仅 0.27 BW，负重 51/49 与 CoP
    稳定性全部建立在坐姿上。此判定把这类窗口挡在结论之外。
    """
    from extended import static_balance

    cfg = GaitConfig(body_weight_kg=70.0)          # 1 BW = 70 000 gf
    stand = static_balance(_static_frames(35000.0), cfg)   # 双脚 70 000 = 1.00 BW
    sit = static_balance(_static_frames(9500.0), cfg)      # 双脚 19 000 = 0.27 BW

    assert stand["static_segment_valid"] is True
    assert abs(stand["static_load_fraction_bw"] - 1.0) < 0.01
    assert "static_validity_note" not in stand

    assert sit["static_segment_valid"] is False
    assert sit["static_load_fraction_bw"] < 0.30
    assert "坐姿" in sit["static_validity_note"]


def test_long_stance_flags_possible_turn():
    """转身碾转的接触会明显长于正常步，必须被点出来，而不是悄悄拉高支撑时间均值。

    A06 走 10 m 往返必然转身。绕行转身（walking turn）接触时长正常，
    原地碾转（pivot turn）脚在地面停住 1-2 s，仍落在 max_stance_ms=2000 之内、
    会被当成"完整接触"计入统计。这里用插入承重帧模拟碾转。
    """
    from es18p import Frame

    cfg = GaitConfig(body_weight_kg=70.0)
    thr = cfg.contact_frac_bw * 70000.0
    frames = synth_gait_frames(n_steps=20, period_ms=50, stance_ms=350, cadence_spm=110)

    base = extract_gait(frames, cfg)
    med = base.temporal["stance_time_median_ms"]
    assert base.temporal["stance_time_max_ms"] < med * cfg.turn_stance_ratio
    assert not any("转身" in n for n in base.notes)

    # 找出右脚最长的一段连续承重，在中间插入 20 帧（+1000 ms）
    right = [f for f in frames if f.foot == "right"]
    held = [f.values.sum() > thr for f in right]
    best, cur = (0, 0), None
    for i, m in enumerate(held):
        if m and cur is None:
            cur = i
        if cur is not None and (not m or i == len(held) - 1):
            end = i if not m else i + 1
            if end - cur > best[1] - best[0]:
                best = (cur, end)
            cur = None
    a, b = best
    assert b - a >= 3, f"没找到足够的承重帧：{best}"
    mid = right[(a + b) // 2]

    period, extra = 50, 20
    new_right: list[Frame] = []
    for f in right:
        if f.timestamp_ms > mid.timestamp_ms:
            new_right.append(
                Frame(timestamp_ms=f.timestamp_ms + extra * period, foot=f.foot, values=f.values)
            )
        else:
            new_right.append(f)
        if f.timestamp_ms == mid.timestamp_ms:
            for m in range(1, extra + 1):
                new_right.append(
                    Frame(timestamp_ms=mid.timestamp_ms + m * period, foot="right", values=mid.values)
                )

    frames2 = sorted(
        [f for f in frames if f.foot == "left"] + new_right,
        key=lambda f: (f.timestamp_ms, f.foot),
    )
    r = extract_gait(frames2, cfg)
    t = r.temporal
    assert t["stance_time_max_ms"] > t["stance_time_median_ms"] * cfg.turn_stance_ratio
    assert t["stance_time_p95_ms"] >= t["stance_time_median_ms"]
    assert any("转身" in n for n in r.notes), r.notes
    # 超长接触要给出具体时刻，否则无法定位转身/停步边界
    assert t["long_contact_count"] >= 1
    assert len(t["long_contact_start_s"]) == t["long_contact_count"]
    assert t["long_contact_start_s"] == sorted(t["long_contact_start_s"])


def test_parse_walk_ranges_single_and_multi():
    """短场地往返需要多区间拼接；单区间必须仍然兼容旧写法。"""
    from cli import _parse_ranges

    assert _parse_ranges("108-164") == [(108.0, 164.0)]
    assert _parse_ranges("3.2-6.8,11.4-15.0") == [(3.2, 6.8), (11.4, 15.0)]
    assert _parse_ranges("3.2-6.8; 11.4-15.0") == [(3.2, 6.8), (11.4, 15.0)]
    for bad in ("108", "164-108", "", "a-b"):
        try:
            _parse_ranges(bad)
        except SystemExit:
            continue
        raise AssertionError(f"应拒绝非法区间: {bad!r}")


def test_slice_by_ranges_drops_turn_gap():
    """拼接多段时，段间空洞必须被剔除，不能被当成连续采样。"""
    from extended import slice_by_ranges, slice_by_seconds

    frames = synth_gait_frames(n_steps=24, period_ms=50, stance_ms=350, cadence_spm=110)
    t0 = frames[0].timestamp_ms
    picked = slice_by_ranges(frames, [(1.0, 2.0), (4.0, 5.0)])

    assert picked, "多区间未取到帧"
    assert picked == sorted(picked, key=lambda f: (f.timestamp_ms, f.foot))
    rel = [(f.timestamp_ms - t0) / 1000.0 for f in picked]
    assert min(rel) >= 1.0 and max(rel) < 5.0
    assert not [x for x in rel if 2.0 <= x < 4.0], "2-4 s 空洞应被完全剔除"
    # 单区间行为必须与 slice_by_seconds 相同
    a = slice_by_ranges(frames, [(1.0, 2.0)])
    b = slice_by_seconds(frames, 1.0, 2.0)
    assert [f.timestamp_ms for f in a] == [f.timestamp_ms for f in b]
