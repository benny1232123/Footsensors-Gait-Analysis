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


def test_cop_normalized_range():
    p = np.zeros(18)
    p[:6] = 100  # 全在前掌 -> 纵向 0
    cop = center_of_pressure(p)
    assert cop[0] == 0.0
    p = np.zeros(18)
    p[12:] = 100  # 全在足跟 -> 纵向 1
    cop = center_of_pressure(p)
    assert cop[0] == 1.0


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
