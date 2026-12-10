"""CLI：从 25 列 Excel / 原始二进制帧流提取步态参数。"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from config import GaitConfig
from es18p import Frame, fit_calibration, parse_stream, pressure_curve
from extended import (
    SEGMENT_NOTE,
    segment_by_activity,
    slice_by_ranges,
    slice_by_seconds,
    static_balance,
    walking_metrics,
)
from gait import extract_gait
from quality import bridge_short_gaps, link_quality

EXCEL_COLUMNS = [f"p{i:02d}" for i in range(18)]

FOOT_LEFT_TOKENS = {"left", "左脚", "左", "l", "1"}
FOOT_RIGHT_TOKENS = {"right", "右脚", "右", "r", "2"}


def _json_safe(obj):
    """把 NaN/Inf 换成 None，numpy 标量换成本类型。

    json.dumps 默认会把 NaN 写成裸 `NaN`，这不是合法 JSON，
    下游（JS/严格解析器）会直接报错，绘图格式化也会被 nan 打崩。
    """
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def load_excel(
    path: str | Path,
    *,
    raw_resistance: bool = False,
    config: GaitConfig = GaitConfig(),
    drop_zero_frames: bool = False,
    on_missing_channel: str = "raise",
) -> list[Frame]:
    """读取上位机导出的 25 列 Excel/CSV（timestamp_ms / time_local / foot / p00..p17）。

    严格性（F04 修正）：
    - **18 个压力列必须齐全**。旧版缺中间通道时会顺序读取剩余列再在末尾补 0，
      等于把 p05 的值写进 p04 的位置、并把后半只脚全部置零——静默产出错误分区。
    - 空值不再填 0：NaN 意味着该帧该点没有有效读数，填 0 会被当成"该点卸载"。
      默认直接报错并给出前几处行号；确实要填 0 时显式传 on_missing_channel="zero"。
    - 未知脚位不再默认成右脚，直接报错。

    raw_resistance=True 时把 p00..p17 当作电阻原始值（r×10，单位 0.1 kΩ），
    走 pressure_curve 换算成 gf；默认 False，即值已是标定后的 gf。
    """
    import pandas as pd

    p = Path(path)
    if p.suffix.lower() in (".csv", ".txt"):
        # 上位机导出的 CSV 常带 BOM
        df = pd.read_csv(p, encoding="utf-8-sig")
    else:
        df = pd.read_excel(p, sheet_name=0, engine="openpyxl")
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "timestamp_ms" not in cols:
        raise ValueError("Excel 缺少 timestamp_ms 列")
    foot_col = cols.get("foot")
    if foot_col is None:
        raise ValueError("Excel 缺少 foot 列")

    # 表头别名容错（手册 6.3.1），但必须按序号逐个命中，不允许"跳到下一个"
    p_cols: list = []
    missing: list[int] = []
    for i in range(18):
        hit = None
        for alias in (f"p{i:02d}", f"p{i}", f"P{i:02d}", f"P{i}"):
            if alias in cols:
                hit = cols[alias]
                break
        if hit is None:
            missing.append(i)
        p_cols.append(hit)
    if missing:
        raise ValueError(
            f"缺少压力通道列 {missing}（共需 p00–p17 全部 18 列）。"
            "缺列不能顺序顶替或末尾补零：那会把后一个点的读数放到前一个点的位置上。"
        )

    val = df[p_cols].to_numpy(dtype=np.float64)
    nan_mask = ~np.isfinite(val)
    if nan_mask.any():
        rows = np.unique(np.where(nan_mask)[0])[:5].tolist()
        n_bad = int(np.isnan(val).sum())
        if on_missing_channel == "zero":
            val = np.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            raise ValueError(
                f"{n_bad} 个压力值缺失（NaN/Inf），首批行号 {rows}。"
                "空值填 0 会把该点当成卸载，改变分区与 CoP；"
                "确认要填 0 请显式传 on_missing_channel='zero'，或回到采集端补齐。"
            )

    if raw_resistance:
        # r×10 (0.1 kΩ) -> kΩ -> gf
        val = np.vstack([pressure_curve(row / 10.0) for row in val]) if val.size else val

    ts = df[cols["timestamp_ms"]].to_numpy(dtype=np.float64)
    feet_raw = df[foot_col].astype(str).str.strip().str.lower()
    unknown = sorted(set(feet_raw) - FOOT_LEFT_TOKENS - FOOT_RIGHT_TOKENS)
    if unknown:
        raise ValueError(f"未知脚位取值 {unknown}；只接受 {sorted(FOOT_LEFT_TOKENS)} / {sorted(FOOT_RIGHT_TOKENS)}")

    frames: list[Frame] = []
    for i in range(len(df)):
        raw = val[i]
        # 全 0 帧是 swing 期证据，事件检测必须保留。
        # 上位机"数据分析"页会跳过它们，但那是为了回放绘图，不是参数提取。
        if drop_zero_frames and not np.any(raw):
            continue
        foot = "left" if feet_raw.iat[i] in FOOT_LEFT_TOKENS else "right"
        frames.append(Frame(timestamp_ms=float(ts[i]), foot=foot, values=raw))

    frames.sort(key=lambda f: f.timestamp_ms)
    return frames


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ES-18P 足底压力步态参数提取")
    ap.add_argument("input", nargs="?", help="Excel (.xlsx/.csv) 或原始二进制 (.bin) 文件路径；--calibrate 时可省略")
    ap.add_argument("--format", choices=("excel", "raw"), default=None)
    ap.add_argument("--config", help="JSON 配置文件路径")
    ap.add_argument("--period-ms", type=int, default=None, help="原始帧流采样周期（SETT，单脚口径）")
    ap.add_argument(
        "--timestamp-basis",
        choices=("per_foot", "stream"),
        default="per_foot",
        help="原始帧流的时间戳分配方式：per_foot=SETT 为单脚周期（默认，实测口径）；stream=按全流顺序",
    )
    ap.add_argument("--raw-resistance", action="store_true", help="输入是 SETO=R 电阻原始值（r×10），先换算成 gf")
    ap.add_argument("--timestamp-version", choices=("standard", "syncts"), default="standard")
    ap.add_argument("-o", "--output", help="输出 JSON 路径；不指定则打印到 stdout")
    ap.add_argument("--calibrate", action="store_true", help="用内置压力曲线表拟合标定系数")
    ap.add_argument("--extended", action="store_true", help="额外输出扩展指标（触地模式/负荷率/分区PTI/静态平衡/逐点）")
    ap.add_argument("--auto-segment", action="store_true", help="按总力 CV 自动切步行/静止段，只对步行段出参数")
    ap.add_argument(
        "--walk-range",
        help="手动指定步行段，相对首帧秒数：单段 108-164，或多段拼接 3.2-6.8,11.4-15.0",
    )
    ap.add_argument("--static-range", help="手动指定静止段，相对首帧秒数，如 40-98")
    ap.add_argument("--body-weight-kg", type=float, default=None, help="受试者体重，用于 %BW 阈值（默认取配置 70）")
    ap.add_argument("--quality", action="store_true", help="输出链路质量报告（帧率/空隙/打戳方式）；户外 BLE 采集后先跑这个")
    ap.add_argument("--bridge-gaps", type=float, default=None, metavar="MS", help="先补齐不超过 MS 的短空隙再分析（缓解 BLE 丢包造成的假离地）")
    args = ap.parse_args(argv)

    config = GaitConfig.from_json(args.config) if args.config else GaitConfig()
    if args.body_weight_kg:
        config = replace(config, body_weight_kg=args.body_weight_kg)
    fmt = args.format or ("raw" if (args.input or "").lower().endswith(".bin") else "excel")

    if args.calibrate:
        # 厂家标定表（足底压力传感器压力曲线.xlsx）
        r = np.array([307, 170, 107, 85.7, 71.1, 54.1, 42.5, 35.8, 29.2, 25.7, 22.6, 20.4, 18.6, 15.4, 13.1, 11.3, 9.8, 8.9, 8.0], dtype=float)  # kΩ
        f = np.array([1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 25000, 30000, 35000, 40000, 45000, 50000], dtype=float)  # g
        gain, offset, r2, resid = fit_calibration(r, f)
        print(json.dumps({"gain": gain, "offset": offset, "r2": r2, "residual_std_g": float(np.std(resid))}, indent=2))
        return 0

    if not args.input:
        print("错误：需要指定输入文件（`--calibrate` 除外）", file=sys.stderr)
        return 2

    if fmt == "raw":
        frames = parse_stream(
            Path(args.input).read_bytes(),
            args.period_ms or config.frame_period_ms,
            timestamp_basis=args.timestamp_basis,
        )
    else:
        frames = load_excel(args.input, config=config, raw_resistance=args.raw_resistance)
    if not frames:
        print("错误：未读到任何帧", file=sys.stderr)
        return 2

    # 质量报告必须在任何插值之前算，否则反映的是修过的数据而不是真实链路。
    # 周期用 `--period-ms`（设备实际设定），不要再回落到配置默认值 50 ms，
    # 否则"设定周期一致性"这一项永远是拿 50 ms 去比实测值。
    expected_period = args.period_ms or config.frame_period_ms
    quality = link_quality(frames, expected_period_ms=expected_period) if args.quality else None
    bridge_stats = None
    if args.bridge_gaps:
        frames, bridge_stats = bridge_short_gaps(frames, max_gap_ms=args.bridge_gaps)

    # ---- 分段：整段直接算会把站立/停顿当成超长支撑相，步频会掉到个位数 ----
    analysis_frames = frames
    segmentation: dict = {"mode": "whole", "note": "整段分析，未分段；站立/停顿会被当成超长支撑相"}
    if args.walk_range:
        ranges = _parse_ranges(args.walk_range)
        analysis_frames = slice_by_ranges(frames, ranges)
        segmentation = {
            "mode": "manual" if len(ranges) == 1 else "manual_multi",
            "walk_range_s": [list(r) for r in ranges] if len(ranges) > 1 else list(ranges[0]),
            "n_frames": len(analysis_frames),
        }
        if len(ranges) > 1:
            segmentation["note"] = (
                "多区间拼接：段间空洞不参与接触与周期统计，跨段接触按首尾截断剔除。"
            )
    elif args.auto_segment:
        segs = segment_by_activity(frames)
        walks = [s for s in segs if s["label"] == "walk"]
        segmentation = {"mode": "auto", "segments": segs, "note": SEGMENT_NOTE}
        if walks:
            best = max(walks, key=lambda s: s["end_s"] - s["start_s"])
            analysis_frames = slice_by_seconds(frames, best["start_s"], best["end_s"])
            segmentation["used_walk_range_s"] = [best["start_s"], best["end_s"]]
        else:
            # 不退回整段：整段含站立/停顿，算出来的支撑时间与步频没有意义，
            # 宁可不出数也不要出一个"看起来像结果"的错误数。
            analysis_frames = []
            segmentation["warning"] = (
                "未识别出周期性加载段，已跳过步态参数（不回退整段分析）。"
                "如需强制分析，请用 --walk-range 指定区间。"
            )

    if not analysis_frames:
        payload = {
            "n_contacts": 0,
            "temporal": {},
            "pressure": {},
            "spatial": {},
            "notes": ["分析段为空，未计算任何参数"],
            "contacts": [],
            "segmentation": segmentation,
        }
    else:
        result = extract_gait(analysis_frames, config, timestamp_version=args.timestamp_version)
        payload = result.as_dict()
        payload["segmentation"] = segmentation

        if args.extended:
            payload["extended"] = walking_metrics(analysis_frames, config).as_dict()
            if args.static_range:
                sa, sb = _parse_range(args.static_range)
                payload["static"] = static_balance(slice_by_seconds(frames, sa, sb), config)
                note = payload["static"].get("static_validity_note")
                if note:
                    print(f"[警告] 静态段无效：{note}", file=sys.stderr)

    if quality is not None:
        payload["link_quality"] = quality
    if bridge_stats is not None:
        payload["gap_bridging"] = bridge_stats

    payload = _json_safe(payload)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"written: {args.output}")
    else:
        print(text)
    return 0


def _parse_range(s: str) -> tuple[float, float]:
    """解析 `108-164` 形式的秒数区间。"""
    try:
        a, b = s.split("-")
        return float(a), float(b)
    except ValueError as e:
        raise SystemExit(f"--walk-range/--static-range 需要 `起-止` 秒数，例如 108-164，收到: {s}") from e


def _parse_ranges(s: str) -> list[tuple[float, float]]:
    """解析单区间 `108-164`，或多区间 `3.2-6.8,11.4-15.0`（逗号分隔）。

    多区间用于短场地往返：只取每趟单程的稳态中段，剔掉起停与转身。
    """
    out: list[tuple[float, float]] = []
    for chunk in s.replace(";", ",").replace("，", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            a, b = chunk.split("-")
            a_f, b_f = float(a), float(b)
        except ValueError as e:
            raise SystemExit(
                f"区间需为 `起-止` 秒数，多段用逗号分隔，例如 108-164 或 3.2-6.8,11.4-15.0，收到: {chunk}"
            ) from e
        if b_f <= a_f:
            raise SystemExit(f"区间起止颠倒: {chunk}")
        out.append((a_f, b_f))
    if not out:
        raise SystemExit(f"未解析出任何区间: {s}")
    return out


if __name__ == "__main__":
    sys.exit(main())
