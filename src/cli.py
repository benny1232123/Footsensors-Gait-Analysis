"""CLI：从 25 列 Excel / 原始二进制帧流提取步态参数。"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from config import GaitConfig
from es18p import Frame, fit_calibration, parse_stream
from extended import segment_by_activity, slice_by_seconds, static_balance, walking_metrics
from gait import extract_gait
from quality import bridge_short_gaps, link_quality

EXCEL_COLUMNS = [f"p{i:02d}" for i in range(18)]


def load_excel(
    path: str | Path,
    *,
    raw_resistance: bool = False,
    config: GaitConfig = GaitConfig(),
    drop_zero_frames: bool = False,
) -> list[Frame]:
    """读取上位机导出的 25 列 Excel/CSV（timestamp_ms / time_local / foot / p00..p17）。"""
    import pandas as pd

    p = Path(path)
    if p.suffix.lower() in (".csv", ".txt"):
        # 上位机导出的 CSV 常带 BOM
        df = pd.read_csv(p, encoding="utf-8-sig")
    else:
        df = pd.read_excel(p, sheet_name=0)
    cols = {c.lower(): c for c in df.columns}
    if "timestamp_ms" not in cols:
        raise ValueError("Excel 缺少 timestamp_ms 列")
    foot_col = cols.get("foot")
    if foot_col is None:
        raise ValueError("Excel 缺少 foot 列")

    # 表头别名容错（手册 6.3.1）
    p_cols = []
    for i in range(18):
        for alias in (f"p{i:02d}", f"p{i}", f"P{i:02d}", f"P{i}"):
            if alias in cols:
                p_cols.append(cols[alias])
                break
    if len(p_cols) < 6:
        raise ValueError(f"仅识别到 {len(p_cols)} 个压力列，至少需要 6 个")

    frames: list[Frame] = []
    for _, row in df.iterrows():
        raw = np.asarray([float(row[c]) if not pd.isna(row[c]) else 0.0 for c in p_cols], dtype=np.float64)
        if raw.size < 18:
            raw = np.pad(raw, (0, 18 - raw.size))
        # 全 0 帧是 swing 期证据，事件检测必须保留。
        # 上位机"数据分析"页会跳过它们，但那是为了回放绘图，不是参数提取。
        if drop_zero_frames and not np.any(raw):
            continue
        foot_val = str(row[foot_col]).strip().lower()
        foot = "left" if foot_val in ("left", "左脚", "左", "1") else "right"
        frames.append(Frame(timestamp_ms=float(row[cols["timestamp_ms"]]), foot=foot, values=raw))

    frames.sort(key=lambda f: f.timestamp_ms)
    return frames


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ES-18P 足底压力步态参数提取")
    ap.add_argument("input", nargs="?", help="Excel (.xlsx/.csv) 或原始二进制 (.bin) 文件路径；--calibrate 时可省略")
    ap.add_argument("--format", choices=("excel", "raw"), default=None)
    ap.add_argument("--config", help="JSON 配置文件路径")
    ap.add_argument("--period-ms", type=int, default=None, help="原始帧流采样周期（SETT）")
    ap.add_argument("--timestamp-version", choices=("standard", "syncts"), default="standard")
    ap.add_argument("-o", "--output", help="输出 JSON 路径；不指定则打印到 stdout")
    ap.add_argument("--calibrate", action="store_true", help="用内置压力曲线表拟合标定系数")
    ap.add_argument("--extended", action="store_true", help="额外输出扩展指标（触地模式/负荷率/分区PTI/静态平衡/逐点）")
    ap.add_argument("--auto-segment", action="store_true", help="按总力 CV 自动切步行/静止段，只对步行段出参数")
    ap.add_argument("--walk-range", help="手动指定步行段，相对首帧秒数，如 108-164")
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
        frames = parse_stream(Path(args.input).read_bytes(), args.period_ms or config.frame_period_ms)
    else:
        frames = load_excel(args.input, config=config)
    if not frames:
        print("错误：未读到任何帧", file=sys.stderr)
        return 2

    # 质量报告必须在任何插值之前算，否则反映的是修过的数据而不是真实链路
    quality = link_quality(frames, expected_period_ms=config.frame_period_ms) if args.quality else None
    bridge_stats = None
    if args.bridge_gaps:
        frames, bridge_stats = bridge_short_gaps(frames, max_gap_ms=args.bridge_gaps)

    # ---- 分段：整段直接算会把站立/停顿当成超长支撑相，步频会掉到个位数 ----
    analysis_frames = frames
    segmentation: dict = {"mode": "whole", "note": "整段分析，未分段"}
    if args.walk_range:
        a, b = _parse_range(args.walk_range)
        analysis_frames = slice_by_seconds(frames, a, b)
        segmentation = {"mode": "manual", "walk_range_s": [a, b], "n_frames": len(analysis_frames)}
    elif args.auto_segment:
        segs = segment_by_activity(frames)
        walks = [s for s in segs if s["label"] == "walk"]
        segmentation = {"mode": "auto", "segments": segs}
        if walks:
            best = max(walks, key=lambda s: s["end_s"] - s["start_s"])
            analysis_frames = slice_by_seconds(frames, best["start_s"], best["end_s"])
            segmentation["used_walk_range_s"] = [best["start_s"], best["end_s"]]
        else:
            segmentation["warning"] = "未识别出步行段，退回整段分析"

    result = extract_gait(analysis_frames, config, timestamp_version=args.timestamp_version)
    payload = result.as_dict()
    payload["segmentation"] = segmentation

    if quality is not None:
        payload["link_quality"] = quality
    if bridge_stats is not None:
        payload["gap_bridging"] = bridge_stats

    if args.extended:
        payload["extended"] = walking_metrics(analysis_frames, config).as_dict()
        if args.static_range:
            sa, sb = _parse_range(args.static_range)
            payload["static"] = static_balance(slice_by_seconds(frames, sa, sb))

    text = json.dumps(payload, indent=2, ensure_ascii=False)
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


if __name__ == "__main__":
    sys.exit(main())
