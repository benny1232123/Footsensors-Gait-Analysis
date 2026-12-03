"""CLI：从 25 列 Excel / 原始二进制帧流提取步态参数。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from config import GaitConfig
from es18p import Frame, fit_calibration, parse_stream
from gait import extract_gait

EXCEL_COLUMNS = [f"p{i:02d}" for i in range(18)]


def load_excel(
    path: str | Path,
    *,
    raw_resistance: bool = False,
    config: GaitConfig = GaitConfig(),
    drop_zero_frames: bool = False,
) -> list[Frame]:
    """读取上位机导出的 25 列 Excel（timestamp_ms / time_local / foot / p00..p17）。"""
    import pandas as pd

    df = pd.read_excel(path, sheet_name=0)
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
    ap.add_argument("input", help="Excel (.xlsx/.csv) 或原始二进制 (.bin) 文件路径")
    ap.add_argument("--format", choices=("excel", "raw"), default=None)
    ap.add_argument("--config", help="JSON 配置文件路径")
    ap.add_argument("--period-ms", type=int, default=None, help="原始帧流采样周期（SETT）")
    ap.add_argument("--timestamp-version", choices=("standard", "syncts"), default="standard")
    ap.add_argument("--output", help="输出 JSON 路径；不指定则打印到 stdout")
    ap.add_argument("--calibrate", action="store_true", help="用内置压力曲线表拟合标定系数")
    args = ap.parse_args(argv)

    config = GaitConfig.from_json(args.config) if args.config else GaitConfig()
    fmt = args.format or ("raw" if args.input.lower().endswith(".bin") else "excel")

    if args.calibrate:
        # 厂家标定表（足底压力传感器压力曲线.xlsx）
        r = np.array([307, 170, 107, 85.7, 71.1, 54.1, 42.5, 35.8, 29.2, 25.7, 22.6, 20.4, 18.6, 15.4, 13.1, 11.3, 9.8, 8.9, 8.0], dtype=float)  # kΩ
        f = np.array([1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 25000, 30000, 35000, 40000, 45000, 50000], dtype=float)  # g
        gain, offset, r2, resid = fit_calibration(r, f)
        print(json.dumps({"gain": gain, "offset": offset, "r2": r2, "residual_std_g": float(np.std(resid))}, indent=2))
        return 0

    if fmt == "raw":
        frames = parse_stream(Path(args.input).read_bytes(), args.period_ms or config.frame_period_ms)
    else:
        frames = load_excel(args.input, config=config)

    result = extract_gait(frames, config, timestamp_version=args.timestamp_version)
    payload = json.dumps(result.as_dict(), indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(payload, encoding="utf-8")
        print(f"written: {args.output}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
