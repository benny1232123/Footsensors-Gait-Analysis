"""批量跑一个目录下的采集文件，输出一张汇总表（每条记录一行）。

用法：
    PYTHONPATH=src python src/batch_report.py data/collect_20261207 \
        --body-weight-kg 70 --period-ms 20 -o out/summary.csv

为什么需要：补采一轮有 10 条记录，逐条看 JSON 太低效，也容易漏掉"分段失败"
或"接触数不足"这类整条无效的情况。这里把每条的关键量并到一行，
并对 10 条记录做同样的口径，便于横向比较。

每条记录的处理与 CLI 一致：
  1. 读文件（严格校验，缺列/NaN 直接记错误，不静默跳过）
  2. 可选 --range 指定区间；否则自动分段取最长周期性加载段
  3. 提取时间/力参数 + 扩展指标
  4. 记录使用的区间、完整接触数、以及是否触发警告
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

from cli import _json_safe, _parse_range, load_excel
from config import GaitConfig
from dataclasses import replace

from extended import segment_by_activity, slice_by_seconds, walking_metrics
from gait import extract_gait
from quality import link_quality

COLUMNS = [
    "file",
    "n_frames",
    "duration_s",
    "mode",
    "used_range_s",
    "n_contacts",
    "n_used",
    "stance_ms",
    "stance_sd_ms",
    "swing_ms",
    "stride_ms",
    "stride_cv_pct",
    "cadence_spm",
    "duty_pct",
    "sym_stance_LR",
    "peak_bw_L",
    "peak_bw_R",
    "hind_pct_L",
    "mid_pct_L",
    "fore_pct_L",
    "hind_pct_R",
    "mid_pct_R",
    "fore_pct_R",
    "arch_L",
    "arch_R",
    "strike_L",
    "strike_R",
    "loading_L",
    "loading_R",
    "missing_frames_est",
    "status",
]


def _round(v, n=1):
    if isinstance(v, (int, float)):
        return round(float(v), n)
    return v


def process(path: Path, cfg: GaitConfig, period_ms: int, fixed_range: tuple[float, float] | None) -> dict:
    row: dict = {"file": path.name}
    frames = load_excel(path, config=cfg)
    row["n_frames"] = len(frames)
    row["duration_s"] = _round((frames[-1].timestamp_ms - frames[0].timestamp_ms) / 1000.0, 1)

    q = link_quality(frames, expected_period_ms=period_ms)
    row["missing_frames_est"] = sum(v.get("estimated_missed_frames") or 0 for v in q["per_foot"].values())

    if fixed_range:
        a, b = fixed_range
        sub = slice_by_seconds(frames, a, b)
        row["mode"] = "manual"
        row["used_range_s"] = f"{a:g}-{b:g}"
    else:
        segs = segment_by_activity(frames)
        walks = [s for s in segs if s["label"] == "walk"]
        row["mode"] = "auto"
        if walks:
            best = max(walks, key=lambda s: s["end_s"] - s["start_s"])
            sub = slice_by_seconds(frames, best["start_s"], best["end_s"])
            row["used_range_s"] = f"{best['start_s']:g}-{best['end_s']:g}"
        else:
            row["status"] = "no_cyclic_segment"
            return row

    res = extract_gait(sub, cfg)
    T = res.temporal
    row["n_contacts"] = T.get("n_contacts_total")
    row["n_used"] = T.get("n_contacts_used")
    row["stance_ms"] = _round(T.get("stance_time_mean_ms"))
    row["stance_sd_ms"] = _round(T.get("stance_time_std_ms"))
    row["swing_ms"] = _round(T.get("swing_time_mean_ms"))
    row["stride_ms"] = _round(T.get("stride_time_mean_ms"))
    row["stride_cv_pct"] = _round(T.get("stride_time_cv_pct"))
    row["cadence_spm"] = _round(T.get("cadence_spm"))
    row["duty_pct"] = _round(T.get("duty_factor_pct"))
    row["sym_stance_LR"] = _round(T.get("stance_symmetry_ratio"), 3)

    w = walking_metrics(sub, cfg).walk
    for foot, tag in (("left", "L"), ("right", "R")):
        row[f"peak_bw_{tag}"] = _round(w.get(f"{foot}_peak_total_bw"), 3)
        row[f"hind_pct_{tag}"] = _round(w.get(f"{foot}_load_hindfoot_pct"))
        row[f"mid_pct_{tag}"] = _round(w.get(f"{foot}_load_midfoot_pct"))
        row[f"fore_pct_{tag}"] = _round(w.get(f"{foot}_load_forefoot_pct"))
        row[f"arch_{tag}"] = _round(w.get(f"{foot}_arch_index_loaded"), 3)
        row[f"strike_{tag}"] = w.get(f"{foot}_foot_strike_mode")
        row[f"loading_{tag}"] = _round(w.get(f"{foot}_loading_rate_N_per_s_median"), 0)

    row["status"] = "ok" if T.get("n_valid_strides") else "insufficient_cycles"
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="批量跑一个目录下的采集文件，输出汇总表")
    ap.add_argument("folder", help="包含 .csv/.xlsx 的目录")
    ap.add_argument("--body-weight-kg", type=float, default=None)
    ap.add_argument("--period-ms", type=int, default=50)
    ap.add_argument("--range", dest="range_", help="对所有文件使用同一区间，如 10-170（缺省自动分段）")
    ap.add_argument("-o", "--output", default="out/summary.csv")
    args = ap.parse_args(argv)

    cfg = GaitConfig()
    if args.body_weight_kg:
        cfg = replace(cfg, body_weight_kg=args.body_weight_kg)
    fixed = _parse_range(args.range_) if args.range_ else None

    folder = Path(args.folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".csv", ".xlsx", ".xls"))
    if not files:
        print(f"错误：{folder} 下没有 .csv/.xlsx", file=sys.stderr)
        return 2

    rows = []
    for p in files:
        try:
            rows.append(process(p, cfg, args.period_ms, fixed))
            print(f"ok   {p.name}")
        except Exception as exc:  # 单条失败不影响整批
            rows.append({"file": p.name, "status": f"error: {exc}"})
            print(f"FAIL {p.name}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    print(f"\nsummary: {out}  ({len(rows)} files)")

    # 同时留一份 JSON，便于后续脚本读取（NaN 已清洗为 None）
    json.dump(_json_safe(rows), open(out.with_suffix(".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, allow_nan=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
