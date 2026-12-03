"""生成合成 25 列 Excel，演示 cli.py 的完整输入格式。

⚠️ SYNTHETIC DATA — 仅用于验证流程，不是实测数据。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from synth import synth_gait_frames


def main() -> None:
    frames = synth_gait_frames(n_steps=16, period_ms=50, stance_ms=350, cadence_spm=110)
    rows = []
    for i, f in enumerate(frames):
        row = {
            "id": i + 1,
            "timestamp_ms": int(f.timestamp_ms),
            "time_local": "",
            "foot": "左脚" if f.foot == "left" else "右脚",
            "tester_name": "SYNTHETIC",
            "tester_gender": "",
            "tester_age": "",
        }
        row.update({f"p{j:02d}": int(round(v)) for j, v in enumerate(f.values)})
        rows.append(row)

    out = Path(__file__).resolve().parents[1] / "data" / "demo_synthetic.xlsx"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_excel(out, sheet_name="pressure", index=False)
    print(f"written: {out}  ({len(rows)} rows, SYNTHETIC)")


if __name__ == "__main__":
    main()
