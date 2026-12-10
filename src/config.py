"""阈值与算法超参集中配置（禁硬编码魔数）。

默认值来源：
- 帧周期/量程/死区：ES-18P 通信协议手册 V1.5
- 步态事件阈值：文献常用值，标注为"可调"，需按受试者体重和穿着条件校准
- 所有阈值可通过 config.json 覆盖，不写死在算法代码里
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GaitConfig:
    # --- 设备侧（来自协议手册，一般不动） ---
    frame_period_ms: int = 50            # SETT 默认值，20~500
    min_pressure_g: float = 50.0         # 足接触判定压力阈值（可覆盖）
    body_weight_kg: float = 70.0         # 用于把 g 归一化为体重百分比

    # --- 事件检测（可调） ---
    contact_frac_bw: float = 0.05        # 总力 > 5% BW 判为足接触
    release_frac_bw: float = 0.03        # 总力 < 3% BW 判为离地（滞回，防抖）
    heel_forefoot_ratio: float = 0.6     # 跟/掌力比翻转 -> heel-off 事件
    min_stance_ms: int = 200             # 短于此不是真步
    max_stance_ms: int = 2000            # 长于此不是真步（站立会被排除）
    min_swing_ms: int = 100
    max_swing_ms: int = 1500
    event_hysteresis_frames: int = 2     # 事件持续 N 帧才确认

    # --- 步态周期配对 ---
    max_stride_ms: int = 2500            # 同脚相邻着地间隔上限

    # --- 转身接触提示 ---
    # 原地碾转（pivot turn）的脚在地面停住，接触时长可达正常步的 2–3 倍。
    # 最长接触超过中位数的该倍数时，提示区间内可能含转身碾转接触。
    turn_stance_ratio: float = 1.5

    # --- 静态段有效性 ---
    # 双足站立时双脚合力应接近 1 BW；低于此值说明体重没压在鞋垫上
    # （坐姿/半倚/只轻放脚），负重分配与 CoP 稳定性结论不成立。
    # 0.6 留出"站得松、部分体重在扶手"的余量；实测坐姿段为 0.27，踮脚段 0.74。
    static_min_load_bw: float = 0.60

    # --- 输出 ---
    min_valid_strides: int = 5           # 少于 N 个有效步不出统计

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GaitConfig":
        valid = {f: v for f, v in d.items() if f in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def from_json(cls, path: str | Path) -> "GaitConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = GaitConfig()
