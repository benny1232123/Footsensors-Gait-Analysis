"""生成多动作实测汇总图：静态平衡 / 左右转移 / 前后转移 / 正常步行 / 单脚侧摆。

用法：
    PYTHONPATH=src python src/plot_summary.py -o docs/figs/actions_summary.png
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cli import load_excel
from config import GaitConfig
from es18p import center_of_pressure
from extended import static_balance

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#c9cdd2"
plt.rcParams["axes.linewidth"] = 0.8

CLR = {"L": "#2f6fb5", "R": "#c0392b"}
DATA = Path("data/collect_20261210")


def load(name, cfg):
    return load_excel(str(DATA / name), config=cfg)


def section(ax, title, num, note=""):
    ax.set_title("", loc="left")
    ax.text(0, 1.05, num, transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#1f4e79", va="bottom")
    ax.text(0.045, 1.05, title, transform=ax.transAxes, fontsize=10,
            color="#2b2f33", va="bottom")
    if note:
        ax.text(1, 1.05, note, transform=ax.transAxes, fontsize=8.5,
                color="#8c949c", va="bottom", ha="right")
    ax.tick_params(labelsize=8.5)
    ax.grid(alpha=0.2, lw=0.6)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="docs/figs/actions_summary.png")
    args = ap.parse_args(argv)
    cfg = replace(GaitConfig(), body_weight_kg=60)

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05],
                          hspace=0.55, wspace=0.26,
                          left=0.055, right=0.975, top=0.88, bottom=0.06)

    bw = cfg.body_weight_kg * 1000.0

    # ① A02 静立：双脚总力时间序列 + 合力参考线
    ax = fig.add_subplot(gs[0, 0])
    f = load("A02_stand_72s.csv", cfg)
    t0 = f[0].timestamp_ms
    for foot, key in (("left", "L"), ("right", "R")):
        fs = [x for x in f if x.foot == foot]
        t = np.array([(x.timestamp_ms - t0) / 1000 for x in fs])
        v = np.array([sum(x.values) for x in fs]) / bw
        ax.plot(t, v, lw=0.7, color=CLR[key], label="左脚" if foot == "left" else "右脚")
    ax.axhline(0.5, ls="--", lw=0.9, color="#8c949c", label="单脚 0.5 BW")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("单脚力 (BW)")
    ax.set_ylim(0, 1.2)
    ax.legend(fontsize=8, loc="upper right", ncol=2, frameon=False)
    section(ax, "A02 双脚静立 · 合力 1.041 BW", "①", "79.7 s")

    # ② A03 左右重心转移：左右占比时间序列
    ax = fig.add_subplot(gs[0, 1])
    f = load("A03_sway_54s.csv", cfg)
    t0 = f[0].timestamp_ms
    # 左右脚独立打戳，时间戳不重合 → 按 20 ms 栅格对齐（各栅格取最大）
    lts = np.array([x.timestamp_ms for x in f if x.foot == "left"], dtype=float)
    rts = np.array([x.timestamp_ms for x in f if x.foot == "right"], dtype=float)
    lut = {x.timestamp_ms: sum(x.values) for x in f}
    base = min(lts.min(), rts.min())
    n = int((max(lts.max(), rts.max()) - base) / 20) + 1
    grid = np.zeros((2, n))
    for arr, row in ((lts, 0), (rts, 1)):
        for ts in arr:
            b = int(round((ts - base) / 20))
            grid[row, b] = max(grid[row, b], lut[ts])
    t = np.arange(n) * 0.02
    # 左右脚交替打戳，单个 20 ms 栅格只有一只脚有值 → 1 s 滑动平均后再算占比
    w = 50
    sm = np.vstack([np.convolve(g, np.ones(w) / w, mode="same") for g in grid])
    s = sm.sum(axis=0)
    share = np.divide(sm[0] * 100, s, out=np.full(n, 50.0), where=s > 0)
    ax.plot(t, share, lw=1.0, color=CLR["L"])
    ax.axhline(50, ls="--", lw=0.9, color="#8c949c")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("左脚占比 (%)")
    ax.set_ylim(0, 100)
    section(ax, "A03 左右重心转移 · 17.1% — 97.6%", "②", "54.0 s")

    # ③ A04 前后转移：双脚 CoP 纵向时间序列
    ax = fig.add_subplot(gs[1, 0])
    f = load("A04_sway_ap_50s.csv", cfg)
    t0 = f[0].timestamp_ms
    for foot, key in (("left", "L"), ("right", "R")):
        fs = [x for x in f if x.foot == foot]
        t = np.array([(x.timestamp_ms - t0) / 1000 for x in fs])
        ap = np.array([center_of_pressure(x.values)[0] for x in fs])
        ax.plot(t, ap, lw=0.7, color=CLR[key], label="左脚" if foot == "left" else "右脚")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("CoP 纵向 (归一，0 前掌 1 足跟)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper right", ncol=2, frameon=False)
    section(ax, "A04 前后重心转移 · RMS 0.328 / 0.342", "③", "50.0 s")

    # ④ A06 正常步速：双脚总力（截取前 30 s）
    ax = fig.add_subplot(gs[1, 1])
    f_all = load("A06_walk_114s.csv", cfg)
    t0 = f_all[0].timestamp_ms
    f = [x for x in f_all if (x.timestamp_ms - t0) / 1000 < 30]
    for foot, key in (("left", "L"), ("right", "R")):
        fs = [x for x in f if x.foot == foot]
        t = np.array([(x.timestamp_ms - t0) / 1000 for x in fs])
        v = np.array([sum(x.values) for x in fs]) / bw
        ax.plot(t, v, lw=0.7, color=CLR[key], label="左脚" if foot == "left" else "右脚")
    ax.set_xlabel("时间 (s，前 30 s)")
    ax.set_ylabel("单脚力 (BW)")
    ax.set_ylim(0, 1.5)
    ax.legend(fontsize=8, loc="upper right", ncol=2, frameon=False)
    section(ax, "A06 正常步行 · 108.0 spm / 728 ms", "④", "113.9 s")

    # ⑤ A11 单脚侧摆：左右脚 CoP 横向轨迹（双脚各一图叠加）
    ax = fig.add_subplot(gs[2, 0])
    for name, key, label in (("A11_sway_49s.csv", "L", "左脚"),
                             ("A11_sway_R_54s.csv", "R", "右脚")):
        f = load(name, cfg)
        fs = [x for x in f if x.foot == ("left" if key == "L" else "right")]
        ml = np.array([center_of_pressure(x.values)[1] for x in fs])
        t = np.arange(len(ml)) / 50.0
        ax.plot(t, ml, lw=0.6, color=CLR[key], label=label + f" (行程 {np.percentile(ml,95)-np.percentile(ml,5):.3f})")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("CoP 横向 (归一)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    section(ax, "A11 单脚侧摆 · 横向 CoP 0.439 / 0.497", "⑤", "双足基线 0.14–0.16")

    # ⑥ 关键结论文字面板
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    lines = [
        ("静态绝对力", "A02 合力 1.041 BW（物理约束，验设备）", False),
        ("动态力口径", "压力鞋垫测足-鞋界面力；力板 GRF 常模不可直接比较", False),
        ("速度区间", "71.5 / 102.9 / 108.0 / 110.0 spm — 支撑 1131 / 788 / 728 / 701 ms", False),
        ("横向 CoP", "双足 0.14–0.16 列；单脚 0.439 / 0.497 列（2.9 / 3.1 倍）", False),
        ("触点布局", "18 点阵列已逐点核对；1 列×2 行无测点", False),
        ("距离参数", "步长 / 步幅 / 步速不可测（需 IMU 或测距）", True),
    ]
    ax.text(0, 1.05, "⑥", transform=ax.transAxes, fontsize=11, fontweight="bold", color="#1f4e79")
    ax.text(0.045, 1.05, "关键结论", transform=ax.transAxes, fontsize=10, color="#2b2f33")
    for i, (k, v, muted) in enumerate(lines):
        y = 0.88 - i * 0.14
        ax.text(0.0, y, k, fontsize=9.5, color="#4a5056", va="center")
        ax.text(0.20, y, v, fontsize=9.2, color="#8c949c" if muted else "#1f2328", va="center")
    ax.text(0, 0.02, "数据：data/collect_20261210/ ｜ 体重 60 kg ｜ 11 条动作 + A12 全部闭环",
            fontsize=8.5, color="#8c949c")

    fig.text(0.055, 0.955, "ES-18P 足底压力鞋垫 · 多动作实测汇总", fontsize=15,
             fontweight="bold", color="#1f2328", ha="left", va="top")
    fig.text(0.055, 0.925, "洛阳冠拓 ES-18P ｜ 18 通道 ｜ 采样 20 ms ｜ 单位 gf / BW（压力鞋垫口径）",
             fontsize=9, color="#8c949c", ha="left", va="top")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=0.25)
    print("written:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
