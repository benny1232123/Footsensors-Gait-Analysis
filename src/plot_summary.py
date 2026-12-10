"""全动作实测汇总图：A01–A12，每个动作一个面板。

用法：
    PYTHONPATH=src python src/plot_summary.py -o docs/figs/actions_summary.png

图中数值全部来自实测数据，不引用文献常数。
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#c9cdd2"
plt.rcParams["axes.linewidth"] = 0.8

CLR = {"left": "#2f6fb5", "right": "#c0392b"}
DATA = Path("data/collect_20261210")


def load(name: str, cfg: GaitConfig):
    return load_excel(str(DATA / name), config=cfg)


def panel(ax, num: str, title: str, note: str = "") -> None:
    ax.text(0, 1.045, num, transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#1f4e79", va="bottom")
    ax.text(0.045, 1.045, title, transform=ax.transAxes, fontsize=10,
            color="#2b2f33", va="bottom")
    if note:
        ax.text(1, 1.045, note, transform=ax.transAxes, fontsize=8.5,
                color="#8c949c", va="bottom", ha="right")
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.2, lw=0.6)


def force_panel(ax, cfg, name, title, note, span=None, ylim=1.5, legend=True):
    """画双脚总力时间序列（BW），span 为截取秒数区间。"""
    f = load(name, cfg)
    t0 = f[0].timestamp_ms
    for foot in ("left", "right"):
        fs = [x for x in f if x.foot == foot]
        if not fs:
            continue
        t = np.array([(x.timestamp_ms - t0) / 1000 for x in fs])
        v = np.array([sum(x.values) for x in fs]) / (cfg.body_weight_kg * 1000)
        if span:
            m = (t >= span[0]) & (t <= span[1])
            t, v = t[m], v[m]
        ax.plot(t, v, lw=0.7, color=CLR[foot],
                label="左脚" if foot == "left" else "右脚")
    if span:
        ax.set_xlim(*span)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("单脚力 (BW)")
    ax.set_ylim(0, ylim)
    if legend:
        ax.legend(fontsize=8, loc="upper right", ncol=2, frameon=False)
    panel(ax, title=title, num="", note=note)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="docs/figs/actions_summary.png")
    args = ap.parse_args(argv)
    cfg = replace(GaitConfig(), body_weight_kg=60)

    fig = plt.figure(figsize=(16.5, 17))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1],
                          hspace=0.58, wspace=0.28,
                          left=0.045, right=0.985, top=0.90, bottom=0.045)

    # ① A01 零点平放
    ax = fig.add_subplot(gs[0, 0])
    f = load("A01_flat_108s.csv", cfg)
    t0 = f[0].timestamp_ms
    for foot in ("left", "right"):
        fs = [x for x in f if x.foot == foot]
        t = np.array([(x.timestamp_ms - t0) / 1000 for x in fs])
        v = np.array([sum(x.values) for x in fs])
        ax.plot(t, v, lw=0.9, color=CLR[foot],
                label="左脚" if foot == "left" else "右脚")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("单脚力 (gf)")
    ax.set_ylim(-50, 100)
    ax.legend(fontsize=8, loc="upper right", ncol=2, frameon=False)
    panel(ax, "1", "A01 零点平放 · 18 点全 0 gf", "108 s")

    # ② A02 静立
    ax = fig.add_subplot(gs[0, 1])
    force_panel(ax, cfg, "A02_stand_72s.csv", "A02 双脚静立 · 合力 1.041 BW", "79.7 s", ylim=1.2)

    # ③ A03 左右转移（20 ms 栅格对齐 + 1 s 滑平均）
    ax = fig.add_subplot(gs[0, 2])
    f = load("A03_sway_54s.csv", cfg)
    t0 = f[0].timestamp_ms
    lts = np.array([x.timestamp_ms for x in f if x.foot == "left"], dtype=float)
    rts = np.array([x.timestamp_ms for x in f if x.foot == "right"], dtype=float)
    lut = {x.timestamp_ms: sum(x.values) for x in f}
    base = min(lts.min(), rts.min())
    n = int((max(lts.max(), rts.max()) - base) / 20) + 1
    grid = np.zeros((2, n))
    for arr, row in ((lts, 0), (rts, 1)):
        for ts_ in arr:
            b = int(round((ts_ - base) / 20))
            grid[row, b] = max(grid[row, b], lut[ts_])
    w = 50
    sm = np.vstack([np.convolve(g, np.ones(w) / w, mode="same") for g in grid])
    s = sm.sum(axis=0)
    share = np.divide(sm[0] * 100, s, out=np.full(n, 50.0), where=s > 0)
    ax.plot(np.arange(n) * 0.02, share, lw=1.0, color=CLR["left"])
    ax.axhline(50, ls="--", lw=0.9, color="#8c949c")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("左脚占比 (%)")
    ax.set_ylim(0, 100)
    panel(ax, "3", "A03 左右转移 · 17.1% — 97.6%", "54.0 s")

    # ④ A04 前后转移
    ax = fig.add_subplot(gs[1, 0])
    f = load("A04_sway_ap_50s.csv", cfg)
    t0 = f[0].timestamp_ms
    for foot in ("left", "right"):
        fs = [x for x in f if x.foot == foot]
        t = np.array([(x.timestamp_ms - t0) / 1000 for x in fs])
        ap = np.array([center_of_pressure(x.values)[0] for x in fs])
        ax.plot(t, ap, lw=0.7, color=CLR[foot],
                label="左脚" if foot == "left" else "右脚")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("CoP 纵向 (归一)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper right", ncol=2, frameon=False)
    panel(ax, "4", "A04 前后转移 · 6 次完整循环", "50.0 s")

    # ⑤ A05 原地踏步
    ax = fig.add_subplot(gs[1, 1])
    force_panel(ax, cfg, "A05_step_44s.csv", "A05 原地踏步 · 119.3 spm", "43.5 s")

    # ⑥ A06 正常步行
    ax = fig.add_subplot(gs[1, 2])
    force_panel(ax, cfg, "A06_walk_114s.csv", "A06 正常步行 · 108.0 spm / 728 ms",
                "113.9 s", span=(0, 30))

    # ⑦ A07/A08 速度梯度（A06 三段 + 旧数据）
    ax = fig.add_subplot(gs[2, 0])
    cad = np.array([71.5, 102.9, 108.0, 110.0])
    st = np.array([1131, 788, 728, 701])
    lbl = ["旧慢速", "A06-62s", "A06-114s", "A06-41s"]
    ax.plot(cad, st, "o-", lw=1.3, ms=6, color=CLR["left"])
    for x, y, l in zip(cad, st, lbl):
        ax.annotate(l, (x, y), fontsize=8, xytext=(4, 5), textcoords="offset points")
    ax.set_xlabel("步频 (步/分)")
    ax.set_ylabel("支撑时间 (ms)")
    ax.set_ylim(600, 1250)
    panel(ax, "7", "A07/A08 速度区间 · 单调反向", "由 A06 提取")

    # ⑧ A09 走停切换（标注 43–45 s 静态段）
    ax = fig.add_subplot(gs[2, 1])
    force_panel(ax, cfg, "A09_walk_stop_53s.csv", "A09 走停切换 · 静态段 0.898 BW", "62.4 s")
    ax.axvspan(43, 45, color="#2e7d32", alpha=0.22, lw=0)

    # ⑨ A10 转身段 CoP 横向行程
    ax = fig.add_subplot(gs[2, 2])
    ml_vals = [0.553, 0.245, 0.244, 0.379, 0.252, 0.166, 0.091, 0.187, 0.252, 0.199, 0.209, 0.220]
    names = ["41s-a", "41s-b", "114s-a", "114s-b", "114s-c",
             "62s-a", "62s-b", "62s-c", "62s-d", "62s-e", "62s-f", "62s-g"]
    cols = [CLR["right"] if v >= 0.4 else CLR["left"] for v in ml_vals]
    ax.bar(range(len(ml_vals)), ml_vals, color=cols, width=0.7)
    ax.axhline(0.16, ls="--", lw=0.9, color="#8c949c", label="双足基线 0.16")
    ax.set_xticks(range(len(ml_vals)), names, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("CoP 横向行程 (列)")
    ax.set_ylim(0, 0.65)
    ax.legend(fontsize=7.5, frameon=False)
    panel(ax, "9", "A10 转身段 · 横向 0.09—0.55", "由 A06 提取")

    # ⑩ A11 单脚侧摆
    ax = fig.add_subplot(gs[3, 0])
    for name, foot, key, label in (("A11_sway_49s.csv", "left", "left", "左脚 0.439"),
                                   ("A11_sway_R_54s.csv", "right", "right", "右脚 0.497")):
        f = load(name, cfg)
        fs = [x for x in f if x.foot == foot]
        ml = np.array([center_of_pressure(x.values)[1] for x in fs])
        ax.plot(np.arange(len(ml)) / 50.0, ml, lw=0.6, color=CLR[key], label=label)
    ax.axhline(0.15, ls="--", lw=0.9, color="#8c949c", label="双足基线 0.15")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("CoP 横向 (归一)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    panel(ax, "10", "A11 单脚侧摆 · 横向 0.439 / 0.497", "双脚")

    # ⑪ A12 单脚静止
    ax = fig.add_subplot(gs[3, 1])
    for name, foot, label in (("A12_single_L_10s.csv", "left", "左脚 0.867 BW"),
                              ("A12_single_R_10s.csv", "right", "右脚 0.742 BW")):
        f = load(name, cfg)
        fs = [x for x in f if x.foot == foot]
        if not fs:
            continue
        t0 = fs[0].timestamp_ms
        t = np.array([(x.timestamp_ms - t0) / 1000 for x in fs])
        v = np.array([sum(x.values) for x in fs]) / (cfg.body_weight_kg * 1000)
        ax.plot(t, v, lw=0.8, color=CLR[foot], label=label)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("承重脚力 (BW)")
    ax.set_ylim(0, 1.2)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    panel(ax, "11", "A12 单脚静止 · 左右一致性核对", "各一段")

    # ⑫ 关键结论文字面板
    ax = fig.add_subplot(gs[3, 2])
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    lines = [
        ("静态绝对力", "A02 合力 1.041 BW（物理约束）"),
        ("动态力口径", "鞋垫口径，不与力板 GRF 比较"),
        ("速度区间", "71.5 — 110.0 spm 已覆盖"),
        ("横向 CoP", "单脚为双足基线的 2.9 / 3.1 倍"),
        ("采集状态", "11 条动作 + A12 全部闭环"),
    ]
    ax.text(0, 1.045, "12", transform=ax.transAxes, fontsize=11,
            fontweight="bold", color="#1f4e79")
    ax.text(0.045, 1.045, "关键结论", transform=ax.transAxes, fontsize=10, color="#2b2f33")
    for i, (k, v) in enumerate(lines):
        y = 0.82 - i * 0.16
        ax.text(0.0, y, k, fontsize=9.5, color="#4a5056", va="center")
        ax.text(0.22, y, v, fontsize=9.2, color="#1f2328", va="center")
    ax.text(0, 0.03, "data/collect_20261210/ ｜ 60 kg ｜ 压力鞋垫口径",
            fontsize=8.5, color="#8c949c")

    fig.text(0.045, 0.962, "ES-18P 足底压力鞋垫 · 全动作实测汇总（A01—A12）",
             fontsize=16, fontweight="bold", color="#1f2328", ha="left", va="top")
    fig.text(0.045, 0.928, "洛阳冠拓 ES-18P ｜ 18 通道 ｜ 采样 20 ms ｜ 单位 gf / BW（压力鞋垫口径）",
             fontsize=9, color="#8c949c", ha="left", va="top")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=0.25)
    print("written:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
