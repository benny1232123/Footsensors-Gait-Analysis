"""用实测数据生成一页式图解（支撑时间 / 分区时序 / CoP / 步态周期）。

用法：
    PYTHONPATH=src python src/plot_report.py data/test_2139_2141.csv \
        --walk-range 108-166 --static-range 40-98 --body-weight-kg 70 \
        --out docs/figs/demo_overview.png

图中每个数字都来自输入数据本身，不使用任何文献常数或合成曲线。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from cli import load_excel
from config import GaitConfig
from es18p import N_COLS, N_ROWS, POINT_COL, POINT_ROW, center_of_pressure
from extended import slice_by_seconds
from gait import extract_gait

CJK = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["font.sans-serif"] = CJK
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#c9cdd2"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["xtick.color"] = "#5b6167"
plt.rcParams["ytick.color"] = "#5b6167"

CLR = {"left": "#2f6fb5", "right": "#c0392b"}


def to_grams(frames, config: GaitConfig) -> list[np.ndarray]:
    """上位机导出的 p00–p17 已经是标定后的压力值（g），直接使用。

    不能再用 y = gain/r − offset 二次换算：CSV 里的值不是原始电阻，硬套曲线公式
    会在 r=0 处产生 inf（这也是旧脚本画不出图的原因）。
    """
    return [np.asarray(f.values, dtype=np.float64) for f in frames]


def split(frames, pressures):
    out = {"left": ([], []), "right": ([], [])}
    for f, p in zip(frames, pressures):
        out[f.foot][0].append(f)
        out[f.foot][1].append(p)
    return out


def collect_stances(frames, pressures, contacts, n: int = 100):
    """返回 [(n,18) 矩阵...]，每行是一次支撑相归一化后的压力。"""
    ts = np.array([f.timestamp_ms for f in frames], dtype=float)
    mat = np.stack(pressures) if pressures else np.zeros((0, 18))
    out = []
    for c in contacts:
        sel = (ts >= c.start_ms) & (ts <= c.end_ms)
        if sel.sum() < 4:
            continue
        seg = mat[sel]
        t = ts[sel]
        u = (t - t[0]) / max(t[-1] - t[0], 1e-9)
        grid = np.linspace(0, 1, n)
        res = np.empty((n, seg.shape[1]))
        for j in range(seg.shape[1]):
            res[:, j] = np.interp(grid, u, seg[:, j])
        out.append(res)
    return out


def panel_title(ax, text: str, num: str) -> None:
    """统一样式的面板标题：编号用主题色，正文深灰。"""
    ax.set_title("", loc="left")
    ax.text(0.0, 1.045, num, transform=ax.transAxes, fontsize=12, fontweight="bold",
            color="#1f4e79", va="bottom", ha="left")
    ax.text(0.052 if num else 0.0, 1.045, text, transform=ax.transAxes, fontsize=10.5,
            color="#2b2f33", va="bottom", ha="left")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--walk-range", default="108-166")
    ap.add_argument("--static-range", default=None)
    ap.add_argument("--body-weight-kg", type=float, default=70.0)
    ap.add_argument("-o", "--out", default="docs/figs/demo_overview.png")
    args = ap.parse_args(argv)

    config = replace(GaitConfig(), body_weight_kg=args.body_weight_kg)
    frames = load_excel(args.input, config=config)
    a, b = (float(x) for x in args.walk_range.split("-"))
    walk = slice_by_seconds(frames, a, b)
    assert walk, "步行段为空"

    res = extract_gait(walk, config)
    grams = to_grams(walk, config)
    by_foot = split(walk, grams)

    t0 = walk[0].timestamp_ms
    tt = np.array([(f.timestamp_ms - t0) / 1000 for f in walk])

    fig = plt.figure(figsize=(13.6, 10.6))
    gs = fig.add_gridspec(
        3, 2,
        height_ratios=[0.95, 1.15, 1.10],
        hspace=0.62, wspace=0.30,
        left=0.055, right=0.975, top=0.868, bottom=0.075,
    )

    # ---------- (1) 总力曲线 + 支撑相 ----------
    ax = fig.add_subplot(gs[0, :])
    tot_max = 0.0
    for foot in ("left", "right"):
        fl, pl = by_foot[foot]
        if not fl:
            continue
        t = np.array([(f.timestamp_ms - t0) / 1000 for f in fl])
        tot = np.array([p.sum() for p in pl])
        tot_max = max(tot_max, float(tot.max()))
        ax.plot(t, tot, lw=1.0, color=CLR[foot],
                label={"left": "左脚", "right": "右脚"}[foot])
    bw = config.body_weight_kg * 1000.0
    for c in res.contacts:
        if not c.is_complete:      # 首尾截断的接触不进统计，也不上色
            continue
        ax.axvspan((c.start_ms - t0) / 1000, (c.end_ms - t0) / 1000,
                   color=CLR[c.foot], alpha=0.09, lw=0)
    ax.axhline(bw * config.contact_frac_bw, ls="--", lw=0.9, color="#8c949c",
               label=f"接触阈值 {config.contact_frac_bw:.0%} BW")
    ax.set_xlim(0, min(tt[-1], 30))
    ax.set_ylim(0, tot_max * 1.30)          # 留出顶部空间，图例不再压峰
    ax.set_xlabel("时间 (s，相对步行段起点)", fontsize=9.5)
    ax.set_ylabel("足底总力 (gf)", fontsize=9.5)
    ax.tick_params(labelsize=9)
    ax.legend(loc="upper right", fontsize=8.5, ncol=3, frameon=True,
              framealpha=0.92, edgecolor="none", borderpad=0.5, handlelength=1.6)
    ax.grid(alpha=0.22, lw=0.6)
    n_used = int(res.temporal.get("n_contacts_used") or 0)
    panel_title(ax, f"总力曲线与支撑相切分 · {n_used} 次完整接触（检出 {len(res.contacts)}，阴影＝支撑相）", "①")

    # ---------- (2) 24 点阵列布局与峰值 ----------
    ax = fig.add_subplot(gs[1, 0])
    fl, pl = by_foot["left"]
    peak = np.stack(pl).max(axis=0) if pl else np.zeros(18)
    grid = np.full((N_ROWS, N_COLS), np.nan)
    for i in range(18):
        grid[POINT_ROW[i], POINT_COL[i]] = peak[i]
    cmap1 = matplotlib.colormaps["YlOrRd"].copy()
    cmap1.set_bad("#eceff2")               # 阵列上没有编号的位，铺灰底
    im = ax.imshow(grid, origin="lower", cmap=cmap1, aspect="auto",
                   extent=(-0.5, N_COLS - 0.5, -0.5, N_ROWS - 0.5))
    vmax = float(np.nanmax(grid))
    occupied = {(POINT_ROW[i], POINT_COL[i]) for i in range(18)}
    for r in range(N_ROWS):
        for c in range(N_COLS):
            if (r, c) not in occupied:
                ax.text(c, r, "无测点", ha="center", va="center", fontsize=7.5,
                        color="#a8adb2")
    for i in range(18):
        r, c = POINT_ROW[i], POINT_COL[i]
        v = peak[i]
        ax.text(c, r + 0.16, f"P{i}", ha="center", va="center", fontsize=7.8,
                color="white" if v > vmax * 0.55 else "#40464b")
        ax.text(c, r - 0.19, f"{v:.0f}", ha="center", va="center", fontsize=8.6,
                fontweight="bold",
                color="white" if v > vmax * 0.55 else "#1f2328")
    ax.set_xticks(range(N_COLS), [f"col{c}" for c in range(N_COLS)], fontsize=8.5)
    ax.set_yticks(range(N_ROWS), [f"row{r}" for r in range(N_ROWS)], fontsize=8.5)
    ax.set_xlabel("横向（内侧 → 外侧）", fontsize=9.5)
    ax.set_ylabel("纵向（足跟 → 前掌）", fontsize=9.5, labelpad=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.033, pad=0.03)
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_visible(False)
    panel_title(ax, "左脚各点峰值力 (gf) 与 4 列 × 6 行布局", "②")

    # ---------- (3) 步态周期内分区时序 ----------
    ax = fig.add_subplot(gs[1, 1])
    fl, pl = by_foot["left"]
    lc = [c for c in res.contacts if c.foot == "left" and c.is_complete]
    st = collect_stances(fl, pl, lc)
    if st:
        M = np.mean(np.stack(st), axis=0)          # (100, 18)
        grid_u = np.linspace(0, 100, M.shape[0])
        cmap = matplotlib.colormaps["viridis"]
        ymax = 0.0
        for r in range(N_ROWS):
            pts = [i for i in range(18) if POINT_ROW[i] == r]
            y = M[:, pts].sum(axis=1)
            ymax = max(ymax, float(y.max()))
            ax.plot(grid_u, y, lw=1.8, color=cmap(r / (N_ROWS - 1)),
                    label=f"row{r}" + ("（足跟）" if r == 0 else "（前掌）" if r == N_ROWS - 1 else ""))
        ax.set_ylim(0, ymax * 1.34)                # 顶部留白给图例
        ax.set_xlim(0, 100)
        ax.set_xlabel("支撑相进程 (%)", fontsize=9.5)
        ax.set_ylabel("分区力 (gf)", fontsize=9.5, labelpad=6)
        ax.tick_params(labelsize=9)
        ax.legend(loc="upper left", fontsize=7.8, ncol=3, frameon=True,
                  framealpha=0.92, edgecolor="none", columnspacing=1.0,
                  handlelength=1.5, borderpad=0.45, labelspacing=0.35)
        ax.grid(alpha=0.22, lw=0.6)
        panel_title(ax, f"周期内分区时序（左脚 {len(st)} 次支撑相平均）", "③")
    else:
        ax.axis("off")

    # ---------- (4) CoP 轨迹 ----------
    ax = fig.add_subplot(gs[2, 0])
    ts = np.array([f.timestamp_ms for f in fl], dtype=float)
    mat = np.stack(pl)
    tot_all = mat.sum(axis=1)
    trajs = []
    for c in lc:
        sel = np.where((ts >= c.start_ms) & (ts <= c.end_ms))[0]
        if sel.size < 4:
            continue
        # 只用有效受力帧：接触段两端压力很低时 CoP 会被噪声甩飞
        peak_c = float(tot_all[sel].max())
        keep = sel[tot_all[sel] >= 0.10 * peak_c]
        if keep.size < 4:
            continue
        cop = np.array([center_of_pressure(mat[i]) for i in keep])
        ok = np.isfinite(cop[:, 0])
        cop = cop[ok]
        if len(cop) < 4:
            continue
        u = np.linspace(0, 1, len(cop))
        grid = np.linspace(0, 1, 100)
        traj = np.column_stack([np.interp(grid, u, cop[:, 0]), np.interp(grid, u, cop[:, 1])])
        trajs.append(traj)
        ax.plot(traj[:, 1], traj[:, 0], lw=0.8, alpha=0.16, color="#4a7fb5")
    if trajs:
        mean = np.mean(np.stack(trajs), axis=0)
        cmap2 = matplotlib.colormaps["plasma"]
        pts = ax.scatter(mean[:, 1], mean[:, 0], c=np.linspace(0, 1, len(mean)),
                         cmap=cmap2, s=9, zorder=3, edgecolors="none")
        cb2 = fig.colorbar(pts, ax=ax, fraction=0.033, pad=0.03)
        cb2.set_label("支撑相进程", fontsize=8.5)
        cb2.ax.tick_params(labelsize=8, length=2)
        cb2.outline.set_visible(False)
        ax.plot(mean[0, 1], mean[0, 0], "o", ms=8, mfc="none", mec="#2e7d32",
                mew=1.8, zorder=4, label="着地")
        ax.plot(mean[-1, 1], mean[-1, 0], "s", ms=8, mfc="none", mec="#c62828",
                mew=1.8, zorder=4, label="离地")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92,
                  edgecolor="none", handlelength=1.0, borderpad=0.45)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("横向归一坐标（0 内侧 → 1 外侧）", fontsize=9.5)
    ax.set_ylabel("纵向归一坐标（0 前掌 → 1 足跟）", fontsize=9.5, labelpad=6)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.22, lw=0.6)
    panel_title(ax, f"CoP 轨迹（{len(trajs)} 次支撑相 · 细线单次 · 彩色均值）", "④")

    # ---------- (5) 关键参数 ----------
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    T, P = res.temporal, res.pressure
    lines = [
        ("支撑时间", f"{T.get('stance_time_mean_ms', float('nan')):.0f} ± "
                     f"{T.get('stance_time_std_ms', float('nan')):.0f} ms"),
        ("摆动时间", f"{T.get('swing_time_mean_ms', float('nan')):.0f} ms"),
        ("步态周期", f"{T.get('stride_time_mean_ms', float('nan')):.0f} ms  "
                    f"(CV {T.get('stride_time_cv_pct', float('nan')):.1f}%)"),
        ("步频", f"{T.get('cadence_spm', float('nan')):.1f} 步/分"),
        ("支撑相占比", f"{T.get('duty_factor_pct', float('nan')):.1f} %"),
        ("左右支撑对称比", f"{T.get('stance_symmetry_ratio', float('nan')):.3f}"),
        ("峰值总力", f"{P.get('peak_total_g_mean', float('nan')):.0f} gf "
                    f"({P.get('peak_total_g_mean', 0) / bw:.2f} BW)"),
        ("CoP 纵向幅度", f"{P.get('cop_longitudinal_excursion_norm', float('nan')):.3f} (归一)"),
        ("步长/步幅/步速", "不可测（需 IMU 或测距）"),
    ]
    ax.text(0.0, 1.045, "⑤", transform=ax.transAxes, fontsize=12, fontweight="bold",
            color="#1f4e79", va="bottom", ha="left")
    ax.text(0.052, 1.045, "本次数据的关键参数", transform=ax.transAxes, fontsize=10.5,
            color="#2b2f33", va="bottom", ha="left")

    top, step, bh = 0.955, 0.0985, 0.086
    for i, (k, v) in enumerate(lines):
        y = top - i * step
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.0, y - bh / 2), 1.0, bh, facecolor="#f4f6f8",
                                   edgecolor="none", zorder=0))
        muted = "不可测" in v
        ax.text(0.015, y, k, fontsize=9.5, va="center", color="#4a5056", zorder=1)
        ax.text(0.44, y, v, fontsize=9.5, va="center", zorder=1,
                color="#8c949c" if muted else "#1f2328",
                fontweight="normal" if muted else "medium")
    ax.text(0.0, 0.015, f"数据：{Path(args.input).name}｜步行段 {a:.0f}–{b:.0f} s｜"
                        f"{n_used} 次完整接触｜体重 {args.body_weight_kg:.0f} kg",
            fontsize=8, color="#8c949c", va="center")

    fig.text(0.055, 0.962, "ES-18P 足底压力鞋垫 · 实测数据图解", fontsize=15,
             fontweight="bold", color="#1f2328", ha="left", va="top")
    fig.text(0.055, 0.930, "洛阳冠拓 ES-18P ｜ 18 通道（24 点阵列）｜ 采样周期 20 ms ｜ "
                           "压力单位 gf（克力，非压强）",
             fontsize=9, color="#8c949c", ha="left", va="top")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=0.25)
    print("written:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
