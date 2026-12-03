# ES-18P 足底压力鞋垫 · 步态分析工具链

冠拓电子 ES-18P（18 通道压阻式足底压力鞋垫）的协议解析 + 步态参数提取工具链。
输入设备原始 39 字节帧或上位机导出的 Excel/CSV，输出支撑时间、步频、分区负荷、
CoP 轨迹等 30+ 项指标。

![实测数据图解](docs/figs/demo_overview.png)

**能测**：支撑/摆动时间、步态周期、步频、支撑相占比、左右对称性、负荷率、
分区压力占比、足弓指数、CoP 轨迹与幅度、静态平衡。
**不能测**：步长、步幅、步宽、步速——压力对时间的积分是冲量而非位移，
需配 IMU（ZUPT）或在地面测距标定。详见 [`docs/测试报告.md`](docs/测试报告.md)。

> 上图为 2026-12-03 本机 BLE 双脚实测（15,890 帧 / 64 次接触 / 步行段 108–166 s），
> 由 `src/plot_report.py` 从 `data/test_2139_2141.csv` 直接生成，
> 图中每个数字都来自这份数据，不含文献常数或合成曲线。

## 状态

- ✅ 协议解析、标定换算、事件检测、参数提取：24/24 自检通过
- ✅ 合成数据端到端验证（stance/stride/cadence 复现误差 < 2%）
- ✅ **实物实测已完成**：15,890 帧 BLE 双脚数据，64 次接触（左 33 / 右 31），
  结果见 [`docs/实测结果.md`](docs/实测结果.md)
- ✅ 一页式图解生成器 `src/plot_report.py`（5 面板，见上图）
- 📋 已跑通 30+ 个参数，完整清单见 [`docs/可测参数清单.md`](docs/可测参数清单.md)

> ⚠️ **点位布局更正**：18 点的分区**不能**按 P 序号连续切段。24 点阵列是
> 4 列×6 行、列优先编号（`row = idx % 6`，row0=足跟、row5=前掌），
> 手册 7.2 的映射本身跳序。详见 `docs/可测参数清单.md` 第 0 节。

## 快速开始

```bash
pip install numpy pandas pytest

# 0. 零数据也能先跑通：生成合成 25 列 Excel（SYNTHETIC，非实测）
python examples/make_demo_excel.py
python src/cli.py data/demo_synthetic.xlsx --timestamp-version syncts --output data/demo_cli_out.json

# 1. 厂家标定表拟合一致性检查（用的是内置的 19 组 R↔F 数据，不需要输入文件）
python src/cli.py --calibrate

# 2. 从上位机 25 列 Excel/CSV 提取参数（换成你的采集文件）
python src/cli.py data/subject01.xlsx --timestamp-version syncts --output out01.json

# 3. 自动切步行/静止段 + 全部扩展指标（推荐）
python src/cli.py data/subject01.xlsx --auto-segment --extended \
  --static-range 40-98 --body-weight-kg 70 --output out01_full.json

# 4. 蓝牙采集必做：先查链路质量，再决定参数可不可信
python src/cli.py data/户外.csv --quality --period-ms 20
python src/cli.py data/户外.csv --auto-segment --bridge-gaps 100

# 5. 自检
python -m pytest tests/ -q

# 6. 出一页式图解（README 顶部那张）
PYTHONPATH=src python src/plot_report.py data/test_2139_2141.csv \
  --walk-range 108-166 --body-weight-kg 70 --out docs/figs/demo_overview.png
```

输入 Excel/CSV 需含 `timestamp_ms`、`foot`、`p00..p17`（兼容 `时间戳`/`ts`/`脚位`/`p0` 别名）。

`--auto-segment` 按总力变异系数自动区分步行与静止段，只对最长步行段出参数。
**强烈建议加上**——整段直接算会把站立当成超长支撑相，步频会掉到个位数。

`--extended` 额外输出触地模式、负荷率、分区 PTI、CoP 轨迹、静态平衡、逐点统计。

`--quality` 输出链路质量（有效帧率/空隙占比/打戳方式/可用性判定）。BLE 丢包会在
支撑期中间造成"假归零"，把一次支撑切成两次；先看这个再信参数。
`--bridge-gaps MS` 把不超过 MS 的短空隙线性插值补齐，更长的保留原样。

**注意**：全 0 压力帧会被**保留**——它们是 swing 期证据。上位机"数据分析"页回放时会跳过这些行，但参数提取不能跳（否则检测不到离地事件）。

`--timestamp-version`：标准版采集传 `standard`（跨脚时间参数置 None）；SyncTS 版采集传 `syncts`。

## 目录

```
src/es18p.py       帧解析/校验/标定换算/点位布局/分区/CoP
src/config.py      阈值配置（JSON 覆盖，禁硬编码魔数）
src/gait.py        事件检测 + 基础参数提取
src/extended.py    扩展参数：触地模式/负荷率/分区PTI/静态平衡/逐点
src/quality.py     链路质量判定 + 短空隙桥接
src/plot_report.py 一页式图解（总力/点位/时序/CoP/参数表）
src/synth.py       合成信号（仅自检用，非实测）
src/cli.py         命令行入口
tests/             24 项自检
docs/测试报告.md        论文调研 + 能力边界 + 实测协议
docs/实测结果.md        本机实测数据与结论
docs/可测参数清单.md    还能测什么（30+ 参数，含口径与实测值）
docs/实物使用指南.md    硬件连接/标定/采集操作
docs/figs/              图解输出
examples/               合成 Excel 演示
data/                   采集数据与结果 JSON
```

## 时间戳重要提示

ES-18P 的 0xAA 帧**不含时间戳**。标准版上位机左右脚独立打戳，`step time` 和
`double support` 有 SETT 级误差，工具会将其置 `None` 并给出提示。
要测跨脚时间参数，需用「串口·左右脚同步时间戳版」（SyncTS）采集，并传
`--timestamp-version syncts`。

## 许可

MIT
