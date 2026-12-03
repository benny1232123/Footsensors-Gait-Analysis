# ES-18P 足底压力鞋垫 · 步态分析工具链

冠拓电子 ES-18P（18 点压阻式足底压力鞋垫）的数据解析 + 步态参数提取工具。

**核心结论**：该鞋垫适合测**时间参数**（支撑时间、步频、步态周期）和**压力分布**；
**步长 / 步幅 / 步宽无法从纯压力数据直接测得**，需加 IMU（ZUPT）或光学动捕。
详见 [`docs/测试报告.md`](docs/测试报告.md)。

## 状态

- ✅ 协议解析、标定换算、事件检测、参数提取：20/20 自检通过
- ✅ 合成数据端到端验证（stance/stride/cadence 复现误差 < 2%）
- ✅ **实物实测已完成**：15890 帧 BLE 双脚数据，57 次接触，结果见
  [`docs/实测结果.md`](docs/实测结果.md)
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

# 1. 厂家标定表拟合一致性检查
python src/cli.py --calibrate data/dummy.xlsx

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
src/es18p.py     帧解析/校验/标定换算/点位布局/分区/CoP
src/config.py    阈值配置（JSON 覆盖，禁硬编码魔数）
src/gait.py      事件检测 + 基础参数提取
src/extended.py  扩展参数：触地模式/负荷率/分区PTI/静态平衡/逐点
src/synth.py     合成信号（仅自检用，非实测）
src/cli.py       命令行入口
tests/           15 项自检
docs/测试报告.md        论文调研 + 能力边界 + 实测协议
docs/实测结果.md        本机实测数据与结论
docs/可测参数清单.md    还能测什么（30+ 参数，含口径与实测值）
docs/实物使用指南.md    硬件连接/标定/采集操作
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
