# ES-18P 足底压力鞋垫 · 步态分析工具链

冠拓电子 ES-18P（18 点压阻式足底压力鞋垫）的数据解析 + 步态参数提取工具。

**核心结论**：该鞋垫适合测**时间参数**（支撑时间、步频、步态周期）和**压力分布**；
**步长 / 步幅 / 步宽无法从纯压力数据直接测得**，需加 IMU（ZUPT）或光学动捕。
详见 [`docs/测试报告.md`](docs/测试报告.md)。

## 状态

- ✅ 协议解析、标定换算、事件检测、参数提取：13/13 自检通过
- ✅ 合成数据端到端验证（stance/stride/cadence 复现误差 < 2%）
- ⚠️ **实物实测待执行**：仓库内暂无采集数据。把 Excel/CSV/bin 放进 `data/` 后可出真实报告

## 快速开始

```bash
pip install numpy pandas pytest

# 0. 零数据也能先跑通：生成合成 25 列 Excel（SYNTHETIC，非实测）
python examples/make_demo_excel.py
python src/cli.py data/demo_synthetic.xlsx --timestamp-version syncts --output data/demo_cli_out.json

# 1. 厂家标定表拟合一致性检查
python src/cli.py --calibrate data/dummy.xlsx

# 2. 从上位机 25 列 Excel 提取参数（换成你的采集文件）
python src/cli.py data/subject01.xlsx --timestamp-version syncts --output out01.json

# 3. 自检
python -m pytest tests/ -q
```

输入 Excel 需含 `timestamp_ms`、`foot`、`p00..p17`（兼容 `时间戳`/`ts`/`脚位`/`p0` 别名）。

**注意**：全 0 压力帧会被**保留**——它们是 swing 期证据。上位机"数据分析"页回放时会跳过这些行，但参数提取不能跳（否则检测不到离地事件）。

`--timestamp-version`：标准版采集传 `standard`（跨脚时间参数置 None）；SyncTS 版采集传 `syncts`。

## 目录

```
src/es18p.py     帧解析/校验/标定换算/分区/CoP
src/config.py    阈值配置（JSON 覆盖，禁硬编码魔数）
src/gait.py      事件检测 + 参数提取
src/synth.py     合成信号（仅自检用，非实测）
src/cli.py       命令行入口
tests/           13 项自检
docs/测试报告.md  论文调研 + 能力边界 + 实测协议
data/demo_syncts.json  合成数据演示输出（SYNTHETIC）
```

## 时间戳重要提示

ES-18P 的 0xAA 帧**不含时间戳**。标准版上位机左右脚独立打戳，`step time` 和
`double support` 有 SETT 级误差，工具会将其置 `None` 并给出提示。
要测跨脚时间参数，需用「串口·左右脚同步时间戳版」（SyncTS）采集，并传
`--timestamp-version syncts`。

## 许可

MIT
