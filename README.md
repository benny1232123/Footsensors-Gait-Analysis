# ES-18P 足底压力鞋垫 · 步态分析工具链

冠拓电子 ES-18P（18 通道压阻式足底压力鞋垫）的协议解析与步态参数提取工具。
输入设备原始 39 字节帧或上位机导出的 Excel/CSV，输出时间、压力、空间三类共 30 余项指标。

![实测数据图解](docs/figs/demo_overview.png)

*图为 2026-12-03 实测数据（15,890 帧，64 次接触）由 `src/plot_report.py` 生成，图中数值均来自该份数据。*

## 能力边界

| 类别 | 参数 |
|---|---|
| 时间 | 支撑时间、摆动时间、步态周期、步频、支撑相占比、步态变异性 |
| 压力 | 峰值/平均总力、负荷率、分区 PTI、足弓指数、接触面积 |
| 空间 | CoP 轨迹与幅度、分区压力占比、左右对称性、静态平衡 |
| **不可测** | **步长、步幅、步宽、步速** |

压力对时间的积分是冲量而非位移，纯压力鞋垫无法给出距离类参数。补足方式：加 IMU 做
ZUPT 推算，或在地面测量距离后按步数标定。跨脚时间参数（step time、双支撑）需
同步时间戳版固件，标准版会将相应字段置 `null`。

## 实测摘要

步行段 108–166 s，15,890 帧，64 次接触（左 33 / 右 31）。

| 指标 | 左 | 右 |
|---|---|---|
| 支撑时间 | 1088 ± 263 ms | 1156 ± 292 ms |
| 支撑相占比 | 64.0% | 69.4% |
| 分区占比（足跟/中足/前掌） | 42.1 / 22.4 / 35.5 % | 47.3 / 18.3 / 34.4 % |
| 负荷率（中位） | 1374 N/s | 1024 N/s |
| 足弓指数 | 0.224 | 0.183 |

步频 36.1 spm，步态周期 1663.6 ms（CV 17.5%）。该时长内为慢速踩踏而非正常步行，
时间参数反映的是动作本身。峰值总力 0.69 BW，低于正常步行的 1.1–1.3 BW，
绝对压力值须重新标定后使用，比例类指标不受影响。

## 安装

```bash
pip install -r requirements.txt
```

## 使用

```bash
# 标定表一致性检查（内置 19 组 R↔F 数据，无需输入文件）
python src/cli.py --calibrate

# 提取参数
python src/cli.py data/subject01.xlsx --timestamp-version syncts -o out01.json

# 自动切分步行/静止段，输出全部扩展指标
python src/cli.py data/subject01.xlsx --auto-segment --extended \
  --static-range 40-98 --body-weight-kg 70 -o out01_full.json

# BLE 采集后先查链路质量，再判断参数可信度
python src/cli.py data/field.csv --quality --period-ms 20

# 生成图解
PYTHONPATH=src python src/plot_report.py data/test_2139_2141.csv \
  --walk-range 108-166 --body-weight-kg 70 -o docs/figs/demo_overview.png

# 自检
python -m pytest tests/ -q
```

### 参数

| 参数 | 说明 |
|---|---|
| `--auto-segment` | 按总力变异系数切分步行段与静止段，仅对最长步行段出参数。不加则整段统计，站立会被当作超长支撑相 |
| `--walk-range A-B` / `--static-range A-B` | 手动指定分析区间，单位为相对首帧的秒数 |
| `--extended` | 输出触地模式、负荷率、分区 PTI、CoP 轨迹、静态平衡、逐点统计 |
| `--quality` | 输出有效帧率、空隙占比、打戳方式与可用性判定 |
| `--bridge-gaps MS` | 对不超过 MS 的空隙线性插值，更长的保留原样 |
| `--period-ms` | 采样周期，与固件 `SETT` 一致 |
| `--timestamp-version` | `standard`（默认）或 `syncts`；后者才能计算跨脚时间参数 |
| `-o/--output` | 输出 JSON 路径，缺省打印到 stdout |

### 输入格式

需包含 `timestamp_ms`、`foot`、`p00`–`p17` 三列组，兼容 `时间戳`/`ts`、`脚位`、`p0` 等别名。
全 0 压力帧必须保留：它们是摆动期的判据，跳过会导致离地事件检测失败。

## 点位布局

传感器为 RX-ES42-18，6 行 × 4 列阵列、启用 18 点。按通道映射推导，纵向 `row = idx % 6`，
row0 为足跟、row5 为趾端；分区点数足跟 4、中足 6、前掌 8。
该布局已与用户手册第 4 页的点位编号图逐点核对（18/18 吻合）。

协议手册 7.2 的 24→18 映射是通道序（`P0←22, P1←23, P2←12 … P14←2`），
与物理位置不同构，按 P 序号连续切段会把不相邻的点归为同一区。

## 目录

```
src/es18p.py       帧解析、校验、标定换算、点位布局、CoP
src/config.py      阈值配置（支持 JSON 覆盖）
src/gait.py        事件检测与基础参数
src/extended.py    扩展指标：触地模式、负荷率、分区 PTI、静态平衡、逐点
src/quality.py     链路质量判定与短空隙桥接
src/plot_report.py 一页式图解
src/synth.py       合成信号（仅自检用）
src/cli.py         命令行入口
tests/             24 项自检
docs/              测试报告、实测结果、参数清单、实物使用指南
data/              采集数据与结果 JSON
```

## 许可

MIT
