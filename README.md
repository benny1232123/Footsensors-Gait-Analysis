# ES-18P 足底压力鞋垫 · 步态分析工具链

冠拓电子 ES-18P（18 通道压阻式足底压力鞋垫）的协议解析与步态参数提取工具。
输入设备原始 39 字节帧或上位机导出的 Excel/CSV，输出时间、力、空间三类共 30 余项指标。

![多动作实测汇总](docs/figs/actions_summary.png)

*A01–A12 全动作汇总；A07/A08、A10 由 A06 数据提取生成。*

正常步速单次支撑相、分区时序、CoP 轨迹见 [一页式图解](docs/figs/demo_overview.png)。

## 能力边界

| 类别 | 参数 |
|---|---|
| 时间 | 支撑时间、摆动时间、步态周期、步频、支撑相占比、步态变异性 |
| 力 | 峰值/平均合力、负荷率、分区力-时间积分、足弓指数、承重点数 |
| 空间 | CoP 轨迹与幅度、分区承重占比、左右对称性、静态平衡 |
| **不可测** | **步长、步幅、步宽、步速** |

出力值为**克力 gf**，非压强；无受力面积，故无 Pa/cm²，承重范围以"承重点数"表示。
CoP 为归一网格坐标，换算毫米需点位间距。

力-时间积分是冲量而非位移，距离类参数需外接 IMU（ZUPT）或测距标定。跨脚时间参数
（step time、双支撑）需 SyncTS 固件，标准版置 `null`。

## 实测结果

正常步速（A06 114 s 段，198 次接触，60 kg）：

| 指标 | 合并 | 左 | 右 |
|---|---|---|---|
| 步频 / 支撑时间 / 支撑相占比 | 108.0 步/分 / 728 ms / 65.5% | — | — |
| 分区承重（足跟/中足/前掌） | — | 23.1 / 20.6 / 56.3 % | 28.7 / 18.8 / 52.5 % |
| 触地模式 | — | 后跟 | 后跟 |
| 峰值合力 | — | 0.813 BW | 0.751 BW |

标准版左右脚独立打戳，跨脚的 step time / 双支撑时间不可靠，故时相参数只报合并值。

**力值口径**：以上 BW 为压力鞋垫口径（足-鞋界面力）。文献中 1.1–1.3 BW 是**力板 GRF** 常模，
压力鞋垫系统性低 10–20%+，两者不可直接比较，详见 `补采协议.md` §2.1。静立双脚合力 1.041 BW
是物理约束，可用于验设备；动态段只报相对量。

**速度区间**：71.5 / 102.9 / 108.0 / 110.0 步/分 ↔ 支撑 1131 / 788 / 728 / 701 ms，单调反向。

**横向 CoP**：双足站姿仅 0.14–0.16 列；单脚侧摆实测左 0.439 / 右 0.497 列（基线 2.9 / 3.1 倍）。

## 采集状态

11 条动作 + A12 已闭环，无待测项。A01/A02/A03/A04/A06/A11/A12 实测合格并入库
（`data/collect_20261210/`）；A05/A07/A08/A09/A10 由现有数据提取，见 `补采协议.md` §2.2。

## 安装

```bash
pip install -r requirements.txt   # numpy / pandas / matplotlib / pytest

# 自检（协议解析、标定换算、事件检测、空间参数拒绝逻辑）
python -m pytest tests -q
```

## 使用

```bash
# 标定表一致性检查（内置 19 组 R↔F 数据，无需输入文件）
python src/cli.py --calibrate

# 提取参数
python src/cli.py data/subject01.xlsx --timestamp-version syncts -o out01.json

# 自动切分步行/静止段，输出全部扩展指标
# 注意：静态段须双脚合力 ≥ 0.60 BW，否则判为坐姿/半倚并告警（见下）
python src/cli.py data/subject01.xlsx --auto-segment --extended \
  --static-range 40-98 --body-weight-kg 60 -o out01_full.json

# BLE 采集后先查链路质量，再判断参数可信度
python src/cli.py data/field.csv --quality --period-ms 20

# 生成图解
PYTHONPATH=src python src/plot_report.py data/test_2139_2141.csv \
  --walk-range 108-166 --body-weight-kg 60 -o docs/figs/demo_overview.png

# 整目录批量：每条记录一行汇总表
PYTHONPATH=src python src/batch_report.py data/collect_20261210 \
  --body-weight-kg 60 --period-ms 20 -o out/summary.csv
```

### 参数

| 参数 | 说明 |
|---|---|
| `--auto-segment` | 按**单脚**总力变异系数切分周期性加载段与静止段，仅对最长的一段出参数；切不出时不回退整段（整段会把站立当超长支撑相） |
| `--walk-range A-B` / `--static-range A-B` | 手动指定分析区间，单位为相对首帧的秒数；`--walk-range` 支持多段拼接 `3.2-6.8,11.4-15.0`，用于短场地往返时只取每趟单程的中段；静态段先判有效性：双脚合力 < `static_min_load_bw`（默认 0.60 BW）则输出 `static_segment_valid=false` 并在 stderr 告警 |
| `--extended` | 输出触地模式、负荷率、分区力-时间积分、CoP 轨迹、静态平衡、逐点统计 |
| `--quality` | 输出帧率、长间隔占比、打戳方式与可用性判定；长间隔不直接等同于丢包 |
| `--bridge-gaps MS` | 对不超过 MS 的空隙线性插值；插值帧标记 `interpolated`，不作为 IC/TO 时刻 |
| `--period-ms` | 采样周期（固件 `SETT`，**单脚**口径） |
| `--timestamp-basis` | 原始帧流的时间戳分配：`per_foot`（默认，SETT 为单脚周期）或 `stream`（按全流顺序） |
| `--raw-resistance` | 输入是 `SETO=R` 的电阻原始值（r×10），先换算成 gf |
| `--timestamp-version` | `standard`（默认）或 `syncts`；后者才能计算跨脚时间参数 |
| `-o/--output` | 输出 JSON 路径，缺省打印到 stdout；NaN/Inf 统一输出为 `null` |

### 输入格式

需包含 `timestamp_ms`、`foot`、`p00`–`p17` 三列组，兼容 `时间戳`/`ts`、`脚位`、`p0` 等别名。
**18 个压力列必须齐全**：缺列时不做顺序顶替、不补零（会把后一个点的读数放到前一个点位置上）。
压力值为 NaN 时默认报错，确认要当 0 处理须显式 `on_missing_channel="zero"`。
全 0 压力帧必须保留：它们是摆动期的判据，跳过会导致离地事件检测失败。

## 点位布局

传感器为 RX-ES42-18，6 行 × 4 列阵列、启用 18 点。按通道映射推导，纵向 `row = idx % 6`，
row0 为足跟、row5 为趾端；分区点数足跟 4、中足 6、前掌 8。
该布局已与用户手册第 4 页的点位编号图逐点核对（18/18 吻合）。

协议手册 7.2 的 24→18 映射是通道序（`P0←22, P1←23, P2←12 … P14←2`），
与物理位置不同构，按 P 序号连续切段会把不相邻的点归为同一区。

## 目录

```
src/es18p.py        帧解析、校验、标定换算、点位布局、CoP（39 字节帧 / SETO=R 电阻输入）
src/config.py       阈值配置（默认值见 config/default.json，支持 --config JSON 覆盖）
src/gait.py         事件检测（滞回 + 连续帧防抖）与基础参数
src/extended.py     扩展指标：触地模式、负荷率、分区力-时间积分、静态平衡、逐点
src/quality.py      链路质量判定与短空隙桥接
src/plot_report.py  一页式图解
src/plot_summary.py 多动作汇总图
src/batch_report.py 整目录批量汇总
src/synth.py        合成信号
src/cli.py          命令行入口
tests/test_all.py   自检用例（pytest）
examples/           示例数据生成（make_demo_excel.py）
docs/               实测结果、参数清单、实物使用指南、补采协议、定义修正复测、测试报告
data/               采集数据与结果 JSON（collect_*/ 为补采批次）
config/default.json 默认阈值（frame_period_ms=50、contact/release BW 分数等）
out/                分析中间产物（不入库）
```

## 文档

| 文件 | 内容 |
|---|---|
| `docs/补采协议.md` | 采集协议、验收标准、实测台账、口径约定（§2.1）、数据提取（§2.2） |
| `docs/实测结果.md` | 实测数据（含 BLE 链路质量与 v1.2 定义修正后参数） |
| `docs/定义修正复测.md` | 步频/支撑相占比/接触数/PTI 口径修正的前后差异说明 |
| `docs/可测参数清单.md` | 参数口径与实测值 |
| `docs/实物使用指南.md` | 连接、标定、采集 |
| `docs/测试报告.md` | 自检测试记录 |

## 许可

MIT（Copyright (c) 2026 benny1232123），详见 [LICENSE](LICENSE)。
