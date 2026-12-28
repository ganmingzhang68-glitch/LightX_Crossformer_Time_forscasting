# LightX 双目标压力预测

本分支提供 **Crossformer 和 Chronos-2 LoRA 的 6 套双目标权重**。每套模型同时预测 H13 压差与洁净室压力。数据间隔为 10 分钟，可选 12、24、48 小时预测。

**从 [dual_target 使用指南](dual_target/README.md) 开始**，按需查看 [权重](dual_target/weights)、[训练步骤](dual_target/TRAINING.md) 和 [验证结果](dual_target/VALIDATION.md)。请在 `dual_target` 目录安装独立依赖并运行命令。下方历史版本有不同的特征、采样间隔和预测接口。

---

## 原 main 分支的 ALL90 使用说明

本分支用于：**ALL90训练与已发布模型，另保留27输出历史实验入口**。

**2026-11-10独立使用补齐：** 安装、原始数据转换、特征处理、训练、恢复及推理的完整步骤见 [USAGE.md](USAGE.md)。其他人不需要作者电脑路径或外部模型库。检查入口为 `python tools/check_install.py --training --models`，测试入口为 `python -m pytest -q`；本次验证不启动正式训练。

- 新训练与推理任务统一10秒空档（2秒采样跳过5点，首个标签为+12秒）。历史Epoch45及30秒A/B/C/D结果仅为档案，不适用于新任务。
- 自行训练需要用户自己的合法数据和CUDA环境；原始数据、数据库凭据及尚未训练的新模型权重不随Git发布。
- ALL90的12套正式权重可通过根目录 [download_model.py](download_model.py) 按组和种子下载，自动校验文件。已有模型目录的分支也可直接使用模型内的独立 `predict.py`。
- 已发布模型的权重、预处理器及运行时代码保留；原训练代码签名与本次更新后的新训练代码不同。旧运行使用原代码恢复，新实验另建队列，不手改签名。

下面保留本分支此前的说明与历史实验记录；执行新流程请从 [独立使用指南](USAGE.md) 开始。

---

> **2026-11-10：ALL90正式权重已发布。** G1–G4各三个种子，共12套218输入→原128输出模型，包含原始best.pt、scaler、类别词表、特征顺序、窗口配置、训练记录和独立推理脚本。下载与用法见 [models/all90_20261110/README.md](models/all90_20261110/README.md)。ALL90请使用模型目录中的predict.py；下文根目录发布包仍是旧Epoch45模型。

# LightX Crossformer 时间序列预测

这是用于 LightX SLM 3D 打印机 PLC 传感器的 Crossformer 部署项目。仓库包含最佳模型权重、固定特征契约、训练集归一化参数、原始 InfluxDB Parquet 预处理脚本和推理脚本，可以在其他同构设备上执行与训练阶段一致的预测任务。

## 预测任务

- 输入：过去 300 秒数据，即 150 个点 × 128 个特征。
- 采样间隔：2 秒。
- 输出：未来 10 秒，即 5 个点 × 128 个特征。
- 滚动预测默认步长：5 个点，即每 10 秒移动一次窗口。
- 连续特征输出为原始物理量。
- 布尔特征在反归一化后使用 `0.5` 阈值，最终输出严格为 `0/1`。

时间关系如下：

```text
过去 300 秒真实观测                     未来 10 秒模型输出
[t-298s, ..., t-2s, t]  ────────────>  [t+2s, t+4s, t+6s, t+8s, t+10s]
```

模型不会用前 300 秒“预测自身”。前 300 秒只是模型输入，预测结果从输入窗口结束后的第 2 秒开始。

## 模型与训练信息

- 模型：Crossformer + RevIN + 最后值残差预测。
- 最佳 Epoch：45。
- 训练设备：`01-X450-1`、`02-X450-2`、`03-X450-3`。
- `04-X450-4` 未参与梯度更新或最佳模型选择。
- 最佳分组验证损失：`0.0120321285`。
- 连续特征相对最后值基线的 MSE skill：`66.73%`。
- 布尔特征宏平均 F1：`0.80065`，最后值基线为 `0.72977`。

完整指标见 [`artifacts/final_metrics.json`](artifacts/final_metrics.json)，训练历史见 [`artifacts/training_history.json`](artifacts/training_history.json)。

全部训练特征、固定顺序、类型划分和预处理规则见 [`FEATURES.md`](FEATURES.md)。

## 外部设备适用条件

可以部署到其他设备，但需要满足以下条件：

1. 数据属于同一种 `PLC-Sensors` 测量，传感器字段语义和单位一致。
2. 必须包含 [`artifacts/feature_manifest.json`](artifacts/feature_manifest.json) 中按固定顺序定义的全部 128 个特征。
3. 原始数据应以 2 秒为主要采样周期。脚本只在线性/前向方式补一个缺失点，长缺口会切成新的独立片段。
4. 新设备不得重新拟合归一化器。推理始终使用训练设备 01/02/03 的 [`artifacts/scaler.json`](artifacts/scaler.json)。
5. 额外字段会被忽略；缺失训练字段会直接报错，不会静默填零。

模型在同构设备上可以直接运行，但新设备的传感器校准、控制逻辑或工作区间如果明显不同，精度可能下降。正式上线前建议保留一段带真实未来值的数据，使用 `rolling` 模式先评估模型相对最后值基线的提升。

## 仓库结构

```text
.
├── artifacts/
│   ├── checkpoint.pth          # Epoch 45 最佳权重
│   ├── feature_manifest.json   # 128 特征顺序及布尔/连续分组
│   ├── scaler.json             # 仅在训练拆分上拟合的 StandardScaler
│   ├── model_config.json       # 固定模型结构和预测配置
│   ├── final_metrics.json
│   └── training_history.json
├── config/
│   └── plc_feature_quality_rules.json
├── FEATURES.md                    # 128个训练特征的完整说明
├── crossformer/
│   └── model.py                # 精简、可独立加载权重的 Crossformer
├── prepare_influx.py           # Influx 长表 Parquet → 128 特征宽表
├── predict.py                  # 最新窗口或滚动预测
└── validate_bundle.py          # checkpoint 严格加载及前向冒烟测试
```

原始训练数据、InfluxDB token 和设备访问凭据不包含在仓库中。

## 安装

建议 Python `3.10` 或 `3.11`。

```bash
git clone https://github.com/ganmingzhang68-glitch/LightX_Crossformer_Time_forscasting.git
cd LightX_Crossformer_Time_forscasting

python -m venv .venv
source .venv/bin/activate                 # Linux
# .venv\Scripts\Activate.ps1             # Windows PowerShell

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python validate_bundle.py
```

`validate_bundle.py` 正常输出应包含：

```json
{
  "strict_checkpoint_load": true,
  "input_shape": [2, 150, 128],
  "output_shape": [2, 5, 128]
}
```

CPU 可以推理；如果安装的 PyTorch 支持 CUDA，默认会自动使用 GPU。

## 输入数据

### 方式一：InfluxDB 下载的长表 Parquet

输入文件需要包含：

```text
time, measurement, field, value_type, value_bool, value_float
```

每个文件应只包含待预测的一台设备。执行：

```bash
python prepare_influx.py \
  --input data/external_device.parquet \
  --output outputs/external_device_prepared.parquet
```

预处理会：

- 只选择 `measurement = PLC-Sensors`；
- 按固定的 128 特征契约转为宽表；
- 检查必需字段是否完整；
- 按 2 秒时间网格整理数据；
- 连续特征最多线性插值一个缺失点；
- 布尔特征最多前向填充一个缺失点；
- 对无法安全填补的缺口切分片段；
- 不使用训练百分位裁剪外部设备的真实物理量。

### 方式二：已经整理好的宽表

可以直接使用 CSV 或 Parquet，但必须包含：

- `time_beijing`、`time_utc` 或 `time` 中的一个时间列；
- 特征清单中的全部 128 列；
- 每个连续片段内严格 2 秒一个点；
- 不含 NaN 或无穷值。

## 预测最新 10 秒

使用最后 150 个连续点预测其后的 5 个点：

```bash
python predict.py \
  --input outputs/external_device_prepared.parquet \
  --output outputs/latest_prediction.csv \
  --mode latest
```

输出包含：

- `forecast_origin_time`：输入窗口的最后时刻；
- `prediction_time`：预测点对应时刻；
- `horizon_step`：1 至 5；
- 128 个反归一化后的物理量预测值。

## 从头到尾滚动预测

每 10 秒移动一次 300 秒窗口，并预测下一个 10 秒：

```bash
python predict.py \
  --input outputs/external_device_prepared.parquet \
  --output outputs/rolling_predictions.parquet \
  --mode rolling \
  --stride 5 \
  --batch-size 64 \
  --include-target
```

`--include-target` 会为已存在于输入文件中的未来点增加 `actual__特征名` 列，便于计算外部设备指标。部署到实时流时使用 `latest` 模式，不需要真实未来值。

当预处理结果含有 `observed_mask` 时，`rolling` 模式会排除未来5个目标点中包含插值行的窗口，与训练阶段的验证口径保持一致；输入窗口本身仍允许包含预处理规则许可的单点插值。

## 固定模型参数

| 参数 | 数值 | 含义 |
|---|---:|---|
| `seq_len` | 150 | 过去 300 秒 |
| `pred_len` | 5 | 未来 10 秒 |
| `enc_in` | 128 | PLC 特征数 |
| `d_model` | 128 | 隐状态维度 |
| `n_heads` | 2 | 注意力头数 |
| `e_layers` | 3 | Crossformer 编码尺度数 |
| `d_ff` | 512 | 前馈网络维度 |
| `seg_len` | 10 | 每段 10 个采样点 |
| `win_size` | 2 | 跨尺度合并窗口 |
| `dropout` | 0.0 | 推理时关闭随机丢弃 |

完整配置见 [`artifacts/model_config.json`](artifacts/model_config.json)。

## 模型文件校验

发布的最佳 checkpoint SHA-256：

```text
8365b802d2fef8bc8d5c54f7398ff74459cc1b987664ddf4db0ef0e8351aee11
```

模型基于 THUML Time-Series-Library 中的 Crossformer 实现修改，沿用其 MIT License。
