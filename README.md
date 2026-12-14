# 全厂统一 5 分钟洁净室压力预测模型（`Model_U_5min_6h` + `M6_v2_unc` 门控策略）

> **独立纯净分支提示**：本分支（`experiment/chronos2-cleanroom-5min`）为独立纯净交付分支，仅包含全厂统一 **5 分钟分辨率 `0–6 小时` 精细预测模型** `Model_U_5min_6h`、对应 `M6_v2_unc` 门控策略与复现工具，不含 `main` 分支的 Crossformer 内容，也不含 `30min` 或其他实验分支的模型权重，**请勿合并至 `main` 或其他模型分支**。

本仓库分支提供一套**跨机型全厂通用、开箱即用、且可从零完全复现**的 **5 分钟细分辨率洁净室压力预测包**。即使你完全不了解此前项目背景，也可以按本文档直接加载内置的 4.7 MB LoRA 权重执行未来 6 小时（每 5 分钟 1 点，共 72 步）精细预测，或在任意新机器上重新从数据准备开始复现训练与盲测。

---

## 一、模型定位与核心结论

- **它是干什么的**：针对 LightX SLM 3D 打印机（覆盖 **X450 / X450H / X450C / X880** 全系列机台），输入**过去 24 小时**的 17 个历史 PLC 传感器特征（每 `5 分钟` 一个点，共 **288 步**），一次性精细预测**未来 6 小时**（**72 步**）的 **`洁净室压力(mBar)`** 趋势与分位数区间（`q10 / q50 / q90`）。
- **核心架构**：全厂仅维护 **1 套统一模型**（`amazon/chronos-2` + LoRA 微调，即 `Model_U_5min_6h`）+ **零成本后处理门控策略 `M6_v2_unc`**。
- **真实水平与跨分辨率战绩（5 台从未见过的外部隔离机台 × 365 个全天候 12 小时起点盲测）**：
  - **原生 `5min` 严苛实时基准全线为正**：对比滞后仅 5 分钟窗口的强实时 Persistence（`p0_5m`），`M6_v2_unc` 在 **`15m (+1.50%)`、`30m (+4.16%)`、`1h (+5.50%)`、`2h (+6.15%)`、`6h (+3.33%)`** 全部获得正收益；
  - **稳态打印工况精度大幅领先**：在设备稳态打印（`active_steady`, 155 起点）下，`15m` 降误差 **`6.31%`**、`1h` 降误差 **`13.00%`**、`2h` 降误差 **`14.81%`**、`6h` 降误差 **`7.97%`**；
  - **公共 `30min` 网格同起点 PK 全面击败 `Model_U_30min`**：将 5 分钟预测聚合到 30 分钟公共网格后，在完全对齐的 365 个盲测起点上，`Model_U_5min_6h (M6_v2_unc)` 的 `1h MAE = 1.964`（配对 **`257-105`** 击败最强实时锚点版 `Model_U_30min` 的 `2.183`），`6h MAE = 7.713`（配对 **`215-148`** 击败 `7.828`）。
  - **彻底止血保护**：停机待机态（`idle`）在 `2–6h` 权重强制归零、切工况剧烈波动态（`active_trans`）全段权重归零，结合 `q90 - q10` 不确定性衰减，防止模型在无法预知的未来启停切换时刻乱猜失血。

---

## 二、模型架构与 `M6_v2_unc` 门控机制图解

```text
过去 24h 严格因果输入 (288 步 × 5min, 17 红框特征 + setpoints_available)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│  1. Chronos-2 + LoRA (Model_U_5min_6h, 单目标: 洁净室压力) │
│     • 基座: amazon/chronos-2                              │
│     • LoRA: r=8, alpha=16, 仅 4.7 MB (adapter_model)      │
│     • 输出: 未来 6h (72 步) 原始分位数 q10 / q50 / q90     │
└───────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│  2. V2 零成本因果后处理 (M6_v2_unc)                        │
│     • 仅看预测起点之前历史判定三态工况：                     │
│       - idle (近 2h 风机运行<0.5 或 风频<5Hz):             │
│         0-2h w=0.42 轻量收缩, 2-6h w=0.0 保底              │
│       - active_trans (非停机且近 6h 压力 std>=5): 全段 w=0.0│
│       - active_steady (稳态打印):                          │
│         0_15m=0.50, 15_30m=0.82, 30m_1h=0.82,             │
│         1_2h=0.86, 2_6h=0.82                              │
│     • 不确定性自动刹车: w_eff = w / (1 + alpha*(iqr/iqr_ref)^2)│
│       其中 alpha=0.1, iqr=max(q90-q10, 0), iqr_ref=2.391  │
│     • 最终输出: yhat = p0_5m + w_eff * (q50 - p0_5m)       │
└───────────────────────────────────────────────────────────┘
```

### 为什么 `Model_U_5min_6h`（`288 → 72`）能成功翻身？

1. **短归短（`0–6h` 聚焦 72 步）**：早期 `5min → 48h`（576 步）失败是因为长步自回归脉冲噪声滚雪球；把预测视野收敛到 `0–6h`（72 步）后，既保留了 5 分钟级高鲜活动态响应，又落在 Chronos-2 最擅长的输出步数区间内（`eval_loss = 0.4035`，显著优于 `24h` 对照模型 `0.8867`）。
2. **全厂 17 台联合训练 + 严格因果三态门控**：X450 / X450H / X450C / X880 底层流体动力学同源，联合训练提升泛化；`M6_v2_unc` 对 `active_trans` 全段归零、对 `idle` 在 2h 后归零，消除了高波动与停机长程误跳。
3. **只单目标预测 `洁净室压力(mBar)`**：将受滤芯寿命影响的 `H13压差(mBar)` 保留为历史协变量而非联合目标，避免梯度竞争拖累主目标。

---

## 三、完整 17 个输入特征契约表与数据格式

全部特征定义在 [`scripts/features.py`](scripts/features.py)，时间网格为**严格右闭右标 `5min`（`aggregateWindow(every: 5m, timeSrc: "_stop")`）**，**绝不允许任何目标列插值或未来回填**：

| 序号 | 列名（精确匹配） | 角色 | 重采样聚合 | 缺失/填充规则 |
|---:|---|---|---|---|
| 1 | `洁净室压力(mBar)` | **预测目标（Target）** | `mean` | **严禁插值与向过去回填**，保留真实 `NaN` |
| 2 | `H13压差(mBar)` | 历史协变量 | `mean` | 仅限有限步纯因果前向填充 `ffill(limit=4)`（20 分钟） |
| 3 | `风速(m/s)` | 历史协变量 | `mean` | 仅限有限步 `ffill(limit=4)` |
| 4 | `风频(Hz)` | 历史协变量 | `mean` | 仅限有限步 `ffill(limit=4)` |
| 5 | `管道压力(mBar)` | 历史协变量 | `mean` | 仅限有限步 `ffill(limit=4)` |
| 6 | `过滤压力(mBar)` | 历史协变量 | `mean` | 仅限有限步 `ffill(limit=4)` |
| 7 | `打印层` | 状态/计数协变量 | **`max`** | 仅限有限步 `ffill(limit=4)` |
| 8 | `大充气运行` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=4)` |
| 9 | `排气运行` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=4)` |
| 10 | `风机运行` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=4)` |
| 11 | `舱压运行` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=4)` |
| 12 | `旋风` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=4)` |
| 13 | `设反吹P(mBar)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 14 | `设过滤报警P(mBar)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 15 | `设洁净室报警P(mBar)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 16 | `设H13报警P(mBar)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 17 | `设反吹风速(m/s)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 18 | `setpoints_available` | 设定值可用指示（`1.0`/`0.0`） | — | 若真实表已含 5 个设定值则恒为 `1.0`（推理缺失时脚本自动补 `1.0`） |

### 无 InfluxDB 时的自备数据最小 Schema 示例

如果你是在其他环境使用自有 CSV 或 Parquet 文件直接推理/训练，只需保证文件至少包含以下列且时间戳为等间隔 `5min`（至少 **288 行**，即 24 小时）：

```text
item_id,timestamp,洁净室压力(mBar),H13压差(mBar),打印层,风速(m/s),风频(Hz),大充气运行,排气运行,风机运行,舱压运行,旋风,管道压力(mBar),过滤压力(mBar),设反吹P(mBar),设过滤报警P(mBar),设洁净室报警P(mBar),设H13报警P(mBar),设反吹风速(m/s)
04-X450-4,2026-12-10 00:05:00,-18.5,120.4,152,1.82,45.0,0,1,1,1,1,-22.1,310.2,35.0,800.0,15.0,500.0,2.5
...
```

> 训练数据集还需额外包含 `segment_id`（用于隔离非连续时间段）与 `洁净室压力(mBar)__observed`（布尔掩码，训练前会被脚本自动剥离，仅在评估真实观测点时使用）。

---

## 四、环境安装与快速推理上手（3 分钟跑通）

### 1. 安装依赖

推荐 Python `3.10 ~ 3.12`（已在 `Python 3.10 + CUDA + torch 2.9.1 + chronos-forecasting 3.0.0 + peft 0.21.3` 上完整验证）：

```bash
git clone -b experiment/chronos2-cleanroom-5min https://github.com/ganmingzhang68-glitch/LightX_Crossformer_Time_forscasting.git
cd LightX_Crossformer_Time_forscasting
pip install -r requirements.txt
```

### 2. 下载或准备基座权重 `amazon/chronos-2`

仓库内置的是 **4.7 MB 的 LoRA 增量权重**（`artifacts/Model_U_5min_6h/finetuned-ckpt/adapter_model.safetensors`）。首次运行加载模型时，代码会自动从 HuggingFace Hub 下载基座模型 `amazon/chronos-2`（之后缓存于本地）。

- 若国内网络访问 HuggingFace 较慢，可提前设置镜像：
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```
- 若处于**完全离线内网环境**，可先在有网机器执行 `huggingface-cli download amazon/chronos-2 --local-dir /path/to/chronos-2`，然后把 `artifacts/Model_U_5min_6h/finetuned-ckpt/adapter_config.json` 指向本地或将缓存拷贝至 `~/.cache/huggingface/hub`，并在运行时加上 `--local-files-only`。

### 3. 校验格式与一键执行推理

1. **先做格式与工况干跑校验（无需 GPU，1 秒完成）**：
   ```bash
   python scripts/predict_cleanroom_5min.py \
     --input your_5min_history.parquet \
     --dry-run-schema
   ```
2. **使用内置 `Model_U_5min_6h` + `M6_v2_unc` 执行未来 6 小时预测**：
   ```bash
   python scripts/predict_cleanroom_5min.py \
     --input your_5min_history.parquet \
     --device cpu \
     --output forecast_6h.csv
   ```
   - 若线上同时采集到了最新瞬时洁净室压力读数（例如 `-19.2 mBar`），可通过 `--realtime-p0 -19.2` 传入覆盖 5min 末点锚点。
   - 输出文件包含：`item_id`, `origin`, `timestamp`, `step`, `regime_3`, `anchor_p0`, `raw_q10`, `raw_q50`, `raw_q90`, `effective_weight`, `yhat_gated`。

---

## 五、从零复现训练与盲测全流程

仓库内提供了完整的一键脚本 [`scripts/reproduce_train_and_eval.sh`](scripts/reproduce_train_and_eval.sh)，也可以按下面 4 步逐条执行：

### 1. 机台划分与严格隔离原则

- **训练 + 早停验证机台（17 台，2026-11-03 ~ 12-02 训练，12-03 ~ 12-13 时间留出验证）**：
  - X450 家族（5 台）：`02-X450-2`, `03-X450-3`, `05-X450H-1`, `07-X450H-2`, `10-X450C-2`
  - X880 家族（12 台）：`08-X880-2`, `11-X880-3`, `12-X880-4`, `13-X880-5`, `15-X880-7`, `16-X880-8`, `17-X880-9`, `18-X880-10`, `19-X880-11`, `20-X880-12`, `21-X880-13`, `22-X880-14`
- **严格隔离外部测试机台（5 台，全程永不参与训练与调参）**：
  - `04-X450-4`, `23-X450H-3`, `24-X450H-4`, `06-X880-1`, `14-X880-6`
- **剔除故障机台**：`01-X450-1`（传感器持续异常恒定）、`09-X450C-1`（12 月缺打印层）。

### 2. 导出 5min 严格因果宽表（从 InfluxDB）

```bash
export INFLUX_TOKEN="<你的 InfluxDB 只读 Token>"
python scripts/export_influx_5min_wide.py \
  --start "2026-11-03T08:05:00Z" \
  --stop "2026-12-13T00:00:00Z" \
  --workers 3 \
  --output-dir data
```

### 3. LoRA 微调训练 `Model_U_5min_6h`

在单张 RTX 4090（24 GB 显存）上实测耗时 **`422.2 秒`**（训练集 `145,231` 行 / `17` 序列，验证集 `48,977` 行 / `306` 窗口，最低 `eval_loss = 0.4035`）：

| 训练参数 | 数值 | 说明 |
|---|---|---|
| `--targets` | `"洁净室压力(mBar)"` | 单目标输出，其余特征作为历史协变量 |
| `--context-length` / `--prediction-length` | `288` / `72` | `5min` 网格下对应 `24h → 6h` |
| `--val-days` / `--val-stride` | `10` / `144` | 最后 10 天作时间留出验证集，开启最低 `eval_loss` 自动回滚 |
| `--finetune-mode` / `--lora-r` / `--lora-alpha` | `lora` / `8` / `16` | LoRA 目标模块：`self_attention.{q,k,v,o}`, `output_patch_embedding.output_layer` |
| `--num-steps` / `--batch-size` / `--grad-accum` | `1200` / `16` / `2` | 学习率 `5e-6`，固定随机种子 `--seed 20261208` |

```bash
python scripts/finetune_chronos2.py \
  --train-files data/*_fleet_17f_5min.parquet \
  --val-days 10 --val-stride 144 \
  --targets "洁净室压力(mBar)" \
  --finetune-mode lora --lora-r 8 --lora-alpha 16 \
  --num-steps 1200 --batch-size 16 --grad-accum 2 --learning-rate 5e-6 \
  --eval-steps 100 --logging-steps 50 --seed 20261208 \
  --context-length 288 --prediction-length 72 \
  --device cuda --output-dir outputs/Model_U_5min_6h
```
> 注意：训练时请仅传入 17 台训练机台文件（不含 `04/23/24/06/14`），`finetune_chronos2.py` 也会自动拦截隔离测试设备。

### 4. 拟合 `M6_v2_unc` 门控参数并复现盲测评估

```bash
python scripts/regime_blend_5min.py collect \
  --model-6h outputs/Model_U_5min_6h/finetuned-ckpt \
  --model-24h outputs/Model_U_5min_6h/finetuned-ckpt \
  --data-dir data \
  --val-hosts 02-X450-2 03-X450-3 05-X450H-1 07-X450H-2 10-X450C-2 08-X880-2 11-X880-3 12-X880-4 13-X880-5 15-X880-7 16-X880-8 17-X880-9 18-X880-10 19-X880-11 20-X880-12 21-X880-13 22-X880-14 \
  --test-hosts 04-X450-4 23-X450H-3 24-X450H-4 06-X880-1 14-X880-6 \
  --device cuda --cache-dir outputs/regime_blend_5min/cache

python scripts/regime_blend_5min.py evaluate \
  --cache-dir outputs/regime_blend_5min/cache \
  --output-dir outputs/regime_blend_5min
```

---

## 六、5 台严格隔离外部机台盲测成绩单（365 个全天候 12h 起点）

### 1. 原生 `5min` 严苛实时基准（`vs p0_5m`）

| 策略 | 验证嵌套 CV (`15m / 1h / 6h`) | 盲测 15m | 盲测 30m | 盲测 1h | 盲测 2h | 盲测 6h | 6h RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ZS_5min_6h_raw` | `-3.12% / +9.92% / -9.11%` | 1.165 (-18.99%) | 1.567 (-6.44%) | 2.163 (-1.48%) | 3.714 (+3.23%) | 7.912 (+2.00%) | 17.20 |
| `M6_raw`（未门控） | `-6.38% / +8.85% / -7.88%` | 1.197 (-22.26%) | 1.586 (-7.75%) | 2.166 (-1.66%) | 3.705 (+3.46%) | 7.821 (+3.13%) | 17.06 |
| `M6_v2_cvmono` | `+3.83% / +8.91% / +1.40%` | 0.991 (-1.15%) | 1.428 (+2.97%) | 2.053 (+3.67%) | **3.585 (+6.60%)** | **7.708 (+4.52%)** | **16.59** |
| **`M6_v2_unc`（本包默认）** | **`+4.20% / +6.82% / +3.57%`** | **0.965 (+1.50%)** | **1.411 (+4.16%)** | **2.014 (+5.50%)** | **3.602 (+6.15%)** | **7.804 (+3.33%)** | **16.59** |

- **稳态打印子集（`active_steady`, 155 起点）**：`15m +6.31%`、`1h +13.00%`、`2h +14.81%`、`6h +7.97%`；
- **5 台机台 `2h / 6h` 全正收益**：`04-X450-4` (`+5.27% / +1.90%`)、`06-X880-1` (`+5.91% / +5.81%`)、`14-X880-6` (`+10.77% / +6.03%`)、`23-X450H-3` (`+8.78% / +1.52%`)、`24-X450H-4` (`+4.11% / +1.41%`)。

### 2. 跨分辨率同起点 PK（`30min` 公共网格）

| 模型与锚点 | `vs p0_30m` `1h` | `vs p0_30m` `6h` | `vs p0_5m` `1h` | `vs p0_5m` `6h` |
| --- | ---: | ---: | ---: | ---: |
| `Model_U_30min` (`p0_30m` 锚点) | 2.613 (+1.86%) | 7.935 (+2.83%) | 2.613 (-25.23%) | 7.935 (+0.54%) |
| `Model_U_30min` (`p0_10m` 实时锚点) | 2.183 (+18.02%) | 7.828 (+4.14%) | 2.183 (-4.62%) | 7.828 (+1.88%) |
| **`Model_U_5min_6h (M6_v2_unc)`** | **1.964 (+26.24%)** | **7.713 (+5.54%)** | **1.964 (+5.88%)** | **7.713 (+3.33%)** |

完整对比分析与逐机台、分班次、波动事件拆解见 [`docs/FLEET_5MIN_MODEL_VERIFICATION_REPORT_20261213.md`](docs/FLEET_5MIN_MODEL_VERIFICATION_REPORT_20261213.md)。

---

## 七、目录结构与校验说明

```text
./
├── .gitattributes                         # 二进制与 LF 换行规范
├── .gitignore                             # 忽略数据、缓存与运行产物
├── LICENSE                                # 开源许可证
├── README.md                              # 本指南（零基础复现与部署文档）
├── requirements.txt                       # 已验证依赖清单
├── artifacts/
│   ├── SHA256SUMS.txt                     # 权重与核心配置校验和
│   ├── blend_policy_5min_v2.json          # M6_v2_unc 三态门控与不确定性衰减策略参数
│   ├── validation_metrics_summary.json    # 验证集 LOHO-CV 与 5 台盲测汇总指标
│   └── Model_U_5min_6h/
│       ├── inference_config.json          # 推理特征与窗口契约（288->72）
│       ├── train_config.json              # 脱敏后的完整训练配置快照
│       └── finetuned-ckpt/
│           ├── README.md                  # PEFT LoRA 模型卡片
│           ├── adapter_config.json        # LoRA 超参配置
│           └── adapter_model.safetensors  # LoRA 权重文件（4.7 MB）
├── docs/
│   └── FLEET_5MIN_MODEL_VERIFICATION_REPORT_20261213.md
├── scripts/
│   ├── features.py                        # 17 红框特征与目标契约定义
│   ├── export_influx_5min_wide.py         # InfluxDB 严格因果 5min 宽表导出脚本
│   ├── finetune_chronos2.py               # Chronos-2 LoRA 微调训练脚本
│   ├── run_baseline.py                    # 单模型滚动评估脚本
│   ├── regime_gated_blend.py              # V1 三态工况判定工具（classify_regime）
│   ├── regime_blend_5min.py               # 5min 嵌套 LOHO-CV + 不确定性门控脚本
│   ├── predict_cleanroom_5min.py          # 开箱即用推理脚本（支持 --realtime-p0）
│   └── reproduce_train_and_eval.sh        # 一键复现训练与盲测脚本
└── tests/
    └── test_chronos2_cleanroom_5min.py    # 完整性、无泄漏与门控策略回归单测
```

运行打包校验与单元测试：

```bash
python -m pytest tests/test_chronos2_cleanroom_5min.py -v
```
