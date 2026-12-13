# 全厂统一 30 分钟洁净室压力预测模型（`Model_U_30min` + V2 门控止血策略）

> **独立纯净分支提示**：本分支（`experiment/chronos2-cleanroom-30min`）为独立纯净交付分支，仅包含全厂统一 30 分钟 Chronos-2 洁净室压力预测模型、权重与复现工具，不含 `main` 分支的旧 Crossformer 内容，**请勿合并至 `main`**。

本仓库分支提供一套**跨机型全厂通用、开箱即用、且可从零完全复现**的 **30 分钟分辨率洁净室压力趋势预测包**。即使你完全不了解此前项目背景，也可以按本文档直接加载预训练好的 4.7 MB LoRA 权重执行预测，或在任意新机器上重新从数据准备开始复现训练与盲测。

---

## 一、模型定位与核心结论

- **它是干什么的**：针对 LightX SLM 3D 打印机（覆盖 **X450 / X450H / X450C / X880** 全系列机台），输入**过去 24 小时**的 17 个历史 PLC 传感器特征（每 `30 分钟` 一个点，共 48 步），一次性预测**未来 48 小时**（96 步）的 **`洁净室压力(mBar)`** 趋势与分位数区间（`q10 / q50 / q90`）。
- **核心架构**：全厂仅维护 **1 套统一模型**（`amazon/chronos-2` + LoRA 微调，即 `Model_U_30min`）+ **零成本后处理门控策略 `V2_m30_q50_unc`**。
- **真实水平与能力边界（5 台从未见过的外部隔离机台 × 365 个全天候 12 小时起点盲测）**：
  - **有效增益区间（`0–6 小时`）**：在设备**稳态打印（`active_steady`）**时，`6h` 预测误差比直接沿用当前压力值（Persistence）实打实降低 **`6.81% ~ 6.91%`**；全厂全天候 `6h` 平均降低 **`2.83% ~ 2.92%`**（`5 / 5` 台测试机在实时锚点口径下全部正收益，零一台倒扣）。
  - **彻底止血（`6–48 小时`）**：原始未门控模型在停机或切工况期间盲目猜测启停，导致 `2d` 误差倒扣 **`-11.59%`**；加上本包内置的 **`V2_m30_q50_unc`** 三态工况门控与 `q90 - q10` 不确定性衰减后，停机与剧烈切工况自动回退至当前值保底，`2d` 误差稳健翻正至 **`+0.17%`**。
  - **诚实边界**：纯历史传感器无法提前获知未来 6–48 小时何时完工停机或开下一单，因此本包在 `6–48h` 自动收缩回当前值防误判失血；若未来业务需要把 `1d–2d` 长程收益拉高到两位数，需接入 **MES / 工单未来开停机排程**。

---

## 二、模型架构与预测机制图解

```text
过去 24h 严格因果输入 (48 步 × 30min, 17 红框特征 + setpoints_available)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│  1. Chronos-2 + LoRA (Model_U_30min, 单目标: 洁净室压力)   │
│     • 基座: amazon/chronos-2                              │
│     • LoRA: r=8, alpha=16, 仅 4.7 MB (adapter_model)      │
│     • 输出: 未来 48h (96 步) 原始分位数 q10 / q50 / q90    │
└───────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│  2. V2 零成本因果后处理 (V2_m30_q50_unc)                   │
│     • 仅看预测起点之前历史判定三态工况：                     │
│       - idle (近 2h 风机运行<0.5 或 风频<5Hz) -> w = 0      │
│       - active_trans (非停机且近 6h 压力 std>=5) -> w = 0   │
│       - active_steady (稳态打印) -> 0-1h w=0.70, 1-6h w=0.96│
│       - 全部工况 6-48h 权重强制归 0（单调防过拟合）          │
│     • 不确定性自动刹车：w_eff = w / (1 + alpha*(iqr/iqr_ref)^2)│
│       其中 iqr = max(q90 - q10, 0), iqr_ref = 26.84 mBar  │
│     • 最终输出：yhat = p0 + w_eff * (q50 - p0)             │
└───────────────────────────────────────────────────────────┘
```

### 三个关键设计为什么这样做？

1. **为什么选 `30min` 分辨率，而不是更细的 `5min` 或 `10min`？**
   - 团队已完成 `5min`（`288→576` 步）、`10min`（`144→288` 步）、`30min`（`48→96` 步）三档分辨率严格消融：
     - `5min` 在未来 1–2 天步数过长，高频脉冲噪声滚雪球放大，在 Chronos-2 与 Crossformer 上全线垫底；
     - `10min` 在 17 台验证机看似短窗更高，但在 5 台未见隔离测试机上发生跨机台泛化衰减（实时基准 `1h` 倒扣 `-1.12%`），且 `1–6h` 仍弱于 `30min`；
     - **`30min` 有效过滤了高频毛刺，跨机台最稳健，训练与推理速度也快约 3 倍**。若线上同时有最新 `10min` 传感器读数，只需通过 `--realtime-p0` 传入作为锚点 `p0`，即可同时消除 `30min` 的 15 分钟滞后并保留 `30min` 模型的全部趋势增益（`1h MAE` 从 `2.613` 压至 `2.183 mBar`）。
2. **为什么只单目标预测 `洁净室压力(mBar)`，把 `H13压差(mBar)` 留作协变量？**
   - `H13压差` 在不同设备间均值漂移极大且高度受滤芯寿命影响，联合预测会拖累主目标与梯度分配；将其保留为历史协变量单目标预测洁净室压力，精度更稳。
3. **为什么全厂只训 1 套统一模型（`Model_U`），不按 X450 / X450H / X880 拆分？**
   - 在 5 台跨机型盲测机上的配对检验（[全厂 1 vs 2 架构决策报告](docs/FLEET_1VS2_DECISION_REPORT_20261213.md)）证实：X450 与 X880 底层流体力学强耦合机制一致（`r = -0.87 ~ -0.996`），联合训练产生双向正迁移，`1 套统一模型` 以 `231-134`（`+0.81 pct`）全面击败分机型 2 套模型。

---

## 三、完整 17 个输入特征契约表与数据格式

全部特征定义在 [`scripts/features.py`](scripts/features.py)，时间网格为**严格右闭右标 `30min`（`closed='right', label='right'`）**，**绝不允许任何目标列插值或未来回填**：

| 序号 | 列名（精确匹配） | 角色 | 重采样聚合 | 缺失/填充规则 |
|---:|---|---|---|---|
| 1 | `洁净室压力(mBar)` | **预测目标（Target）** | `mean` | **严禁插值与向过去回填**，保留真实 `NaN` |
| 2 | `H13压差(mBar)` | 历史协变量 | `mean` | 仅限有限步纯因果前向填充 `ffill(limit=1)` |
| 3 | `风速(m/s)` | 历史协变量 | `mean` | 仅限有限步 `ffill(limit=1)` |
| 4 | `风频(Hz)` | 历史协变量 | `mean` | 仅限有限步 `ffill(limit=1)` |
| 5 | `管道压力(mBar)` | 历史协变量 | `mean` | 仅限有限步 `ffill(limit=1)` |
| 6 | `过滤压力(mBar)` | 历史协变量 | `mean` | 仅限有限步 `ffill(limit=1)` |
| 7 | `打印层` | 状态/计数协变量 | **`max`** | 仅限有限步 `ffill(limit=1)` |
| 8 | `大充气运行` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=1)` |
| 9 | `排气运行` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=1)` |
| 10 | `风机运行` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=1)` |
| 11 | `舱压运行` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=1)` |
| 12 | `旋风` | 状态协变量 | **`max`** | 仅限有限步 `ffill(limit=1)` |
| 13 | `设反吹P(mBar)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 14 | `设过滤报警P(mBar)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 15 | `设洁净室报警P(mBar)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 16 | `设H13报警P(mBar)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 17 | `设反吹风速(m/s)` | PLC 设定值协变量 | `mean` | 纯因果前向填充 `ffill` |
| 18 | `setpoints_available` | 设定值可用指示（`1.0`/`0.0`） | — | 若真实表已含 5 个设定值则恒为 `1.0`（推理缺失时脚本自动补 `1.0`） |

### 无 InfluxDB 时的自备数据最小 Schema 示例

如果你是在其他环境使用自有 CSV 或 Parquet 文件直接推理/训练，只需保证文件至少包含以下列且时间戳为等间隔 `30min`（至少 48 行，即 24 小时）：

```text
item_id,timestamp,洁净室压力(mBar),H13压差(mBar),打印层,风速(m/s),风频(Hz),大充气运行,排气运行,风机运行,舱压运行,旋风,管道压力(mBar),过滤压力(mBar),设反吹P(mBar),设过滤报警P(mBar),设洁净室报警P(mBar),设H13报警P(mBar),设反吹风速(m/s)
04-X450-4,2026-12-10 00:30:00,-18.5,120.4,152,1.82,45.0,0,1,1,1,1,-22.1,310.2,35.0,800.0,15.0,500.0,2.5
...
```

> 训练数据集还需额外包含 `segment_id`（用于隔离非连续时间段）与 `洁净室压力(mBar)__observed`（布尔掩码，训练前会被脚本自动剥离，仅在评估真实观测点时使用）。

---

## 四、环境安装与快速推理上手（3 分钟跑通）

### 1. 安装依赖

推荐 Python `3.10 ~ 3.12`（已在 `Python 3.12 + CUDA + torch 2.9.1 + chronos-forecasting 3.0.0 + peft 0.21.3` 上完整验证）：

```bash
git clone -b experiment/chronos2-cleanroom-30min https://github.com/ganmingzhang68-glitch/LightX_Crossformer_Time_forscasting.git
cd LightX_Crossformer_Time_forscasting
pip install -r requirements.txt
```

### 2. 下载或准备基座权重 `amazon/chronos-2`

仓库内置的是 **4.7 MB 的 LoRA 增量权重**（`artifacts/Model_U_30min/finetuned-ckpt/adapter_model.safetensors`）。首次运行加载模型时，代码会自动从 HuggingFace Hub 下载基座模型 `amazon/chronos-2`（之后缓存于本地）。

- 若国内网络访问 HuggingFace 较慢，可提前设置镜像：
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```
- 若处于**完全离线内网环境**，可先在有网机器执行 `huggingface-cli download amazon/chronos-2 --local-dir /path/to/chronos-2`，然后把 `artifacts/Model_U_30min/finetuned-ckpt/adapter_config.json` 指向本地或将缓存拷贝至 `~/.cache/huggingface/hub`，并在运行时加上 `--local-files-only`。

### 3. 校验格式与一键执行推理

1. **先做格式与工况干跑校验（无需 GPU，1 秒完成）**：
   ```bash
   python scripts/predict_cleanroom_30min.py \
     --input your_30min_history.parquet \
     --dry-run-schema
   ```
2. **使用内置 `Model_U_30min` + `V2_m30_q50_unc` 执行未来 48 小时预测**：
   ```bash
   python scripts/predict_cleanroom_30min.py \
     --input your_30min_history.parquet \
     --device cpu \
     --output forecast_48h.csv
   ```
   - 若线上同时采集到了**最新 `10min` / 实时洁净室压力读数**（例如 `-19.2 mBar`），建议通过 `--realtime-p0 -19.2` 传入，脚本会自动切换 `realtime_10m_anchor` 参数策略以消除 15 分钟滞后。
   - 输出文件包含：`timestamp`, `regime_3`, `anchor_mode`, `anchor_p0`, `raw_q10`, `raw_q50`, `raw_q90`, `effective_weight`, `yhat_gated`。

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

### 2. 导出严格因果宽表（从 InfluxDB）

```bash
export INFLUX_TOKEN="<你的 InfluxDB 只读 Token>"
python scripts/export_influx_causal_wide.py \
  --start "2026-11-03T08:10:00Z" \
  --stop "2026-12-13T00:00:00Z" \
  --workers 2 \
  --output-dir data
```

### 3. LoRA 微调训练 `Model_U_30min`

在单张 RTX 4090（24 GB 显存）上实测仅耗时 **`141.6 秒`**（训练集 `24,191` 行 / `17` 序列，验证集 `8,177` 行 / `136` 滚动窗口）：

| 训练参数 | 数值 | 说明 |
|---|---|---|
| `--targets` | `"洁净室压力(mBar)"` | 单目标输出，其余特征作为历史协变量 |
| `--context-length` / `--prediction-length` | `48` / `96` | `30min` 网格下对应 `24h → 48h` |
| `--val-days` / `--val-stride` | `10` / `48` | 最后 10 天作时间留出验证集，开启最低 `eval_loss` 自动回滚 |
| `--finetune-mode` / `--lora-r` / `--lora-alpha` | `lora` / `8` / `16` | LoRA 目标模块：`self_attention.{q,k,v,o}`, `output_patch_embedding.output_layer` |
| `--num-steps` / `--batch-size` / `--learning-rate` | `1200` / `32` / `5e-6` | 固定随机种子 `--seed 20261208` |

```bash
python scripts/finetune_chronos2.py \
  --train-files data/02-X450-2_cross_family_17f_30min.parquet \
                data/03-X450-3_cross_family_17f_30min.parquet \
                data/05-X450H-1_cross_family_17f_30min.parquet \
                data/07-X450H-2_cross_family_17f_30min.parquet \
                data/10-X450C-2_cross_family_17f_30min.parquet \
                data/08-X880-2_cross_family_17f_30min.parquet \
                data/11-X880-3_cross_family_17f_30min.parquet \
                data/12-X880-4_cross_family_17f_30min.parquet \
                data/13-X880-5_cross_family_17f_30min.parquet \
                data/15-X880-7_cross_family_17f_30min.parquet \
                data/16-X880-8_cross_family_17f_30min.parquet \
                data/17-X880-9_cross_family_17f_30min.parquet \
                data/18-X880-10_cross_family_17f_30min.parquet \
                data/19-X880-11_cross_family_17f_30min.parquet \
                data/20-X880-12_cross_family_17f_30min.parquet \
                data/21-X880-13_cross_family_17f_30min.parquet \
                data/22-X880-14_cross_family_17f_30min.parquet \
  --val-days 10 --val-stride 48 \
  --targets "洁净室压力(mBar)" \
  --finetune-mode lora --lora-r 8 --lora-alpha 16 \
  --num-steps 1200 --batch-size 32 --learning-rate 5e-6 \
  --eval-steps 100 --logging-steps 50 --seed 20261208 \
  --context-length 48 --prediction-length 96 \
  --device cuda --output-dir outputs/Model_U_30min
```

### 4. 拟合 V2 门控参数并复现盲测评估

```bash
python scripts/regime_blend_v2.py collect \
  --model-30m outputs/Model_U_30min/finetuned-ckpt \
  --model-10m outputs/Model_U_30min/finetuned-ckpt \
  --data-dir data \
  --val-hosts 02-X450-2 03-X450-3 05-X450H-1 07-X450H-2 10-X450C-2 08-X880-2 11-X880-3 12-X880-4 13-X880-5 15-X880-7 16-X880-8 17-X880-9 18-X880-10 19-X880-11 20-X880-12 21-X880-13 22-X880-14 \
  --test-hosts 04-X450-4 23-X450H-3 24-X450H-4 06-X880-1 14-X880-6 \
  --device cuda --cache-dir outputs/regime_blend_v2/cache

python scripts/regime_blend_v2.py evaluate \
  --cache-dir outputs/regime_blend_v2/cache \
  --output-dir outputs/regime_blend_v2
```

---

## 六、5 台严格隔离外部机台盲测成绩单（365 个全天候 12h 起点）

| 评估基准口径 | 策略 | 验证集嵌套 LOHO-CV (`1h / 6h / 2d`) | 盲测 1h MAE (Skill) | 盲测 6h MAE (Skill) | 盲测 1d MAE (Skill) | 盲测 2d MAE (Skill) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 公共 `30min` 锚点 | 原始 `Model_U_30min`（未门控） | `-10.32% / -13.18% / -11.36%` | 2.832 (-6.37%) | 8.731 (-6.92%) | 15.221 (-10.64%) | 19.395 (-11.59%) |
| 公共 `30min` 锚点 | **`V2_m30_q50_unc`（本包默认）** | **`+0.99% / +2.88% / +0.12%`** | **2.613 (+1.86%)** | **7.935 (+2.83%)** | **13.699 (+0.42%)** | **17.351 (+0.17%)** |
| 实时 `10min` 锚点 | 原始 `Model_U_30min`（未门控） | `-21.36% / -15.28% / -11.54%` | 2.832 (-27.70%) | 8.731 (-8.28%) | 15.221 (-10.66%) | 19.395 (-11.09%) |
| 实时 `10min` 锚点 | **`V2_m30_q50_unc`（传 `--realtime-p0`）** | **`+0.61% / +2.52% / +0.11%`** | **2.183 (+1.58%)** | **7.828 (+2.92%)** | **13.695 (+0.43%)** | **17.428 (+0.17%)** |

- **稳态打印子集（`active_steady`, 163 起点）**：`6h` 收益高达 **`+6.81% ~ +6.91%`**；
- **实时 `10min` 锚点逐机台**：`04-X450-4` (`+3.41%`)、`06-X880-1` (`+4.20%`)、`14-X880-6` (`+2.86%`)、`23-X450H-3` (`+1.62%`)、`24-X450H-4` (`+1.50%`) —— **5 / 5 台机台 `6h/1d/2d` 全部正收益**。

完整对比分析与配对检验见 [`docs/`](docs/)：
- [全厂多机台终极架构决策报告（1 套统一模型 vs 2 套分组模型）](docs/FLEET_1VS2_DECISION_REPORT_20261213.md)
- [第二轮深化零成本“止血翻正”验证报告](docs/REGIME_BLEND_V2_VERIFICATION_REPORT_20261213.md)

---

## 七、目录结构与校验说明

```text
./
├── .gitignore                             # 忽略数据、缓存与运行产物
├── LICENSE                                # 开源许可证
├── README.md                              # 本指南（零基础复现与部署文档）
├── requirements.txt                       # 已验证依赖清单
├── artifacts/
│   ├── SHA256SUMS.txt                     # 权重与核心配置校验和
│   ├── blend_policy_v2.json               # V2 三态门控与不确定性衰减策略参数
│   ├── validation_metrics_summary.json    # 验证集 LOHO-CV 与 5 台盲测汇总指标
│   └── Model_U_30min/
│       ├── inference_config.json          # 推理特征与窗口契约
│       ├── train_config.json              # 脱敏后的完整训练配置快照
│       └── finetuned-ckpt/
│           ├── README.md                  # PEFT LoRA 模型卡片
│           ├── adapter_config.json        # LoRA 超参配置
│           └── adapter_model.safetensors  # LoRA 权重文件（4.7 MB）
├── docs/
│   ├── FLEET_1VS2_DECISION_REPORT_20261213.md
│   └── REGIME_BLEND_V2_VERIFICATION_REPORT_20261213.md
├── scripts/
│   ├── features.py                        # 17 红框特征与目标契约定义
│   ├── export_influx_causal_wide.py       # InfluxDB 严格因果宽表导出脚本
│   ├── finetune_chronos2.py               # Chronos-2 LoRA 微调训练脚本
│   ├── run_baseline.py                    # 单模型滚动评估脚本
│   ├── regime_gated_blend.py              # V1 三态门控与网格对齐工具
│   ├── regime_blend_v2.py                 # V2 嵌套 LOHO-CV + 不确定性门控脚本
│   ├── predict_cleanroom_30min.py         # 开箱即用推理脚本（支持 --realtime-p0）
│   └── reproduce_train_and_eval.sh        # 一键复现训练与盲测脚本
└── tests/
    └── test_chronos2_cleanroom_30min.py   # 完整性、无泄漏与门控策略回归单测
```

运行打包校验与单元测试：

```bash
python -m pytest tests/test_chronos2_cleanroom_30min.py -v
```
