---
base_model: amazon/chronos-2
library_name: peft
tags:
- base_model:adapter:amazon/chronos-2
- lora
- time-series-forecasting
- cleanroom-pressure
---

# Model_U_5min_6h (Chronos-2 LoRA Adapter)

本权重为 LightX 全厂统一 `5min` 细分辨率洁净室压力预测模型 `Model_U_5min_6h` 的 PEFT LoRA 适配器。

- **基座模型**：`amazon/chronos-2`
- **微调方法**：LoRA（`r=8`, `lora_alpha=16`, `lora_dropout=0.0`，目标模块：`self_attention.{q,k,v,o}`, `output_patch_embedding.output_layer`）
- **预测目标**：`洁净室压力(mBar)`（单目标，其余 16 个红框特征与 `setpoints_available` 作为历史协变量）
- **输入/输出窗口**：`288` 步（过去 24 小时 @ `5min`）→ `72` 步（未来 6 小时 @ `5min`）
- **训练范围**：全厂 17 台机台（X450 / X450H / X450C / X880），`2026-11-03 ~ 2026-12-02`（共 145,231 行）；`12-03 ~ 12-13` 作为时间留出早停验证集（306 窗口，最低 `eval_loss = 0.4035`）；`04/23/24/06/14` 共 5 台外部测试机台全程隔离。
- **使用方式**：配合仓库上层的 `M6_v2_unc` 三态工况门控与 `q90-q10` 不确定性衰减策略（`../../blend_policy_5min_v2.json`），详见上级目录 `README.md`。
