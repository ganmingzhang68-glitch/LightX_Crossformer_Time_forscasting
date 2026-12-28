# 用自己的数据重新训练

本目录包含数据清洗、训练、验证、隔离设备评估和推理代码。发布权重可直接加载。训练需要自行准备原始数据，仓库仅提供合成样例。请先完成 [环境安装](README.md)，Chronos-2 还需提前执行 `python src/base_model.py`。

## 先用合成数据检查流程

保留 [features_12.py](src/features_12.py) 的示例设备名和切分时间，在 `dual_target` 目录依次运行以下命令。建议在独立的示例目录写出数据和检查点，避免与正式训练混用。

```bash
python example.py --training-data
python src/prepare_printing_dataset.py --raw-dir data/demo --output-dir data/demo_prepared
python train.py --model crossformer --hours 24 --smoke --data-dir data/demo_prepared/trim2 --output-dir outputs/demo_cf
python train.py --model chronos2 --hours 24 --smoke --data-dir data/demo_prepared/trim2 --output-dir outputs/demo_c2
```

`--smoke` 将 Crossformer 缩短到 1 轮，将 Chronos-2 缩短到 2 步。合成曲线只用于验证程序能否执行。训练入口会拒绝覆盖非空输出目录。

## 准备真实训练集

1. 在 [src/features_12.py](src/features_12.py) 修改 `TRAIN_HOSTS_X450`、`TRAIN_HOSTS_X880`、`ISOLATED_TEST_HOSTS` 和 `VAL_CUTOFF_UTC`。设备 ID 在三份清单中应相互独立。建议用 `设备编号-系列` 格式，例如 `train01-X450`，以便生成分系列指标。其他系列归入 other，仍参与全厂汇总。截止时间使用不带时区后缀的 UTC 字符串。
2. 每台设备准备 `data/raw/<设备ID>_12f_10min.parquet`。包含字符串 `item_id`、`timestamp` 和 [12 个数值特征](README.md#接入设备数据)，其中 `item_id` 与文件名前缀相同。保留非打印记录和缺测格点。缺测用 NaN，目标不插值。清洗规则见 [物理阈值](config/plc_feature_quality_rules.json)，迁移到新传感器时需复核量程。
3. 运行预处理。它把时间转成 UTC，按打印层切分任务，分别生成 trim2 和保留边缘的 raw_edge。正式入口使用 trim2，每段首尾各去掉 2 格，即 20 分钟。对非目标协变量只在段内向前填充最多 2 格。

```bash
python src/prepare_printing_dataset.py --raw-dir data/raw --output-dir data/prepared
```

检查 `data/prepared/trim2/dataset_manifest.json` 中各预测时长的训练设备和验证、测试窗口数量。48h 预测要求历史和未来合计 432 个连续点，另需预留打印段首尾共 4 格。训练期与验证期都要留有足够长的任务。设备清单或切分时间变化后需重新生成数据。

训练只使用截止时刻及以前的数据，验证输入必须晚于截止时刻。验证、测试起报步长为 36 格，两个目标在历史中都需有实测点，在预测段内都需至少 95% 的观测覆盖。隔离设备不参与拟合。当前回测要求整窗处在同一打印任务内，线上无法预先知道任务何时结束，还需另评估实际起报后的中断场景。

## 正式训练六套权重

以下命令每条对应一套独立模型，均读取同一份预处理结果。可以只执行所需的时长。默认输出为 `outputs/<架构>_<时长>h/`，使用 `--output-dir` 可指定另一目录。

```bash
python train.py --model crossformer --hours 12
python train.py --model crossformer --hours 24
python train.py --model crossformer --hours 48
python train.py --model chronos2 --hours 12
python train.py --model chronos2 --hours 24
python train.py --model chronos2 --hours 48
```

| 参数 | Crossformer | Chronos-2 LoRA |
|---|---|---|
| 输入与输出 | 12 个通道加观测掩码，2 个目标 | 2 个历史目标和 10 个历史协变量，预测 2 个目标 |
| 结构 | d_model 128，4 头，2 层，前馈 256，分段 6，窗口 2，dropout 0.2 | [固定的基础模型](src/base_model.py)，LoRA rank 8，alpha 16，发布适配器作用于 q、v |
| 训练 | AdamW，批量 128，学习率 1e-4，余弦退火，最多 30 轮 | 批量 16，梯度累积 2，学习率 5e-6，共 1,200 步 |
| 选模 | 验证损失连续 6 轮未改善时早停，保存最优轮 | 每 100 步验证，按库内验证损失选择最佳检查点 |
| 随机种子 | 20261225 | 20261225 |
| 推理文件 | best.pt 和 scaler.json | finetuned-ckpt/ 下的 adapter_config.json 和 adapter_model.safetensors |

[Crossformer 训练脚本](src/train_crossformer_joint.py) 在训练期拟合输入标准化参数，训练窗步长 6 格，要求两个目标未来有效率均达到 90%。每个目标的 Huber 损失按训练窗口相对最后观测值的平均绝对变化进行归一化，两个目标等权。模型使用带掩码的 RevIN 和残差预测。[Chronos-2 训练脚本](src/train_chronos2_joint.py) 将每个打印段作为独立序列传入原生多目标微调接口。两套方法的训练采样和损失不同。

## 评估与部署自训练模型

冻结模型和评价标准后再使用隔离设备。以下是 24 小时示例，若训练时指定了自定义输出目录，测试时也需传入相同的 `--output-dir`。

```bash
python train.py --model crossformer --hours 24 --test
python train.py --model chronos2 --hours 24 --test
python forecast.py --model crossformer --hours 24 --checkpoint outputs/crossformer_24h --input outputs/history.csv --output outputs/custom_cf.csv
python forecast.py --model chronos2 --hours 24 --checkpoint outputs/chronos2_24h/finetuned-ckpt --input outputs/history.csv --output outputs/custom_c2.csv
```

查看输出目录中的 `val_joint_summary.json` 与 `test_joint_summary.json`。完整指标和逐窗口预测按 h13、cr 分别保存。模型目录与时长要一一对应。自训练的检查点不在发布校验清单中，应单独记录来源和哈希。不要提交本机原始数据或逐窗口预测。

发布时使用 17 台设备的训练清单与另外 5 台隔离设备。实际贡献窗口的台数随时长而变。公开代码改用示例设备 ID，并把验证边界从允许等于截止点收紧为严格晚于截止点，原发布数据没有命中该边界。缺少原始数据时只能复现流程，无法复训出逐位相同的权重。
