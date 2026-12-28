# 打印任务双目标压力预测

给定单台设备同一打印任务的历史记录，一次返回未来每 10 分钟的 **H13 压差** 与 **洁净室压力**，单位均为 mBar。以下 6 套模型来自 2026-12-26 的全厂联合训练实验，特征集为 12f，数据处理版本为 trim2。按预测时长选择独立权重。

| 过去时长 | 预测时长 | 输入 → 输出行数 | Crossformer | Chronos-2 |
|---|---|---|---|---|
| 12 小时 | 12 小时 | 72 → 72 | [模型和标准化参数](weights/crossformer/12h/) | [LoRA 适配器](weights/chronos2/12h/) |
| 12 小时 | 24 小时 | 72 → 144 | [模型和标准化参数](weights/crossformer/24h/) | [LoRA 适配器](weights/chronos2/24h/) |
| 24 小时 | 48 小时 | 144 → 288 | [模型和标准化参数](weights/crossformer/48h/) | [LoRA 适配器](weights/chronos2/48h/) |

[训练与评估](TRAINING.md) · [原始表现和适用边界](VALIDATION.md) · [文件校验值](SHA256SUMS)

## 安装与首次预测

建议使用独立的 Python 3.10 环境。训练环境使用 Linux、PyTorch 2.9.1、CUDA 12.8。可先安装适合目标机器的同版本 PyTorch。下面的命令只检出本分支的预测目录，避免下载旧实验的大文件。

```bash
git clone --branch models/dual-target-12h-24h-48h --single-branch --depth 1 --filter=blob:none --sparse https://github.com/ganmingzhang68-glitch/LightX_Crossformer_Time_forscasting.git lightx-dual
cd lightx-dual
git sparse-checkout set dual_target
cd dual_target
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
python test_inputs.py
python forecast.py --model crossformer --hours 24 --input outputs/history.csv --output outputs/cf24.csv
```

Windows PowerShell 的环境激活命令为 `.\.venv\Scripts\Activate.ps1`。仅使用 Crossformer 时可改装 `requirements-crossformer.txt`。所有后续命令均在本目录执行。`example.py` 核对 12 个权重与配置文件的 SHA-256，再生成 144 行合成历史。示例仅用于检查安装。

### Chronos-2 基础模型

仓库内含训练得到的三套适配器与配置。首次使用需在联网环境获取共同的 [amazon/chronos-2 基础权重](https://huggingface.co/amazon/chronos-2/tree/915ec4364a8c2ad819c5cbfaf17fb092943969b0)，下载脚本固定版本并核对两个文件的哈希值。

```bash
python src/base_model.py
python forecast.py --model chronos2 --hours 48 --input outputs/history.csv --output outputs/c2_48.csv
python example.py --check all
```

最后一条命令对 6 套权重依次执行推理。只测试一个架构可用 `--check crossformer` 或 `--check chronos2`。预测默认优先使用 CUDA，支持 `--device cpu` 和 `--device cuda`。Crossformer 会加载模型及配套的 scaler，Chronos-2 则在内存中把适配器合并到基础模型并返回中位数预测。

**离线部署**时，将下载脚本打印目录中的 `config.json`、`model.safetensors` 两个实体文件与本目录、依赖环境一起复制到部署机。若缓存文件为符号链接，需复制实际内容。设置环境变量 `CHRONOS2_BASE_DIR` 指向包含两个文件的目录，运行 `python src/base_model.py` 可校验本地副本。预测和训练均只从本地读取基础模型。基础模型遵循其发布方的许可条件。

## 接入设备数据

输入为 UTF-8 CSV。使用下面的列名，列顺序可调整。时间戳为已完成的 10 分钟聚合区间的结束时间，推荐使用带时区的 ISO 8601。无时区的时间按 UTC 解释。历史按时间升序排列，严格等间隔。可选 `item_id` 必须为单一设备。不要提供未来观测。

```text
timestamp,打印层,风速(m/s),风频(Hz),大充气运行,排气运行,风机运行,舱压运行,旋风,管道压力(mBar),H13压差(mBar),洁净室压力(mBar),过滤压力(mBar)
```

- 风速、风频及四项压力用 10 分钟均值。打印层、旋风及四个运行状态用最大值。布尔运行状态使用 0 或 1。未知值留空。
- 数据接入端应在每次打印开始后跳过最初 2 格，再累积所需的 72 或 144 格。只传当前任务的记录。打印层非正、缺失，或层数下降超过 50 且回落到前值的 30% 及以下时，应重新开始累积。
- 传入超过所需长度的同任务历史时，程序在清洗后截取最近的窗口。非目标协变量最多向前填充 2 格。两个目标均保持实际观测，历史中各自至少有 1 个有效值。物理阈值见 [清洗配置](config/plc_feature_quality_rules.json)。
- 输出列依次为 `timestamp`、`H13压差(mBar)`、`洁净室压力(mBar)`。首行时间为最后输入时间加 10 分钟，末行为最后输入时间加所选预测时长。输出时间统一为 UTC。

## 嵌入现有服务

在工作进程启动时加载模型，对同一架构与时长重复使用该实例。每次传入一台设备的 DataFrame。

```python
import pandas as pd
from forecast import Forecaster

engine = Forecaster("crossformer", 24, device="auto")
history = pd.read_csv("outputs/history.csv")
forecast = engine.predict(history)
print(forecast.head())
```

切换为 `Forecaster("chronos2", 12)` 即可用另一架构预测 12 小时。多台设备需分别维护历史队列。在停机、换单或输入质量校验失败时停用当前任务的旧预测。建议同步记录真实观测与保持末值基线，按设备和预测时长监测误差。H13 的跨设备收益尚未稳定，请在目标设备上独立验证后再考虑告警应用。

若遇到哈希失败，请重新检出对应目录。若 Chronos-2 提示找不到本地模型，请检查运行账户的缓存或 `CHRONOS2_BASE_DIR`，并确认基础模型版本没有变化。自训练权重的加载见 [训练说明](TRAINING.md)。
