#!/usr/bin/env bash
# 一键复现全厂统一 5min 模型 (Model_U_5min_6h) 与 M6_v2_unc 门控盲测全流程
#
# 前置条件：
#   1. 已安装 requirements.txt 依赖，且具备 NVIDIA GPU（RTX 4090 上训练约 422 秒）
#   2. 若需从 InfluxDB 拉取原始数据，请提前导出环境变量：export INFLUX_TOKEN="<YOUR_TOKEN>"
#      （若已有预处理 Parquet 目录，可跳过 Step 1，直接传 DATA_DIR=...）
#   3. 首次运行若机器无外网，请提前缓存 amazon/chronos-2 并加上 --local-files-only
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON_BIN:-python3}"

DATA_DIR="${DATA_DIR:-${BUNDLE_DIR}/data}"
OUT_DIR="${OUT_DIR:-${BUNDLE_DIR}/outputs/repro_Model_U_5min_6h}"
TARGET="洁净室压力(mBar)"

TRAIN_HOSTS=(
  "02-X450-2" "03-X450-3" "05-X450H-1" "07-X450H-2" "10-X450C-2"
  "08-X880-2" "11-X880-3" "12-X880-4" "13-X880-5" "15-X880-7"
  "16-X880-8" "17-X880-9" "18-X880-10" "19-X880-11" "20-X880-12"
  "21-X880-13" "22-X880-14"
)
TEST_HOSTS=("04-X450-4" "23-X450H-3" "24-X450H-4" "06-X880-1" "14-X880-6")

mkdir -p "${DATA_DIR}" "${OUT_DIR}"

echo "=== [Step 1/4] 从 InfluxDB 导出全厂 22 台机台 40 天严格因果 5min 宽表 ==="
if [[ -n "${INFLUX_TOKEN:-}" ]]; then
  "${PY}" "${SCRIPT_DIR}/export_influx_5min_wide.py" \
    --start "2026-11-03T08:05:00Z" \
    --stop "2026-12-13T00:00:00Z" \
    --workers 3 \
    --skip-existing \
    --output-dir "${DATA_DIR}"
else
  echo "未检测到 INFLUX_TOKEN，跳过导出，直接使用已有目录: ${DATA_DIR}"
fi

TRAIN_FILES=()
for H in "${TRAIN_HOSTS[@]}"; do
  TRAIN_FILES+=("${DATA_DIR}/${H}_fleet_17f_5min.parquet")
done

echo "=== [Step 2/4] 使用 17 台机台 LoRA 微调 Model_U_5min_6h (288->72, 1200 steps) ==="
"${PY}" "${SCRIPT_DIR}/finetune_chronos2.py" \
  --train-files "${TRAIN_FILES[@]}" \
  --val-days 10 \
  --val-stride 144 \
  --targets "${TARGET}" \
  --finetune-mode lora \
  --lora-r 8 \
  --lora-alpha 16 \
  --num-steps 1200 \
  --batch-size 16 \
  --grad-accum 2 \
  --learning-rate 5e-6 \
  --eval-steps 100 \
  --logging-steps 50 \
  --seed 20261208 \
  --context-length 288 \
  --prediction-length 72 \
  --device cuda \
  --output-dir "${OUT_DIR}/model"

echo "=== [Step 3/4] 在 5 台严格隔离测试机上评估原始 Model_U_5min_6h ==="
mkdir -p "${OUT_DIR}/eval_raw"
for H in "${TEST_HOSTS[@]}"; do
  "${PY}" "${SCRIPT_DIR}/run_baseline.py" \
    --input "${DATA_DIR}/${H}_fleet_17f_5min.parquet" \
    --segment-id "2026-11_12" \
    --targets "${TARGET}" \
    --context-points 288 \
    --horizon-points 72 \
    --stride-points 144 \
    --num-origins 80 \
    --start-after "2026-11-04T00:00:00" \
    --eval-grid-freq "5min" \
    --model "${OUT_DIR}/model/finetuned-ckpt" \
    --device cuda \
    --output "${OUT_DIR}/eval_raw/${H}.json"
done

echo "=== [Step 4/4] 拟合 M6_v2_unc 三态门控与不确定性衰减策略并完成盲测 ==="
# 注：M6_v2_unc 仅依赖 Model_U_5min_6h；若未额外训练 24h 对照模型，默认以同权重占位以跑通 5min 管线
MODEL_24H_CKPT="${MODEL_24H_CKPT:-${OUT_DIR}/model/finetuned-ckpt}"
"${PY}" "${SCRIPT_DIR}/regime_blend_5min.py" collect \
  --model-6h "${OUT_DIR}/model/finetuned-ckpt" \
  --model-24h "${MODEL_24H_CKPT}" \
  --data-dir "${DATA_DIR}" \
  --val-hosts "${TRAIN_HOSTS[@]}" \
  --test-hosts "${TEST_HOSTS[@]}" \
  --target "${TARGET}" \
  --segment-id "2026-11_12" \
  --latest-origin "2026-12-11T00:00:00" \
  --val-start-after "2026-12-03T00:00:00" \
  --test-start-after "2026-11-04T00:00:00" \
  --val-num-origins 20 \
  --test-num-origins 80 \
  --batch-size 64 \
  --device cuda \
  --cache-dir "${OUT_DIR}/regime_blend_5min/cache"

"${PY}" "${SCRIPT_DIR}/regime_blend_5min.py" evaluate \
  --cache-dir "${OUT_DIR}/regime_blend_5min/cache" \
  --output-dir "${OUT_DIR}/regime_blend_5min"

echo "REPRODUCE_DONE output=${OUT_DIR}"
