"""chronos2_cleanroom_30min 分支打包完整性、脱敏合规性与推理/门控逻辑回归测试。"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BUNDLE_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BUNDLE_DIR / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "Model_U_30min"
CKPT_DIR = MODEL_DIR / "finetuned-ckpt"
SCRIPTS_DIR = BUNDLE_DIR / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from features import INPUT_FEATURES  # noqa: E402
import regime_blend_v2 as v2  # noqa: E402


def test_artifacts_exist_and_sha256_match():
    """验证权重、配置与策略产物存在，且严格匹配 SHA256SUMS.txt。"""
    sums_path = ARTIFACTS_DIR / "SHA256SUMS.txt"
    assert sums_path.exists()
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 5
    for line in lines:
        expected_hex, rel_path = line.split(None, 1)
        target = ARTIFACTS_DIR / rel_path
        assert target.exists(), f"Missing artifact: {target}"
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch for {rel_path}"

    assert (CKPT_DIR / "adapter_model.safetensors").stat().st_size > 1_000_000
    assert (ARTIFACTS_DIR / "validation_metrics_summary.json").exists()


def test_configs_sanitized_and_match_contract():
    """验证 adapter/train/inference 配置符合契约，且不含 /root/ 或私网 IP 等残留路径。"""
    adapter_cfg = json.loads((CKPT_DIR / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_cfg["base_model_name_or_path"] == "amazon/chronos-2"
    assert adapter_cfg["r"] == 8
    assert adapter_cfg["lora_alpha"] == 16

    inf_txt = (MODEL_DIR / "inference_config.json").read_text(encoding="utf-8")
    train_txt = (MODEL_DIR / "train_config.json").read_text(encoding="utf-8")
    policy_txt = (ARTIFACTS_DIR / "blend_policy_v2.json").read_text(encoding="utf-8")
    for name, txt in [("inference_config", inf_txt), ("train_config", train_txt), ("blend_policy_v2", policy_txt)]:
        assert "/root/" not in txt, f"Found hardcoded /root/ path in {name}"
        assert "192.168." not in txt, f"Found private IP in {name}"

    inf_cfg = json.loads(inf_txt)
    assert inf_cfg["model"] == "./finetuned-ckpt"
    assert inf_cfg["targets"] == ["洁净室压力(mBar)"]
    assert inf_cfg["context_length"] == 48
    assert inf_cfg["prediction_length"] == 96

    train_cfg = json.loads(train_txt)
    assert train_cfg["args"]["num_steps"] == 1200
    assert train_cfg["args"]["batch_size"] == 32
    assert len(train_cfg["train_hosts"]) == 17
    assert "04-X450-4" not in train_cfg["train_hosts"]


def test_blend_policy_v2_gating_and_uncertainty_decay():
    """验证内置 V2_m30_q50_unc 策略对 idle/active_trans 零出血，对 active_steady 6-48h 归零且高 IQR 自动衰减。"""
    bundle = json.loads((ARTIFACTS_DIR / "blend_policy_v2.json").read_text(encoding="utf-8"))
    assert bundle["recommended_strategy"] == "V2_m30_q50_unc"

    for mode in ("public_30m_anchor", "realtime_10m_anchor"):
        pol = bundle["policies"][mode]
        assert pol["weights"]["idle"] == {"0_1h": 0.0, "1_6h": 0.0, "6_24h": 0.0, "24_48h": 0.0}
        assert pol["weights"]["active_trans"] == {"0_1h": 0.0, "1_6h": 0.0, "6_24h": 0.0, "24_48h": 0.0}
        assert pol["weights"]["active_steady"]["6_24h"] == 0.0
        assert pol["weights"]["active_steady"]["24_48h"] == 0.0

        anchor_key = pol["anchor_key"]
        # 1. idle 与 active_trans 即使模型预测剧烈跳变 +80，输出也必须严格锁定在 p0
        for rg in ("idle", "active_trans"):
            s_wild = {
                "regime_3": rg,
                anchor_key: -15.0,
                "m30_q50": np.full(96, 65.0),
                "m30_q10": np.full(96, 55.0),
                "m30_q90": np.full(96, 75.0),
            }
            yhat = v2.apply_single_policy_to_sample(s_wild, pol)
            assert np.allclose(yhat, -15.0)

        # 2. active_steady 下，6-48h 必须锁定在 p0；0-6h 中高不确定性比低不确定性更靠近 p0
        s_low_iqr = {
            "regime_3": "active_steady",
            anchor_key: -20.0,
            "m30_q50": np.full(96, -10.0),
            "m30_q10": np.full(96, -11.0),
            "m30_q90": np.full(96, -9.0),
        }
        s_high_iqr = {
            "regime_3": "active_steady",
            anchor_key: -20.0,
            "m30_q50": np.full(96, -10.0),
            "m30_q10": np.full(96, -70.0),
            "m30_q90": np.full(96, 50.0),
        }
        yhat_low = v2.apply_single_policy_to_sample(s_low_iqr, pol)
        yhat_high = v2.apply_single_policy_to_sample(s_high_iqr, pol)
        assert np.allclose(yhat_low[12:], -20.0)
        assert np.allclose(yhat_high[12:], -20.0)
        assert abs(yhat_low[4] - (-20.0)) > abs(yhat_high[4] - (-20.0)) * 3.0


def test_predict_cli_dry_run_schema_and_script_help(tmp_path: Path):
    """验证推理脚本 --dry-run-schema 跑通三态工况识别，且全部训练/评估 CLI --help 无需网络即可执行。"""
    ts = pd.date_range("2026-12-10 00:30:00", periods=48, freq="30min")
    df = pd.DataFrame({"item_id": "04-X450-4", "timestamp": ts})
    for col in INPUT_FEATURES:
        df[col] = 1.0
    df["洁净室压力(mBar)"] = -18.0
    df["风频(Hz)"] = 50.0
    df["风机运行"] = 1.0

    pq = tmp_path / "sample_steady_30min.parquet"
    df.to_parquet(pq, index=False)

    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "predict_cleanroom_30min.py"),
            "--input",
            str(pq),
            "--realtime-p0",
            "-19.5",
            "--dry-run-schema",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "[SCHEMA_OK]" in res.stdout
    assert "regime_3=active_steady" in res.stdout
    assert "anchor_mode=realtime_10m_anchor" in res.stdout

    for script_name in (
        "export_influx_causal_wide.py",
        "finetune_chronos2.py",
        "run_baseline.py",
        "regime_gated_blend.py",
        "regime_blend_v2.py",
        "predict_cleanroom_30min.py",
    ):
        h = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / script_name), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert h.returncode == 0, f"{script_name} --help failed:\n{h.stderr}"
