"""chronos2_cleanroom_5min 分支打包完整性、脱敏合规性与推理/门控逻辑回归测试。"""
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
MODEL_DIR = ARTIFACTS_DIR / "Model_U_5min_6h"
CKPT_DIR = MODEL_DIR / "finetuned-ckpt"
SCRIPTS_DIR = BUNDLE_DIR / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from features import INPUT_FEATURES  # noqa: E402
import predict_cleanroom_5min as pred5  # noqa: E402
import regime_blend_5min as rb5  # noqa: E402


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
    # 确保未混入其他分辨率模型目录
    assert [p.name for p in ARTIFACTS_DIR.iterdir() if p.is_dir()] == ["Model_U_5min_6h"]


def test_configs_sanitized_and_match_contract():
    """验证 adapter/train/inference/policy 配置符合契约，且全部文本不含残留敏感路径或 IP。"""
    adapter_cfg = json.loads((CKPT_DIR / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_cfg["base_model_name_or_path"] == "amazon/chronos-2"
    assert adapter_cfg["r"] == 8
    assert adapter_cfg["lora_alpha"] == 16

    inf_cfg = json.loads((MODEL_DIR / "inference_config.json").read_text(encoding="utf-8"))
    assert inf_cfg["model"] == "./finetuned-ckpt"
    assert inf_cfg["targets"] == ["洁净室压力(mBar)"]
    assert inf_cfg["context_length"] == 288
    assert inf_cfg["prediction_length"] == 72

    train_cfg = json.loads((MODEL_DIR / "train_config.json").read_text(encoding="utf-8"))
    assert train_cfg["args"]["num_steps"] == 1200
    assert train_cfg["args"]["batch_size"] == 16
    assert train_cfg["args"]["grad_accum"] == 2
    assert len(train_cfg["train_hosts"]) == 17
    for iso_host in ("04-X450-4", "23-X450H-3", "24-X450H-4", "06-X880-1", "14-X880-6"):
        assert iso_host not in train_cfg["train_hosts"]

    pol_bundle = json.loads((ARTIFACTS_DIR / "blend_policy_5min_v2.json").read_text(encoding="utf-8"))
    assert pol_bundle["recommended_strategy"] == "M6_v2_unc"
    assert pol_bundle["model_id"] == "Model_U_5min_6h"
    assert "M6_v2_unc" in pol_bundle
    assert "M24_v2_unc" not in pol_bundle

    forbidden = ("/root/", "192.168.", "d:/PATCHTST", "D:\\PATCHTST")
    for path in BUNDLE_DIR.rglob("*"):
        if (
            not path.is_file()
            or ".git" in path.parts
            or "__pycache__" in path.parts
            or ".pytest_cache" in path.parts
            or path.suffix in (".safetensors", ".pyc")
        ):
            continue
        if path == Path(__file__).resolve():
            continue
        txt = path.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in txt, f"Found forbidden pattern {pat!r} in {path}"


def test_m6_v2_unc_gating_and_uncertainty_decay():
    """验证 M6_v2_unc 对 active_trans 全段锁定、idle 2-6h 锁定以及高 IQR 衰减与推理脚本权重完全一致。"""
    bundle = json.loads((ARTIFACTS_DIR / "blend_policy_5min_v2.json").read_text(encoding="utf-8"))
    pol = bundle["M6_v2_unc"]

    assert pol["weights"]["active_trans"] == {
        "0_15m": 0.0,
        "15_30m": 0.0,
        "30m_1h": 0.0,
        "1_2h": 0.0,
        "2_6h": 0.0,
    }
    assert pol["weights"]["idle"]["2_6h"] == 0.0

    # 1. active_trans 全 72 步严格锁定 p0
    s_trans = {
        "regime_3": "active_trans",
        "p0_5m": -15.0,
        "m6_q50": np.full(72, 65.0),
        "m6_q10": np.full(72, 55.0),
        "m6_q90": np.full(72, 75.0),
    }
    yhat_trans = rb5.apply_5min_policy_to_sample(s_trans, pol)
    assert np.allclose(yhat_trans, -15.0)

    # 2. idle 在 2-6h (index [24:]) 严格锁定 p0，且 0-2h 有效权重 <= 0.42
    s_idle = {
        "regime_3": "idle",
        "p0_5m": -12.0,
        "m6_q50": np.full(72, 28.0),
        "m6_q10": np.full(72, 26.0),
        "m6_q90": np.full(72, 30.0),
    }
    yhat_idle = rb5.apply_5min_policy_to_sample(s_idle, pol)
    assert np.allclose(yhat_idle[24:], -12.0)
    w_idle = pred5.build_effective_weights_vector("idle", s_idle["m6_q10"], s_idle["m6_q90"], pol)
    assert np.all(w_idle[:24] <= 0.42 + 1e-12)
    assert np.allclose(w_idle[24:], 0.0)

    # 3. active_steady 全 6h 有效，高 IQR 时偏离 p0 幅度显著小于低 IQR，且与 build_effective_weights_vector 等价
    q50 = np.full(72, -10.0)
    q10_low, q90_low = np.full(72, -10.5), np.full(72, -9.5)
    q10_high, q90_high = np.full(72, -25.0), np.full(72, 5.0)

    yhat_low = rb5.apply_5min_policy_to_sample(
        {"regime_3": "active_steady", "p0_5m": -20.0, "m6_q50": q50, "m6_q10": q10_low, "m6_q90": q90_low},
        pol,
    )
    yhat_high = rb5.apply_5min_policy_to_sample(
        {"regime_3": "active_steady", "p0_5m": -20.0, "m6_q50": q50, "m6_q10": q10_high, "m6_q90": q90_high},
        pol,
    )
    w_low = pred5.build_effective_weights_vector("active_steady", q10_low, q90_low, pol)
    assert np.allclose(yhat_low, -20.0 + w_low * (q50 - (-20.0)))
    assert abs(yhat_low[10] - (-20.0)) > abs(yhat_high[10] - (-20.0)) * 3.0


def test_predict_cli_dry_run_schema_and_script_help(tmp_path: Path):
    """验证推理脚本 --dry-run-schema 跑通三态工况识别，且全部脚本 --help 无需网络即可执行。"""
    ts = pd.date_range("2026-12-10 00:05:00", periods=288, freq="5min")
    df = pd.DataFrame({"item_id": "04-X450-4", "timestamp": ts})
    for col in INPUT_FEATURES:
        df[col] = 1.0
    df["洁净室压力(mBar)"] = -18.0
    df["风频(Hz)"] = 50.0
    df["风机运行"] = 1.0

    pq_steady = tmp_path / "sample_steady_5min.parquet"
    df.to_parquet(pq_steady, index=False)

    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "predict_cleanroom_5min.py"),
            "--input",
            str(pq_steady),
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
    assert "anchor_p0=-19.500" in res.stdout

    # 构造 idle 样本校验停机判定
    df_idle = df.copy()
    df_idle["风机运行"] = 0.0
    df_idle["风频(Hz)"] = 0.0
    pq_idle = tmp_path / "sample_idle_5min.parquet"
    df_idle.to_parquet(pq_idle, index=False)
    res_idle = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "predict_cleanroom_5min.py"), "--input", str(pq_idle), "--dry-run-schema"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_idle.returncode == 0, f"stdout={res_idle.stdout}\nstderr={res_idle.stderr}"
    assert "regime_3=idle" in res_idle.stdout

    for script_name in (
        "export_influx_5min_wide.py",
        "finetune_chronos2.py",
        "run_baseline.py",
        "regime_gated_blend.py",
        "regime_blend_5min.py",
        "predict_cleanroom_5min.py",
    ):
        h = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / script_name), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert h.returncode == 0, f"{script_name} --help failed:\n{h.stderr}"
