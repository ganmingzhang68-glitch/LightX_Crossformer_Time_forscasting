"""红/蓝契约 Crossformer 模型定义。

修复要点（对应 2026-12-12 审查报告 H-01）：
1. 用无状态 MaskedRevIN 替代原 Normalize：
   - 仅在 mask > 0.5 的有效观测点上计算 mean / stdev / last_valid；
   - 缺失位置标准化后严格保持为 0（不被 -base/stdev 或 affine_bias 污染）；
   - 设置 stdev 下限 revin_min_std（默认 0.1），防止平稳通道（如设备 01 的 H13）底噪被放大 ~300 倍；
   - denorm 完整对称地执行 affine 逆变换，并显式传入 (base, stdev) 保持线程/DDP 安全。
2. 当 use_revin=False 且 residual_forecast=True 时，同样按掩码取最后有效观测值作残差基准。
3. target_indices 注册为 buffer，避免每次 forward 重复创建张量。
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from features_12 import INPUT_FEATURES_12 as INPUT_FEATURES, OUTPUT_FEATURES
from crossformer_backbone import Crossformer, CrossformerConfig  # noqa: E402


def masked_last_valid(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """按掩码提取 `[B, L, C]` 中每条序列最后一个有效时间步的值。"""
    seq_len = values.shape[1]
    valid = mask > 0.5
    has_valid = valid.any(dim=1, keepdim=True)  # [B, 1, C]
    idx_grid = torch.arange(seq_len, device=values.device, dtype=torch.long).view(1, seq_len, 1)
    masked_idx = torch.where(valid, idx_grid, torch.full_like(idx_grid, -1))
    last_pos = masked_idx.max(dim=1, keepdim=True).values.clamp_min(0)  # [B, 1, C]
    last_val = torch.gather(values, dim=1, index=last_pos)
    last_val = torch.where(has_valid, last_val, torch.zeros_like(last_val))
    return last_val, has_valid


class MaskedRevIN(nn.Module):
    """支持缺失掩码与对称仿射逆变换的无状态 RevIN。"""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        min_std: float = 0.1,
        affine: bool = True,
        subtract_last: bool = False,
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.min_std = min_std
        self.affine = affine
        self.subtract_last = subtract_last
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def norm(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """对有效位置做归一化，缺失位置严格保持 0，返回 (normed, base, stdev)。"""
        m = (mask > 0.5).to(dtype=x.dtype)
        valid_count = m.sum(dim=1, keepdim=True)  # [B, 1, C]
        has_valid = valid_count > 0

        mean = (x * m).sum(dim=1, keepdim=True) / valid_count.clamp_min(1.0)
        var = (((x - mean) ** 2) * m).sum(dim=1, keepdim=True) / valid_count.clamp_min(1.0)
        stdev = torch.sqrt(var + self.eps).clamp_min(self.min_std)
        stdev = torch.where(has_valid, stdev, torch.ones_like(stdev))

        if self.subtract_last:
            last_val, _ = masked_last_valid(x, m)
            base = last_val
        else:
            base = torch.where(has_valid, mean, torch.zeros_like(mean))

        base = base.detach()
        stdev = stdev.detach()

        normed = ((x - base) / stdev) * m
        if self.affine:
            normed = (normed * self.affine_weight + self.affine_bias) * m
        return normed, base, stdev

    def denorm(
        self,
        y: torch.Tensor,
        base: torch.Tensor,
        stdev: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> torch.Tensor:
        """对目标通道执行完整对称反归一化（包含 affine 逆变换）。"""
        if self.affine:
            w = self.affine_weight.index_select(0, target_indices)
            b = self.affine_bias.index_select(0, target_indices)
            # 保护分母远离 0，同时保留权重符号。
            w_safe = torch.where(w >= 0, w.clamp_min(self.eps), w.clamp_max(-self.eps))
            y = (y - b) / w_safe
        stdev_t = stdev.index_select(-1, target_indices)
        base_t = base.index_select(-1, target_indices)
        return y * stdev_t + base_t


@dataclass(frozen=True)
class RedBlueConfig:
    input_features: int = 17
    output_features: int = 2
    seq_len: int = 144          # 1 天（10 分钟粒度）
    pred_len: int = 1008        # 1 周（10 分钟粒度）
    d_model: int = 128
    n_heads: int = 4
    e_layers: int = 3
    d_ff: int = 512
    factor: int = 3
    dropout: float = 0.1
    seg_len: int = 10
    win_size: int = 2
    use_revin: bool = False
    residual_forecast: bool = False
    revin_affine: bool = True
    revin_min_std: float = 0.1
    target_indices: tuple[int, ...] | None = None

    @property
    def enc_in(self) -> int:
        # C 业务特征 + C 缺失掩码
        return self.input_features * 2

    @classmethod
    def from_dict(cls, values: dict) -> "RedBlueConfig":
        allowed = cls.__dataclass_fields__.keys()
        kwargs = {key: values[key] for key in allowed if key in values}
        if kwargs.get("target_indices") is not None:
            kwargs["target_indices"] = tuple(int(i) for i in kwargs["target_indices"])
        return cls(**kwargs)


class RedBlueCrossformer(nn.Module):
    def __init__(self, config: RedBlueConfig):
        super().__init__()
        self.config = config
        backbone_config = CrossformerConfig(
            enc_in=config.enc_in,
            seq_len=config.seq_len,
            pred_len=config.pred_len,
            d_model=config.d_model,
            n_heads=config.n_heads,
            e_layers=config.e_layers,
            d_ff=config.d_ff,
            factor=config.factor,
            dropout=config.dropout,
            crossformer_seg_len=config.seg_len,
            crossformer_win_size=config.win_size,
            use_revin=False,
            residual_forecast=False,
        )
        self.backbone = Crossformer(backbone_config)
        self.head = nn.Linear(config.enc_in, config.output_features)
        self.revin = (
            MaskedRevIN(
                config.input_features,
                min_std=config.revin_min_std,
                affine=config.revin_affine,
                subtract_last=config.residual_forecast,
            )
            if config.use_revin
            else None
        )
        if config.target_indices is not None:
            target_indices = [int(i) for i in config.target_indices]
            if len(target_indices) != config.output_features:
                raise ValueError(
                    f"len(target_indices)={len(target_indices)} != output_features={config.output_features}"
                )
            if any(i < 0 or i >= config.input_features for i in target_indices):
                raise ValueError(
                    f"target_indices={target_indices} out of range for input_features={config.input_features}"
                )
        elif config.input_features == len(INPUT_FEATURES) and config.output_features == len(OUTPUT_FEATURES):
            target_indices = [INPUT_FEATURES.index(name) for name in OUTPUT_FEATURES]
        else:
            raise ValueError(
                "target_indices must be explicitly set when using custom input_features/output_features"
            )
        self.register_buffer("target_indices", torch.tensor(target_indices, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, seq_len, 34]
        business = x[..., : self.config.input_features]
        masks = x[..., self.config.input_features :]

        base = None
        stdev = None
        if self.revin is not None:
            business_norm, base, stdev = self.revin.norm(business, masks)
            x_in = torch.cat([business_norm, masks], dim=-1)
        else:
            x_in = x

        out = self.backbone(x_in)  # [B, pred_len, 34]
        y = self.head(out)         # [B, pred_len, 2]

        if self.revin is not None:
            y = self.revin.denorm(y, base, stdev, self.target_indices)
        elif self.config.residual_forecast:
            last_val, _ = masked_last_valid(business, masks)
            y = y + last_val.detach().index_select(-1, self.target_indices)
        return y

    def config_dict(self) -> dict:
        d = asdict(self.config)
        if d.get("target_indices") is not None:
            d["target_indices"] = list(d["target_indices"])
        return d
