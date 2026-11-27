"""
Input:
    base_pred:    [B, H, N, 1]
    history_data: [B, T_in, N, F(+time features)]
Output:
    residual:     [B, H, N, 1]
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleForecastTrajectoryRefinement(nn.Module):
    """Bounded phase-aware multi-scale forecast trajectory adapter.

    The adapter operates over the prediction horizon for each sensor. It uses
    the base forecast trajectory plus latest observed speed and short-term
    trend. The horizon is softly decomposed into short/middle/long phases, so
    the adapter can focus more on H1-H6 while staying conservative on H7-H12,
    which is mostly handled by episodic memory.
    """

    def __init__(
        self,
        num_feat: int,
        horizon: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        max_delta: float = 0.2,
        init_scale: float = 0.01,
        use_gate: bool = True,
    ):
        super().__init__()
        self.num_feat = int(num_feat)
        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)
        self.max_delta = float(max_delta)
        self.use_gate = bool(use_gate)

        in_channels = 3  # base forecast, last observed value, short-term trend

        # Multi-scale temporal encoders over forecast horizon.
        self.branch_k1 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=1, padding=0),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.branch_k3 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.branch_k5 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(hidden_dim * 3, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Phase-specific residual heads. All zero-initialized, so the whole
        # model starts exactly as the original strong base.
        self.out_short = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.out_mid = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.out_long = nn.Conv1d(hidden_dim, 1, kernel_size=1)

        # Small learnable horizon bias per phase.
        self.horizon_bias = nn.Parameter(torch.zeros(1, self.horizon, 1, 3))

        # Soft phase prior over horizons: short/mid/long. This is a buffer, not
        # a learned parameter. phase_logit_delta allows small learned adjustment.
        prior = self._build_phase_prior(self.horizon)  # [H,3]
        self.register_buffer("phase_prior_logits", torch.log(prior + 1e-6).view(1, self.horizon, 1, 3))
        self.phase_logit_delta = nn.Parameter(torch.zeros(1, self.horizon, 1, 3))

        # Conservative long-horizon coefficient. It is learnable but initialized
        # to down-weight long phase, because EIR memory is designed to handle
        # long-tail episodic responses.
        phase_scale_init = torch.tensor([1.0, 1.0, 0.55], dtype=torch.float32)
        self.phase_scale_logit = nn.Parameter(torch.logit(phase_scale_init.clamp(1e-4, 0.9999)))

        if self.use_gate:
            # Phase-wise node gate: [B,N,3], broadcast over horizon. Zero-init
            # final layer gives sigmoid(0)=0.5 at start.
            self.gate = nn.Sequential(
                nn.Linear(4, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 3),
            )
        else:
            self.gate = None

        # Bounded global scale. init_scale is a fraction of max_delta.
        init_scale = min(max(float(init_scale), 1e-4), 0.99)
        self.scale_logit = nn.Parameter(torch.tensor(math.log(init_scale / (1.0 - init_scale))))

        self.reset_parameters()

    @staticmethod
    def _build_phase_prior(horizon: int) -> torch.Tensor:
        """Create smooth short/middle/long horizon phase prior [H,3]."""
        if horizon <= 1:
            return torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        t = torch.linspace(0.0, 1.0, steps=horizon)
        # Centers chosen for H1-H3, H4-H6, H7-H12 under H=12.
        centers = torch.tensor([0.12, 0.45, 0.82], dtype=torch.float32)
        widths = torch.tensor([0.22, 0.24, 0.30], dtype=torch.float32)
        logits = -((t[:, None] - centers[None, :]) ** 2) / (2.0 * widths[None, :] ** 2)
        prior = torch.softmax(logits, dim=-1)
        return prior

    def reset_parameters(self):
        # Critical: zero-init all final projections and biases so the model is
        # initially exactly the base forecaster.
        for layer in [self.out_short, self.out_mid, self.out_long]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.horizon_bias)
        nn.init.zeros_(self.phase_logit_delta)
        if self.gate is not None:
            last = self.gate[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def _history_features(self, history_data: torch.Tensor, horizon: int):
        # Use the first traffic feature as target variable channel.
        x = history_data[:, :, :, : self.num_feat]
        target = x[..., 0]  # [B,Tin,N]
        last = target[:, -1, :]  # [B,N]
        if target.shape[1] >= 2:
            trend1 = target[:, -1, :] - target[:, -2, :]
        else:
            trend1 = torch.zeros_like(last)
        if target.shape[1] >= 4:
            trend3 = target[:, -1, :] - target[:, -4, :]
        else:
            trend3 = trend1
        last_h = last.unsqueeze(1).expand(-1, horizon, -1)
        trend_h = trend1.unsqueeze(1).expand(-1, horizon, -1)
        return last_h, trend_h, trend1, trend3

    def forward(self, base_pred: torch.Tensor, history_data: torch.Tensor) -> torch.Tensor:
        """Return bounded residual with same shape as base_pred."""
        if base_pred.dim() != 4 or base_pred.shape[-1] != 1:
            raise ValueError(f"Expected base_pred [B,H,N,1], got {tuple(base_pred.shape)}")
        B, H, N, _ = base_pred.shape
        if H > self.horizon:
            raise ValueError(f"Runtime horizon {H} exceeds configured horizon {self.horizon}")

        last_h, trend_h, trend1, trend3 = self._history_features(history_data, H)
        base = base_pred[..., 0]  # [B,H,N]

        # [B,H,N,3] -> [B*N,3,H]
        feat = torch.stack([base, last_h, trend_h], dim=-1)
        feat = feat.permute(0, 2, 3, 1).contiguous().view(B * N, 3, H)

        z1 = self.branch_k1(feat)
        z3 = self.branch_k3(feat)
        z5 = self.branch_k5(feat)
        z = self.fusion(torch.cat([z1, z3, z5], dim=1))

        raw_short = self.out_short(z).view(B, N, H).permute(0, 2, 1).unsqueeze(-1)
        raw_mid = self.out_mid(z).view(B, N, H).permute(0, 2, 1).unsqueeze(-1)
        raw_long = self.out_long(z).view(B, N, H).permute(0, 2, 1).unsqueeze(-1)
        raw_phase = torch.cat([raw_short, raw_mid, raw_long], dim=-1)  # [B,H,N,3]
        raw_phase = raw_phase + self.horizon_bias[:, :H, :, :]

        phase_logits = self.phase_prior_logits[:, :H, :, :] + self.phase_logit_delta[:, :H, :, :]
        phase_weight = torch.softmax(phase_logits, dim=-1)  # [1,H,1,3]
        phase_scale = torch.sigmoid(self.phase_scale_logit).view(1, 1, 1, 3)

        if self.gate is not None:
            gate_feat = torch.stack([
                base.mean(dim=1),
                last_h[:, 0, :],
                trend1,
                trend3,
            ], dim=-1)  # [B,N,4]
            gate = torch.sigmoid(self.gate(gate_feat)).unsqueeze(1)  # [B,1,N,3]
        else:
            gate = 1.0

        raw = (raw_phase * phase_weight * phase_scale * gate).sum(dim=-1, keepdim=True)
        scale = torch.sigmoid(self.scale_logit) * self.max_delta
        residual = torch.tanh(raw) * scale
        return residual
