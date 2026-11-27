#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ReFERBase-v: Persistence-anchored Event-Residual Base.

This module implements the state-anchored parametric forecaster used by ReFER.

Core decomposition:

    Y_base = Y_anchor + Delta_normal + Delta_event

where:
    Y_anchor      = last observed target value repeated over future horizons
    Delta_normal  = normal traffic evolution residual
    Delta_event   = incident/event-induced residual

Normal reference (the "normal" output, Y_ref in the paper):

    Y_normal = Y_anchor + Delta_normal

Optional MSTF refinement of the parametric forecast:

    Y_param = Y_base + Delta_MSTF
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.base.model import BaseModel
from src.models.refer_mstf import MultiScaleForecastTrajectoryRefinement


def _get(model_args: Dict[str, Any], key: str, default: Any) -> Any:
    return model_args[key] if key in model_args and model_args[key] is not None else default


def _safe_float_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)

def _pad_or_truncate_last_dim(x: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Pad or truncate the last dimension to target_dim."""
    cur = x.shape[-1]
    if cur == target_dim:
        return x
    if cur > target_dim:
        return x[..., :target_dim]
    pad_shape = list(x.shape)
    pad_shape[-1] = target_dim - cur
    pad = torch.zeros(*pad_shape, device=x.device, dtype=x.dtype)
    return torch.cat([x, pad], dim=-1)


class PadTruncateLinear(nn.Module):
    """
    Linear layer with fixed parameter shape, while accepting variable last-dim input.

    This avoids nn.LazyLinear, so model parameters are initialized before
    BaseEngine calls model.param_num().
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = int(in_dim)
        self.linear = nn.Linear(self.in_dim, int(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _pad_or_truncate_last_dim(x, self.in_dim)
        return self.linear(x)



class FixedGraphDiffusion(nn.Module):
    """
    Fixed graph diffusion over road-network supports.

    Input:
        x: [B, T, N, C_in]

    Output:
        y: [B, T, N, C_out]
    """

    def __init__(
        self,
        supports: Optional[List[torch.Tensor]],
        in_dim: int,
        out_dim: int,
        steps: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.steps = int(max(0, steps))
        self.support_names: List[str] = []

        supports = supports or []
        for i, adj in enumerate(supports):
            if adj is None:
                continue
            name = f"support_{i}"
            self.register_buffer(name, _safe_float_tensor(adj))
            self.support_names.append(name)

        total_terms = 1 + len(self.support_names) * self.steps
        self.proj = nn.Linear(in_dim * total_terms, out_dim)
        self.dropout = nn.Dropout(dropout)

    def _supports(self) -> List[torch.Tensor]:
        return [getattr(self, name) for name in self.support_names]

    @staticmethod
    def _diffuse_once(x: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        # support: [N,N], x: [B,T,N,C]
        # output node n aggregates from source m using support[n,m].
        return torch.einsum("nm,btmc->btnc", support, x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        for support in self._supports():
            h = x
            for _ in range(self.steps):
                h = self._diffuse_once(h, support)
                feats.append(h)
        out = torch.cat(feats, dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out


class TemporalGraphBlock(nn.Module):
    """
    One residual block:
        fixed graph diffusion -> gated temporal convolution -> residual + norm
    """

    def __init__(
        self,
        hidden_dim: int,
        supports: Optional[List[torch.Tensor]],
        graph_steps: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.graph = FixedGraphDiffusion(
            supports=supports,
            in_dim=hidden_dim,
            out_dim=hidden_dim,
            steps=graph_steps,
            dropout=dropout,
        )

        kernel_size = int(kernel_size)
        if kernel_size < 1:
            kernel_size = 3
        if kernel_size % 2 == 0:
            kernel_size += 1
        pad = (kernel_size - 1) // 2

        self.filter_conv = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=(1, kernel_size),
            padding=(0, pad),
        )
        self.gate_conv = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=(1, kernel_size),
            padding=(0, pad),
        )

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,N,C]
        h = self.graph(x)

        # Conv2d expects [B,C,N,T]
        hc = h.permute(0, 3, 2, 1).contiguous()
        z = torch.tanh(self.filter_conv(hc)) * torch.sigmoid(self.gate_conv(hc))
        z = z.permute(0, 3, 2, 1).contiguous()

        out = x + self.dropout(z)
        out = self.norm(out)
        return out


class NormalTrafficEncoder(nn.Module):
    """
    Encode historical traffic with fixed graph diffusion and temporal convolution.
    """

    def __init__(
        self,
        node_num: int,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        supports: Optional[List[torch.Tensor]],
        graph_steps: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.1,
        use_node_embedding: bool = True,
    ):
        super().__init__()
        self.node_num = int(node_num)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_node_embedding = bool(use_node_embedding)

        self.input_proj = nn.Linear(self.input_dim, self.hidden_dim)

        if self.use_node_embedding:
            self.node_emb = nn.Parameter(torch.zeros(self.node_num, self.hidden_dim))
            nn.init.xavier_uniform_(self.node_emb)
        else:
            self.node_emb = None

        self.blocks = nn.ModuleList([
            TemporalGraphBlock(
                hidden_dim=self.hidden_dim,
                supports=supports,
                graph_steps=graph_steps,
                kernel_size=kernel_size,
                dropout=dropout,
            )
            for _ in range(int(num_layers))
        ])

        self.out_norm = nn.LayerNorm(self.hidden_dim)

    def forward(self, history_data: torch.Tensor) -> torch.Tensor:
        # history_data: [B,T,N,F]
        x = _safe_float_tensor(history_data)
        if x.shape[-1] < self.input_dim:
            pad = torch.zeros(
                *x.shape[:-1],
                self.input_dim - x.shape[-1],
                device=x.device,
                dtype=x.dtype,
            )
            x = torch.cat([x, pad], dim=-1)
        elif x.shape[-1] > self.input_dim:
            x = x[..., : self.input_dim]

        h = self.input_proj(x)

        if self.node_emb is not None:
            h = h + self.node_emb.view(1, 1, self.node_num, self.hidden_dim)

        for block in self.blocks:
            h = block(h)

        h = self.out_norm(h)
        return h  # [B,T,N,D]


class PersistenceAnchoredNormalDecoder(nn.Module):
    """
    Predict normal traffic residual around persistence anchor.

        Y_normal = Y_anchor + Delta_normal

    The final projection is zero-initialized, so the initial model behaves like
    persistence forecasting.
    """

    def __init__(
        self,
        hidden_dim: int,
        horizon: int,
        dropout: float = 0.1,
        max_delta: float = 3.0,
        init_scale: float = 0.05,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.horizon = int(horizon)
        self.max_delta = float(max_delta)

        self.horizon_emb = nn.Embedding(self.horizon, self.hidden_dim)
        self.stat_proj = nn.Linear(5, self.hidden_dim)

        self.net = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, 1),
        )

        init_scale = min(max(float(init_scale), 1e-4), 0.99)
        self.scale_logit = nn.Parameter(
            torch.tensor(math.log(init_scale / (1.0 - init_scale)), dtype=torch.float32)
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        last = self.net[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    @staticmethod
    def history_stats(history_data: torch.Tensor, num_feat: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return:
            anchor: [B,H,N,1] handled outside
            stats:  [B,N,5]
        """
        x = history_data[..., 0]  # [B,T,N]
        last = x[:, -1, :]  # [B,N]

        if x.shape[1] >= 2:
            trend1 = x[:, -1, :] - x[:, -2, :]
        else:
            trend1 = torch.zeros_like(last)

        if x.shape[1] >= 4:
            trend3 = x[:, -1, :] - x[:, -4, :]
        else:
            trend3 = trend1

        mean = x.mean(dim=1)
        std = x.std(dim=1, unbiased=False)

        stats = torch.stack([last, trend1, trend3, mean, std], dim=-1)
        stats = torch.nan_to_num(stats.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return last, stats

    def forward(
        self,
        seq_hidden: torch.Tensor,
        history_data: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        seq_hidden: [B,T,N,D]
        history_data: [B,T,N,F]

        Return:
            y_normal:      [B,H,N,1]
            delta_normal:  [B,H,N,1]
            horizon_hidden:[B,H,N,D]
        """
        B, _, N, D = seq_hidden.shape
        device = seq_hidden.device
        dtype = seq_hidden.dtype

        last_hidden = seq_hidden[:, -1, :, :]  # [B,N,D]
        last_value, stats = self.history_stats(history_data)
        stat_h = self.stat_proj(stats.to(device=device, dtype=dtype))  # [B,N,D]

        horizon_ids = torch.arange(self.horizon, device=device)
        horizon_h = self.horizon_emb(horizon_ids).view(1, self.horizon, 1, D)

        base_h = last_hidden.unsqueeze(1).expand(-1, self.horizon, -1, -1)
        stat_h = stat_h.unsqueeze(1).expand(-1, self.horizon, -1, -1)
        horizon_h = horizon_h.expand(B, -1, N, -1)

        horizon_hidden = base_h + stat_h + horizon_h

        feat = torch.cat([base_h, stat_h, horizon_h], dim=-1)
        raw = self.net(feat)
        scale = torch.sigmoid(self.scale_logit) * self.max_delta
        delta_normal = torch.tanh(raw) * scale

        anchor = last_value.to(device=device, dtype=dtype).view(B, 1, N, 1).expand(-1, self.horizon, -1, -1)
        y_normal = anchor + delta_normal
        return y_normal, delta_normal, horizon_hidden


class EventResidualBranch(nn.Module):
    """
    Independent event residual branch.

    It factorizes event response into:
        traffic susceptibility S(tau,n)
        spatial exposure A(n)
        temporal response K(tau)

    Delta_event = bounded_decoder([S, A, K, S*A*K])
    """

    def __init__(
        self,
        hidden_dim: int,
        event_dim: int,
        horizon: int,
        dropout: float = 0.1,
        max_delta: float = 3.0,
        init_scale: float = 0.05,
        use_exposure_mask: bool = True,
        incident_input_dim: int = 128,
        exposure_input_dim: int = 256,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.event_dim = int(event_dim)
        self.horizon = int(horizon)
        self.max_delta = float(max_delta)
        self.use_exposure_mask = bool(use_exposure_mask)
        self.incident_input_dim = int(incident_input_dim)
        self.exposure_input_dim = int(exposure_input_dim)

        # LazyLinear allows the incident feature dimension to be inferred at
        # the first forward pass.
        self.incident_encoder = nn.Sequential(
            PadTruncateLinear(self.incident_input_dim, self.event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.event_dim, self.event_dim),
            nn.GELU(),
        )

        # Distance/exposure feature dimension may vary by dataset.
        self.exposure_encoder = nn.Sequential(
            PadTruncateLinear(self.exposure_input_dim, self.event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.event_dim, self.event_dim),
            nn.GELU(),
        )

        self.susceptibility = nn.Sequential(
            nn.Linear(self.hidden_dim + 5, self.event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.event_dim, self.event_dim),
            nn.GELU(),
        )

        self.temporal = nn.Sequential(
            nn.Linear(self.event_dim + self.event_dim, self.event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.event_dim, self.event_dim),
            nn.GELU(),
        )
        self.horizon_emb = nn.Embedding(self.horizon, self.event_dim)

        self.decoder = nn.Sequential(
            nn.Linear(self.event_dim * 4, self.event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.event_dim, self.event_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.event_dim, 1),
        )

        init_scale = min(max(float(init_scale), 1e-4), 0.99)
        self.scale_logit = nn.Parameter(
            torch.tensor(math.log(init_scale / (1.0 - init_scale)), dtype=torch.float32)
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        last = self.decoder[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    @staticmethod
    def _prepare_distances(
        distances: Optional[torch.Tensor],
        B: int,
        N: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if distances is None:
            return torch.zeros(B, N, 1, device=device, dtype=dtype)

        d = _safe_float_tensor(distances).to(device=device, dtype=dtype)

        # Expected common shapes:
        #   [B,N]
        #   [B,N,D]
        #   [B,D,N]
        if d.dim() == 2:
            if d.shape[0] == B and d.shape[1] == N:
                d = d.unsqueeze(-1)
            elif d.shape[0] == N and d.shape[1] != N:
                d = d.t().unsqueeze(0).expand(B, -1, -1)
            else:
                d = d.reshape(B, N, -1)
        elif d.dim() == 3:
            if d.shape[0] != B:
                d = d.reshape(B, N, -1)
            elif d.shape[1] == N:
                pass
            elif d.shape[2] == N:
                d = d.transpose(1, 2).contiguous()
            else:
                d = d.reshape(B, N, -1)
        else:
            d = d.reshape(B, N, -1)

        if d.shape[1] != N:
            d = d.reshape(B, N, -1)

        return torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _distance_mask(d: torch.Tensor) -> torch.Tensor:
        # [B,N,D] -> [B,N,1]
        mag = d.abs().sum(dim=-1, keepdim=True)
        mask = (mag > 1e-8).float()
        return mask

    @staticmethod
    def _history_stats(history_data: torch.Tensor) -> torch.Tensor:
        x = history_data[..., 0]  # [B,T,N]
        last = x[:, -1, :]
        if x.shape[1] >= 2:
            trend1 = x[:, -1, :] - x[:, -2, :]
        else:
            trend1 = torch.zeros_like(last)
        if x.shape[1] >= 4:
            trend3 = x[:, -1, :] - x[:, -4, :]
        else:
            trend3 = trend1
        mean = x.mean(dim=1)
        std = x.std(dim=1, unbiased=False)
        stats = torch.stack([last, trend1, trend3, mean, std], dim=-1)
        return torch.nan_to_num(stats.float(), nan=0.0, posinf=0.0, neginf=0.0)

    def forward(
        self,
        horizon_hidden: torch.Tensor,
        history_data: torch.Tensor,
        incident_data: Optional[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """
        horizon_hidden: [B,H,N,D]
        history_data:   [B,T,N,F]
        incident_data:  dict with incident and distances

        Return:
            delta_event: [B,H,N,1]
        """
        B, H, N, D = horizon_hidden.shape
        device = horizon_hidden.device
        dtype = horizon_hidden.dtype

        if incident_data is None:
            return torch.zeros(B, H, N, 1, device=device, dtype=dtype)

        incident = incident_data.get("incident", None)
        if incident is None:
            return torch.zeros(B, H, N, 1, device=device, dtype=dtype)

        inc = _safe_float_tensor(incident).to(device=device, dtype=dtype)
        if inc.dim() > 2:
            inc = inc.view(B, -1)
        elif inc.dim() == 1:
            inc = inc.view(B, -1)

        inc_emb = self.incident_encoder(inc)  # [B,E]

        distances = incident_data.get("distances", None)
        d = self._prepare_distances(distances, B, N, device, dtype)  # [B,N,Dd]
        d_mask = self._distance_mask(d)

        inc_node = inc_emb.unsqueeze(1).expand(-1, N, -1)
        exp_in = torch.cat([d, inc_node], dim=-1)
        A = self.exposure_encoder(exp_in)  # [B,N,E]

        stats = self._history_stats(history_data).to(device=device, dtype=dtype)  # [B,N,5]
        stats_h = stats.unsqueeze(1).expand(-1, H, -1, -1)
        S_in = torch.cat([horizon_hidden, stats_h], dim=-1)
        S = self.susceptibility(S_in)  # [B,H,N,E]

        horizon_ids = torch.arange(H, device=device)
        h_emb = self.horizon_emb(horizon_ids).view(1, H, -1).expand(B, -1, -1)
        inc_h = inc_emb.unsqueeze(1).expand(-1, H, -1)
        K = self.temporal(torch.cat([inc_h, h_emb], dim=-1))  # [B,H,E]

        A_b = A.unsqueeze(1).expand(-1, H, -1, -1)
        K_b = K.unsqueeze(2).expand(-1, -1, N, -1)
        U = S * A_b * K_b

        dec_in = torch.cat([S, A_b, K_b, U], dim=-1)
        raw = self.decoder(dec_in)

        scale = torch.sigmoid(self.scale_logit) * self.max_delta
        delta = torch.tanh(raw) * scale

        if self.use_exposure_mask:
            delta = delta * d_mask.unsqueeze(1)

        return delta


class ReFERBase(BaseModel):
    """
    ReFER base.

    Forward output is a dictionary:
        prediction: final prediction used by engine
        normal:     Y_anchor + Delta_normal
        delta:      Delta_event
        base_pred:  Y_anchor + Delta_normal + Delta_event
        ref_pred:   base_pred + Delta_MSTF if enabled else base_pred
    """

    def __init__(
        self,
        model_args: Dict[str, Any],
        node_num: int,
        input_dim: int,
        output_dim: int,
        seq_len: int = 12,
        horizon: int = 12,
    ):
        super().__init__(
            node_num=node_num,
            input_dim=input_dim,
            output_dim=output_dim,
            seq_len=seq_len,
            horizon=horizon,
        )

        self.model_args = dict(model_args)
        self.node_num = int(node_num)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.seq_len = int(seq_len)
        self.horizon = int(horizon)

        self.num_feat = int(_get(self.model_args, "num_feat", 1))
        self.hidden_dim = int(_get(self.model_args, "base_hidden", 64))
        self.num_layers = int(_get(self.model_args, "base_layers", 4))
        self.graph_steps = int(_get(self.model_args, "graph_steps", 2))
        self.kernel_size = int(_get(self.model_args, "temporal_kernel", 3))
        self.dropout = float(_get(self.model_args, "dropout", 0.1))

        self.normal_max_delta = float(_get(self.model_args, "normal_max_delta", 3.0))
        self.normal_init_scale = float(_get(self.model_args, "normal_init_scale", 0.05))

        self.event_dim = int(_get(self.model_args, "event_dim", 64))
        self.event_max_delta = float(_get(self.model_args, "event_max_delta", 3.0))
        self.event_init_scale = float(_get(self.model_args, "event_init_scale", 0.05))
        self.event_use_exposure_mask = bool(_get(self.model_args, "event_use_exposure_mask", True))
        self.incident_input_dim = int(_get(self.model_args, "incident_input_dim", 128))
        self.exposure_input_dim = int(_get(self.model_args, "exposure_input_dim", 256))

        supports = self.model_args.get("adjs", None)
        if supports is None:
            supports = []
        if not isinstance(supports, (list, tuple)):
            supports = [supports]

        self.encoder = NormalTrafficEncoder(
            node_num=self.node_num,
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            supports=list(supports),
            graph_steps=self.graph_steps,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
            use_node_embedding=True,
        )

        self.normal_decoder = PersistenceAnchoredNormalDecoder(
            hidden_dim=self.hidden_dim,
            horizon=self.horizon,
            dropout=self.dropout,
            max_delta=self.normal_max_delta,
            init_scale=self.normal_init_scale,
        )

        self.event_branch = EventResidualBranch(
            hidden_dim=self.hidden_dim,
            event_dim=self.event_dim,
            horizon=self.horizon,
            dropout=self.dropout,
            max_delta=self.event_max_delta,
            init_scale=self.event_init_scale,
            use_exposure_mask=self.event_use_exposure_mask,
            incident_input_dim=self.incident_input_dim,
            exposure_input_dim=self.exposure_input_dim,
        )

        self.use_mstf = bool(_get(self.model_args, "use_mstf", False))

        if self.use_mstf:
            self.mstf = MultiScaleForecastTrajectoryRefinement(
                num_feat=self.num_feat,
                horizon=self.horizon,
                hidden_dim=int(_get(self.model_args, "mstf_hidden", 64)),
                dropout=float(_get(self.model_args, "mstf_dropout", 0.1)),
                max_delta=float(_get(self.model_args, "mstf_max_delta", 0.2)),
                init_scale=float(_get(self.model_args, "mstf_init_scale", 0.01)),
                use_gate=bool(_get(self.model_args, "mstf_use_gate", True)),
            )
        else:
            self.mstf = None

    def _encode_and_predict_base(
        self,
        history_data: torch.Tensor,
        incident_data: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        seq_hidden = self.encoder(history_data)
        y_normal, delta_normal, horizon_hidden = self.normal_decoder(seq_hidden, history_data)

        delta_event = self.event_branch(horizon_hidden, history_data, incident_data)

        y_base = y_normal + delta_event

        if self.mstf is not None:
            delta_mstf = self.mstf(y_base, history_data)
            y_ref = y_base + delta_mstf
        else:
            delta_mstf = torch.zeros_like(y_base)
            y_ref = y_base

        return {
            "prediction": y_ref,
            "normal": y_normal,
            "delta": delta_event,
            "delta_normal": delta_normal,
            "delta_mstf": delta_mstf,
            "base_pred": y_base,
            "ref_pred": y_ref,
            "forecast_hidden": horizon_hidden,
            "seq_hidden": seq_hidden,
        }

    def forward(
        self,
        history_data: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        incident_data: Optional[Dict[str, torch.Tensor]] = None,
        sensor_data: Optional[Dict[str, torch.Tensor]] = None,
        return_dict: bool = True,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        out = self._encode_and_predict_base(
            history_data=history_data,
            incident_data=incident_data,
        )
        if return_dict:
            return out
        return out["prediction"]

    def freeze_base_parameters_for_mstf(self) -> None:
        if self.mstf is None:
            raise RuntimeError("MSTF is not enabled, but freeze_base_parameters_for_mstf() was called.")

        for p in self.parameters():
            p.requires_grad = False
        for p in self.mstf.parameters():
            p.requires_grad = True

    def freeze_base_parameters_for_residual_correction(self) -> None:
        # For memory wrapper compatibility. In base-only model this freezes all
        # base parameters. The memory wrapper can re-enable its own correction
        # modules after calling this method.
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_all_parameters(self) -> None:
        for p in self.parameters():
            p.requires_grad = True
