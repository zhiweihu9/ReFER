#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ReFER event-response memory model.

Base decomposition:
    Y_base = Y_normal + Delta_event_param

Event-response memory value:
    R_event = Y - Y_normal

Prediction:
    Delta_event_mem   = retrieve(R_event)
    Delta_event_fused = Delta_event_param + lambda * (Delta_event_mem - Delta_event_param)
    Y_hat_pre_mstf    = Y_normal + Delta_event_fused
    Y_hat             = Y_hat_pre_mstf + Delta_MSTF, if MSTF is enabled
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.refer_base import ReFERBase
from src.models.response_retriever import ResponseSupervisedKeyEncoder


def _get(model_args: Dict[str, Any], key: str, default: Any) -> Any:
    return model_args[key] if key in model_args and model_args[key] is not None else default


def _load_npz_array(d, names):
    for name in names:
        if name in d.files:
            return d[name]
    raise KeyError(f"Cannot find any of {names} in memory file. Available: {d.files}")


class ReFEREventMemory(ReFERBase):
    """Event-response memory wrapper over independent ReFERBase."""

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
            model_args=model_args,
            node_num=node_num,
            input_dim=input_dim,
            output_dim=output_dim,
            seq_len=seq_len,
            horizon=horizon,
        )

        self.model_args = dict(model_args)
        self.use_rag = bool(_get(self.model_args, "use_rag", True))
        self.memory_path = _get(self.model_args, "memory_path", None)
        if self.memory_path is None:
            raise ValueError("ReFEREventMemory requires --memory_path")

        self.rag_k = int(_get(self.model_args, "rag_k", 5))
        self.rag_temp = float(_get(self.model_args, "rag_temp", 0.2))
        self.state_forecast_retrieval = bool(_get(self.model_args, "state_forecast_retrieval", False))
        self.response_supervised_retrieval = bool(
            _get(self.model_args, "response_supervised_retrieval", False)
        )
        self.sr_key_weight = float(_get(self.model_args, "sr_key_weight", 0.7))
        self.exclude_self_retrieval = bool(
            _get(self.model_args, "exclude_self_retrieval", False)
        )
        self.memory_self_sim_threshold = float(
            _get(self.model_args, "memory_self_sim_threshold", 0.9999)
        )

        self.event_memory_gate_hidden = int(_get(self.model_args, "memory_gate_hidden", 64))
        self.event_memory_gate_dropout = float(_get(self.model_args, "memory_gate_dropout", 0.1))
        self.event_memory_gate_init = float(_get(self.model_args, "memory_gate_init", 0.05))
        self.event_memory_gate_max = float(_get(self.model_args, "memory_gate_max", 0.30))

        self._load_event_memory(self.memory_path)

        key_dim = int(self.memory_key_mean.shape[-1])
        gate_extra_dim = 5
        self.event_memory_gate = nn.Sequential(
            nn.Linear(key_dim + gate_extra_dim, self.event_memory_gate_hidden),
            nn.GELU(),
            nn.Dropout(self.event_memory_gate_dropout),
            nn.Linear(self.event_memory_gate_hidden, self.event_memory_gate_hidden),
            nn.GELU(),
            nn.Dropout(self.event_memory_gate_dropout),
            nn.Linear(self.event_memory_gate_hidden, 1),
        )
        self._init_gate()

    def _init_gate(self) -> None:
        final = self.event_memory_gate[-1]
        if isinstance(final, nn.Linear):
            nn.init.zeros_(final.weight)
            init_ratio = self.event_memory_gate_init / max(self.event_memory_gate_max, 1e-6)
            init_ratio = min(max(init_ratio, 1e-5), 1.0 - 1e-5)
            final.bias.data.fill_(math.log(init_ratio / (1.0 - init_ratio)))

    def _load_event_memory(self, path: str) -> None:
        d = np.load(path, allow_pickle=True)
        keys = _load_npz_array(d, ["keys", "memory_keys", "key", "memory_key"]).astype(np.float32)
        values = _load_npz_array(d, ["event_values", "event_response", "values", "memory_values", "value", "memory_value"]).astype(np.float32)
        key_mean = _load_npz_array(d, ["key_mean", "memory_key_mean"]).astype(np.float32)
        key_std = _load_npz_array(d, ["key_std", "memory_key_std"]).astype(np.float32)
        key_std = np.maximum(key_std, 1e-6).astype(np.float32)

        raw_retrieval_keys = (keys - key_mean) / (key_std + 1e-6)
        raw_retrieval_keys = np.nan_to_num(
            raw_retrieval_keys, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)
        raw_retrieval_keys = raw_retrieval_keys / np.maximum(
            np.linalg.norm(raw_retrieval_keys, axis=-1, keepdims=True), 1e-6
        )

        self.register_buffer("memory_keys", torch.from_numpy(keys), persistent=False)
        self.register_buffer("memory_values", torch.from_numpy(values), persistent=False)
        self.register_buffer("memory_key_mean", torch.from_numpy(key_mean), persistent=False)
        self.register_buffer("memory_key_std", torch.from_numpy(key_std), persistent=False)
        self.register_buffer("retrieval_keys", torch.from_numpy(raw_retrieval_keys), persistent=False)

        self.rsr_retriever = None
        self.rsr_input_standardized = False
        self.rsr_input_clip = 0.0
        if self.response_supervised_retrieval:
            rsr_flag = (
                bool(d["response_supervised_retrieval"].item())
                if "response_supervised_retrieval" in d.files
                else False
            )
            if not rsr_flag:
                raise RuntimeError(
                    "--response_supervised_retrieval requires a memory produced by "
                    "train_response_retriever.py."
                )
            required = [
                "rsr_input_dim",
                "rsr_hidden_dim",
                "rsr_embed_dim",
                "rsr_memory_keys",
                "rsr_fc1_weight",
                "rsr_fc1_bias",
                "rsr_fc2_weight",
                "rsr_fc2_bias",
            ]
            missing = [name for name in required if name not in d.files]
            if missing:
                raise RuntimeError(f"RSR memory is missing fields: {missing}")
            input_dim = int(d["rsr_input_dim"].item())
            if input_dim != int(keys.shape[1]):
                raise RuntimeError(
                    f"RSR input mismatch: encoder={input_dim}, key={keys.shape[1]}"
                )
            self.rsr_input_standardized = bool(
                d["rsr_input_standardized"].item()
            ) if "rsr_input_standardized" in d.files else False
            self.rsr_input_clip = float(
                d["rsr_input_clip"].item()
            ) if "rsr_input_clip" in d.files else 0.0
            self.rsr_retriever = ResponseSupervisedKeyEncoder(
                input_dim=input_dim,
                hidden_dim=int(d["rsr_hidden_dim"].item()),
                embed_dim=int(d["rsr_embed_dim"].item()),
                dropout=0.0,
            )
            with torch.no_grad():
                self.rsr_retriever.fc1.weight.copy_(
                    torch.from_numpy(d["rsr_fc1_weight"].astype(np.float32))
                )
                self.rsr_retriever.fc1.bias.copy_(
                    torch.from_numpy(d["rsr_fc1_bias"].astype(np.float32))
                )
                self.rsr_retriever.fc2.weight.copy_(
                    torch.from_numpy(d["rsr_fc2_weight"].astype(np.float32))
                )
                self.rsr_retriever.fc2.bias.copy_(
                    torch.from_numpy(d["rsr_fc2_bias"].astype(np.float32))
                )
            self.rsr_retriever.eval()
            for parameter in self.rsr_retriever.parameters():
                parameter.requires_grad = False
            self.register_buffer(
                "rsr_memory_keys",
                torch.from_numpy(d["rsr_memory_keys"].astype(np.float32)),
                persistent=False,
            )
        else:
            self.register_buffer(
                "rsr_memory_keys",
                torch.zeros((0, 0), dtype=torch.float32),
                persistent=False,
            )

    def _match_memory_key_dim(self, key: torch.Tensor) -> torch.Tensor:
        target_dim = int(self.memory_key_mean.shape[-1])
        cur_dim = int(key.shape[-1])
        if cur_dim == target_dim:
            return key
        if cur_dim > target_dim:
            return key[..., :target_dim]
        pad = torch.zeros(key.shape[0], target_dim - cur_dim, device=key.device, dtype=key.dtype)
        return torch.cat([key, pad], dim=-1)

    def _build_event_query_key(
        self,
        history_data: torch.Tensor,
        incident_data: Optional[Dict[str, torch.Tensor]],
        delta_event_param: torch.Tensor,
    ) -> torch.Tensor:
        B = history_data.shape[0]
        N = history_data.shape[2]
        device = history_data.device
        dtype = history_data.dtype
        if incident_data is None:
            incident_data = {}

        parts = []
        inc = incident_data.get("incident", None)
        if inc is None:
            inc = torch.zeros(B, 1, device=device, dtype=dtype)
        else:
            inc = inc.to(device=device, dtype=dtype)
            if inc.dim() == 1:
                inc = inc.view(B, -1)
            elif inc.dim() > 2:
                inc = inc.view(B, -1)
            else:
                inc = inc.view(B, -1)
            inc = torch.nan_to_num(inc, nan=0.0, posinf=0.0, neginf=0.0)
        parts.append(inc)

        distances = incident_data.get("distances", None)
        if distances is not None:
            d = distances.to(device=device, dtype=dtype)
            if d.dim() == 2:
                d = d.unsqueeze(-1)
            elif d.dim() == 3:
                if d.shape[1] != N and d.shape[2] == N:
                    d = d.transpose(1, 2).contiguous()
            else:
                d = d.view(B, N, -1)
            d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            parts.extend([
                d.mean(dim=(1, 2), keepdim=False).view(B, 1),
                d.std(dim=(1, 2), unbiased=False).view(B, 1),
                d.abs().amax(dim=(1, 2), keepdim=False).view(B, 1),
                (d.abs().sum(dim=-1) > 1e-8).float().mean(dim=1, keepdim=True),
            ])

        durations = incident_data.get("durations", None)
        if durations is not None:
            dd = durations.to(device=device, dtype=dtype).view(B, -1)
            dd = torch.nan_to_num(dd, nan=0.0, posinf=0.0, neginf=0.0)
            parts.extend([
                dd.mean(dim=1, keepdim=True),
                dd.std(dim=1, unbiased=False, keepdim=True),
                dd.amax(dim=1, keepdim=True),
            ])

        if self.state_forecast_retrieval:
            speed = history_data[..., 0]
            last = speed[:, -1, :]
            mean = speed.mean(dim=(1, 2), keepdim=True).view(B, 1)
            std = speed.std(dim=(1, 2), unbiased=False, keepdim=True).view(B, 1)
            last_mean = last.mean(dim=1, keepdim=True)
            last_std = last.std(dim=1, unbiased=False, keepdim=True)
            if speed.shape[1] >= 2:
                trend = speed[:, -1, :] - speed[:, -2, :]
            else:
                trend = torch.zeros_like(last)
            trend_mean = trend.mean(dim=1, keepdim=True)
            trend_std = trend.std(dim=1, unbiased=False, keepdim=True)

            e = delta_event_param[..., 0]
            e_mean_h = e.mean(dim=2)
            e_std_h = e.std(dim=2, unbiased=False)
            e_global = torch.cat([
                e.mean(dim=(1, 2), keepdim=True).view(B, 1),
                e.std(dim=(1, 2), unbiased=False, keepdim=True).view(B, 1),
                e[:, 0, :].mean(dim=1, keepdim=True),
                e[:, -1, :].mean(dim=1, keepdim=True),
            ], dim=-1)
            sf = torch.cat([
                mean,
                std,
                last_mean,
                last_std,
                trend_mean,
                trend_std,
                e_mean_h,
                e_std_h,
                e_global,
            ], dim=-1)
            parts.append(sf * float(self.sr_key_weight))

        key = torch.cat(parts, dim=-1)
        key = torch.nan_to_num(key, nan=0.0, posinf=0.0, neginf=0.0)
        return self._match_memory_key_dim(key)

    def _retrieve_event_response(
        self,
        history_data: torch.Tensor,
        incident_data: Optional[Dict[str, torch.Tensor]],
        delta_event_param: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        query_key = self._build_event_query_key(history_data, incident_data, delta_event_param)
        key_mean = self.memory_key_mean.to(query_key.device)
        key_std = self.memory_key_std.to(query_key.device)
        query_z = (query_key - key_mean) / (key_std + 1e-6)
        query_z = torch.nan_to_num(query_z, nan=0.0, posinf=0.0, neginf=0.0)

        if self.response_supervised_retrieval:
            if self.rsr_retriever is None:
                raise RuntimeError("RSR is enabled but no query encoder was loaded.")
            encoder_input = query_z if self.rsr_input_standardized else query_key.float()
            if self.rsr_input_clip > 0:
                encoder_input = torch.clamp(
                    encoder_input,
                    min=-float(self.rsr_input_clip),
                    max=float(self.rsr_input_clip),
                )
            query_for_retrieval = self.rsr_retriever(encoder_input)
            memory_for_retrieval = self.rsr_memory_keys.to(query_key.device)
        else:
            query_for_retrieval = F.normalize(query_z, dim=-1)
            memory_for_retrieval = self.retrieval_keys.to(query_key.device)

        sim = torch.matmul(query_for_retrieval, memory_for_retrieval.t())
        if self.training and self.exclude_self_retrieval:
            sim = sim.masked_fill(
                sim > float(self.memory_self_sim_threshold),
                -1e9,
            )
        k = min(int(self.rag_k), sim.shape[1])
        if k <= 0:
            raise RuntimeError("The event-response memory is empty.")
        top_sim, top_idx = torch.topk(sim, k=k, dim=1)
        weights = torch.softmax(top_sim / max(float(self.rag_temp), 1e-6), dim=1)
        retrieved_values = self.memory_values.to(query_key.device)[top_idx]
        delta_event_mem = torch.sum(weights.view(weights.shape[0], k, 1, 1, 1) * retrieved_values, dim=1)

        sim_gap = top_sim[:, :1] - top_sim[:, -1:]
        mem_std = retrieved_values.std(dim=1, unbiased=False).abs().mean(dim=(1, 2, 3), keepdim=True).view(query_key.shape[0], 1)
        event_mag = delta_event_param.abs().mean(dim=(1, 2, 3), keepdim=True).view(query_key.shape[0], 1)
        mem_mag = delta_event_mem.abs().mean(dim=(1, 2, 3), keepdim=True).view(query_key.shape[0], 1)
        top1 = top_sim[:, :1]
        gate_extra = torch.cat([top1, sim_gap, mem_std, event_mag, mem_mag], dim=-1)
        gate_in = torch.cat([query_key, gate_extra], dim=-1)
        raw_gate = self.event_memory_gate(gate_in)
        gate = torch.sigmoid(raw_gate) * float(self.event_memory_gate_max)
        gate = gate.view(query_key.shape[0], 1, 1, 1)
        return {
            "query_key": query_key,
            "query_retrieval_embedding": query_for_retrieval,
            "top_idx": top_idx,
            "top_sim": top_sim,
            "retrieval_weights": weights,
            "delta_event_mem": delta_event_mem,
            "event_memory_gate": gate,
        }

    def forward(
        self,
        history_data: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        incident_data: Optional[Dict[str, torch.Tensor]] = None,
        sensor_data: Optional[Dict[str, torch.Tensor]] = None,
        return_dict: bool = True,
        **kwargs,
    ):
        base_out = super().forward(
            history_data=history_data,
            label=label,
            incident_data=incident_data,
            sensor_data=sensor_data,
            return_dict=True,
        )
        normal = base_out["normal"]
        delta_event_param = base_out["delta"]
        ret = self._retrieve_event_response(history_data, incident_data, delta_event_param)
        delta_event_mem = ret["delta_event_mem"]
        gate = ret["event_memory_gate"]
        delta_event_fused = delta_event_param + gate * (delta_event_mem - delta_event_param)
        pre_mstf = normal + delta_event_fused
        if self.mstf is not None:
            delta_mstf = self.mstf(pre_mstf, history_data)
            prediction = pre_mstf + delta_mstf
        else:
            delta_mstf = torch.zeros_like(pre_mstf)
            prediction = pre_mstf

        out = dict(base_out)
        out.update(ret)
        out.update({
            "prediction": prediction,
            "normal": normal,
            "delta": delta_event_fused,
            "delta_event_param": delta_event_param,
            "delta_event_mem": delta_event_mem,
            "delta_event_fused": delta_event_fused,
            "delta_mstf": delta_mstf,
            "base_pred": normal + delta_event_param,
            "event_memory_pred": pre_mstf,
            "ref_pred": prediction,
        })
        if return_dict:
            return out
        return prediction

    def freeze_base_parameters_for_residual_correction(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        for p in self.event_memory_gate.parameters():
            p.requires_grad = True

    # Preserve the historical training behavior: freezing parameters does not
    # change module train/eval mode. The training engine calls model.train().

    def freeze_base_parameters_for_mstf(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        if self.mstf is not None:
            for p in self.mstf.parameters():
                p.requires_grad = True
        for p in self.event_memory_gate.parameters():
            p.requires_grad = True
