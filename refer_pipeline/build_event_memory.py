#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the ReFER event-response memory.

Value definition, using the paper's notation:
    Y_ref   = Y_anchor + Delta_hist
    R_event = Y - Y_ref

The model exposes Y_ref as the "normal" output. The memory uses only training
samples and stores their event responses after removing state persistence and
normal traffic evolution.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(3)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from src.models.refer_base import ReFERBase
from src.utils.dataloader import load_dataset, load_adj_from_numpy, get_dataset_info
from src.utils.graph_algo import normalize_adj_mx
from src.utils.logging import get_logger


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dataset_info(dataset: str) -> Tuple[str, str, int]:
    info = get_dataset_info(dataset)
    if isinstance(info, dict):
        data_path = info.get("data_path")
        adj_path = info.get("adj_path")
        node_num = info.get("num_nodes", info.get("node_num"))
        if adj_path is None and data_path is not None:
            adj_path = os.path.join(data_path, "adj_matrix.npy")
        if data_path is None or adj_path is None or node_num is None:
            raise ValueError(f"Bad dataset info dict for {dataset}: {info}")
        return str(data_path), str(adj_path), int(node_num)
    if isinstance(info, (list, tuple)) and len(info) >= 3:
        return str(info[0]), str(info[1]), int(info[2])
    raise ValueError(f"Unsupported get_dataset_info output for {dataset}: {info}")


def resolve_ckpt_file(path: str, seed: int) -> str:
    if path.endswith(".pt"):
        return path
    return os.path.join(path, f"final_model_s{seed}.pt")


def to_tensor(x: Any, device: torch.device, dtype: torch.dtype = torch.float32) -> Optional[torch.Tensor]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def tensor_to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().float().numpy()


def iter_loader(loader: Any) -> Iterable[Any]:
    if hasattr(loader, "get_iterator"):
        yield from loader.get_iterator()
    else:
        yield from loader


def dict_get_any(d: Dict[str, Any], names: List[str]) -> Any:
    for name in names:
        if name in d:
            return d[name]
    return None


def incident_features_to_tensor(obj: Any, batch_size: int, device: torch.device) -> torch.Tensor:
    if obj is None:
        return torch.zeros(batch_size, 1, device=device)
    if isinstance(obj, torch.Tensor):
        x = obj.to(device=device, dtype=torch.float32)
        if x.dim() == 1:
            x = x.view(batch_size, -1)
        elif x.dim() > 2:
            x = x.view(batch_size, -1)
        return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if isinstance(obj, np.ndarray):
        x = torch.as_tensor(obj, device=device, dtype=torch.float32)
        if x.dim() == 1:
            x = x.view(batch_size, -1)
        elif x.dim() > 2:
            x = x.view(batch_size, -1)
        return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if isinstance(obj, dict):
        vals = []
        for k in sorted(obj.keys()):
            v = obj[k]
            if isinstance(v, torch.Tensor):
                t = v.to(device=device, dtype=torch.float32)
            else:
                t = torch.as_tensor(v, device=device, dtype=torch.float32)
            if t.dim() == 0:
                t = t.view(1).expand(batch_size)
            if t.dim() == 1:
                t = t.view(batch_size, 1)
            else:
                t = t.view(batch_size, -1)
            vals.append(t)
        if len(vals) == 0:
            return torch.zeros(batch_size, 1, device=device)
        return torch.nan_to_num(torch.cat(vals, dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
    try:
        x = torch.as_tensor(obj, device=device, dtype=torch.float32)
        if x.dim() == 0:
            x = x.view(1, 1).expand(batch_size, 1)
        elif x.dim() == 1:
            x = x.view(batch_size, -1)
        else:
            x = x.view(batch_size, -1)
        return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return torch.zeros(batch_size, 1, device=device)


def parse_batch(batch: Any, device: torch.device):
    sensor_data = None
    if isinstance(batch, dict):
        x = dict_get_any(batch, ["x", "X", "x_data", "history_data"])
        y = dict_get_any(batch, ["y", "Y", "y_data", "label", "labels"])
        incident_obj = dict_get_any(batch, ["incident", "incident_features", "incident_data"])
        distances = dict_get_any(batch, ["distances", "incident_distances", "distance"])
        durations = dict_get_any(batch, ["durations", "duration"])
        position = dict_get_any(batch, ["incident_position", "position"])
        sensor_data = dict_get_any(batch, ["sensor_data", "sensor"])
    elif isinstance(batch, (list, tuple)):
        if len(batch) < 2:
            raise ValueError(f"Unsupported batch tuple length: {len(batch)}")
        x = batch[0]
        y = batch[1]
        incident_obj = batch[2] if len(batch) > 2 else None
        position = batch[3] if len(batch) > 3 else None
        distances = batch[4] if len(batch) > 4 else None
        durations = batch[5] if len(batch) > 5 else None
        sensor_data = batch[6] if len(batch) > 6 else None
    else:
        raise TypeError(f"Unsupported batch type: {type(batch)}")

    x = to_tensor(x, device=device)
    y = to_tensor(y, device=device)
    if x is None or y is None:
        raise ValueError("Cannot find x/y in batch.")
    if y.shape[-1] > 1:
        y = y[..., :1]

    B = x.shape[0]
    incident_vec = incident_features_to_tensor(incident_obj, B, device)
    incident_data: Dict[str, torch.Tensor] = {"incident": incident_vec}

    distances_t = to_tensor(distances, device=device) if distances is not None else None
    durations_t = to_tensor(durations, device=device) if durations is not None else None
    position_t = to_tensor(position, device=device) if position is not None else None
    if distances_t is not None:
        incident_data["distances"] = distances_t
    if durations_t is not None:
        incident_data["durations"] = durations_t
    if position_t is not None:
        incident_data["position"] = position_t
    return x, y, incident_data, sensor_data


def smooth_response(response: torch.Tensor, kernel: int = 3, alpha: float = 0.5) -> torch.Tensor:
    if kernel <= 1 or alpha <= 0:
        return response
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    B, H, N, C = response.shape
    r = response.permute(0, 2, 3, 1).contiguous().view(B * N * C, 1, H)
    r_pad = F.pad(r, (pad, pad), mode="replicate")
    weight = torch.ones(1, 1, kernel, device=response.device, dtype=response.dtype) / float(kernel)
    avg = F.conv1d(r_pad, weight).view(B, N, C, H).permute(0, 3, 1, 2).contiguous()
    return (1.0 - alpha) * response + alpha * avg


def compute_event_key(
    x: torch.Tensor,
    delta_event_param: torch.Tensor,
    incident_data: Dict[str, torch.Tensor],
    use_state_forecast: bool = True,
    sr_key_weight: float = 0.7,
) -> torch.Tensor:
    B = x.shape[0]
    parts = []

    inc = incident_data.get("incident", torch.zeros(B, 1, device=x.device))
    parts.append(inc.view(B, -1))

    distances = incident_data.get("distances", None)
    if distances is not None:
        d = distances.float()
        if d.dim() == 2:
            d = d.unsqueeze(-1)
        elif d.dim() == 3:
            if d.shape[1] != x.shape[2] and d.shape[2] == x.shape[2]:
                d = d.transpose(1, 2).contiguous()
        else:
            d = d.view(B, x.shape[2], -1)
        d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
        parts.extend([
            d.mean(dim=(1, 2), keepdim=False).view(B, 1),
            d.std(dim=(1, 2), unbiased=False).view(B, 1),
            d.abs().amax(dim=(1, 2), keepdim=False).view(B, 1),
            (d.abs().sum(dim=-1) > 1e-8).float().mean(dim=1, keepdim=True),
        ])

    durations = incident_data.get("durations", None)
    if durations is not None:
        dd = durations.float().view(B, -1)
        dd = torch.nan_to_num(dd, nan=0.0, posinf=0.0, neginf=0.0)
        parts.extend([
            dd.mean(dim=1, keepdim=True),
            dd.std(dim=1, unbiased=False, keepdim=True),
            dd.amax(dim=1, keepdim=True),
        ])

    if use_state_forecast:
        speed = x[..., 0]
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
        parts.append(sf * float(sr_key_weight))

    key = torch.cat(parts, dim=-1)
    return torch.nan_to_num(key, nan=0.0, posinf=0.0, neginf=0.0)


def compute_event_response_desc(event_response: torch.Tensor) -> torch.Tensor:
    r = event_response[..., 0]
    abs_r = r.abs()
    mean_abs_h = abs_r.mean(dim=2)
    signed_mean_h = r.mean(dim=2)
    max_abs_h = abs_r.amax(dim=2)
    std_h = r.std(dim=2, unbiased=False)
    B, H, _ = r.shape
    e = max(1, H // 3)
    early = abs_r[:, :e].mean(dim=(1, 2), keepdim=True).view(B, 1)
    middle = abs_r[:, e:2 * e].mean(dim=(1, 2), keepdim=True).view(B, 1) if 2 * e <= H else early
    late = abs_r[:, 2 * e:].mean(dim=(1, 2), keepdim=True).view(B, 1) if 2 * e < H else middle
    global_feats = torch.cat([
        abs_r.mean(dim=(1, 2), keepdim=True).view(B, 1),
        abs_r.std(dim=(1, 2), unbiased=False, keepdim=True).view(B, 1),
        abs_r.amax(dim=(1, 2), keepdim=True).view(B, 1),
        early,
        middle,
        late,
    ], dim=-1)
    desc = torch.cat([mean_abs_h, signed_mean_h, max_abs_h, std_h, global_feats], dim=-1)
    return torch.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)


def add_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build ReFER event-response memory.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--dataset", type=str, default="Alameda")
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--seq_len", type=int, default=12)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--input_dim", type=int, default=3)
    p.add_argument("--output_dim", type=int, default=1)
    p.add_argument("--incident", action="store_true", default=False)
    p.add_argument("--use_sensor_info", action="store_true", default=False)
    p.add_argument("--num_feat", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--data_path_override", type=str, default=None)
    p.add_argument("--ckpt_path", type=str, required=True)
    p.add_argument("--memory_out", type=str, required=True)

    p.add_argument("--base_hidden", type=int, default=96)
    p.add_argument("--base_layers", type=int, default=6)
    p.add_argument("--graph_steps", type=int, default=2)
    p.add_argument("--temporal_kernel", type=int, default=3)
    p.add_argument("--event_dim", type=int, default=96)
    p.add_argument("--event_max_delta", type=float, default=3.0)
    p.add_argument("--event_init_scale", type=float, default=0.05)

    p.add_argument("--use_mstf", action="store_true", default=False)
    p.add_argument("--mstf_hidden", type=int, default=64)
    p.add_argument("--mstf_dropout", type=float, default=0.1)
    p.add_argument("--mstf_max_delta", type=float, default=0.1)
    p.add_argument("--mstf_init_scale", type=float, default=0.005)
    p.add_argument("--mstf_use_gate", action="store_true", default=True)
    p.add_argument("--no_mstf_use_gate", action="store_false", dest="mstf_use_gate")

    p.add_argument("--memory_smooth", action="store_true", default=False)
    p.add_argument("--memory_smooth_kernel", type=int, default=3)
    p.add_argument("--memory_smooth_alpha", type=float, default=0.5)
    p.add_argument("--state_forecast_retrieval", action="store_true", default=False)
    p.add_argument("--sr_key_weight", type=float, default=0.7)
    return p


def main() -> None:
    args = add_args().parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")

    run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(ROOT, "checkpoints", args.dataset, f"build_event_memory_s{args.seed}_{run_time}")
    logger = get_logger(log_dir, __name__, "build_event_memory.log")
    logger.info(args)

    data_path, adj_path, node_num = resolve_dataset_info(args.dataset)
    if args.data_path_override is not None and str(args.data_path_override).strip() != "":
        data_path = os.path.abspath(os.path.expanduser(args.data_path_override))
        adj_path = os.path.join(data_path, "adj_matrix.npy")
    logger.info(f"Adj path: {adj_path}")
    logger.info(f"Data path: {data_path}")
    logger.info(f"Node num: {node_num}")

    adj_mx = load_adj_from_numpy(adj_path)
    adj_mx = normalize_adj_mx(adj_mx, "doubletransition")
    args.adjs = [torch.tensor(a, dtype=torch.float32, device=device) for a in adj_mx]
    args.node_num = node_num
    args.data_path = data_path

    dataloader, _ = load_dataset(data_path, args, logger)
    loader = dataloader["train_loader"]

    model = ReFERBase(vars(args).copy(), node_num=node_num, input_dim=args.input_dim, output_dim=args.output_dim, seq_len=args.seq_len, horizon=args.horizon).to(device)
    ckpt_file = resolve_ckpt_file(args.ckpt_path, args.seed)
    if not os.path.exists(ckpt_file):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
    logger.info(f"Loading checkpoint: {ckpt_file}")
    state = torch.load(ckpt_file, map_location=device)
    incompatible = model.load_state_dict(state, strict=False)
    logger.info(f"Checkpoint loaded with strict=False. Incompatible: {incompatible}")
    model.eval()

    all_keys: List[np.ndarray] = []
    all_values: List[np.ndarray] = []
    all_desc: List[np.ndarray] = []
    all_normal: List[np.ndarray] = []
    all_delta_event: List[np.ndarray] = []
    all_case_ids: List[np.ndarray] = []
    offset = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(iter_loader(loader)):
            x, y, incident_data, sensor_data = parse_batch(batch, device)
            out = model(history_data=x, label=y, incident_data=incident_data, sensor_data=sensor_data, return_dict=True)
            normal = out["normal"]
            delta_event = out["delta"]
            if normal.shape[-1] > 1:
                normal = normal[..., :1]
            if delta_event.shape[-1] > 1:
                delta_event = delta_event[..., :1]
            event_response = y - normal
            if args.memory_smooth:
                event_response = smooth_response(event_response, kernel=args.memory_smooth_kernel, alpha=args.memory_smooth_alpha)
            key = compute_event_key(x=x, delta_event_param=delta_event, incident_data=incident_data, use_state_forecast=args.state_forecast_retrieval, sr_key_weight=args.sr_key_weight)
            desc = compute_event_response_desc(event_response)
            B = x.shape[0]
            case_ids = torch.arange(offset, offset + B, device=device)
            offset += B
            all_keys.append(tensor_to_numpy(key))
            all_values.append(tensor_to_numpy(event_response))
            all_desc.append(tensor_to_numpy(desc))
            all_normal.append(tensor_to_numpy(normal))
            all_delta_event.append(tensor_to_numpy(delta_event))
            all_case_ids.append(tensor_to_numpy(case_ids).astype(np.int64))
            if batch_idx % 20 == 0:
                logger.info(f"batch={batch_idx}, collected={offset}, key={tuple(key.shape)}, event_value={tuple(event_response.shape)}, desc={tuple(desc.shape)}")

    keys = np.concatenate(all_keys, axis=0).astype(np.float32)
    values = np.concatenate(all_values, axis=0).astype(np.float32)
    response_desc = np.concatenate(all_desc, axis=0).astype(np.float32)
    normal_pred = np.concatenate(all_normal, axis=0).astype(np.float32)
    param_event = np.concatenate(all_delta_event, axis=0).astype(np.float32)
    case_ids = np.concatenate(all_case_ids, axis=0).astype(np.int64)
    key_mean = keys.mean(axis=0, keepdims=True).astype(np.float32)
    key_std = np.maximum(keys.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    desc_mean = response_desc.mean(axis=0, keepdims=True).astype(np.float32)
    desc_std = np.maximum(response_desc.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    out_path = args.memory_out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    meta = {
        "dataset": args.dataset,
        "seed": args.seed,
        "ckpt_path": ckpt_file,
        "use_mstf": bool(args.use_mstf),
        "state_forecast_retrieval": bool(args.state_forecast_retrieval),
        "sr_key_weight": float(args.sr_key_weight),
        "memory_smooth": bool(args.memory_smooth),
        "memory_smooth_kernel": int(args.memory_smooth_kernel),
        "memory_smooth_alpha": float(args.memory_smooth_alpha),
        "created_at": run_time,
        "value_space": "normalized",
        "memory_type": "event_response",
        "value_definition": "Y - (Y_anchor + Delta_normal)",
        "key_builder": "refer_event_response_v1",
    }
    np.savez_compressed(
        out_path,
        keys=keys,
        memory_keys=keys,
        key=keys,
        memory_key=keys,
        values=values,
        memory_values=values,
        value=values,
        memory_value=values,
        event_values=values,
        event_response=values,
        response_desc=response_desc,
        memory_response_desc=response_desc,
        event_response_desc=response_desc,
        normal_pred=normal_pred,
        param_event=param_event,
        case_ids=case_ids,
        key_mean=key_mean,
        key_std=key_std,
        memory_key_mean=key_mean,
        memory_key_std=key_std,
        response_desc_mean=desc_mean,
        response_desc_std=desc_std,
        memory_response_desc_mean=desc_mean,
        memory_response_desc_std=desc_std,
        sr_key_weight=np.array([args.sr_key_weight], dtype=np.float32),
        meta=np.array(json.dumps(meta), dtype=object),
    )
    logger.info(f"Saved event-response memory to: {out_path}")
    logger.info(f"keys: {keys.shape}")
    logger.info(f"event values: {values.shape}")
    logger.info(f"response_desc: {response_desc.shape}")
    logger.info(f"case_ids: {case_ids.shape}")


if __name__ == "__main__":
    main()
