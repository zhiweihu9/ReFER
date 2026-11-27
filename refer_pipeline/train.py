#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main training and evaluation entry point for ReFER.

Supported models:
  1) refer_base
     State-anchored parametric forecaster.

  2) refer
     Full ReFER model with event-response memory and response-supervised retrieval.

This entry point is self-contained and depends only on the released ReFER modules.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, Tuple

import numpy as np
import torch

torch.set_num_threads(3)

# Repository root: refer_pipeline/train.py -> ..
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from src.engines.refer_engine import ReFEREngine
from src.models.refer_base import ReFERBase
from src.models.refer_event_memory import ReFEREventMemory
from src.utils.dataloader import load_dataset, load_adj_from_numpy, get_dataset_info
from src.utils.graph_algo import normalize_adj_mx
from src.utils.logging import get_logger
from src.utils.metrics import masked_mae


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def resolve_ckpt_file(path: str | None, seed: int) -> str | None:
    """Accept either a checkpoint directory or a .pt file path."""
    if path is None or str(path).strip() == "":
        return None
    path = str(path)
    if path.endswith(".pt"):
        return path
    return os.path.join(path, f"final_model_s{seed}.pt")


def resolve_dataset_info(dataset: str) -> Tuple[str, str, int]:
    """
    Compatible with both formats:
      old: get_dataset_info(dataset) -> [data_path, adj_path, node_num]
      new: get_dataset_info(dataset) -> {"data_path": ..., "adj_path": ..., "num_nodes": ...}
    """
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


def add_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train or evaluate ReFER models.")

    # Basic experiment args
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--dataset", type=str, default="Alameda")
    p.add_argument(
        "--model_name",
        type=str,
        default="refer_base",
        choices=["refer_base", "refer"],
        help="Use refer_base for stages 1-2 and refer for the final memory model.",
    )
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--seq_len", type=int, default=12)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--input_dim", type=int, default=3)
    p.add_argument("--output_dim", type=int, default=1)
    p.add_argument("--mode", type=str, default="train", choices=["train", "test"])

    p.add_argument("--max_epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--lrate", type=float, default=1e-3)
    p.add_argument("--wdecay", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--clip_grad_value", type=float, default=5.0)

    p.add_argument("--incident", action="store_true", default=False)
    p.add_argument("--use_sensor_info", action="store_true", default=False)
    p.add_argument("--num_feat", type=int, default=1)

    p.add_argument("--cl_epoch", type=int, default=3)
    p.add_argument("--warm_epoch", type=int, default=30)

    p.add_argument("--data_path_override", type=str, default=None)
    p.add_argument("--ckpt_path", type=str, default=None)
    p.add_argument("--init_ckpt_path", type=str, default=None)
    p.add_argument("--exp_tag", type=str, default="refer")
    p.add_argument(
        "--output_dir", type=str, default=None,
        help="Checkpoint/log directory. Omit it to use a timestamped directory under checkpoints/.",
    )

    # ReFER base arguments
    p.add_argument("--base_hidden", type=int, default=96,
                   help="Hidden dimension for ReFER base.")
    p.add_argument("--base_layers", type=int, default=6,
                   help="Number of temporal graph blocks.")
    p.add_argument("--graph_steps", type=int, default=2,
                   help="Fixed graph diffusion steps.")
    p.add_argument("--temporal_kernel", type=int, default=3,
                   help="Temporal convolution kernel size.")
    p.add_argument("--event_dim", type=int, default=96,
                   help="Hidden dimension of event residual branch.")
    p.add_argument("--event_max_delta", type=float, default=3.0,
                   help="Maximum bounded event residual magnitude in normalized space.")
    p.add_argument("--event_init_scale", type=float, default=0.05,
                   help="Initial event residual scale.")

    # MSTF args
    p.add_argument("--use_mstf", action="store_true", default=False,
                   help="Enable phase-aware MSTF forecast refinement.")
    p.add_argument("--mstf_hidden", type=int, default=64)
    p.add_argument("--mstf_dropout", type=float, default=0.1)
    p.add_argument("--mstf_max_delta", type=float, default=0.1)
    p.add_argument("--mstf_init_scale", type=float, default=0.005)
    p.add_argument("--mstf_use_gate", action="store_true", default=True)
    p.add_argument("--no_mstf_use_gate", action="store_false", dest="mstf_use_gate")
    p.add_argument("--freeze_base_for_mstf", action="store_true", default=False)

    # Memory / retrieval args
    p.add_argument("--use_rag", action="store_true", default=False)
    p.add_argument("--memory_path", type=str, default=None)
    p.add_argument("--rag_k", type=int, default=3)
    p.add_argument("--rag_temp", type=float, default=0.01)

    p.add_argument("--memory_gate_hidden", type=int, default=64)
    p.add_argument("--memory_gate_dropout", type=float, default=0.1)
    p.add_argument("--memory_gate_init", type=float, default=0.05)
    p.add_argument("--memory_gate_max", type=float, default=0.30)

    p.add_argument("--exclude_self_retrieval", action="store_true", default=False)
    p.add_argument("--memory_self_sim_threshold", type=float, default=0.9999)

    # SR / RSR / Cal args
    p.add_argument("--state_forecast_retrieval", action="store_true", default=False)
    p.add_argument("--sr_key_weight", type=float, default=0.7)

    p.add_argument("--response_supervised_retrieval", action="store_true", default=False)

    p.add_argument("--freeze_base_for_residual_correction", action="store_true", default=False)

    return p


def get_config():
    parser = add_args()
    args = parser.parse_args()

    args.run_time = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save checkpoints separately from source code.
    # Example: checkpoints/Alameda/refer_base_s2025_YYYYMMDD_HHMMSS
    log_root = os.path.join(ROOT, "checkpoints", args.dataset)
    log_dir = os.path.join(
        log_root,
        f"{args.model_name}_{args.exp_tag}_s{args.seed}_{args.run_time}"
    )
    if args.output_dir:
        log_dir = os.path.abspath(os.path.expanduser(args.output_dir))
        checkpoint = os.path.join(log_dir, f"final_model_s{args.seed}.pt")
        if args.mode == "train" and os.path.isfile(checkpoint):
            raise FileExistsError(
                f"Checkpoint already exists: {checkpoint}. Choose a new --output_dir; "
                "this entry point does not resume interrupted training."
            )

    logger = get_logger(
        log_dir,
        __name__,
        f"record_s{args.seed}.log"
    )

    logger.info(args)
    args_file = os.path.join(log_dir, f"{args.mode}_args_s{args.seed}.json")
    with open(args_file, "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2, sort_keys=True)
        handle.write("\n")
    logger.info(f"Saved invocation arguments: {args_file}")
    return args, log_dir, logger


def select_model_class(model_name: str):
    if model_name == "refer_base":
        return ReFERBase
    if model_name == "refer":
        return ReFEREventMemory
    raise ValueError(f"Unknown ReFER model_name: {model_name}")


def load_initial_checkpoint_if_needed(model, args, logger, device):
    init_file = resolve_ckpt_file(args.init_ckpt_path, args.seed)
    if init_file is None:
        return

    if not os.path.exists(init_file):
        raise FileNotFoundError(f"init checkpoint not found: {init_file}")

    logger.info(f"Initialize model from checkpoint: {init_file}")
    state = torch.load(init_file, map_location=device)
    incompatible = model.load_state_dict(state, strict=False)
    logger.info(f"Loaded init checkpoint with strict=False. Incompatible: {incompatible}")


def freeze_modules_if_needed(model, args, logger):
    if args.freeze_base_for_mstf:
        if not hasattr(model, "freeze_base_parameters_for_mstf"):
            raise RuntimeError("--freeze_base_for_mstf requires model.freeze_base_parameters_for_mstf().")
        model.freeze_base_parameters_for_mstf()
        logger.info("Frozen base parameters. Training only MSTF parameters.")

    if args.freeze_base_for_residual_correction:
        if not hasattr(model, "freeze_base_parameters_for_residual_correction"):
            raise RuntimeError(
                "--freeze_base_for_residual_correction requires "
                "model.freeze_base_parameters_for_residual_correction()."
            )
        model.freeze_base_parameters_for_residual_correction()
        logger.info("Frozen base parameters. Training only residual correction / calibration modules.")


def build_optimizer(model, args):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if len(trainable) == 0:
        raise RuntimeError("No trainable parameters. Check freeze flags.")
    return torch.optim.AdamW(trainable, lr=args.lrate, weight_decay=args.wdecay)


def main():
    args, log_dir, logger = get_config()
    set_seed(args.seed)

    device = torch.device(
        args.device if (torch.cuda.is_available() or not args.device.startswith("cuda")) else "cpu"
    )

    data_path, adj_path, node_num = resolve_dataset_info(args.dataset)

    if args.data_path_override is not None and str(args.data_path_override).strip() != "":
        logger.info(f"Data path override: {data_path} -> {args.data_path_override}")
        data_path = os.path.abspath(os.path.expanduser(args.data_path_override))
        adj_path = os.path.join(data_path, "adj_matrix.npy")

    args.data_path = data_path
    args.node_num = node_num

    logger.info(f"Adj path: {adj_path}")
    logger.info(f"Data path: {data_path}")
    logger.info(f"Node num: {node_num}")

    # Load fixed road graph.
    adj_mx = load_adj_from_numpy(adj_path)
    adj_mx = normalize_adj_mx(adj_mx, "doubletransition")
    args.adjs = [torch.tensor(a, dtype=torch.float32, device=device) for a in adj_mx]

    # Dataloader may update args with sensor metadata sizes.
    dataloader, scaler = load_dataset(data_path, args, logger)

    model_args: Dict[str, Any] = vars(args).copy()
    ModelClass = select_model_class(args.model_name)

    model = ModelClass(
        model_args,
        node_num=node_num,
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        seq_len=args.seq_len,
        horizon=args.horizon,
    ).to(device)

    load_initial_checkpoint_if_needed(model, args, logger, device)
    freeze_modules_if_needed(model, args, logger)

    optimizer = build_optimizer(model, args)

    # Keep scheduler simple and safe.
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[50],
        gamma=0.5,
    )

    cl_step = int(args.cl_epoch * dataloader["train_loader"].num_batch)
    warm_step = int(args.warm_epoch * dataloader["train_loader"].num_batch)

    engine = ReFEREngine(
        device=device,
        model=model,
        dataloader=dataloader,
        scaler=scaler,
        sampler=None,
        loss_fn=masked_mae,
        lrate=args.lrate,
        optimizer=optimizer,
        scheduler=scheduler,
        clip_grad_value=args.clip_grad_value,
        max_epochs=args.max_epochs,
        patience=args.patience,
        log_dir=log_dir,
        logger=logger,
        seed=args.seed,
        cl_step=cl_step,
        warm_step=warm_step,
        horizon=args.horizon,
        incident=args.incident,
        lambda_delta=0.0,
        lambda_normal=0.0,
        lambda_desc=0.0,
        lambda_eir_mag=0.0,
    )

    if args.mode == "test":
        ckpt_file = resolve_ckpt_file(args.ckpt_path, args.seed)
        if ckpt_file is None:
            raise ValueError("--mode test requires --ckpt_path")
        if not os.path.exists(ckpt_file):
            raise FileNotFoundError(f"test checkpoint not found: {ckpt_file}")

        logger.info(f"Load test checkpoint: {ckpt_file}")
        state = torch.load(ckpt_file, map_location=device)
        model.load_state_dict(state, strict=True)
        logger.info("Loaded test checkpoint with strict=True.")

        # ReFEREngine.evaluate('test') normally reloads final_model_s{seed}.pt
        # from its save directory. We already loaded the requested checkpoint,
        # so disable that reload for this test call.
        engine.load_model = lambda save_path: None
        metrics = engine.evaluate("test")
    else:
        engine.train()
        metrics = engine.last_test_metrics

    metrics_path = os.path.join(log_dir, f"metrics_s{args.seed}.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    logger.info(f"Saved test metrics: {metrics_path}")


if __name__ == "__main__":
    main()
