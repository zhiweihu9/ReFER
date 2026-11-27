#!/usr/bin/env python3
"""Train the response-supervised retrieval encoder used by ReFER.

The trainer standardizes observable keys and response descriptors, uses a sparse
top-k response-similarity teacher, adds a pairwise ranking objective, selects the
encoder using held-out retrieval quality, and stores the query-encoding metadata
needed by the final ReFER model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.response_retriever import ResponseSupervisedKeyEncoder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the ReFER response-supervised retrieval encoder.")
    p.add_argument("--memory_in", required=True, type=str)
    p.add_argument("--memory_out", required=True, type=str)
    p.add_argument("--device", default="cuda:0", type=str)
    p.add_argument("--seed", default=2025, type=int)

    p.add_argument("--hidden_dim", default=128, type=int)
    p.add_argument("--embed_dim", default=64, type=int)
    p.add_argument("--dropout", default=0.05, type=float)

    p.add_argument("--epochs", default=200, type=int)
    p.add_argument("--batch_size", default=512, type=int)
    p.add_argument("--steps_per_epoch", default=30, type=int)
    p.add_argument("--lr", default=5e-4, type=float)
    p.add_argument("--weight_decay", default=1e-4, type=float)

    p.add_argument("--student_temp", default=0.07, type=float)
    p.add_argument("--response_temp", default=0.05, type=float)
    p.add_argument("--hard_topk", default=32, type=int)
    p.add_argument("--rank_topk", default=8, type=int)
    p.add_argument("--rank_margin", default=0.10, type=float)
    p.add_argument("--rank_weight", default=0.25, type=float)

    p.add_argument("--val_ratio", default=0.10, type=float)
    p.add_argument("--eval_every", default=5, type=int)
    p.add_argument("--patience", default=8, type=int)
    p.add_argument("--retrieval_k", default=3, type=int)
    p.add_argument("--input_clip", default=8.0, type=float)
    p.add_argument("--eval_query_chunk", default=256, type=int)
    p.add_argument("--refit_full", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--print_every", default=5, type=int)
    return p.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _as_2d_stat(arrays: Dict[str, np.ndarray], names: Iterable[str], dim: int, default: float) -> np.ndarray:
    for name in names:
        if name in arrays:
            value = np.asarray(arrays[name], dtype=np.float32).reshape(1, -1)
            if value.shape[1] != dim:
                raise ValueError(f"Bad statistic shape for {name}: {value.shape}, expected (*,{dim})")
            return value
    return np.full((1, dim), default, dtype=np.float32)


def standardize_np(x: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float) -> np.ndarray:
    z = (x.astype(np.float32) - mean.astype(np.float32)) / np.maximum(std.astype(np.float32), 1e-6)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    if clip > 0:
        z = np.clip(z, -float(clip), float(clip))
    return z.astype(np.float32)


def sample_without_replacement(indices: torch.Tensor, batch_size: int) -> torch.Tensor:
    n = int(indices.numel())
    if batch_size >= n:
        return indices[torch.randperm(n, device=indices.device)]
    perm = torch.randperm(n, device=indices.device)[:batch_size]
    return indices[perm]


def sparse_teacher_target(
    teacher_sim: torch.Tensor,
    response_temp: float,
    hard_topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return sparse teacher probability and off-diagonal teacher similarities."""
    bsz = int(teacher_sim.shape[0])
    eye = torch.eye(bsz, device=teacher_sim.device, dtype=torch.bool)
    masked = teacher_sim.masked_fill(eye, -1e9)
    logits = masked / max(float(response_temp), 1e-6)

    if hard_topk > 0 and hard_topk < bsz - 1:
        keep_idx = torch.topk(masked, k=int(hard_topk), dim=-1).indices
        keep = torch.zeros_like(masked, dtype=torch.bool)
        keep.scatter_(1, keep_idx, True)
        logits = logits.masked_fill(~keep, -1e9)

    target = torch.softmax(logits, dim=-1).detach()
    return target, masked


def response_supervised_loss(
    z: torch.Tensor,
    response_desc: torch.Tensor,
    student_temp: float,
    response_temp: float,
    hard_topk: int,
    rank_topk: int,
    rank_margin: float,
    rank_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    z = F.normalize(z, dim=-1)
    r = F.normalize(response_desc, dim=-1)

    student_sim = torch.matmul(z, z.t())
    teacher_sim = torch.matmul(r, r.t())
    target, teacher_masked = sparse_teacher_target(
        teacher_sim=teacher_sim,
        response_temp=response_temp,
        hard_topk=hard_topk,
    )

    bsz = int(z.shape[0])
    eye = torch.eye(bsz, device=z.device, dtype=torch.bool)
    student_logits = (student_sim / max(float(student_temp), 1e-6)).masked_fill(eye, -1e9)
    student_log_prob = torch.log_softmax(student_logits, dim=-1)
    kl = F.kl_div(student_log_prob, target, reduction="batchmean")

    available = max(1, bsz - 1)
    rk = min(max(1, int(rank_topk)), available)
    pos_idx = torch.topk(teacher_masked, k=rk, dim=-1).indices
    teacher_for_neg = teacher_sim.masked_fill(eye, 1e9)
    neg_idx = torch.topk(teacher_for_neg, k=rk, dim=-1, largest=False).indices
    pos_score = student_sim.gather(1, pos_idx).mean(dim=-1)
    neg_score = student_sim.gather(1, neg_idx).mean(dim=-1)
    rank = F.relu(float(rank_margin) - pos_score + neg_score).mean()

    loss = kl + float(rank_weight) * rank
    teacher_entropy = -(target * torch.log(target.clamp_min(1e-12))).sum(dim=-1).mean()
    stats = {
        "kl": float(kl.detach().item()),
        "rank": float(rank.detach().item()),
        "teacher_entropy": float(teacher_entropy.detach().item()),
        "student_pos": float(pos_score.detach().mean().item()),
        "student_neg": float(neg_score.detach().mean().item()),
    }
    return loss, stats


@dataclass
class RetrievalMetrics:
    resp_sim_at_k: float
    recall_at_k: float
    ndcg_at_k: float


def _dcg_from_hits(hits: torch.Tensor) -> torch.Tensor:
    # hits: [Q, K] in ranked order.
    k = int(hits.shape[1])
    discount = 1.0 / torch.log2(torch.arange(k, device=hits.device, dtype=torch.float32) + 2.0)
    return (hits.float() * discount.view(1, -1)).sum(dim=-1)


@torch.no_grad()
def retrieval_metrics(
    query_embedding: torch.Tensor,
    bank_embedding: torch.Tensor,
    query_response: torch.Tensor,
    bank_response: torch.Tensor,
    k: int,
    query_chunk: int,
) -> RetrievalMetrics:
    query_embedding = F.normalize(query_embedding, dim=-1)
    bank_embedding = F.normalize(bank_embedding, dim=-1)
    query_response = F.normalize(query_response, dim=-1)
    bank_response = F.normalize(bank_response, dim=-1)

    k = min(int(k), int(bank_embedding.shape[0]))
    if k <= 0:
        raise ValueError("retrieval k must be positive")

    resp_sim_sum = 0.0
    recall_sum = 0.0
    ndcg_sum = 0.0
    count = 0
    ideal_dcg = float((1.0 / torch.log2(torch.arange(k, device=query_embedding.device, dtype=torch.float32) + 2.0)).sum().item())

    for start in range(0, int(query_embedding.shape[0]), int(query_chunk)):
        end = min(int(query_embedding.shape[0]), start + int(query_chunk))
        qz = query_embedding[start:end]
        qr = query_response[start:end]
        pred_sim = torch.matmul(qz, bank_embedding.t())
        pred_idx = torch.topk(pred_sim, k=k, dim=-1).indices

        response_sim = torch.matmul(qr, bank_response.t())
        oracle_idx = torch.topk(response_sim, k=k, dim=-1).indices
        retrieved_response_sim = response_sim.gather(1, pred_idx)
        resp_sim_sum += float(retrieved_response_sim.mean(dim=-1).sum().item())

        hits = (pred_idx.unsqueeze(-1) == oracle_idx.unsqueeze(1)).any(dim=-1)
        recall_sum += float(hits.float().mean(dim=-1).sum().item())
        ndcg_sum += float((_dcg_from_hits(hits) / max(ideal_dcg, 1e-12)).sum().item())
        count += int(end - start)

    return RetrievalMetrics(
        resp_sim_at_k=resp_sim_sum / max(count, 1),
        recall_at_k=recall_sum / max(count, 1),
        ndcg_at_k=ndcg_sum / max(count, 1),
    )


@torch.no_grad()
def encode_in_chunks(model: torch.nn.Module, x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    model.eval()
    out = []
    for start in range(0, int(x.shape[0]), int(chunk)):
        end = min(int(x.shape[0]), start + int(chunk))
        out.append(model(x[start:end]))
    return torch.cat(out, dim=0)


def train_steps(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    r: torch.Tensor,
    indices: torch.Tensor,
    args: argparse.Namespace,
) -> Tuple[float, Dict[str, float]]:
    model.train()
    losses = []
    accum: Dict[str, list] = {}
    batch_size = min(int(args.batch_size), int(indices.numel()))

    for _ in range(int(args.steps_per_epoch)):
        idx = sample_without_replacement(indices, batch_size)
        z = model(x[idx])
        loss, stats = response_supervised_loss(
            z=z,
            response_desc=r[idx],
            student_temp=args.student_temp,
            response_temp=args.response_temp,
            hard_topk=args.hard_topk,
            rank_topk=args.rank_topk,
            rank_margin=args.rank_margin,
            rank_weight=args.rank_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        for key, value in stats.items():
            accum.setdefault(key, []).append(value)

    mean_stats = {key: float(np.mean(values)) for key, values in accum.items()}
    return float(np.mean(losses)), mean_stats


def make_model(args: argparse.Namespace, input_dim: int, device: torch.device) -> ResponseSupervisedKeyEncoder:
    return ResponseSupervisedKeyEncoder(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        dropout=args.dropout,
    ).to(device)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(
        args.device if (torch.cuda.is_available() or not args.device.startswith("cuda")) else "cpu"
    )

    loaded = np.load(args.memory_in, allow_pickle=True)
    arrays: Dict[str, np.ndarray] = {key: loaded[key] for key in loaded.files}
    if "keys" not in arrays or "response_desc" not in arrays:
        raise KeyError("memory file must contain keys and response_desc")

    keys = np.asarray(arrays["keys"], dtype=np.float32)
    response_desc = np.asarray(arrays["response_desc"], dtype=np.float32)
    if keys.ndim != 2 or response_desc.ndim != 2 or keys.shape[0] != response_desc.shape[0]:
        raise ValueError(f"Bad memory shapes: keys={keys.shape}, response_desc={response_desc.shape}")

    key_mean = _as_2d_stat(arrays, ["key_mean", "memory_key_mean"], keys.shape[1], 0.0)
    key_std = _as_2d_stat(arrays, ["key_std", "memory_key_std"], keys.shape[1], 1.0)
    desc_mean = _as_2d_stat(
        arrays,
        ["response_desc_mean", "memory_response_desc_mean"],
        response_desc.shape[1],
        0.0,
    )
    desc_std = _as_2d_stat(
        arrays,
        ["response_desc_std", "memory_response_desc_std"],
        response_desc.shape[1],
        1.0,
    )

    x_np = standardize_np(keys, key_mean, key_std, args.input_clip)
    r_np = standardize_np(response_desc, desc_mean, desc_std, args.input_clip)
    x = torch.from_numpy(x_np).to(device)
    r = torch.from_numpy(r_np).to(device)

    n = int(keys.shape[0])
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed) + 104729)
    permutation = torch.randperm(n, generator=generator)
    val_n = max(1, int(round(n * float(args.val_ratio))))
    val_n = min(val_n, n - 2)
    val_idx = permutation[:val_n].to(device)
    train_idx = permutation[val_n:].to(device)

    raw_train = F.normalize(x[train_idx], dim=-1)
    raw_val = F.normalize(x[val_idx], dim=-1)
    raw_metrics = retrieval_metrics(
        query_embedding=raw_val,
        bank_embedding=raw_train,
        query_response=r[val_idx],
        bank_response=r[train_idx],
        k=args.retrieval_k,
        query_chunk=args.eval_query_chunk,
    )
    print(
        "RAW_BASELINE "
        f"RespSim@{args.retrieval_k}={raw_metrics.resp_sim_at_k:.6f} "
        f"Recall@{args.retrieval_k}={raw_metrics.recall_at_k:.6f} "
        f"NDCG@{args.retrieval_k}={raw_metrics.ndcg_at_k:.6f}",
        flush=True,
    )

    model = make_model(args, keys.shape[1], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    wait = 0
    best_metrics = None

    for epoch in trange(1, int(args.epochs) + 1, desc="Train response retriever"):
        avg_loss, stats = train_steps(model, optimizer, x, r, train_idx, args)

        should_eval = epoch == 1 or epoch % int(args.eval_every) == 0 or epoch == int(args.epochs)
        if should_eval:
            train_embedding = encode_in_chunks(model, x[train_idx])
            val_embedding = encode_in_chunks(model, x[val_idx])
            metrics = retrieval_metrics(
                query_embedding=val_embedding,
                bank_embedding=train_embedding,
                query_response=r[val_idx],
                bank_response=r[train_idx],
                k=args.retrieval_k,
                query_chunk=args.eval_query_chunk,
            )
            score = metrics.resp_sim_at_k + 0.05 * metrics.ndcg_at_k
            if score > best_score + 1e-8:
                best_score = score
                best_epoch = epoch
                best_metrics = metrics
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                wait = 0
            else:
                wait += 1

            print(
                f"Epoch {epoch:04d} loss={avg_loss:.6f} "
                f"kl={stats.get('kl', float('nan')):.6f} "
                f"rank={stats.get('rank', float('nan')):.6f} "
                f"teacher_H={stats.get('teacher_entropy', float('nan')):.4f} "
                f"pos={stats.get('student_pos', float('nan')):.4f} "
                f"neg={stats.get('student_neg', float('nan')):.4f} "
                f"RespSim@{args.retrieval_k}={metrics.resp_sim_at_k:.6f} "
                f"Recall@{args.retrieval_k}={metrics.recall_at_k:.6f} "
                f"NDCG@{args.retrieval_k}={metrics.ndcg_at_k:.6f} "
                f"best_epoch={best_epoch}",
                flush=True,
            )
            if wait >= int(args.patience):
                print(f"Early stop at epoch {epoch}; best_epoch={best_epoch}", flush=True)
                break
        elif args.print_every > 0 and epoch % int(args.print_every) == 0:
            print(
                f"Epoch {epoch:04d} loss={avg_loss:.6f} "
                f"kl={stats.get('kl', float('nan')):.6f} "
                f"rank={stats.get('rank', float('nan')):.6f}",
                flush=True,
            )

    if best_state is None or best_metrics is None:
        raise RuntimeError("No valid RSR checkpoint was selected")

    model.load_state_dict(best_state)
    selected_state = best_state

    if bool(args.refit_full):
        print(f"Refit on all {n} memory cases for {best_epoch} epochs", flush=True)
        set_seed(args.seed + 1)
        refit_model = make_model(args, keys.shape[1], device)
        refit_optimizer = torch.optim.AdamW(
            refit_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        all_idx = torch.arange(n, device=device)
        for epoch in trange(1, int(best_epoch) + 1, desc="Refit response retriever"):
            train_steps(refit_model, refit_optimizer, x, r, all_idx, args)
        model = refit_model
        selected_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    model.eval()
    with torch.no_grad():
        rsr_memory_keys = encode_in_chunks(model, x).cpu().numpy().astype(np.float32)

    arrays.update(
        {
            "response_supervised_retrieval": np.array(True),
            "rsr_version": np.array("v2_standardized_sparse_teacher"),
            "rsr_input_standardized": np.array(True),
            "rsr_input_clip": np.array(float(args.input_clip), dtype=np.float32),
            "rsr_input_dim": np.array(int(keys.shape[1])),
            "rsr_hidden_dim": np.array(int(args.hidden_dim)),
            "rsr_embed_dim": np.array(int(args.embed_dim)),
            "rsr_best_epoch": np.array(int(best_epoch)),
            "rsr_best_val_resp_sim": np.array(float(best_metrics.resp_sim_at_k), dtype=np.float32),
            "rsr_best_val_recall": np.array(float(best_metrics.recall_at_k), dtype=np.float32),
            "rsr_best_val_ndcg": np.array(float(best_metrics.ndcg_at_k), dtype=np.float32),
            "rsr_raw_val_resp_sim": np.array(float(raw_metrics.resp_sim_at_k), dtype=np.float32),
            "rsr_raw_val_recall": np.array(float(raw_metrics.recall_at_k), dtype=np.float32),
            "rsr_raw_val_ndcg": np.array(float(raw_metrics.ndcg_at_k), dtype=np.float32),
            "rsr_config_json": np.array(json.dumps(vars(args), sort_keys=True)),
            "rsr_memory_keys": rsr_memory_keys,
            "rsr_fc1_weight": model.fc1.weight.detach().cpu().numpy().astype(np.float32),
            "rsr_fc1_bias": model.fc1.bias.detach().cpu().numpy().astype(np.float32),
            "rsr_fc2_weight": model.fc2.weight.detach().cpu().numpy().astype(np.float32),
            "rsr_fc2_bias": model.fc2.bias.detach().cpu().numpy().astype(np.float32),
        }
    )

    output = Path(args.memory_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    print(f"Saved stabilized response-supervised memory: {output}")
    print(
        f"best_epoch={best_epoch} "
        f"raw_RespSim@{args.retrieval_k}={raw_metrics.resp_sim_at_k:.6f} "
        f"rsr_RespSim@{args.retrieval_k}={best_metrics.resp_sim_at_k:.6f} "
        f"raw_NDCG@{args.retrieval_k}={raw_metrics.ndcg_at_k:.6f} "
        f"rsr_NDCG@{args.retrieval_k}={best_metrics.ndcg_at_k:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
