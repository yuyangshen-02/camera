"""Deterministic training and evaluation loops for graph minibatches."""

from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .adapter import SMGAAdapter, SMGAConfig
from .data import FINANCE, GraphBatch, RELATION_NAMES, incoming_k_hop_subgraph
from .metrics import classification_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_financial_normalizer(batch: GraphBatch) -> dict[str, torch.Tensor]:
    """Fit numeric scaling using only eligible records from training companies."""
    device = batch.financial.device
    training_companies = batch.train_mask.to(device)[batch.item_company.to(device)]
    finance_rows = (batch.item_modality.to(device) == FINANCE) & training_companies
    values = batch.financial[finance_rows].float()
    observed = batch.financial_mask[finance_rows].to(device) & torch.isfinite(values)
    if values.numel() == 0:
        raise ValueError("no financial evidence for training companies; cannot fit training-only normalization")
    counts = observed.sum(dim=0)
    safe = torch.where(observed, values, torch.zeros_like(values))
    mean = safe.sum(dim=0) / counts.clamp_min(1)
    centered = torch.where(observed, values - mean, torch.zeros_like(values))
    variance = centered.square().sum(dim=0) / (counts - 1).clamp_min(1)
    scale = torch.sqrt(variance)
    scale = torch.where((counts >= 2) & (scale > 1e-8), scale, torch.ones_like(scale))
    mean = torch.where(counts > 0, mean, torch.zeros_like(mean))
    return {"mean": mean.cpu(), "scale": scale.cpu(), "count": counts.cpu()}


def apply_financial_normalizer(batch: GraphBatch, stats: dict[str, torch.Tensor]) -> GraphBatch:
    values = batch.financial.clone()
    rows = batch.item_modality.to(values.device) == FINANCE
    values[rows] = (values[rows] - stats["mean"].to(values.device)) / stats["scale"].to(values.device)
    return replace(batch, financial=values)


def _targets(batch: GraphBatch, split: str, device: torch.device) -> list[int]:
    mask = {"train": batch.train_mask, "val": batch.val_mask, "test": batch.test_mask}[split]
    mask = mask & (batch.labels >= 0)
    return torch.nonzero(mask, as_tuple=False).flatten().to(device).tolist()


def predict_targets(
    model: SMGAAdapter,
    source: GraphBatch,
    split: str,
    target_batch_size: int,
    num_hops: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_rows = _targets(source, split, torch.device("cpu"))
    probabilities: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    owners: list[int] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(target_rows), target_batch_size):
            rows = target_rows[start : start + target_batch_size]
            sub, target_mask = incoming_k_hop_subgraph(source, rows, num_hops, split)
            sub = sub.to(device)
            logits, _ = model.classify_graph(sub)
            selected = torch.nonzero(target_mask, as_tuple=False).flatten().to(device)
            probabilities.append(torch.softmax(logits[selected].float(), dim=-1).cpu())
            labels.append(sub.labels[selected].cpu())
            owners.extend(rows)
    if not probabilities:
        return torch.empty((0, model.config.num_classes)), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
    return torch.cat(probabilities), torch.cat(labels), torch.tensor(owners, dtype=torch.long)


def evaluate_split(
    model: SMGAAdapter,
    source: GraphBatch,
    split: str,
    target_batch_size: int,
    num_hops: int,
    device: torch.device,
    positive_class: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_started = time.perf_counter()
    probabilities, labels, owners = predict_targets(model, source, split, target_batch_size, num_hops, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metrics = classification_metrics(labels, probabilities, positive_class=positive_class)
    metrics["split"] = split
    metrics["inference_ms_per_company"] = (
        1000.0 * (time.perf_counter() - inference_started) / metrics["count"] if metrics["count"] else None
    )
    modality_groups: dict[str, Any] = {}
    relation_groups: dict[str, Any] = {}
    owner_list = owners.tolist()
    for idx, node in enumerate(owner_list):
        # Preserve all three modality availability indicators in the group key.
        present_modalities = [
            "F" if m == 0 else "T" if m == 1 else "V"
            for m in range(3)
            if bool(((source.item_company == node) & (source.item_modality == m)).any())
        ]
        key = "+".join(present_modalities) or "empty"
        modality_groups.setdefault(key, {"labels": [], "probabilities": []})
        modality_groups[key]["labels"].append(int(source.labels[node]))
        modality_groups[key]["probabilities"].append(probabilities[idx])
        incoming_types = sorted(
            set(source.edge_type[source.edge_index[:, 1] == node].tolist())
        ) if source.edge_index.numel() else []
        relation_key = "+".join(RELATION_NAMES[relation] for relation in incoming_types) or "none"
        relation_groups.setdefault(relation_key, {"labels": [], "probabilities": []})
        relation_groups[relation_key]["labels"].append(int(source.labels[node]))
        relation_groups[relation_key]["probabilities"].append(probabilities[idx])
    group_metrics: dict[str, dict[str, Any]] = {
        "by_modality_coverage": {},
        "by_relation_coverage": {},
    }
    for key, value in modality_groups.items():
        group_metrics["by_modality_coverage"][key] = classification_metrics(
            torch.tensor(value["labels"]), torch.stack(value["probabilities"]), positive_class=positive_class
        )
    for key, value in relation_groups.items():
        group_metrics["by_relation_coverage"][key] = classification_metrics(
            torch.tensor(value["labels"]), torch.stack(value["probabilities"]), positive_class=positive_class
        )
    return metrics, group_metrics


def train_adapter(
    model: SMGAAdapter,
    graph: GraphBatch,
    training: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    model_metadata: dict[str, Any] | None = None,
    financial_normalizer: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    epochs = int(training.get("epochs", 50))
    target_batch_size = int(training.get("batch_size", 8))
    patience = int(training.get("patience", 8))
    num_hops = int(training.get("graph_depth", model.config.graph_depth))
    alignment_weight = float(training.get("alignment_weight", 0.1))
    learning_rate = float(training.get("learning_rate", 1e-4))
    weight_decay = float(training.get("weight_decay", 0.01))
    positive_class = int(training.get("positive_class", 1))
    seed = int(training.get("seed", 17))
    if epochs < 1 or target_batch_size < 1 or patience < 1:
        raise ValueError("epochs, batch_size, and patience must be positive")
    seed_everything(seed)
    if financial_normalizer is None:
        financial_normalizer = fit_financial_normalizer(graph)
    graph = apply_financial_normalizer(graph, financial_normalizer)
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("the adapter has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    train_rows = _targets(graph, "train", torch.device("cpu"))
    if not train_rows:
        raise ValueError("no labeled training companies were provided")
    output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []
    rng = torch.Generator().manual_seed(seed)
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = torch.tensor(train_rows)[torch.randperm(len(train_rows), generator=rng)].tolist()
        loss_sum, item_count = 0.0, 0
        for start in range(0, len(shuffled), target_batch_size):
            target_rows = shuffled[start : start + target_batch_size]
            sub, target_mask = incoming_k_hop_subgraph(graph, target_rows, num_hops, "train")
            sub = sub.to(device)
            target_mask = target_mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, result = model.classify_graph(sub)
            risk_loss = F.cross_entropy(logits[target_mask], sub.labels[target_mask])
            loss = risk_loss + alignment_weight * result.alignment_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss; inspect model inputs and masks")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            count = int(target_mask.sum())
            loss_sum += float(loss.detach()) * count
            item_count += count

        train_loss = loss_sum / max(item_count, 1)
        val_metrics, _ = evaluate_split(model, graph, "val", target_batch_size, num_hops, device, positive_class)
        if val_metrics["count"]:
            # Validation log loss is more stable than a single small split's F1.
            val_prob, val_labels, _ = predict_targets(model, graph, "val", target_batch_size, num_hops, device)
            val_loss = float(F.nll_loss(val_prob.clamp_min(1e-8).log(), val_labels))
        else:
            val_loss = train_loss
        record = {"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss, **val_metrics}
        history.append(record)
        if val_loss < best_val:
            best_val, best_epoch, stale = val_loss, epoch, 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_config": model.config.__dict__,
                    "epoch": epoch,
                    "seed": seed,
                    "split_seed": (model_metadata or {}).get("split_seed", 17),
                    "training_config": dict(training),
                    "model_metadata": model_metadata or {},
                    "financial_normalizer": financial_normalizer,
                },
                output_dir / "best.pt",
            )
        else:
            stale += 1
        if stale >= patience:
            break
    elapsed = time.perf_counter() - started
    checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics, test_groups = evaluate_split(model, graph, "test", target_batch_size, num_hops, device, positive_class)
    prediction_rows = _write_predictions(model, graph, output_dir, target_batch_size, num_hops, device)
    summary = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "elapsed_seconds": elapsed,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "test": test_metrics,
        "test_by_modality_coverage": test_groups["by_modality_coverage"],
        "test_by_relation_coverage": test_groups["by_relation_coverage"],
        "history": history,
        "predictions": prediction_rows,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _write_predictions(
    model: SMGAAdapter,
    graph: GraphBatch,
    output_dir: Path,
    batch_size: int,
    hops: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        probabilities, labels, owners = predict_targets(model, graph, split, batch_size, hops, device)
        for probs, label, owner in zip(probabilities.tolist(), labels.tolist(), owners.tolist()):
            rows.append(
                {
                    "company_id": graph.company_ids[owner],
                    "split": split,
                    "label": label,
                    "prediction": int(np.argmax(probs)),
                    "probabilities": probs,
                }
            )
    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("company_id", "split", "label", "prediction", "probabilities"))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "probabilities": json.dumps(row["probabilities"])})
    return rows


def load_checkpoint(path: str | Path, device: torch.device) -> SMGAAdapter:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = SMGAConfig(**checkpoint["model_config"])
    model = SMGAAdapter(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.financial_normalizer = checkpoint.get("financial_normalizer")
    model.model_metadata = checkpoint.get("model_metadata", {})
    model.training_config = checkpoint.get("training_config", {})
    return model
