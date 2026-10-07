"""Train and evaluate QwenSMGA using a project-specific processor collator."""

from __future__ import annotations

import csv
import gc
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .data import GraphBatch, RELATION_NAMES, incoming_k_hop_subgraph
from .engine import apply_financial_normalizer, classification_metrics, fit_financial_normalizer, seed_everything
from .adapter import SMGAAdapter, SMGAConfig
from .baselines import QwenLoRAClassifier, QwenOutputGraph
from .qwen import QwenSMGA

BatchProvider = Callable[[GraphBatch], Mapping[str, Any]]


def _targets(batch: GraphBatch, split: str) -> list[int]:
    mask = {"train": batch.train_mask, "val": batch.val_mask, "test": batch.test_mask}[split]
    return torch.nonzero(mask & (batch.labels >= 0), as_tuple=False).flatten().tolist()


def _predict(
    model: nn.Module,
    graph: GraphBatch,
    provider: BatchProvider,
    split: str,
    batch_size: int,
    graph_depth: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    targets = _targets(graph, split)
    probabilities, labels, owners = [], [], []
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(targets), batch_size):
            rows = targets[offset : offset + batch_size]
            sub, target_mask = incoming_k_hop_subgraph(graph, rows, graph_depth, split)
            sub = sub.to(device)
            output = model(graph_batch=sub, **provider(sub))
            selected = torch.nonzero(target_mask, as_tuple=False).flatten().to(output["logits"].device)
            probabilities.append(output["probabilities"][selected].float().cpu())
            labels.append(sub.labels[selected].cpu())
            owners.extend(rows)
    if not probabilities:
        classifier = getattr(model, "classifier", None)
        config = getattr(getattr(model, "adapter", None), "config", None)
        classes = getattr(classifier, "out_features", getattr(config, "num_classes", 2))
        return torch.empty((0, classes)), torch.empty(0, dtype=torch.long), []
    return torch.cat(probabilities), torch.cat(labels), owners


def _evaluate(
    model: nn.Module,
    graph: GraphBatch,
    provider: BatchProvider,
    split: str,
    batch_size: int,
    graph_depth: int,
    device: torch.device,
    positive_class: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    probabilities, labels, owners = _predict(model, graph, provider, split, batch_size, graph_depth, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metrics = classification_metrics(labels, probabilities, positive_class)
    metrics["split"] = split
    metrics["inference_ms_per_company"] = 1000.0 * (time.perf_counter() - started) / metrics["count"] if metrics["count"] else None
    modality_groups: dict[str, dict[str, list[Any]]] = {}
    relation_groups: dict[str, dict[str, list[Any]]] = {}
    for row, company in enumerate(owners):
        modalities = [
            "F" if modality == 0 else "T" if modality == 1 else "V"
            for modality in range(3)
            if bool(((graph.item_company == company) & (graph.item_modality == modality)).any())
        ]
        key = "+".join(modalities) or "empty"
        modality_groups.setdefault(key, {"labels": [], "probabilities": []})
        modality_groups[key]["labels"].append(int(labels[row]))
        modality_groups[key]["probabilities"].append(probabilities[row])
        incoming_types = sorted(
            set(graph.edge_type[graph.edge_index[:, 1] == company].tolist())
        ) if graph.edge_index.numel() else []
        relation_key = "+".join(RELATION_NAMES[relation] for relation in incoming_types) or "none"
        relation_groups.setdefault(relation_key, {"labels": [], "probabilities": []})
        relation_groups[relation_key]["labels"].append(int(labels[row]))
        relation_groups[relation_key]["probabilities"].append(probabilities[row])
    reduced = {
        "by_modality_coverage": {
            key: classification_metrics(torch.tensor(value["labels"]), torch.stack(value["probabilities"]), positive_class)
            for key, value in modality_groups.items()
        },
        "by_relation_coverage": {
            key: classification_metrics(torch.tensor(value["labels"]), torch.stack(value["probabilities"]), positive_class)
            for key, value in relation_groups.items()
        },
    }
    return metrics, reduced


def train_qwen(
    model: nn.Module,
    graph: GraphBatch,
    batch_provider: BatchProvider,
    training: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    model_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train QwenSMGA with exact graph neighborhoods and provider-built inputs.

    `batch_provider` receives each graph sub-batch and returns the matching
    Qwen AutoProcessor tensors, including one sequence per company in order.
    """
    if graph.target_task == "regression":
        from .regression import train_qwen_regression
        return train_qwen_regression(model, graph, batch_provider, training, output_dir, device, model_metadata)
    epochs = int(training.get("epochs", 50))
    batch_size = int(training.get("batch_size", 1))
    accumulation_steps = int(training.get("gradient_accumulation_steps", 1))
    patience = int(training.get("patience", 8))
    default_depth = getattr(model, "graph_depth", getattr(getattr(model, "adapter", None), "config", None))
    if not isinstance(default_depth, int):
        default_depth = default_depth.graph_depth
    graph_depth = int(training.get("graph_depth", default_depth))
    align_weight = float(training.get("alignment_weight", 0.1))
    positive_class = int(training.get("positive_class", 1))
    seed = int(training.get("seed", 17))
    if min(epochs, batch_size, accumulation_steps, patience) < 1:
        raise ValueError("epochs, batch_size, gradient_accumulation_steps and patience must be positive")
    seed_everything(seed)
    normalizer = fit_financial_normalizer(graph)
    graph = apply_financial_normalizer(graph, normalizer)
    train_rows = _targets(graph, "train")
    if not train_rows:
        raise ValueError("no labeled training companies were provided")
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("the selected Qwen experiment has no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(training.get("learning_rate", 1e-4)),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rng = torch.Generator().manual_seed(seed)
    best_val, best_epoch, stale = float("inf"), 0, 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = torch.tensor(train_rows)[torch.randperm(len(train_rows), generator=rng)].tolist()
        total_loss, total_count = 0.0, 0
        window_size = batch_size * accumulation_steps
        for offset in range(0, len(shuffled), window_size):
            micro_batches = [
                shuffled[start : start + batch_size]
                for start in range(offset, min(offset + window_size, len(shuffled)), batch_size)
            ]
            window_target_count = sum(map(len, micro_batches))
            optimizer.zero_grad(set_to_none=True)
            for targets in micro_batches:
                sub, target_mask = incoming_k_hop_subgraph(graph, targets, graph_depth, "train")
                sub, target_mask = sub.to(device), target_mask.to(device)
                output = model(graph_batch=sub, **batch_provider(sub))
                risk_loss = F.cross_entropy(output["logits"][target_mask], sub.labels[target_mask])
                loss = risk_loss + align_weight * output["alignment_loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite QwenSMGA loss")
                (loss * (len(targets) / window_target_count)).backward()
                finish_backward = getattr(model, "finish_backward", None)
                if callable(finish_backward):
                    finish_backward()
                count = int(target_mask.sum())
                total_loss += float(loss.detach()) * count
                total_count += count
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
        train_loss = total_loss / max(1, total_count)
        val_metrics, _ = _evaluate(model, graph, batch_provider, "val", batch_size, graph_depth, device, positive_class)
        val_prob, val_labels, _ = _predict(model, graph, batch_provider, "val", batch_size, graph_depth, device)
        val_loss = float(F.nll_loss(val_prob.clamp_min(1e-8).log(), val_labels)) if val_labels.numel() else train_loss
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss, **val_metrics})
        if val_loss < best_val:
            best_val, best_epoch, stale = val_loss, epoch, 0
            trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
            state = {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
                if name in trainable_names
            }
            metadata = {
                "backbone_identifier": getattr(model, "backbone_identifier", None),
                **(model_metadata or {}),
            }
            torch.save(
                {
                    "trainable_state_dict": state,
                    "financial_normalizer": normalizer,
                    "epoch": epoch,
                    "seed": seed,
                    "split_seed": int(training.get("split_seed", (model_metadata or {}).get("split_seed", 17))),
                    "graph_depth": graph_depth,
                    "model_class": type(model).__name__,
                    "training_config": dict(training),
                    "insert_layers": list(model.insert_layers),
                    "marker_token_ids": getattr(model, "marker_token_ids", None),
                    "adapter_config": (
                        model.smga_config.__dict__
                        if getattr(model, "smga_config", None) is not None
                        else model.adapter.config.__dict__
                        if getattr(model, "adapter", None) is not None
                        else None
                    ),
                    "model_metadata": metadata,
                },
                output_dir / "best_qwen_adapter.pt",
            )
        else:
            stale += 1
        if stale >= patience:
            break
    best_checkpoint = torch.load(output_dir / "best_qwen_adapter.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["trainable_state_dict"], strict=False)
    test_metrics, test_groups = _evaluate(model, graph, batch_provider, "test", batch_size, graph_depth, device, positive_class)
    prediction_rows: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        probabilities, labels, owners = _predict(model, graph, batch_provider, split, batch_size, graph_depth, device)
        for probability, label, owner in zip(probabilities.tolist(), labels.tolist(), owners):
            prediction_rows.append(
                {
                    "company_id": graph.company_ids[owner],
                    "split": split,
                    "label": label,
                    "prediction": int(torch.tensor(probability).argmax()),
                    "probabilities": probability,
                }
            )
    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("company_id", "split", "label", "prediction", "probabilities"))
        writer.writeheader()
        for row in prediction_rows:
            writer.writerow({**row, "probabilities": json.dumps(row["probabilities"])})
    summary = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "elapsed_seconds": time.perf_counter() - started,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "gradient_accumulation_steps": accumulation_steps,
        "test": test_metrics,
        "test_by_modality_coverage": test_groups["by_modality_coverage"],
        "test_by_relation_coverage": test_groups["by_relation_coverage"],
        "history": history,
        "predictions": prediction_rows,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_qwen_adapter_checkpoint(model: nn.Module, path: str | Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("model_class") not in (None, type(model).__name__):
        raise ValueError(f"checkpoint is for {checkpoint['model_class']}, not {type(model).__name__}")
    saved_layers = checkpoint.get("insert_layers")
    if saved_layers is not None and list(saved_layers) != list(getattr(model, "insert_layers", [])):
        raise ValueError("checkpoint insertion layers do not match this Qwen model")
    adapter_config = getattr(model, "smga_config", None)
    if adapter_config is None:
        adapter_config = getattr(getattr(model, "adapter", None), "config", None)
    saved_config = checkpoint.get("adapter_config")
    if saved_config is not None and adapter_config is not None and saved_config != adapter_config.__dict__:
        raise ValueError("checkpoint SMGA configuration does not match this model")
    saved_backbone = checkpoint.get("model_metadata", {}).get("backbone_identifier")
    current_backbone = getattr(model, "backbone_identifier", None)
    if saved_backbone and current_backbone and saved_backbone != current_backbone:
        raise ValueError("checkpoint Qwen backbone identifier does not match the loaded backbone")
    saved_markers = checkpoint.get("marker_token_ids")
    current_markers = getattr(model, "marker_token_ids", None)
    if saved_markers is not None and tuple(saved_markers) != current_markers:
        raise ValueError("bind the checkpoint's company and decision marker tokens before loading its adapter")
    missing, unexpected = model.load_state_dict(checkpoint["trainable_state_dict"], strict=False)
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    loaded_names = set(model.state_dict()) - set(missing)
    if not trainable_names.issubset(loaded_names):
        raise ValueError("checkpoint is missing trainable QwenSMGA parameters")
    if unexpected:
        raise ValueError(f"unexpected trainable parameters in checkpoint: {unexpected}")
    model.financial_normalizer = checkpoint.get("financial_normalizer")
    model.target_normalizer = checkpoint.get("target_normalizer")
    model.model_metadata = checkpoint.get("model_metadata", {})
    model.training_config = checkpoint.get("training_config", {})
    return model


def run_qwen_comparison_suite(
    backbone_factory: Callable[[], nn.Module],
    graph: GraphBatch,
    batch_provider: BatchProvider,
    config: SMGAConfig,
    insert_layers: list[int],
    training: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    model_metadata: dict[str, Any] | None = None,
    lora_rank: int = 8,
    marker_token_ids: tuple[int, int] | None = None,
    gradient_checkpointing: bool = False,
) -> dict[str, Any]:
    """Train comparable Qwen-SMGA, read/write MLP, LoRA and output-graph runs.

    The factory must return a fresh, locally loaded Qwen backbone on each call.
    Models run sequentially so one 7B checkpoint is resident at a time. All
    variants share the same graph splits, model seed and processor callback.
    """
    if len(insert_layers) != config.num_insertions:
        raise ValueError("insert_layers must match SMGAConfig.num_insertions")
    output_dir.mkdir(parents=True, exist_ok=True)
    def bind_markers(model: nn.Module) -> nn.Module:
        if marker_token_ids is not None:
            setter = getattr(model, "set_marker_token_ids", None)
            if callable(setter):
                setter(marker_token_ids)
        return model

    builders: dict[str, Callable[[], nn.Module]] = {
        "qwen_smga": lambda: bind_markers(
            QwenSMGA(backbone_factory(), SMGAAdapter(config), insert_layers, gradient_checkpointing)
        ),
        "read_write_mlp": lambda: bind_markers(
            QwenSMGA(
                backbone_factory(),
                SMGAAdapter(replace(config, use_graph_relations=False)),
                insert_layers,
                gradient_checkpointing,
            )
        ),
        "qwen_lora": lambda: bind_markers(
            QwenLoRAClassifier(backbone_factory(), config.num_classes, rank=lora_rank, alpha=2.0 * lora_rank, prediction_task=config.prediction_task)
        ),
        "output_graph": lambda: bind_markers(
            QwenOutputGraph(backbone_factory(), SMGAAdapter(replace(config, num_insertions=1)))
        ),
    }
    summaries: dict[str, Any] = {}
    for name, build_model in builders.items():
        seed_everything(int(training.get("seed", 17)))
        model = build_model()
        try:
            summaries[name] = train_qwen(
                model,
                graph,
                batch_provider,
                training,
                output_dir / name,
                device,
                model_metadata={**(model_metadata or {}), "comparison": name},
            )
        finally:
            close = getattr(model, "close", None)
            if callable(close):
                close()
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    report = {
        name: {
            "test": result["test"],
            "best_epoch": result["best_epoch"],
            "trainable_parameters": result["trainable_parameters"],
            "run_dir": str(output_dir / name),
        }
        for name, result in summaries.items()
    }
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
