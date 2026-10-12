"""Continuous-score Qwen training/evaluation, with training-only target scaling."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import incoming_k_hop_subgraph, RELATION_NAMES
from .engine import fit_financial_normalizer, apply_financial_normalizer, seed_everything
from .checkpointing import training_contract, save_recovery_checkpoint, load_recovery_checkpoint


def regression_metrics(actual: torch.Tensor, predicted: torch.Tensor, target_scale: float | None = None) -> dict:
    actual, predicted = actual.detach().cpu().double().flatten(), predicted.detach().cpu().double().flatten()
    if actual.shape != predicted.shape or not torch.isfinite(actual).all() or not torch.isfinite(predicted).all():
        raise ValueError("regression metrics require equally sized finite targets and predictions")
    if not actual.numel():
        result = {"count": 0, "mae": None, "rmse": None, "r2": None}
        if target_scale is not None:
            result.update(normalized_mae=None, normalized_rmse=None)
        return result
    error = predicted - actual
    variance = (actual - actual.mean()).square().sum()
    result = {"count": actual.numel(), "mae": error.abs().mean().item(),
            "rmse": error.square().mean().sqrt().item(),
            "r2": 1 - error.square().sum().item() / variance.item() if variance > 0 else None}
    if target_scale is not None:
        if not math.isfinite(target_scale) or target_scale <= 0:
            raise ValueError("target scale must be finite and positive")
        result.update(normalized_mae=result["mae"] / target_scale, normalized_rmse=result["rmse"] / target_scale)
    return result


def prediction_record(company_id: str, split: str, target_name: str, actual: float, predicted: float) -> dict:
    row = {"company_id": company_id, "split": split, "target_name": target_name,
           "target_value": actual, "predicted_value": predicted}
    if target_name == "zchina_2025":
        row.update(target_zchina=actual, predicted_zchina=predicted)
    return row


def fit_target_normalizer(graph) -> dict:
    rows = graph.train_mask & graph.known_target_mask()
    values = graph.target_values[rows].double()
    if not values.numel():
        raise ValueError("no finite training targets")
    scale = values.std(unbiased=False)
    return {"mean": values.mean().cpu(), "scale": (scale if scale > 1e-8 else scale.new_tensor(1.)).cpu(),
            "count": int(values.numel())}


def targets(graph, split):
    mask = {"train": graph.train_mask, "val": graph.val_mask, "test": graph.test_mask}[split]
    return torch.nonzero(mask & graph.known_target_mask(), as_tuple=False).flatten().tolist()


def predict(model, graph, provider, split, batch_size, depth, device, normalizer):
    rows = targets(graph, split)
    # map_location may restore checkpoint statistics onto CUDA. Scalar values
    # keep inverse scaling independent of the prediction/reporting device.
    mean, scale = float(normalizer["mean"]), float(normalizer["scale"])
    predictions, actual, owners = [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            selected = rows[start:start + batch_size]
            sub, mask = incoming_k_hop_subgraph(graph, selected, depth, split)
            sub, mask = sub.to(device), mask.to(device)
            output = model(graph_batch=sub, **provider(sub))
            value = output["predictions"][mask].double().cpu()
            value = value * scale + mean
            predictions.append(value)
            actual.append(sub.target_values[mask].double().cpu())
            owners.extend(selected)
    if not predictions:
        return torch.empty(0, dtype=torch.float64), torch.empty(0, dtype=torch.float64), []
    return torch.cat(predictions), torch.cat(actual), owners


def evaluate(model, graph, provider, split, batch_size, depth, device, normalizer):
    if device.type == "cuda": torch.cuda.synchronize(device)
    started = time.perf_counter()
    pred, actual, owners = predict(model, graph, provider, split, batch_size, depth, device, normalizer)
    if device.type == "cuda": torch.cuda.synchronize(device)
    metrics = regression_metrics(actual, pred, float(normalizer["scale"]))
    metrics.update(split=split, inference_ms_per_company=1000 * (time.perf_counter() - started) / len(owners) if owners else None)
    groups = {"by_modality_coverage": {}, "by_relation_coverage": {}}
    for i, owner in enumerate(owners):
        modes = ["FTV"[m] for m in range(3) if ((graph.item_company == owner) & (graph.item_modality == m)).any()]
        rels = sorted(set(graph.edge_type[graph.edge_index[:, 1] == owner].tolist())) if graph.edge_index.numel() else []
        for kind, key in [("by_modality_coverage", "+".join(modes) or "empty"),
                          ("by_relation_coverage", "+".join(RELATION_NAMES[r] for r in rels) or "none")]:
            groups[kind].setdefault(key, []).append(i)
    for kind in groups:
        groups[kind] = {key: regression_metrics(actual[indices], pred[indices], float(normalizer["scale"])) for key, indices in groups[kind].items()}
    return metrics, groups


def train_qwen_regression(model, graph, provider, training, output_dir: Path, device, model_metadata=None):
    if graph.target_task != "regression":
        raise ValueError("regression training requires explicit continuous targets")
    model_metadata = dict(model_metadata or {})
    target_name = model_metadata.setdefault("target_name", "zchina_2025")
    epochs, batch_size, accumulation, patience = [int(training.get(k, d)) for k, d in
        [("epochs", 30), ("batch_size", 1), ("gradient_accumulation_steps", 1), ("patience", 5)]]
    if min(epochs, batch_size, accumulation, patience) < 1:
        raise ValueError("training counts must be positive")
    stop_after_epoch = int(training.get("stop_after_epoch", epochs))
    if not 1 <= stop_after_epoch <= epochs:
        raise ValueError("stop_after_epoch must be between 1 and configured epochs")
    adapter_config = getattr(getattr(model, "adapter", None), "config", None)
    depth = int(training.get("graph_depth", getattr(model, "graph_depth", getattr(adapter_config, "graph_depth", 1))))
    seed = int(training.get("seed", 17))
    seed_everything(seed)
    financial_normalizer = fit_financial_normalizer(graph)
    target_normalizer = fit_target_normalizer(graph)
    graph = apply_financial_normalizer(graph, financial_normalizer)
    rows = targets(graph, "train")
    if not rows or not targets(graph, "test"):
        raise ValueError("regression requires scored training and test companies")
    selection = training.get("checkpoint_selection", "validation_rmse" if targets(graph, "val") else "final_epoch")
    if selection not in {"validation_rmse", "final_epoch"}:
        raise ValueError("checkpoint_selection must be validation_rmse or final_epoch")
    use_validation = selection == "validation_rmse"
    if use_validation and not targets(graph, "val"):
        raise ValueError("validation checkpoint selection requires a validation split")
    checkpoint_file = "best_qwen_adapter.pt" if use_validation else "final_qwen_adapter.pt"
    recovery_every = int(training.get("checkpoint_every_optimizer_steps", 0 if use_validation else 50))
    if recovery_every < 0:
        raise ValueError("checkpoint_every_optimizer_steps must be non-negative")
    resume_from = training.get("resume_from")
    if resume_from and use_validation:
        raise ValueError("recovery resume currently supports fixed final_epoch training")
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(training.get("learning_rate", 1e-4)), weight_decay=float(training.get("weight_decay", .01)))
    output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, stale, history = math.inf, 0, 0, []
    optimizer_steps, gradient_checked = 0, False
    alignment_observed = []
    started = time.perf_counter()
    contract = training_contract(graph, training, model, model_metadata)
    recovery_path = output_dir / "latest_training_state.pt"
    resume, first_epoch = None, 1
    if resume_from:
        resume = load_recovery_checkpoint(Path(resume_from), model, optimizer, contract, device)
        first_epoch = int(resume["epoch"])
        optimizer_steps = int(resume["optimizer_steps"])
        gradient_checked = optimizer_steps > 0
        history = resume["history"]
        alignment_observed = resume["alignment_observed"]
        generator.set_state(resume["shuffle_generator_state"].cpu())
        started -= float(resume["elapsed_seconds"])
        print(json.dumps({"stage": "regression_resumed", "epoch": first_epoch,
                          "next_window_start": resume["next_window_start"],
                          "optimizer_steps": optimizer_steps, "resume_from": str(resume_from)}), flush=True)
    for epoch in range(first_epoch, stop_after_epoch + 1):
        model.train()
        if resume is not None and epoch == first_epoch:
            shuffled = resume["shuffled"]
            total, count = float(resume["total_loss"]), int(resume["count"])
            next_start = int(resume["next_window_start"])
        else:
            shuffled = torch.tensor(rows)[torch.randperm(len(rows), generator=generator)].tolist()
            total, count, next_start = 0., 0, 0
        for start in range(next_start, len(rows), batch_size * accumulation):
            window = shuffled[start:start + batch_size * accumulation]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(window), batch_size):
                selected = window[offset:offset + batch_size]
                sub, mask = incoming_k_hop_subgraph(graph, selected, depth, "train")
                sub, mask = sub.to(device), mask.to(device)
                output = model(graph_batch=sub, **provider(sub))
                predicted = output["predictions"][mask]
                actual = sub.target_values[mask].to(predicted.dtype)
                normalized = (actual - target_normalizer["mean"].to(device=device, dtype=predicted.dtype)) / target_normalizer["scale"].to(device=device, dtype=predicted.dtype)
                loss = F.mse_loss(predicted, normalized) + float(training.get("alignment_weight", .1)) * output["alignment_loss"]
                if sub.pairs.numel():
                    alignment_observed.append(float(output["alignment_loss"].detach()))
                if not torch.isfinite(loss): raise FloatingPointError("non-finite regression loss")
                (loss * len(selected) / len(window)).backward()
                finish = getattr(model, "finish_backward", None)
                if callable(finish): finish()
                total += float(loss.detach()) * len(selected)
                count += len(selected)
            gradients = [p.grad for p in params if p.grad is not None]
            if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise FloatingPointError("regression gradients are absent or nonfinite")
            gradient_checked = True
            gradient_norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            optimizer_steps += 1
            progress = {"stage": "regression_training", "target_name": target_name, "epoch": epoch, "epochs": stop_after_epoch,
                        "train_companies_completed": count, "train_companies_per_epoch": len(rows),
                        "optimizer_steps": optimizer_steps, "gradients_finite": True,
                        "gradient_norm_before_clip": float(gradient_norm),
                        "running_normalized_loss": total / count,
                        "elapsed_seconds": time.perf_counter() - started,
                        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
            progress_path = output_dir / "progress.json.tmp"
            progress_path.write_text(json.dumps(progress, ensure_ascii=False, allow_nan=False))
            progress_path.replace(output_dir / "progress.json")
            if optimizer_steps == 1 or optimizer_steps % 10 == 0:
                print(json.dumps(progress), flush=True)
            if recovery_every and not use_validation and (optimizer_steps == 1 or optimizer_steps % recovery_every == 0 or start + len(window) == len(rows)):
                save_recovery_checkpoint(recovery_path, model, optimizer, contract,
                    {"target_name": target_name, "epoch": epoch, "next_window_start": start + len(window), "shuffled": shuffled,
                     "total_loss": total, "count": count, "optimizer_steps": optimizer_steps,
                     "history": history, "alignment_observed": alignment_observed,
                     "shuffle_generator_state": generator.get_state(),
                     "elapsed_seconds": time.perf_counter() - started,
                     "financial_normalizer": financial_normalizer, "target_normalizer": target_normalizer})
                print(json.dumps({"stage": "recovery_checkpoint", "epoch": epoch,
                                  "optimizer_steps": optimizer_steps, "next_window_start": start + len(window),
                                  "path": str(recovery_path)}), flush=True)
        val = evaluate(model, graph, provider, "val", batch_size, depth, device, target_normalizer)[0] if use_validation else None
        history.append({"epoch": epoch, "train_normalized_mse_plus_alignment": total / count, "validation": val})
        print(json.dumps({"stage": "regression_epoch", **history[-1]}), flush=True)
        save_selected = val["rmse"] < best if use_validation else epoch == stop_after_epoch
        if save_selected:
            best, best_epoch, stale = (val["rmse"] if val else None), epoch, 0
            config = getattr(model, "smga_config", None) or getattr(getattr(model, "adapter", None), "config", None)
            trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
            torch.save({"trainable_state_dict": {n: v.detach().cpu() for n, v in model.state_dict().items() if n in trainable_names},
                        "target_name": target_name, "financial_normalizer": financial_normalizer, "target_normalizer": target_normalizer,
                        "epoch": epoch, "seed": seed, "split_seed": int(training.get("split_seed", 17)), "graph_depth": depth,
                        "model_class": type(model).__name__, "training_config": dict(training),
                        "insert_layers": list(getattr(model, "insert_layers", [])), "marker_token_ids": getattr(model, "marker_token_ids", None),
                        "adapter_config": config.__dict__ if config else None,
                        "model_metadata": {**(model_metadata or {}), "backbone_identifier": getattr(model, "backbone_identifier", None),
                                           "target_task": "regression", "loss": "training-standardized MSE + alignment",
                                           "checkpoint_selection": selection,
                                           "selection_metric": f"validation RMSE in original {target_name} units" if use_validation else "predeclared final epoch; no validation or test-based selection"}},
                       output_dir / checkpoint_file)
        elif use_validation:
            stale += 1
        if use_validation and stale >= patience: break
    checkpoint = torch.load(output_dir / checkpoint_file, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["trainable_state_dict"], strict=False)
    model.target_normalizer = target_normalizer
    test, groups = evaluate(model, graph, provider, "test", batch_size, depth, device, target_normalizer)
    predictions = []
    for split in ["train", "val", "test"]:
        pred, actual, owners = predict(model, graph, provider, split, batch_size, depth, device, target_normalizer)
        predictions.extend(prediction_record(graph.company_ids[o], split, target_name, y, p)
                           for o, y, p in zip(owners, actual.tolist(), pred.tolist()))
    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["company_id", "split", "target_name", "target_value", "predicted_value"]
        if target_name == "zchina_2025":
            fields += ["target_zchina", "predicted_zchina"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(predictions)
    test_actual = actual  # The final prediction split above is test.
    summary = {"target_task": "regression", "target_name": target_name,
               "configured_epochs": epochs, "stopped_after_epoch": best_epoch if best_epoch else stop_after_epoch,
               "target_normalizer": {"mean": float(target_normalizer["mean"]), "scale": float(target_normalizer["scale"]), "count": target_normalizer["count"]},
               "model_metadata": model_metadata, "best_epoch": best_epoch, "selected_epoch": best_epoch,
               "best_validation_rmse": best, "checkpoint_selection": selection, "checkpoint_file": checkpoint_file,
               "test": test, "test_by_modality_coverage": groups["by_modality_coverage"], "test_by_relation_coverage": groups["by_relation_coverage"],
               "train_mean_baseline_test": regression_metrics(test_actual, torch.full_like(test_actual, target_normalizer["mean"].item()), float(target_normalizer["scale"])),
               "elapsed_seconds": time.perf_counter() - started, "trainable_parameters": sum(p.numel() for p in params),
               "optimizer_steps": optimizer_steps, "gradients_finite": gradient_checked,
               "resumed_from": str(resume_from) if resume_from else None,
               "recovery_checkpoint": str(recovery_path) if recovery_path.exists() else None,
               "training_alignment_losses_with_pairs": alignment_observed,
               "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
               "history": history, "predictions": predictions}
    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return summary
