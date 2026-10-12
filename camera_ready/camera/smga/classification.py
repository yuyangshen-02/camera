"""Fixed-budget binary Qwen training with genuine sample-weighted loss."""
from __future__ import annotations
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from .metrics import _binary_auc
from .data import incoming_k_hop_subgraph, RELATION_NAMES
from .engine import fit_financial_normalizer, apply_financial_normalizer, seed_everything
from .checkpointing import training_contract, save_recovery_checkpoint, load_recovery_checkpoint


def binary_metrics(labels, probabilities, threshold=.5):
    y = labels.detach().cpu().numpy()
    p = probabilities.detach().float().cpu().numpy()
    if p.shape != (len(y), 2) or not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("binary metrics require known binary labels and finite two-class probabilities")
    if not 0 < threshold < 1 or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=.01):
        raise ValueError("invalid probability or decision threshold")
    if not len(y):
        return {"count": 0, **{k: None for k in ["auroc", "auprc", "precision", "recall", "f1", "macro_f1", "accuracy"]},
                "confusion_matrix": [[0, 0], [0, 0]], "positive_class": 1, "threshold": threshold}
    pred = p[:, 1] >= threshold
    tp, fp = int(((y == 1) & pred).sum()), int(((y == 0) & pred).sum())
    tn, fn = int(((y == 0) & ~pred).sum()), int(((y == 1) & ~pred).sum())
    # Average precision integrates recall changes at distinct score thresholds,
    # so tied scores cannot acquire arbitrary row-order-dependent precision.
    order = np.argsort(-p[:, 1], kind="stable")
    positive = (y[order] == 1).astype(int)
    cumulative = np.cumsum(positive)
    ends = np.r_[np.flatnonzero(np.diff(p[order, 1]) != 0), len(y)-1]
    increments = np.diff(np.r_[0, cumulative[ends]])
    ap = float(np.sum(increments * cumulative[ends] / (ends + 1)) / max(1, tp+fn)) if tp+fn else None
    auc = _binary_auc(y, p[:, 1])
    f1 = 2*tp/max(1, 2*tp+fp+fn)
    return {"count": len(y), "positive_count": tp+fn, "negative_count": tn+fp,
            "auroc": auc if np.isfinite(auc) else None, "auprc": ap,
            "precision": tp/max(1, tp+fp), "recall": tp/max(1, tp+fn), "risk_recall": tp/max(1, tp+fn),
            "f1": f1, "macro_f1": (f1 + 2*tn/max(1, 2*tn+fp+fn))/2,
            "accuracy": (tp+tn)/len(y), "confusion_matrix": [[tn, fp], [fn, tp]],
            "confusion_matrix_order": "rows=true 0,1; columns=predicted 0,1", "positive_class": 1, "threshold": threshold}


def balanced_weights(graph):
    labels = graph.labels[graph.train_mask & graph.known_target_mask()]
    counts = torch.bincount(labels.cpu(), minlength=2)
    if len(counts) != 2 or not (counts > 0).all():
        raise ValueError("balanced binary loss requires both training classes")
    return len(labels)/(2*counts.double())


def weighted_ce(logits, labels, weights):
    if not labels.numel() or (labels < 0).any():
        raise ValueError("loss accepts only known target labels")
    losses = F.cross_entropy(logits.float(), labels, reduction="none")
    return (losses * weights.to(device=logits.device, dtype=losses.dtype)[labels]).mean()


def predict(model, graph, provider, split, batch_size, depth, device):
    from .qwen_engine import _predict
    return _predict(model, graph, provider, split, batch_size, depth, device)


def evaluate(model, graph, provider, split, batch_size, depth, device, threshold, cached=None):
    probabilities, labels, owners = cached if cached is not None else predict(model, graph, provider, split, batch_size, depth, device)
    groups = {"by_modality_coverage": {}, "by_relation_coverage": {}}
    for row, owner in enumerate(owners):
        modes = ["FTV"[m] for m in range(3) if ((graph.item_company == owner) & (graph.item_modality == m)).any()]
        relations = sorted(set(graph.edge_type[graph.edge_index[:, 1] == owner].tolist())) if graph.edge_index.numel() else []
        for kind, key in [("by_modality_coverage", "+".join(modes) or "empty"),
                          ("by_relation_coverage", "+".join(RELATION_NAMES[r] for r in relations) or "none")]:
            groups[kind].setdefault(key, []).append(row)
    groups = {kind: {key: binary_metrics(labels[rows], probabilities[rows], threshold) for key, rows in entries.items()}
              for kind, entries in groups.items()}
    return binary_metrics(labels, probabilities, threshold), groups


def train_fixed_binary(model, graph, provider, training, output_dir: Path, device, model_metadata=None):
    if graph.target_task != "classification" or graph.val_mask.any() or training.get("checkpoint_selection") != "final_epoch":
        raise ValueError("fixed binary protocol requires classification, no validation, final_epoch selection")
    if training.get("class_weighting") != "balanced":
        raise ValueError("binary protocol requires training-only balanced weights")
    epochs, batch_size, accumulation = [int(training.get(k, v)) for k, v in
                                        [("epochs", 15), ("batch_size", 1), ("gradient_accumulation_steps", 8)]]
    every = int(training.get("checkpoint_every_optimizer_steps", 50))
    threshold = float(training.get("decision_threshold", .5))
    if min(epochs, batch_size, accumulation, every) < 1 or not 0 < threshold < 1:
        raise ValueError("invalid fixed training settings")
    metadata = dict(model_metadata or {})
    name = metadata.get("target_name", "classification")
    seed_everything(int(training.get("seed", 17)))
    normalizer = fit_financial_normalizer(graph)
    weights = balanced_weights(graph)
    graph = apply_financial_normalizer(graph, normalizer)
    # Pilot limits targets only; the full frozen graph, labels used for weight
    # fitting and inherited training-only normalization remain intact.
    for key, mask_name in [("pilot_train_ids", "train_mask"), ("pilot_test_ids", "test_mask")]:
        if key in training:
            chosen = set(training[key])
            original = getattr(graph, mask_name)
            selected = torch.tensor([ident in chosen for ident in graph.company_ids])
            if int(selected.sum()) != len(chosen) or (selected & ~original).any():
                raise ValueError("pilot targets must belong to their inherited split")
            graph = replace(graph, **{mask_name: original & selected})
    rows = torch.nonzero(graph.train_mask & graph.known_target_mask()).flatten().tolist()
    if not rows or not (graph.test_mask & graph.known_target_mask()).any():
        raise ValueError("known training and test labels are required")
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(training.get("learning_rate", 1e-4)), weight_decay=float(training.get("weight_decay", .01)))
    output_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(int(training.get("seed", 17)))
    contract = training_contract(graph, training, model, metadata)
    recovery = output_dir / "latest_training_state.pt"
    first_epoch, steps, history, alignments = 1, 0, [], []
    resume = None
    started = time.perf_counter()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    if training.get("resume_from"):
        resume = load_recovery_checkpoint(Path(training["resume_from"]), model, optimizer, contract, device)
        first_epoch, steps = int(resume["epoch"]), int(resume["optimizer_steps"])
        history, alignments = resume["history"], resume["alignment_observed"]
        generator.set_state(resume["shuffle_generator_state"].cpu())
        started -= float(resume["elapsed_seconds"])
    if resume is not None:
        print(json.dumps({"stage":"classification_resumed","epoch":first_epoch,"optimizer_steps":steps,
                          "next_window_start":resume["next_window_start"],"training_contract":contract}),flush=True)
    def adapter_checkpoint(epoch):
        config = getattr(model, "smga_config", None) or getattr(getattr(model, "adapter", None), "config", None)
        names = {n for n,p in model.named_parameters() if p.requires_grad}
        return {"trainable_state_dict":{n:v.detach().cpu() for n,v in model.state_dict().items() if n in names},
                "target_name":name,"financial_normalizer":normalizer,"class_weights":weights,
                "epoch":epoch,"seed":int(training.get("seed",17)),"training_config":dict(training),
                "insert_layers":list(getattr(model,"insert_layers",[])),"marker_token_ids":getattr(model,"marker_token_ids",None),
                "adapter_config":config.__dict__ if config else None,"training_contract":contract,
                "model_metadata":{**metadata,"backbone_identifier":getattr(model,"backbone_identifier",None)}}
    for epoch in range(first_epoch, epochs+1):
        model.train()
        if resume is not None and epoch == first_epoch:
            shuffled, start_at = resume["shuffled"], int(resume["next_window_start"])
            total, count = float(resume["total_loss"]), int(resume["count"])
        else:
            shuffled = torch.tensor(rows)[torch.randperm(len(rows), generator=generator)].tolist()
            start_at, total, count = 0, 0., 0
        depth = int(training.get("graph_depth", getattr(model, "graph_depth", 1)))
        for start in range(start_at, len(rows), batch_size*accumulation):
            window = shuffled[start:start+batch_size*accumulation]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(window), batch_size):
                selected = window[offset:offset+batch_size]
                sub, mask = incoming_k_hop_subgraph(graph, selected, depth, "train")
                sub, mask = sub.to(device), mask.to(device)
                out = model(graph_batch=sub, **provider(sub))
                loss = weighted_ce(out["logits"][mask], sub.labels[mask], weights) + float(training.get("alignment_weight", .1))*out["alignment_loss"]
                if not torch.isfinite(loss): raise FloatingPointError("nonfinite weighted binary loss")
                (loss*len(selected)/len(window)).backward()
                finish = getattr(model, "finish_backward", None)
                if callable(finish): finish()
                total += float(loss.detach())*len(selected); count += len(selected)
                if sub.pairs.numel(): alignments.append(float(out["alignment_loss"].detach()))
            gradients = [p.grad for p in params if p.grad is not None]
            if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise FloatingPointError("absent or nonfinite classification gradients")
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step(); steps += 1
            progress = {"stage": "classification_training", "target_name": name, "epoch": epoch, "epochs": epochs,
                        "optimizer_steps": steps, "train_companies_completed": count, "train_companies_per_epoch": len(rows),
                        "running_weighted_loss": total/count, "gradients_finite": True,
                        "gradient_norm_before_clip": float(norm), "elapsed_seconds": time.perf_counter()-started}
            temporary = output_dir / "progress.json.tmp"
            temporary.write_text(json.dumps(progress, allow_nan=False), encoding="utf-8"); temporary.replace(output_dir / "progress.json")
            if steps == 1 or steps%10 == 0: print(json.dumps(progress), flush=True)
            if steps == 1 or steps%every == 0 or start+len(window) == len(rows):
                save_recovery_checkpoint(recovery, model, optimizer, contract,
                    {"epoch": epoch, "next_window_start": start+len(window), "shuffled": shuffled,
                     "total_loss": total, "count": count, "optimizer_steps": steps, "history": history,
                     "alignment_observed": alignments, "shuffle_generator_state": generator.get_state(),
                     "elapsed_seconds": time.perf_counter()-started, "financial_normalizer": normalizer,
                     "class_weights": weights, "target_name": name})
        history.append({"epoch": epoch, "weighted_ce_plus_alignment": total/count})
        epoch_path=output_dir / f"epoch_{epoch:02d}_qwen_adapter.pt"
        epoch_checkpoint=adapter_checkpoint(epoch)
        if epoch_path.exists():
            prior=torch.load(epoch_path,map_location="cpu",weights_only=True)
            if prior.get("training_contract")!=contract or any(not torch.equal(prior["trainable_state_dict"][k],v) for k,v in epoch_checkpoint["trainable_state_dict"].items()):
                raise ValueError("immutable epoch checkpoint conflicts with resumed state")
        else:
            temporary=epoch_path.with_suffix(".pt.tmp");torch.save(epoch_checkpoint,temporary);temporary.replace(epoch_path)
        print(json.dumps({"stage": "classification_epoch", **history[-1],"checkpoint_file":epoch_path.name}), flush=True)
    checkpoint=adapter_checkpoint(epochs)
    temporary = output_dir / "final_qwen_adapter.pt.tmp"
    torch.save(checkpoint, temporary); temporary.replace(output_dir / "final_qwen_adapter.pt")
    progress={"stage":"classification_evaluation","target_name":name,"epoch":epochs,"epochs":epochs,
              "optimizer_steps":steps,"gradients_finite":True,"elapsed_seconds":time.perf_counter()-started}
    (output_dir/"progress.json").write_text(json.dumps(progress),encoding="utf-8")
    print(json.dumps(progress),flush=True)
    test_predictions=predict(model, graph, provider, "test", batch_size, depth, device)
    test, groups = evaluate(model, graph, provider, "test", batch_size, depth, device, threshold, cached=test_predictions)
    predictions = []
    for split in ["train", "test"]:
        probabilities, labels, owners = test_predictions if split == "test" else predict(model, graph, provider, split, batch_size, depth, device)
        predictions.extend({"company_id": graph.company_ids[o], "split": split, "target_name": name,
                            "label": y, "risk_probability": p[1], "prediction": int(p[1]>=threshold)}
                           for o,y,p in zip(owners,labels.tolist(),probabilities.tolist()))
    with (output_dir / "predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(predictions[0])); writer.writeheader(); writer.writerows(predictions)
    summary = {"target_task":"classification", "target_name":name, "selected_epoch":epochs, "best_epoch":epochs,
               "checkpoint_selection":"final_epoch", "checkpoint_file":"final_qwen_adapter.pt", "training_contract":contract,
               "class_weights":weights.tolist(), "threshold":threshold, "optimizer_steps":steps,
               "gradients_finite":True, "test":test, "test_by_modality_coverage":groups["by_modality_coverage"],
               "test_by_relation_coverage":groups["by_relation_coverage"], "history":history,"predictions":predictions,
               "training_alignment_losses_with_pairs":alignments,"financial_normalizer_scope":"full inherited training companies",
               "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
               "elapsed_seconds":time.perf_counter()-started,"resumed_from":training.get("resume_from"),
               "model_metadata":metadata, "recovery_checkpoint":str(recovery)}
    (output_dir / "metrics.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False), encoding="utf-8")
    return summary
