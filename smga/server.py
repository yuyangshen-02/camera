"""Runnable preparation, processor validation, GPU smoke test and Qwen training."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch

from .adapter import SMGAAdapter, SMGAConfig
from .data import FINANCE, TEXT, VISION, incoming_k_hop_subgraph
from .processor import EvidenceProcessor, COMPANY_MARKER, DECISION_MARKER
from .qwen import QwenSMGA
from .qwen_engine import train_qwen
from .store import load_graph_json
from .cli import _read_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["validate", "smoke", "pilot", "train"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="alternate experiment TOML, e.g. a dense-neighborhood memory profile")
    parser.add_argument("--dataset", choices=["strict", "interface"])
    parser.add_argument("--dataset-file", type=Path, help="explicit prepared JSON, including the merged exploratory dataset")
    parser.add_argument("--experiment-mode", choices=["strict", "exploratory"], default="strict")
    parser.add_argument("--resume", type=Path, help="resume fixed final_epoch training from a recovery checkpoint")
    parser.add_argument("--target", help="company ID to probe with its exact neighborhood")
    parser.add_argument("--backbone", default="Qwen2-VL-7B-Instruct")
    args = parser.parse_args()
    root = args.root.resolve()
    args.dataset = args.dataset or ("interface" if args.action == "pilot" else "strict")
    config_path = (args.config or root / "configs/experiment.toml").resolve()
    config = _read_config(config_path)
    model_config = config.get("model", {})
    processor_config = config.get("processor", {})
    path = args.dataset_file.resolve() if args.dataset_file else root / "data/prepared" / f"dataset_{args.dataset}.json"
    raw = json.loads(path.read_text())
    graph = load_graph_json(path, hidden_size=3584)
    metadata = raw["data"]
    task = metadata.get("target_task", "classification")
    if model_config.get("prediction_task", task) != task:
        raise ValueError("dataset target task does not match experiment configuration")
    pilot_dir = None
    if args.action == "pilot":
        from .pilot import prepare_pilot
        pilot_dir = root / "runs" / ("pilot-zchina-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        path = prepare_pilot(root, raw, graph, pilot_dir, int(model_config.get("graph_depth", 1)))
        raw = json.loads(path.read_text())
        metadata = raw["data"]
        graph = load_graph_json(path, hidden_size=3584)
        print(json.dumps({"stage": "pilot_prepared", "run_dir": str(pilot_dir),
                          "manifest": json.loads((pilot_dir / "pilot_manifest.json").read_text())}), flush=True)
    if args.action == "train":
        exploratory = args.experiment_mode == "exploratory"
        if exploratory and (metadata.get("mode") != "exploratory" or metadata.get("historical_evaluation") is not False):
            raise ValueError("exploratory training requires the explicitly exploratory prepared dataset")
        if not exploratory and any(c.get("roster_status") != "listed_before_cutoff" for c in raw["companies"]):
            raise ValueError("company listing dates need verification before the historical company roster is fixed")
        if not exploratory and (metadata.get("training_allowed") is not True or metadata.get("unverified_records", 0)):
            raise ValueError("formal training requires strictly verified historical inputs; interface dataset is for format tests only")
        if not graph.train_mask.any() or not graph.test_mask.any():
            raise ValueError("scored training and test companies are required")
        if exploratory and (graph.val_mask.any() or config.get("training", {}).get("checkpoint_selection") != "final_epoch"):
            raise ValueError("80/20 exploratory training requires no validation split and final_epoch selection")
        if task == "classification" and set(graph.labels[graph.labels >= 0].tolist()) != {0, 1}:
            raise ValueError("binary risk training requires verified positive events and verified negative outcome coverage")
        if not (graph.item_modality == FINANCE).any():
            raise ValueError("historically verified finance inputs are missing")
        if not (graph.item_modality == TEXT).any():
            raise ValueError("historically verified news/text inputs are missing")
        if not graph.edge_index.numel():
            raise ValueError("historically verified company relations are missing")
    from transformers import AutoConfig, AutoProcessor, Qwen2VLForConditionalGeneration
    model_path = root / "models" / args.backbone
    hf_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if hf_config.model_type != "qwen2_vl":
        raise ValueError(f"this experiment requires qwen2_vl, got {hf_config.model_type}")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False,
        min_pixels=int(processor_config.get("min_visual_tokens", 64))*28*28,
        max_pixels=(64 if args.action == "pilot" else int(processor_config.get("max_visual_tokens", 256)))*28*28)
    provider = EvidenceProcessor(processor,
        max_sequence_tokens=int(processor_config.get("max_sequence_tokens", 2048)),
        max_batch_tokens=int(processor_config.get("max_batch_tokens", 65536)),
        chunk_token_budget=processor_config.get("chunk_token_budget"))
    insert_layers = list(model_config.get("insert_layers", [14]))
    cfg = SMGAConfig(financial_fields=metadata["financial_fields"], hidden_size=hf_config.text_config.hidden_size,
                     graph_width=int(model_config.get("graph_width", 128)), relation_rank=int(model_config.get("relation_rank", 8)),
                     graph_depth=int(model_config.get("graph_depth", 1)), num_insertions=len(insert_layers),
                     prediction_task=task, num_classes=1 if task == "regression" else 2,
                     use_evidence_time=bool(model_config.get("use_evidence_time", False)))
    if args.action in ["validate", "smoke"]:
        # Probe actual eligible evidence, including a company with images where possible.
        if args.target:
            target = graph.company_ids.index(args.target)
        else:
            owners = graph.item_company[graph.item_modality == VISION]
            target = int(owners[0]) if owners.numel() else 0
        # Temporary mask selects an unlabeled inference target, without inventing labels.
        probe_graph = replace(graph, train_mask=torch.ones_like(graph.train_mask), val_mask=torch.zeros_like(graph.val_mask), test_mask=torch.zeros_like(graph.test_mask))
        if args.action == "smoke" and (graph.item_modality == FINANCE).any():
            # Exercise the real scaling interface without inventing training labels.
            # These diagnostic statistics are never saved as a training normalizer.
            from .engine import apply_financial_normalizer, fit_financial_normalizer
            probe_graph = apply_financial_normalizer(probe_graph, fit_financial_normalizer(probe_graph))
        sub, target_mask = incoming_k_hop_subgraph(probe_graph, [target], cfg.graph_depth, "train")
        inputs = provider(sub)
        report = {"action": args.action, "dataset": args.dataset, "target": graph.company_ids[target],
                  "dataset_path": str(path), "data_mode": metadata.get("mode"),
                  "processor": provider.last_batch_stats, "label_free_probe": True,
                  "config_path": str(config_path), "processor_budget": processor_config,
                  "target_task": task, "output_dimension": cfg.num_classes,
                  "backbone": args.backbone, "input_year": 2024, "outcome_year": 2025}
        if args.action == "smoke":
            if not torch.cuda.is_available():
                raise ValueError("GPU smoke test requires CUDA")
            torch.cuda.reset_peak_memory_stats()
            backbone = Qwen2VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True).to("cuda")
            model = QwenSMGA(backbone, SMGAAdapter(cfg), insert_layers, gradient_checkpointing=True).to("cuda")
            model.set_marker_token_ids(provider.marker_token_ids)
            model.train()
            output = model(graph_batch=sub, **inputs)
            # A scalar probe checks backward connectivity; it is not a risk-training loss.
            probe_loss = output["logits"].float().square().mean() + output["alignment_loss"]
            if task == "regression" and graph.known_target_mask()[target]:
                from .regression import fit_target_normalizer
                scale = fit_target_normalizer(graph)
                actual = sub.target_values[target_mask].float().to("cuda")
                normalized = (actual - scale["mean"].float().to("cuda")) / scale["scale"].float().to("cuda")
                probe_loss = torch.nn.functional.mse_loss(output["predictions"][target_mask.to("cuda")], normalized) + output["alignment_loss"]
                report.update(label_free_probe=False, imported_target_value=float(actual[0]),
                              probe_objective="MSE on training-standardized score; backward probe only, no optimizer step")
            probe_loss.backward()
            model.finish_backward()
            gradients = [p.grad for p in model.adapter.parameters() if p.requires_grad and p.grad is not None]
            report.update(finite_logits=bool(torch.isfinite(output["logits"]).all()),
                          adapter_gradient_present=bool(gradients),
                          adapter_gradients_finite=all(bool(torch.isfinite(g).all()) for g in gradients),
                          adapter_parameters_with_gradient=len(gradients),
                          financial_normalizer_scope="diagnostic candidates only; formal training fits train companies only",
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                          gpu=torch.cuda.get_device_name(),
                          trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            model.close()
            if not report["finite_logits"] or not report["adapter_gradient_present"] or not report["adapter_gradients_finite"]:
                raise RuntimeError(f"GPU gradient probe failed: {report}")
        suffix = "" if args.config is None else "_" + config_path.stem
        report_path = root / "reports" / f"{args.action}_{args.dataset}{suffix}.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if not torch.cuda.is_available():
        raise ValueError("Qwen training/pilot requires CUDA")
    from .engine import seed_everything
    seed_everything(int(config.get("training", {}).get("seed", 17)))
    backbone = Qwen2VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True).to("cuda")
    model = QwenSMGA(backbone, SMGAAdapter(cfg), insert_layers, gradient_checkpointing=True).to("cuda")
    model.set_marker_token_ids(provider.marker_token_ids)
    training = {**config.get("training", {}), "graph_depth": cfg.graph_depth}
    metadata = {**metadata, "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if args.resume:
        if args.action != "train":
            raise ValueError("--resume is only supported for full training")
        training["resume_from"] = str(args.resume.resolve())
    batch_provider = provider
    initial, batches = {}, []
    if pilot_dir:
        training.update(epochs=1, batch_size=1, gradient_accumulation_steps=2, patience=1)
        initial = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        def batch_provider(batch):
            inputs = provider(batch)
            stats = {"companies": batch.num_companies, "evidence": batch.num_items,
                     "images": provider.last_batch_stats["images"], "pairs": len(batch.pairs),
                     "padded_tokens": provider.last_batch_stats["padded_tokens"],
                     "modalities": sorted(set(batch.item_modality.tolist()))}
            batches.append(stats)
            print(json.dumps({"stage": "pilot_batch", **stats}), flush=True)
            return inputs
    run_dir = Path(training.get("run_dir", root / "runs/qwen-smga"))
    if not run_dir.is_absolute():
        run_dir = config_path.parent / run_dir
    result = train_qwen(model, graph, batch_provider, training,
              pilot_dir or run_dir, torch.device("cuda"), model_metadata=metadata)
    if pilot_dir:
        from .qwen_engine import load_qwen_adapter_checkpoint
        from .regression import predict, regression_metrics
        from .engine import apply_financial_normalizer
        changed = sum(not torch.equal(initial[n], p.detach().cpu())
                      for n, p in model.named_parameters() if n in initial)
        frozen = all(not p.requires_grad and p.grad is None for p in backbone.parameters())
        model.close()
        del model
        torch.cuda.empty_cache()
        restored = QwenSMGA(backbone, SMGAAdapter(cfg), insert_layers, gradient_checkpointing=True).to("cuda")
        restored.set_marker_token_ids(provider.marker_token_ids)
        load_qwen_adapter_checkpoint(restored, pilot_dir / result.get("checkpoint_file", "best_qwen_adapter.pt"), torch.device("cuda"))
        normalized_graph = apply_financial_normalizer(graph, restored.financial_normalizer)
        pred, actual, owners = predict(restored, normalized_graph, provider, "test", 1, cfg.graph_depth,
                                     torch.device("cuda"), restored.target_normalizer)
        saved = {p["company_id"]: p["predicted_zchina"] for p in result["predictions"] if p["split"] == "test"}
        expected = torch.tensor([saved[graph.company_ids[o]] for o in owners], dtype=pred.dtype)
        error = (pred - expected).abs().max().item()
        if not changed or not frozen or error > 1e-6:
            raise RuntimeError(f"pilot verification failed: changed={changed}, frozen={frozen}, reload_error={error}")
        report = {"status": "passed", "purpose": "pipeline test only", "run_dir": str(pilot_dir),
                  "target_task": task, "output_dimension": cfg.num_classes,
                  "epochs": 1, "optimizer_steps": result["optimizer_steps"],
                  "trainable_tensors_changed": changed, "backbone_frozen": frozen,
                  "gradients_finite": result["gradients_finite"],
                  "checkpoint_reload_max_prediction_difference": error,
                  "test_after_reload": regression_metrics(actual, pred), "batches": batches,
                  "peak_allocated_gib": result["peak_cuda_memory_bytes"] / 2**30,
                  "gpu": torch.cuda.get_device_name(), "formal_training_started": False,
                  "pilot_contains_current_wikipedia": metadata["pilot_contains_current_wikipedia"]}
        report.update(checkpoint_selection=result.get("checkpoint_selection"),
                      checkpoint_file=result.get("checkpoint_file"),
                      training_alignment_losses_with_pairs=result.get("training_alignment_losses_with_pairs", []),
                      dataset_path=str(path))
        restored.close()
        (pilot_dir / "pilot_verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        (root / "reports/pilot_latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return
    print(json.dumps({k: result[k] for k in ["best_epoch", "test", "peak_cuda_memory_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
