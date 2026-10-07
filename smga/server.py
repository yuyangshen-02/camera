"""Runnable preparation, processor validation, GPU smoke test and Qwen training."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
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
    parser.add_argument("action", choices=["validate", "smoke", "train"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="alternate experiment TOML, e.g. a dense-neighborhood memory profile")
    parser.add_argument("--dataset", default="strict", choices=["strict", "interface"])
    parser.add_argument("--target", help="company ID to probe with its exact neighborhood")
    parser.add_argument("--backbone", default="Qwen2-VL-7B-Instruct")
    args = parser.parse_args()
    root = args.root.resolve()
    config_path = (args.config or root / "configs/experiment.toml").resolve()
    config = _read_config(config_path)
    model_config = config.get("model", {})
    processor_config = config.get("processor", {})
    path = root / "data/prepared" / f"dataset_{args.dataset}.json"
    raw = json.loads(path.read_text())
    graph = load_graph_json(path, hidden_size=3584)
    metadata = raw["data"]
    if args.action == "train":
        if any(c.get("roster_status") != "listed_before_cutoff" for c in raw["companies"]):
            raise ValueError("company listing dates need verification before the historical company roster is fixed")
        if metadata.get("training_allowed") is not True or metadata.get("unverified_records", 0):
            raise ValueError("formal training requires strictly verified historical inputs; interface dataset is for format tests only")
        if not graph.train_mask.any() or not graph.val_mask.any() or not graph.test_mask.any():
            raise ValueError("2025 risk labels and complete outcome coverage are missing; import verified events/coverage and rebuild first")
        if set(graph.labels[graph.labels >= 0].tolist()) != {0, 1}:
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
        max_pixels=int(processor_config.get("max_visual_tokens", 256))*28*28)
    provider = EvidenceProcessor(processor,
        max_sequence_tokens=int(processor_config.get("max_sequence_tokens", 2048)),
        max_batch_tokens=int(processor_config.get("max_batch_tokens", 65536)))
    insert_layers = list(model_config.get("insert_layers", [14]))
    cfg = SMGAConfig(financial_fields=metadata["financial_fields"], hidden_size=hf_config.text_config.hidden_size,
                     graph_width=int(model_config.get("graph_width", 128)), relation_rank=int(model_config.get("relation_rank", 8)),
                     graph_depth=int(model_config.get("graph_depth", 1)), num_insertions=len(insert_layers),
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
        sub, _ = incoming_k_hop_subgraph(probe_graph, [target], cfg.graph_depth, "train")
        inputs = provider(sub)
        report = {"action": args.action, "dataset": args.dataset, "target": graph.company_ids[target],
                  "processor": provider.last_batch_stats, "label_free_probe": True,
                  "config_path": str(config_path), "processor_budget": processor_config,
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
    backbone = Qwen2VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True).to("cuda")
    model = QwenSMGA(backbone, SMGAAdapter(cfg), insert_layers, gradient_checkpointing=True).to("cuda")
    model.set_marker_token_ids(provider.marker_token_ids)
    result = train_qwen(model, graph, provider,
              {**config.get("training", {}), "graph_depth": cfg.graph_depth},
              root / "runs/qwen-smga", torch.device("cuda"), model_metadata=metadata)
    print(json.dumps({k: result[k] for k in ["best_epoch", "test", "peak_cuda_memory_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
