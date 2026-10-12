"""Export original frozen Qwen layer-14 evidence spans, without adapters or labels.

Uses the server's own EvidenceProcessor, one complete company sequence at a time.
The 1-based native layer 14 output is captured BEFORE any SMGA injection. Only
that frozen prefix is computed; smoke mode compares it with native full forward.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import time
import tomllib

import numpy as np

from embedding_features import aggregate_modalities, atomic_npz
from run_financial import check_snapshot


class PrefixCaptured(Exception):
    pass


def report(stage, **values):
    print(json.dumps({"stage": stage, **values}, ensure_ascii=False, allow_nan=False), flush=True)


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def pool_spans(hidden, batch):
    if hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] != 3584:
        raise ValueError("Expected one company sequence with native width 3584")
    vectors = []
    for row in range(batch.num_items):
        if int(batch.item_modality[row]) == 0:
            continue
        start, end = map(int, batch.item_spans[row].tolist())
        if not (0 <= start < end <= int(batch.company_positions[0])):
            raise ValueError("Evidence span is outside the label-free prefix")
        vectors.append(hidden[0, start:end].float().mean(dim=0).detach().cpu().numpy())
    values = np.stack(vectors).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite native evidence vectors")
    return values


def encode_prefix(torch, backbone, inputs, batch):
    captured = []

    def capture(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(pool_spans(hidden, batch))
        raise PrefixCaptured

    handle = backbone.model.language_model.layers[13].register_forward_hook(capture)
    try:
        with torch.inference_mode():
            try:
                backbone.model(**inputs, use_cache=False, output_hidden_states=False, return_dict=True)
            except PrefixCaptured:
                pass
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("Native layer 14 capture did not execute exactly once")
    return captured[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--smga-root", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="native full/prefix consistency, no formal feature export")
    mode.add_argument("--validate-only", action="store_true", help="all-company processor checks; no backbone load")
    parser.add_argument("--resume", action="store_true", help="reuse only exact-contract completed company caches")
    args = parser.parse_args()
    if args.resume and (args.smoke or args.validate_only):
        parser.error("--resume is for full exports")
    root = args.root.resolve()
    code = (args.smga_root or Path(__file__).resolve().parents[3]).resolve()
    dataset = (args.dataset or root / "data/prepared/exploratory_2024_2025/dataset_exploratory.json").resolve()
    config_path = (args.config or root / "configs/exploratory_80_20.toml").resolve()
    model_path = (args.model or root / "models/Qwen2-VL-7B-Instruct").resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise ValueError(f"Nonempty output: {out}; choose a fresh directory or --resume for a full export")
    sys.path.insert(0, str(code))
    import torch
    import smga.store
    from smga.data import TEXT, VISION, incoming_k_hop_subgraph
    from smga.processor import EvidenceProcessor
    from transformers import AutoConfig, AutoProcessor, Qwen2VLForConditionalGeneration
    if Path(smga.store.__file__).resolve().parent.parent != code:
        raise ValueError("Loaded a different SMGA installation")
    if metadata.version("transformers") != "4.57.1":
        raise ValueError("The native bridge requires transformers==4.57.1")
    # Match the server entry point's working directory for relative image locators.
    os.chdir(root)
    raw_bytes = dataset.read_bytes()
    raw = json.loads(raw_bytes)
    graph = smga.store.load_graph_json(dataset, hidden_size=3584, num_classes=1)
    split_counts, evidence_counts = check_snapshot(raw, graph)
    if dataset.read_bytes() != raw_bytes:
        raise ValueError("Dataset changed during loading")
    config = tomllib.loads(config_path.read_text())
    pcfg = config.get("processor", {})
    if pcfg.get("min_visual_tokens") != 64 or pcfg.get("max_visual_tokens") != 64:
        raise ValueError("Expected the main experiment's fixed 64/64 visual-token processor budget")
    if config.get("model", {}).get("insert_layers") != [14]:
        raise ValueError("Expected the agreed single insertion at native layer 14")
    for row in raw["evidence"]:
        if row["modality"] == "text":
            text = row.get("text", row.get("content"))
            if not isinstance(text, str) or not text.strip() or len(text) > 1000:
                raise ValueError(f"Text budget/payload mismatch: {row['evidence_id']}; do not re-truncate here")
    hf = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if hf.model_type != "qwen2_vl" or hf.text_config.hidden_size != 3584 or hf.text_config.num_hidden_layers <= 14:
        raise ValueError("Expected original Qwen2-VL-7B with native hidden width 3584")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False,
                                            min_pixels=64 * 28 * 28, max_pixels=64 * 28 * 28)
    provider = EvidenceProcessor(processor,
        max_sequence_tokens=int(pcfg.get("max_sequence_tokens", 8192)),
        max_batch_tokens=int(pcfg.get("max_batch_tokens", 131072)), chunk_token_budget=None)
    # Labels are explicitly removed before passing any batch to the processor.
    probe = replace(graph, labels=torch.full_like(graph.labels, -1),
                    target_values=torch.full_like(graph.target_values, float("nan")),
                    train_mask=torch.ones_like(graph.train_mask),
                    val_mask=torch.zeros_like(graph.val_mask), test_mask=torch.zeros_like(graph.test_mask),
                    early_features=None, early_feature_mask=None)
    web_rows = torch.nonzero(graph.item_modality != 0).flatten().tolist()
    groups = {}
    for row in web_rows:
        groups.setdefault(int(graph.item_company[row]), []).append(row)
    companies = sorted(groups)
    # Exercise the largest image collection and largest text payload, without labels.
    image_owner = max(companies, key=lambda i: (sum(int(graph.item_modality[r]) == VISION for r in groups[i]), -i))
    text_owner = max(companies, key=lambda i: (sum(len((graph.evidence_content[r] or {}).get("text", ""))
                            for r in groups[i] if int(graph.item_modality[r]) == TEXT), -i))
    smoke_companies = list(dict.fromkeys([image_owner, text_owner]))
    out.mkdir(parents=True, exist_ok=True)
    # Reject two concurrent exporters writing the same cache directory.
    import fcntl
    lock = (out / ".export.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tracked = {}

    def fingerprint(path):
        path = path.resolve()
        stat = path.stat()
        hashed = file_hash(path)
        if path.stat().st_size != stat.st_size or path.stat().st_mtime_ns != stat.st_mtime_ns:
            raise ValueError(f"Source changed during hashing: {path}")
        tracked[str(path)] = (stat.st_size, stat.st_mtime_ns)
        return {"sha256": hashed, "bytes": stat.st_size}

    model_files = {}
    for path in sorted(model_path.iterdir()):
        if path.is_file() and path.suffix in {".json", ".jinja", ".txt", ".safetensors", ".bin"}:
            report("fingerprint_model", file=path.name)
            model_files[path.name] = fingerprint(path)
    if not any(name.endswith((".safetensors", ".bin")) for name in model_files):
        raise ValueError("Local backbone weights are missing")
    image_files = {}
    for row in web_rows:
        if int(graph.item_modality[row]) == VISION:
            path = Path(graph.evidence_content[row]["image_path"]).resolve()
            if str(path) not in image_files:
                image_files[str(path)] = fingerprint(path)
    contract = dict(format_version=1, dataset=str(dataset), dataset_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        split_seed=17, split_counts=split_counts, evidence_counts=evidence_counts,
        company_ids=graph.company_ids, evidence_ids=[graph.evidence_ids[r] for r in web_rows],
        extraction="native 1-based decoder layer 14 output before adapter; layers[13] forward hook",
        sequence="one complete company sequence; original EvidenceProcessor; no graph or adapters",
        pooling="float32 mean within evidence spans; equal-weight mean within company/modality",
        financial_inputs_in_decoder=False, missing="zero vector plus explicit modality-presence flag",
        model_path=str(model_path), model_files=model_files, image_files=image_files,
        config_sha256=fingerprint(config_path)["sha256"], processor_config=pcfg,
        smga_sources={p.name: fingerprint(p)["sha256"] for p in sorted((code / "smga").glob("*.py"))},
        exporter_sha256=fingerprint(Path(__file__))["sha256"],
        helpers_sha256={name: fingerprint(Path(__file__).with_name(name))["sha256"]
                       for name in ["embedding_features.py", "run_financial.py", "financial_features.py"]},
        package_versions={name: metadata.version(name) for name in ["torch", "transformers", "accelerate", "numpy", "Pillow"]},
        backbone_dtype="bfloat16", attention="sdpa", hidden_size=3584, adapter_checkpoint=None)
    identity = json_hash(contract)
    manifest_path = out / "manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise ValueError("--resume requires an existing full-export manifest")
        saved = json.loads(manifest_path.read_text())
        if saved.get("contract_sha256") != identity or saved.get("mode") != "full":
            raise ValueError("Resume contract differs (data, weights, processor, code or environment); use a fresh output")
    manifest = dict(contract=contract, contract_sha256=identity, mode="smoke" if args.smoke else
                    "validate_only" if args.validate_only else "full", export_status="prepared",
                    configured_main_epochs=config.get("training", {}).get("epochs"),
                    companies_with_web_evidence=len(companies), web_evidence=len(web_rows))
    save_json(manifest_path, manifest)
    report("validated", split_counts=split_counts, web_evidence=len(web_rows),
           companies_with_web_evidence=len(companies), configured_main_epochs=manifest["configured_main_epochs"])
    backbone = None
    if not args.validate_only:
        device = torch.device(args.device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Frozen Qwen export requires the verified GPU environment")
        torch.cuda.set_device(device)
        free, total = torch.cuda.mem_get_info(device)
        if not torch.cuda.is_bf16_supported(including_emulation=False) or free < 20 * 2**30:
            raise ValueError("Need native BF16 and at least 20 GiB currently free; select another assigned GPU or wait")
        report("loading_frozen_backbone", gpu=torch.cuda.get_device_name(device), free_gib=free / 2**30)
        torch.manual_seed(17)
        backbone = Qwen2VLForConditionalGeneration.from_pretrained(model_path,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            low_cpu_mem_usage=True).to(device)
        backbone.requires_grad_(False)
        backbone.eval()
        if any(p.requires_grad for p in backbone.parameters()):
            raise ValueError("Backbone must be fully frozen")
        torch.cuda.reset_peak_memory_stats(device)
    cache = out / "companies"
    cache.mkdir(exist_ok=True)
    vectors_by_row, cache_digests, stats = {}, {}, []
    selected = smoke_companies if args.smoke else companies
    started = time.perf_counter()
    manifest["export_status"] = "running"
    save_json(manifest_path, manifest)
    for step, owner in enumerate(selected, 1):
        item_rows = groups[owner]
        evidence_ids = [graph.evidence_ids[r] for r in item_rows]
        cache_path = cache / f"{owner:05d}.npz"
        if args.resume and cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as saved:
                if saved["contract_sha256"].item() != identity or saved["company_id"].item() != graph.company_ids[owner]:
                    raise ValueError(f"Invalid cache identity: {cache_path}")
                if saved["evidence_ids"].tolist() != evidence_ids:
                    raise ValueError(f"Invalid cache evidence order: {cache_path}")
                vectors = saved["vectors"].copy()
                stat = json.loads(saved["processor_stats"].item())
            if vectors.shape != (len(item_rows), 3584) or not np.isfinite(vectors).all():
                raise ValueError(f"Invalid cached vectors: {cache_path}")
        else:
            batch, _ = incoming_k_hop_subgraph(probe, [owner], 0, "train")
            inputs = provider(batch)
            if "qwen_chunks" in inputs:
                raise ValueError("One complete company must not be reordered or chunked")
            selected_ids = [eid for eid, mod in zip(batch.evidence_ids, batch.item_modality.tolist()) if mod != 0]
            if selected_ids != evidence_ids:
                raise ValueError("Company evidence order changed")
            stat = dict(company_id=graph.company_ids[owner], **provider.last_batch_stats)
            if args.validate_only:
                stats.append(stat)
                if step % 25 == 0 or step == len(selected):
                    report("processor_progress", completed=step, total=len(selected))
                continue
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            vectors = encode_prefix(torch, backbone, inputs, batch)
            if owner in smoke_companies:
                with torch.inference_mode():
                    reference = backbone.model(**inputs, use_cache=False, output_hidden_states=True, return_dict=True)
                    expected = pool_spans(reference.hidden_states[14], batch)
                np.testing.assert_allclose(vectors, expected, rtol=0, atol=0,
                                           err_msg="Frozen prefix differs from native layer-14 full forward")
                del reference, expected
                report("native_consistency_passed", company_id=graph.company_ids[owner],
                       web_evidence=len(item_rows), images=stat["images"], sequence_lengths=stat["sequence_lengths"])
            atomic_npz(cache_path, company_id=np.asarray(graph.company_ids[owner]),
                contract_sha256=np.asarray(identity), evidence_ids=np.asarray(evidence_ids), vectors=vectors,
                processor_stats=np.asarray(json.dumps(stat)))
            del inputs, batch
        for row, vector in zip(item_rows, vectors):
            vectors_by_row[row] = vector
        cache_digests[cache_path.name] = file_hash(cache_path)
        stats.append(stat)
        if step % 10 == 0 or step == len(selected):
            report("export_progress", completed=step, total=len(selected), elapsed_seconds=time.perf_counter() - started)
    if dataset.read_bytes() != raw_bytes or any(Path(p).stat().st_size != s or Path(p).stat().st_mtime_ns != t
                                              for p, (s, t) in tracked.items()):
        raise ValueError("Sources changed during export; do not use these features")
    save_json(out / "processor_stats.json", stats)
    if not args.smoke and not args.validate_only:
        if set(vectors_by_row) != set(web_rows):
            raise ValueError("Some retained evidence was not encoded")
        vectors = np.stack([vectors_by_row[row] for row in web_rows]).astype(np.float32)
        owners = graph.item_company[web_rows].numpy()
        modalities = graph.item_modality[web_rows].numpy()
        features = aggregate_modalities(vectors, owners, modalities, graph.num_companies)
        feature_path = out / "frozen_features.npz"
        atomic_npz(feature_path, company_ids=np.asarray(graph.company_ids),
            evidence_ids=np.asarray([graph.evidence_ids[r] for r in web_rows]), evidence_features=vectors,
            evidence_company=owners, evidence_modality=modalities, **features,
            edge_index=graph.edge_index.numpy(), edge_type=graph.edge_type.numpy(),
            edge_similarity=graph.edge_similarity.numpy(), train_mask=graph.train_mask.numpy(),
            test_mask=graph.test_mask.numpy(), contract_sha256=np.asarray(identity))
        manifest["feature_file_sha256"] = file_hash(feature_path)
        manifest["modality_company_counts"] = {k: int(features[k + "_present"].sum()) for k in ["text", "vision"]}
        manifest["feature_shapes"] = {k: list(features[k].shape) for k in ["text", "vision"]}
    manifest.update(export_status="validated" if args.validate_only else "smoke_passed" if args.smoke else "completed",
        cache_sha256=cache_digests, elapsed_seconds=time.perf_counter() - started,
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if backbone is not None else None)
    save_json(manifest_path, manifest)
    report(manifest["export_status"], out=str(out), feature_shapes=manifest.get("feature_shapes"),
           peak_cuda_memory_bytes=manifest["peak_cuda_memory_bytes"])


if __name__ == "__main__":
    main()
