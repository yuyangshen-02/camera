"""Command-line utilities for the SMGA experiment skeleton."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .adapter import SMGAAdapter, SMGAConfig
from .data import make_synthetic_batch
from .engine import apply_financial_normalizer, evaluate_split, load_checkpoint, seed_everything, train_adapter
from .store import load_graph_json


def _read_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        config = tomllib.load(f)
    config["_config_dir"] = str(path.resolve().parent)
    return config


def _resolve(base: Path, path: str) -> Path:
    result = Path(path).expanduser()
    return result if result.is_absolute() else (base / result).resolve()


def _financial_field_count(config: dict[str, Any]) -> int:
    data = config.get("data", {})
    if "financial_fields" in data:
        return int(data["financial_fields"])
    if not data.get("synthetic", False) and data.get("path"):
        raw = json.loads(_resolve(Path(config["_config_dir"]), data["path"]).read_text(encoding="utf-8"))
        declared = raw.get("data", {}).get("financial_fields")
        if declared is not None:
            return int(declared)
        for item in raw.get("evidence", []):
            if item.get("modality") in ("finance", "financial"):
                return len(item.get("financial_values", []))
    return 1


def _make_model_config(config: dict[str, Any], financial_fields: int) -> SMGAConfig:
    model = dict(config.get("model", {}))
    insertions = model.pop("insert_layers", [14])
    model.pop("backbone_path", None)
    model.pop("torch_dtype", None)
    model.pop("device_map", None)
    model["financial_fields"] = financial_fields
    model["num_insertions"] = len(insertions)
    model.setdefault("hidden_size", 3584)
    model.setdefault("graph_width", 128)
    model.setdefault("relation_rank", 8)
    model.setdefault("num_classes", 2)
    model.setdefault("graph_depth", 1)
    return SMGAConfig(**model)


def _load_data(config: dict[str, Any], model_config: SMGAConfig):
    data = config.get("data", {})
    if data.get("synthetic", False):
        return make_synthetic_batch(
            num_companies=int(data.get("num_companies", 80)),
            financial_fields=model_config.financial_fields,
            hidden_size=model_config.hidden_size,
            seed=int(data.get("seed", 17)),
            split_seed=int(data.get("split_seed", 17)),
        )
    data_path = data.get("path")
    if not data_path:
        raise ValueError("data.path is required when data.synthetic=false")
    return load_graph_json(
        _resolve(Path(config["_config_dir"]), data_path),
        model_config.hidden_size,
        model_config.num_classes,
        split_seed=int(data["split_seed"]) if "split_seed" in data else None,
    )


def _run_metadata(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    data = config.get("data", {})
    training = config.get("training", {})
    path = data.get("path")
    split_seed = int(data.get("split_seed", 17))
    if path and not data.get("synthetic", False):
        resolved = _resolve(Path(config["_config_dir"]), path)
        if "split_seed" not in data:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
            split_seed = int(raw.get("data", {}).get("split_seed", 17))
        dataset_version = str(data.get("version") or hashlib.sha256(resolved.read_bytes()).hexdigest())
    else:
        dataset_version = str(
            data.get(
                "version",
                f"synthetic-v1:n{int(data.get('num_companies', 80))}:p{int(data.get('financial_fields', 1))}:"
                f"d{int(config.get('model', {}).get('hidden_size', 3584))}:"
                f"seed{int(data.get('seed', 17))}:split{int(split_seed)}",
            )
        )
    return {
        "dataset": str(path or "synthetic"),
        "dataset_version": dataset_version,
        "config": str(config_path),
        "model_seed": int(training.get("seed", 17)),
        "split_seed": split_seed,
        "run_config": {key: value for key, value in config.items() if key != "_config_dir"},
    }


def cmd_train(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser().resolve()
    config = _read_config(config_path)
    model_config = _make_model_config(config, _financial_field_count(config))
    graph = _load_data(config, model_config)
    training = dict(config.get("training", {}))
    training["graph_depth"] = model_config.graph_depth
    run_dir = _resolve(Path(config["_config_dir"]), training.get("run_dir", "runs/default"))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(int(training.get("seed", 17)))
    model = SMGAAdapter(model_config)
    print(f"training companies={graph.num_companies} evidence={graph.num_items} edges={graph.edge_index.shape[0]} device={device}")
    print("mode=graph-adapter; Qwen decoder integration is available through smga.qwen.QwenSMGA")
    result = train_adapter(
        model,
        graph,
        training,
        run_dir,
        device,
        model_metadata=_run_metadata(config, config_path),
    )
    print(json.dumps({k: result[k] for k in ("best_epoch", "best_validation_loss", "elapsed_seconds", "trainable_parameters", "test")}, ensure_ascii=False, indent=2))
    print(f"checkpoint: {run_dir / 'best.pt'}")
    print(f"metrics: {run_dir / 'metrics.json'}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser().resolve()
    config = _read_config(config_path)
    model_cfg = _make_model_config(config, _financial_field_count(config))
    graph = _load_data(config, model_cfg)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_checkpoint(checkpoint, device)
    if model.config.__dict__ != model_cfg.__dict__:
        raise ValueError("checkpoint model configuration does not match the evaluation config")
    saved_version = getattr(model, "model_metadata", {}).get("dataset_version")
    current_version = _run_metadata(config, config_path)["dataset_version"]
    if saved_version and saved_version != current_version:
        raise ValueError("checkpoint dataset version does not match the current evaluation data")
    if model.financial_normalizer is not None:
        graph = apply_financial_normalizer(graph, model.financial_normalizer)
    result, groups = evaluate_split(
        model,
        graph,
        args.split,
        int(config.get("training", {}).get("batch_size", 8)),
        model.config.graph_depth,
        device,
        int(config.get("training", {}).get("positive_class", 1)),
    )
    print(
        json.dumps(
            {
                "metrics": result,
                "by_modality_coverage": groups["by_modality_coverage"],
                "by_relation_coverage": groups["by_relation_coverage"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "devices": [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory,
                "free_memory_bytes": torch.cuda.mem_get_info(i)[0],
                "capability": list(torch.cuda.get_device_capability(i)),
            }
            for i in range(torch.cuda.device_count())
        ],
    }
    config_path = Path(args.config).expanduser().resolve() if args.config else None
    if config_path:
        config = _read_config(config_path)
        backbone_path = config.get("model", {}).get("backbone_path", "")
        report["backbone_path"] = backbone_path or None
        if backbone_path:
            path = _resolve(Path(config["_config_dir"]), backbone_path)
            report["backbone_exists"] = path.exists()
            if not path.exists():
                report["error"] = f"Qwen local model directory does not exist: {path}"
                print(json.dumps(report, ensure_ascii=False, indent=2))
                return 2
            try:
                import transformers
                from transformers import AutoConfig, AutoProcessor

                report["transformers"] = transformers.__version__
                if transformers.__version__ != "4.57.1":
                    report["warning"] = "SMGA Qwen hooks were pinned and checked against Transformers 4.57.1"
                AutoConfig.from_pretrained(path, local_files_only=True)
                AutoProcessor.from_pretrained(path, local_files_only=True)
                report["config_and_processor_load"] = "ok"
                if args.load_model:
                    from transformers import Qwen2VLForConditionalGeneration

                    dtype = getattr(torch, config.get("model", {}).get("torch_dtype", "bfloat16"))
                    model = Qwen2VLForConditionalGeneration.from_pretrained(
                        path,
                        torch_dtype=dtype,
                        local_files_only=True,
                        low_cpu_mem_usage=True,
                    )
                    report["model_load"] = "ok"
                    del model
            except Exception as exc:
                report["error"] = f"offline Qwen validation failed: {type(exc).__name__}: {exc}"
                print(json.dumps(report, ensure_ascii=False, indent=2))
                return 2
    try:
        import transformers
    except ImportError:
        report["transformers"] = None
        report["qwen_support"] = "install with pip install -e '.[qwen]'"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser().resolve()
    config = _read_config(config_path)
    model_cfg = _make_model_config(config, _financial_field_count(config))
    graph = _load_data(config, model_cfg)
    training = dict(config.get("training", {}))
    training["graph_depth"] = model_cfg.graph_depth
    base_run_dir = _resolve(Path(config["_config_dir"]), training.get("run_dir", "runs/default"))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    variants = {
        "full": {},
        "read_write_mlp": {"use_graph_relations": False},
        "no_selective_fusion": {"use_selective_fusion": False},
        "no_missingness_awareness": {"missingness_aware": False},
        "joint_neighbor_pooling": {"separate_relation_channels": False},
        "shared_relation_directions": {"preserve_relation_direction": False},
        "no_low_rank_relation_residual": {"use_low_rank_residual": False},
    }
    summaries = {}
    for name, changes in variants.items():
        seed = int(training.get("seed", 17))
        variant_cfg = replace(model_cfg, **changes)
        variant_training = {**training, "seed": seed, "run_dir": str(base_run_dir / "ablations" / name)}
        run_dir = base_run_dir / "ablations" / name
        seed_everything(seed)
        model = SMGAAdapter(variant_cfg)
        summaries[name] = train_adapter(
            model,
            graph,
            variant_training,
            run_dir,
            device,
            model_metadata={**_run_metadata(config, config_path), "ablation": name, "changes": changes},
        )
        print(f"{name}: {json.dumps(summaries[name]['test'], ensure_ascii=False)}")
    report = {name: {"test": value["test"], "best_epoch": value["best_epoch"]} for name, value in summaries.items()}
    (base_run_dir / "ablations" / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ablation summary: {base_run_dir / 'ablations' / 'summary.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smga", description="Selective Multimodal Graph Adaptation")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train the graph adapter from a config")
    train.add_argument("--config", required=True)
    train.add_argument("--device")
    train.set_defaults(func=cmd_train)
    evaluate = sub.add_parser("evaluate", help="evaluate a saved graph adapter checkpoint")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--split", choices=("train", "val", "test"), default="test")
    evaluate.add_argument("--device")
    evaluate.set_defaults(func=cmd_evaluate)
    doctor = sub.add_parser("doctor", help="check Python, Torch, GPU, and optional local Qwen files")
    doctor.add_argument("--config")
    doctor.add_argument("--load-model", action="store_true", help="load the full local model; needs sufficient RAM/VRAM")
    doctor.set_defaults(func=cmd_doctor)
    ablate = sub.add_parser("ablate", help="run the core SMGA component ablations")
    ablate.add_argument("--config", required=True)
    ablate.add_argument("--device")
    ablate.set_defaults(func=cmd_ablate)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(f"smga: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
