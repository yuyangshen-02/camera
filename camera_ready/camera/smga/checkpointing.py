"""Atomic recovery snapshots, separate from the model selected for evaluation."""

from dataclasses import fields
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch


def training_contract(graph, training, model, model_metadata=None) -> str:
    digest = hashlib.sha256()
    for field in fields(graph):
        value = getattr(graph, field.name)
        digest.update(field.name.encode())
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous()
            digest.update(str((value.dtype, tuple(value.shape))).encode())
            digest.update(value.numpy().tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())
    effective = {key: training[key] for key in ["epochs", "batch_size", "gradient_accumulation_steps",
                 "seed", "graph_depth", "learning_rate", "weight_decay", "alignment_weight", "checkpoint_selection", "class_weighting", "decision_threshold", "pilot_train_ids", "pilot_test_ids"]
                 if key in training}
    adapter_config = getattr(getattr(model, "adapter", None), "config", None) or getattr(model, "smga_config", None)
    contract = {"training": effective, "model_metadata": model_metadata or {},
                "model_class": type(model).__name__,
                "adapter_config": adapter_config.__dict__ if adapter_config is not None else None,
                "insert_layers": list(getattr(model, "insert_layers", [])),
                "backbone_identifier": getattr(model, "backbone_identifier", None),
                "trainable_parameters": [(name, tuple(p.shape)) for name, p in model.named_parameters() if p.requires_grad]}
    digest.update(json.dumps(contract, sort_keys=True, ensure_ascii=False).encode())
    return digest.hexdigest()


def save_recovery_checkpoint(path: Path, model, optimizer, contract: str, progress: dict) -> None:
    numpy_state = np.random.get_state()
    state = {
        "format_version": 1, "training_contract": contract,
        "trainable_state_dict": {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
        "optimizer_state_dict": optimizer.state_dict(), "progress": progress,
        "python_rng_state": random.getstate(), "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy_rng_state": {"name": numpy_state[0], "keys": numpy_state[1].tolist(),
                            "position": numpy_state[2], "has_gauss": numpy_state[3], "cached_gaussian": numpy_state[4]},
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_recovery_checkpoint(path: Path, model, optimizer, contract: str, device) -> dict:
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("format_version") != 1 or state.get("training_contract") != contract:
        raise ValueError("recovery checkpoint does not match this dataset, model and training configuration")
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(state["trainable_state_dict"]) != names:
        raise ValueError("recovery checkpoint trainable parameter names differ")
    model.load_state_dict(state["trainable_state_dict"], strict=False)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    random.setstate(state["python_rng_state"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if state["cuda_rng_states"]:
        if not torch.cuda.is_available():
            raise ValueError("a CUDA training checkpoint requires CUDA to restore its random state")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng_states"]])
    numpy_state = state["numpy_rng_state"]
    np.random.set_state((numpy_state["name"], np.asarray(numpy_state["keys"], dtype=np.uint32),
                         numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    return state["progress"]
