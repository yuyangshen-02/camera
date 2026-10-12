"""Strict inference for newly trained epoch15 checkpoints; no training is performed."""
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from fusion_inputs import sha256
from neural_checkpoint import checked_state, construct, forward
from thgnn_risk import THGNNRisk
from tribe_inputs import graph_content_sha


def load_and_predict(name, run_dir, data, manifest, device="cpu", expected_checkpoint_sha256=None):
    if manifest.get("training_kind") != "from_scratch_fixed_budget" or manifest["settings"]["epochs"] != 15:
        raise ValueError("Require a genuine from-scratch epoch15 experiment")
    if manifest["settings"]["early_stopping"] is not False:
        raise ValueError("Require fixed final checkpoint selection")
    path = Path(run_dir) / "final_epoch.pt"
    identity = sha256(path)
    if identity != expected_checkpoint_sha256:
        raise ValueError("Checkpoint hash differs from the measured run")
    seed = int(Path(run_dir).name.rsplit("seed", 1)[-1])
    if name in {"gatv2", "rgcn", "graph4mm_risk", "ktgnn_risk"}:
        state = checked_state(path, name, seed, data, manifest, identity)
        model = construct(name, data, manifest["settings"], device)
    elif name == "thgnn_risk":
        for filename in ["thgnn_risk.py", "tribe_inputs.py"]:
            if sha256(Path(__file__).with_name(filename)) != manifest["source_sha256"][filename]:
                raise ValueError("TH-GNN architecture or graph source changed")
        if metadata.version("torch-geometric") != manifest["package_versions"]["torch-geometric"]:
            raise ValueError("PyG version changed")
        state = torch.load(path, map_location="cpu", weights_only=True)
        required = dict(model_name=name, seed=seed, completed_epochs=15, settings=manifest["settings"],
                        dataset_sha256=manifest["dataset_sha256"], fused_feature_source=manifest["fused_feature_source"],
                        target_normalizer=manifest["target_normalizer"],
                        architecture_sha256=manifest["source_sha256"]["thgnn_risk.py"],
                        tribe_graph_sha256=manifest["tribe_graph_source"]["sha256"])
        for key, value in required.items():
            if state.get(key) != value:
                raise ValueError("TH-GNN checkpoint metadata differs: " + key)
        graph_path = Path(data.get("tribe_graph_path", manifest["tribe_graph_source"]["path"]))
        if sha256(graph_path) != state["tribe_graph_sha256"]:
            raise ValueError("TH-GNN graph changed")
        with np.load(graph_path, allow_pickle=False) as cached:
            arrays = {k: cached[k].copy() for k in cached.files}
        if arrays["company_ids"].tolist() != data["graph"].company_ids:
            raise ValueError("TH-GNN company order changed")
        if graph_content_sha(arrays) != manifest["tribe_graph_source"]["content_sha256"]:
            raise ValueError("TH-GNN graph content changed")
        settings = manifest["settings"]
        model = THGNNRisk(data["features"].shape[1], arrays, settings["hidden"], settings["dropout"],
                         settings["contrastive_temperature"]).to(device)
    else:
        raise ValueError("Unsupported epoch15 neural baseline")
    if state["completed_epochs"] != 15 or "optimizer_state" not in state or "rng_state" not in state:
        raise ValueError("Missing actual epoch15 or resumable training state")
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    with torch.inference_mode():
        features = torch.from_numpy(data["features"]).to(device)
        output = model(features) if name == "thgnn_risk" else forward(model, name, features, data["graph"], device)
    prediction = output.cpu().numpy()[data["test_rows"]].astype(np.float64) * data["target_scale"] + data["target_mean"]
    if not np.isfinite(prediction).all() or sha256(path) != identity:
        raise ValueError("Invalid inference or changing checkpoint")
    return prediction, dict(path=str(path.resolve()), sha256=identity, model=name, reloaded=True,
                            training_performed=False, completed_epochs=15,
                            training_kind="from_scratch_fixed_budget", optimizer_and_rng_saved=True)
