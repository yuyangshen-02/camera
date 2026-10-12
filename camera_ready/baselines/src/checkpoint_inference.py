"""Inference from the saved baseline files; never calls fit or optimizer.step."""
from importlib import metadata
import json
from pathlib import Path

import numpy as np

from fusion_inputs import sha256


def load_and_predict(name, run_dir, data, manifest, device="cpu", expected_checkpoint_sha256=None):
    """Return original-unit predictions and identity of the loaded checkpoint."""
    run_dir = Path(run_dir)
    rows = data["test_rows"]
    mean, scale = data["target_mean"], data["target_scale"]
    if name in {"lr", "rf"}:
        if device != "cpu":
            raise ValueError("Reload sklearn baselines in the original CPU environment")
        import joblib
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor
        expected = manifest["package_versions"].get("scikit-learn")
        if expected and metadata.version("scikit-learn") != expected:
            raise ValueError(f"Use the saved sklearn version {expected} for checkpoint loading")
        checkpoint = run_dir / "model.joblib"
        checkpoint_hash = sha256(checkpoint)
        model = joblib.load(checkpoint)
        cls = {"lr": LinearRegression, "rf": RandomForestRegressor}[name]
        if not isinstance(model, cls):
            raise ValueError("Checkpoint estimator type differs from the reported model")
        if name == "rf":
            model.n_jobs = 4
        prediction = model.predict(data["features"][rows])
    elif name == "xgb":
        if device != "cpu":
            raise ValueError("Reload these CPU XGBoost baselines in the original CPU environment")
        import xgboost
        expected = manifest["package_versions"].get("xgboost") or manifest["package_versions"].get("xgboost-cpu")
        if expected and xgboost.__version__ != expected:
            raise ValueError(f"Use the saved XGBoost version {expected}")
        checkpoint = run_dir / "model.ubj"
        checkpoint_hash = sha256(checkpoint)
        model = xgboost.XGBRegressor()
        model.load_model(checkpoint)
        model.set_params(device="cpu", n_jobs=4)
        prediction = model.predict(data["features"][rows])
    elif name in {"gatv2", "rgcn"}:
        import torch
        from gnn_models import GraphRegressor, message_weights
        if metadata.version("torch-geometric") != manifest["package_versions"]["torch-geometric"]:
            raise ValueError("PyG version differs from the saved graph experiment")
        if sha256(Path(__file__).with_name("gnn_models.py")) != manifest["source_sha256"]["gnn_models.py"]:
            raise ValueError("Graph architecture source differs from the training manifest")
        checkpoint = run_dir / "final_epoch.pt"
        checkpoint_hash = sha256(checkpoint)
        if expected_checkpoint_sha256 and checkpoint_hash != expected_checkpoint_sha256:
            raise ValueError("Graph checkpoint hash differs from its completed run")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        settings = manifest["settings"]
        for key, expected in [("model_name", name), ("settings", settings),
                              ("dataset_sha256", manifest["dataset_sha256"]),
                              ("completed_epochs", settings["epochs"]),
                              ("target_normalizer", manifest["target_normalizer"]),
                              ("fused_feature_source", manifest["fused_feature_source"])]:
            if state.get(key) != expected:
                raise ValueError(f"Graph checkpoint {key} differs from its completed experiment")
        model = GraphRegressor(name, data["features"].shape[1], settings["hidden"],
                               settings["dropout"], settings["gat_heads"]).to(device)
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        graph = data["graph"]
        with torch.inference_mode():
            output = model(torch.from_numpy(data["features"]).to(device), graph.edge_index.T.contiguous().to(device),
                           graph.edge_type.to(device), message_weights(graph.edge_type, graph.edge_similarity).to(device))
        prediction = output.cpu().numpy()[rows]
        del model, output
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    else:
        raise ValueError(f"Unsupported baseline checkpoint: {name}; Qwen main adapters require their own evaluator")
    if expected_checkpoint_sha256 and checkpoint_hash != expected_checkpoint_sha256:
        raise ValueError("Checkpoint hash differs from the saved run")
    if sha256(checkpoint) != checkpoint_hash:
        raise ValueError("Checkpoint changed while loading")
    prediction = np.asarray(prediction, dtype=np.float64) * scale + mean
    if prediction.shape != (len(rows),) or not np.isfinite(prediction).all():
        raise ValueError("Checkpoint did not produce one finite original-unit score per test company")
    return prediction, dict(path=str(checkpoint.resolve()), sha256=checkpoint_hash,
                            model=name, reloaded=True, training_performed=False)
