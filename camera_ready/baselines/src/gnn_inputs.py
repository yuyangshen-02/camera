"""Reuse the exact completed Fin+TV tree feature matrix for graph experiments."""
import hashlib
import json
from pathlib import Path

import numpy as np

from fusion_inputs import prepare_inputs, sha256


def verify_fused_cache(data, fused_dir):
    """Cross-check original normalizers and cached rows before selecting cached X."""
    directory = Path(fused_dir).resolve()
    manifest_path = directory / "manifest.json"
    manifest_hash = sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("training_status") != "completed" or manifest.get("modalities") != "Fin+TV" or manifest.get("use_graph") is not False:
        raise ValueError("Require a completed Fin+TV tree experiment, not a validation/smoke cache")
    source = data["provenance"]
    for key in ["dataset_sha256", "split_seed", "split_counts", "financial_field_names",
                "financial_cache_sha256", "feature_order", "modality_company_counts"]:
        if manifest.get(key) != source.get(key):
            raise ValueError(f"Fin+TV source {key} differs")
    for key in ["contract_sha256", "feature_file_sha256"]:
        if manifest["frozen_source"][key] != source["frozen_source"][key]:
            raise ValueError(f"Fin+TV frozen source {key} differs")
    for key in ["financial_normalizer", "target_normalizer"]:
        for field, expected in source[key].items():
            actual = np.asarray(manifest[key][field])
            expected = np.asarray(expected)
            if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-6, atol=1e-8):
                raise ValueError(f"Fin+TV {key}.{field} differs")
    for modality in ["text", "vision"]:
        for key in ["count", "variance_ddof", "minimum_scale", "scope"]:
            if manifest["web_normalizer"][modality][key] != source["web_normalizer"][modality][key]:
                raise ValueError(f"Fin+TV {modality} normalizer scope differs")
        for key in ["mean", "scale"]:
            actual = np.asarray(manifest["web_normalizer"][modality][key])
            expected = np.asarray(source["web_normalizer"][modality][key])
            if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-6, atol=1e-8):
                raise ValueError(f"Fin+TV {modality} normalizer {key} differs")
    path = directory / "company_features.npz"
    stat, file_hash = path.stat(), sha256(path)
    with np.load(path, allow_pickle=False) as cache:
        features = cache["features"].copy()
        if cache["company_ids"].tolist() != data["graph"].company_ids:
            raise ValueError("Fin+TV cached company order differs")
        for key in ["train_rows", "test_rows"]:
            if not np.array_equal(cache[key], data[key]):
                raise ValueError(f"Fin+TV cached {key} differs")
    if path.stat().st_size != stat.st_size or path.stat().st_mtime_ns != stat.st_mtime_ns or sha256(manifest_path) != manifest_hash:
        raise ValueError("Fin+TV inputs changed during validation")
    if (features.dtype != np.float32 or features.shape != data["features"].shape
            or not np.isfinite(features).all()
            or not np.allclose(features, data["features"], rtol=1e-5, atol=1e-5)):
        raise ValueError("Fin+TV matrix differs from the shared train-only feature pipeline")
    # Training uses the bytes of the already measured tree cache, not a new fit.
    data["features"] = features
    source["web_normalizer"] = manifest["web_normalizer"]
    source["fused_feature_source"] = dict(directory=str(directory), feature_file_sha256=file_hash,
        manifest_sha256=manifest_hash,
        manifest_content_sha256=hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        exact_cached_features=True)
    return data


def prepare_graph_inputs(root, code, dataset, finance_dir, frozen_dir, fused_dir):
    data = verify_fused_cache(prepare_inputs(root, code, dataset, finance_dir, frozen_dir), fused_dir)
    if data["features"].shape != (5680, 7258):
        raise ValueError("Expected the original 5680x7258 Fin+TV feature matrix")
    return data
