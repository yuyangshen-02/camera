"""Validate completed frozen features and reuse the measured Fin baseline inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from embedding_features import aggregate_modalities
from financial_features import aggregate_finance
from run_financial import check_snapshot, tensor_stats


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def load_frozen(directory, dataset_sha256, graph):
    """Reject partial, reordered, different-data or inconsistent feature exports."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("mode") != "full" or manifest.get("export_status") != "completed":
        raise ValueError("Frozen feature export is incomplete; smoke/validation caches are not training inputs")
    contract = manifest["contract"]
    identity = hashlib.sha256(json.dumps(contract, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if identity != manifest["contract_sha256"] or contract["dataset_sha256"] != dataset_sha256:
        raise ValueError("Frozen feature contract or dataset hash differs")
    if contract["hidden_size"] != 3584 or contract.get("adapter_checkpoint") is not None:
        raise ValueError("Expected original frozen Qwen vectors of width 3584")
    path = directory / "frozen_features.npz"
    stat = path.stat()
    if sha256(path) != manifest["feature_file_sha256"]:
        raise ValueError("Frozen feature file hash differs from its completed manifest")
    with np.load(path, allow_pickle=False) as saved:
        values = {key: saved[key].copy() for key in saved.files}
    if path.stat().st_size != stat.st_size or path.stat().st_mtime_ns != stat.st_mtime_ns:
        raise ValueError("Frozen feature file changed while loading")
    if values["contract_sha256"].item() != identity or values["company_ids"].tolist() != graph.company_ids:
        raise ValueError("Frozen company order/identity differs")
    for name in ["train_mask", "test_mask", "edge_index", "edge_type", "edge_similarity"]:
        if not np.array_equal(values[name], array(getattr(graph, name))):
            raise ValueError(f"Frozen {name} differs from the original dataset loader")
    rows = np.flatnonzero(array(graph.item_modality) != 0)
    expected_ids = [graph.evidence_ids[int(row)] for row in rows]
    if values["evidence_ids"].tolist() != expected_ids or contract["evidence_ids"] != expected_ids:
        raise ValueError("Frozen evidence order differs")
    for name, expected in [("evidence_company", array(graph.item_company)[rows]),
                           ("evidence_modality", array(graph.item_modality)[rows])]:
        if not np.array_equal(values[name], expected):
            raise ValueError(f"Frozen {name} differs")
    if values["evidence_features"].shape != (len(rows), 3584):
        raise ValueError("Invalid frozen evidence matrix shape")
    recomputed = aggregate_modalities(values["evidence_features"], values["evidence_company"],
                                     values["evidence_modality"], graph.num_companies)
    for name, expected in recomputed.items():
        actual = values[name]
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError(f"Invalid frozen {name}")
        if not np.array_equal(actual, expected):
            raise ValueError(f"Frozen {name} does not match its evidence aggregation")
    return recomputed, {"directory": str(directory.resolve()), "contract_sha256": identity,
                        "feature_file_sha256": manifest["feature_file_sha256"],
                        "configured_main_epochs_at_export": manifest.get("configured_main_epochs")}


def normalize_web(values, present, train_mask):
    """Train-observed per-dimension sample statistics; absent modalities stay zero."""
    values = np.asarray(values, dtype=np.float32)
    present, train_mask = np.asarray(present, dtype=bool), np.asarray(train_mask, dtype=bool)
    if values.ndim != 2 or present.shape != (len(values),) or train_mask.shape != present.shape:
        raise ValueError("Misaligned modality features and masks")
    if not np.isfinite(values).all() or np.any(values[~present] != 0):
        raise ValueError("Expected finite features and zero vectors for absent modalities")
    observed = values[train_mask & present].astype(np.float64)
    mean = observed.mean(axis=0) if len(observed) else np.zeros(values.shape[1])
    scale = observed.std(axis=0, ddof=1) if len(observed) > 1 else np.ones(values.shape[1])
    scale = np.where(scale > 1e-6, scale, 1.)
    normalized = np.zeros_like(values)
    normalized[present] = ((values[present] - mean) / scale).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Non-finite normalized modality features")
    return normalized, {"mean": mean.tolist(), "scale": scale.tolist(), "count": len(observed),
                        "variance_ddof": 1, "minimum_scale": 1e-6,
                        "scope": "observed modality on original training companies only"}


def prepare_inputs(root, code, dataset, finance_dir, frozen_dir):
    """Return label-separated features; no new split or fit on test companies."""
    import torch
    root, code, dataset = map(lambda p: Path(p).resolve(), [root, code, dataset])
    sys.path.insert(0, str(code))
    import smga.store
    from smga.engine import fit_financial_normalizer, apply_financial_normalizer
    from smga.regression import fit_target_normalizer
    if Path(smga.store.__file__).resolve().parent.parent != code:
        raise ValueError("Loaded a different SMGA installation")
    data_bytes = dataset.read_bytes()
    raw = json.loads(data_bytes)
    graph = smga.store.load_graph_json(dataset, hidden_size=3584, num_classes=1)
    splits, evidence = check_snapshot(raw, graph)
    data_hash = hashlib.sha256(data_bytes).hexdigest()
    finance_dir = Path(finance_dir).resolve()
    saved = json.loads((finance_dir / "manifest.json").read_text())
    if saved.get("training_status") != "completed" or saved.get("modalities") != "Fin":
        raise ValueError("Require the completed financial-only baseline manifest")
    if saved["dataset_sha256"] != data_hash or saved["financial_field_names"] != raw["data"]["financial_field_names"]:
        raise ValueError("Fin and frozen baselines must use identical data and financial field order")
    fitted_fin, fitted_target = fit_financial_normalizer(graph), fit_target_normalizer(graph)
    statistics = {}
    for name, fitted in [("financial_normalizer", fitted_fin), ("target_normalizer", fitted_target)]:
        statistics[name] = {}
        for key, expected in fitted.items():
            expected = torch.as_tensor(expected)
            actual = torch.as_tensor(saved[name][key], dtype=expected.dtype)
            if actual.shape != expected.shape or not torch.allclose(actual.double(), expected.double(), rtol=1e-6, atol=1e-8):
                raise ValueError(f"Saved {name}.{key} differs from current training companies")
            statistics[name][key] = actual
    mean, scale = (float(statistics["target_normalizer"][key]) for key in ["mean", "scale"])
    if not np.isclose(mean, 0.6626926859737173, rtol=1e-10, atol=1e-10) or not np.isclose(scale, 1.3154265095718767, rtol=1e-10, atol=1e-10):
        raise ValueError("Training target statistics differ from the original experiment")
    normalized = apply_financial_normalizer(graph, statistics["financial_normalizer"])
    finance_rows = array(graph.item_modality) == 0
    expected, _ = aggregate_finance(array(normalized.financial)[finance_rows],
        array(normalized.financial_mask)[finance_rows], array(normalized.item_company)[finance_rows], graph.num_companies)
    with np.load(finance_dir / "financial_features.npz", allow_pickle=False) as cache:
        fin = cache["features"].copy()
        if cache["company_ids"].tolist() != graph.company_ids:
            raise ValueError("Fin company order differs")
        for name, mask in [("train_rows", graph.train_mask), ("test_rows", graph.test_mask)]:
            if not np.array_equal(cache[name], np.flatnonzero(array(mask))):
                raise ValueError(f"Fin {name} differs")
    if fin.shape != expected.shape or not np.isfinite(fin).all() or not np.allclose(fin, expected, rtol=1e-5, atol=1e-5):
        raise ValueError("Fin cache differs from shared normalization/aggregation")
    train, test = np.flatnonzero(array(graph.train_mask)), np.flatnonzero(array(graph.test_mask))
    provenance = dict(dataset=str(dataset), dataset_sha256=data_hash, split_seed=17,
        split_counts=splits, evidence_counts=evidence, financial_baseline_dir=str(finance_dir),
        financial_cache_sha256=sha256(finance_dir / "financial_features.npz"),
        financial_field_names=raw["data"]["financial_field_names"],
        **{name: tensor_stats(stats) for name, stats in statistics.items()},
        smga_source_sha256={path.name: sha256(path) for path in sorted((code / "smga").glob("*.py"))})
    modality = "Fin"
    features = fin
    if frozen_dir is not None:
        web, frozen_source = load_frozen(frozen_dir, data_hash, graph)
        text, text_stats = normalize_web(web["text"], web["text_present"], array(graph.train_mask))
        vision, vision_stats = normalize_web(web["vision"], web["vision_present"], array(graph.train_mask))
        features = np.concatenate([fin, text, vision, web["text_present"][:, None],
                                   web["vision_present"][:, None]], axis=1).astype(np.float32)
        modality = "Fin+TV"
        provenance.update(frozen_source=frozen_source, web_normalizer={"text": text_stats, "vision": vision_stats},
            modality_company_counts={name: int(web[name + "_present"].sum()) for name in ["text", "vision"]},
            feature_order="Fin 44 values + 44 presence; text 3584; vision 3584; text presence; vision presence")
    if dataset.read_bytes() != data_bytes:
        raise ValueError("Dataset changed during input preparation")
    targets = array(graph.target_values).copy()
    # Only training targets are standardized for fitting; test targets stay separate.
    train_target = ((targets[train] - mean) / scale).astype(np.float64)
    return dict(graph=graph, features=features, train_rows=train, test_rows=test, targets=targets,
                train_target=train_target, target_mean=mean, target_scale=scale,
                modality=modality, provenance=provenance)
