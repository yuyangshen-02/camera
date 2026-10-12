"""Reload completed baseline checkpoints on the same test set, without training."""
import argparse
from contextlib import nullcontext
import csv
from importlib import metadata
import json
from pathlib import Path
import time

import numpy as np

from checkpoint_inference_epoch15 import load_and_predict as neural_predict
from checkpoint_inference import load_and_predict as tree_predict
from combine_tree_results import validate_summary
from experiment_outputs import save_predictions, save_summary
from fusion_inputs import prepare_inputs, sha256
from gnn_inputs import prepare_graph_inputs, verify_fused_cache
from run_financial import write_json


def compare_saved_predictions(path, data, prediction, use_graph):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        saved = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    expected_ids = [data["graph"].company_ids[row] for row in data["test_rows"]]
    if [row["company_id"] for row in saved] != expected_ids:
        raise ValueError("Saved checkpoint-test company order differs")
    target = np.array([float(row["target_zchina"]) for row in saved])
    old = np.array([float(row["predicted_zchina"]) for row in saved])
    if not np.array_equal(target, data["targets"][data["test_rows"]]):
        raise ValueError("Saved checkpoint test targets differ from the original dataset")
    rtol, atol = (1e-5, 1e-5) if use_graph else (1e-7, 1e-8)
    if not np.isfinite(old).all() or not np.allclose(old, prediction, rtol=rtol, atol=atol):
        raise ValueError("Reloaded predictions differ from the completed experiment; investigate before classification")
    return dict(verified=True, max_absolute_difference=float(np.max(np.abs(old - prediction))), rtol=rtol, atol=atol,
                source_predictions_sha256=sha256(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--experiments", nargs="+", type=Path, required=True, help="Original completed run directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smga-root", type=Path)
    parser.add_argument("--blas-threads", type=int, help="Reproduce the original CPU floating-point reduction order; no model fitting")
    args = parser.parse_args()
    if args.blas_threads is not None and args.blas_threads < 1:
        parser.error("--blas-threads must be positive")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output is nonempty; use a fresh mktemp -d directory")
    experiments = [p.resolve() for p in args.experiments]
    if len(set(experiments)) != len(experiments):
        parser.error("Duplicate experiment directories")
    import torch
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        torch.cuda.set_device(device)
        free, total = torch.cuda.mem_get_info(device)
        if free < 4 * 2**30:
            raise ValueError("Need at least 4 GiB free for graph checkpoint inference")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print(json.dumps(dict(stage="gpu_checked", gpu=torch.cuda.get_device_name(device), free_gib=free / 2**30)), flush=True)
    root = args.root.resolve()
    code = (args.smga_root or Path(__file__).resolve().parents[3]).resolve()
    measured, sources, keys = [], [], set()
    manifest = dict(evaluation_kind="checkpoint_reload_no_training", training_performed=False,
                    classification_evaluated=False, training_status="started", model_seeds=[17, 23, 42],
                    inference_blas_threads=args.blas_threads,
                    source_experiments=sources, source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                        ["retest_zchina.py", "checkpoint_inference_epoch15.py", "neural_checkpoint.py", "checkpoint_inference.py", "fusion_inputs.py", "gnn_inputs.py",
                         "combine_tree_results.py", "experiment_outputs.py", "run_financial.py", "financial_features.py", "embedding_features.py"]},
                    package_versions={name: metadata.version(name) for name in ["numpy", "torch"]})
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "manifest.json", manifest)
    try:
        for experiment in experiments:
            summary_path = experiment / "summary.json"
            source = json.loads(summary_path.read_text())
            original = source["manifest"]
            if (original.get("training_status") != "completed" or original.get("target_task") != "regression"
                    or original.get("target_name") != "zchina_2025" or original.get("model_seeds") != [17, 23, 42]):
                raise ValueError("Require a completed original three-seed ZChina baseline summary")
            dataset = Path(original["dataset"])
            finance = experiment if original["modalities"] == "Fin" else Path(original["financial_baseline_dir"])
            frozen = None if original["modalities"] == "Fin" else Path(original["frozen_source"]["directory"])
            use_graph = original["use_graph"]
            if not use_graph:
                validate_summary(source, original["modalities"])
            if use_graph:
                data = prepare_graph_inputs(root, code, dataset, finance, frozen, original["fused_feature_source"]["directory"])
                for key in ["feature_file_sha256", "manifest_content_sha256"]:
                    if data["provenance"]["fused_feature_source"][key] != original["fused_feature_source"][key]:
                        raise ValueError("Graph checkpoint feature source changed")
            else:
                data = prepare_inputs(root, code, dataset, finance, frozen)
                if original["modalities"] == "Fin+TV":
                    data = verify_fused_cache(data, experiment)
            for key in ["dataset_sha256", "split_counts", "financial_field_names", "target_normalizer", "financial_normalizer"]:
                if data["provenance"][key] != original[key]:
                    raise ValueError(f"Checkpoint data/normalizer {key} differs")
            if measured and original["dataset_sha256"] != manifest["dataset_sha256"]:
                raise ValueError("Experiments use different datasets")
            manifest.update(dataset=str(dataset), dataset_sha256=original["dataset_sha256"],
                            split_counts=original["split_counts"], target_task="regression", target_name="zchina_2025",
                            data_mode="exploratory", historical_evaluation=False)
            sources.append(dict(directory=str(experiment), summary_sha256=sha256(summary_path), original_manifest=original,
                                current_smga_source_sha256=data["provenance"]["smga_source_sha256"]))
            from smga.regression import regression_metrics
            for recorded in source["runs"]:
                name, seed, modality = recorded["model"], recorded["seed"], recorded["modality"]
                identity = (name, seed, modality, use_graph)
                if identity in keys:
                    raise ValueError("Repeated model/seed/modality source")
                keys.add(identity)
                output_key = f"{modality.replace('+', '')}{'G' if use_graph else ''}-{name}-seed{seed}"
                run_out = out / output_key
                run_out.mkdir()
                print(json.dumps(dict(stage="loading_checkpoint", model=name, seed=seed, modality=modality)), flush=True)
                started = time.perf_counter()
                run_dir = experiment / f"{name}-seed{seed}"
                inference_context = nullcontext()
                if args.blas_threads is not None:
                    from threadpoolctl import threadpool_limits
                    inference_context = threadpool_limits(limits=args.blas_threads, user_api="blas")
                with inference_context:
                    prediction, checkpoint = (neural_predict if use_graph else tree_predict)(name, run_dir, data, original, str(device) if use_graph else 'cpu',
                                                              recorded.get("checkpoint_sha256"))
                checkpoint["inference_blas_threads"] = args.blas_threads
                agreement = compare_saved_predictions(run_dir / "predictions.csv", data, prediction, use_graph)
                metrics = regression_metrics(torch.from_numpy(data["targets"][data["test_rows"]].copy()), torch.from_numpy(prediction))
                for key in ["mae", "rmse", "r2"]:
                    tolerance = 1e-5 if use_graph else 1e-7
                    if not np.isclose(metrics[key], recorded["test"][key], rtol=tolerance, atol=tolerance):
                        raise ValueError("Reloaded regression metrics differ from the saved run")
                prediction_path = run_out / "predictions.csv"
                save_predictions(prediction_path, data["graph"].company_ids, data["test_rows"], data["targets"], prediction)
                result = dict(model=name, seed=seed, modality=modality, use_graph=use_graph, test=metrics,
                    checkpoint=checkpoint, prediction_file=str(prediction_path), prediction_file_sha256=sha256(prediction_path),
                    prediction_agreement=agreement, elapsed_inference_seconds=time.perf_counter() - started,
                    source_run=str(run_dir), parameters=recorded["parameters"], effective_device=str(device) if use_graph else "cpu")
                write_json(run_out / "metrics.json", result)
                measured.append(result)
                print(json.dumps(dict(stage="checkpoint_retested", model=name, seed=seed, modality=modality,
                                      test=metrics, max_prediction_difference=agreement["max_absolute_difference"])), flush=True)
        save_summary(out, manifest, measured)
        print(json.dumps(dict(stage="all_checkpoints_retested", training_performed=False,
                              classification_evaluated=False, out=str(out))), flush=True)
    except Exception as exc:
        manifest.update(training_status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(out / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
