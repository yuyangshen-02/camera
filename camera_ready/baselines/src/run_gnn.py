"""Fixed-budget GPU GATv2 / weighted R-GCN for the original ZChina split."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib import metadata
import json
from pathlib import Path
import random
import time

import numpy as np

from checkpoint_state import resumable_state
from experiment_outputs import save_predictions, save_summary
from fusion_inputs import sha256
from gnn_inputs import prepare_graph_inputs
from run_financial import write_json


def log(stage, **values):
    print(json.dumps(dict(stage=stage, **values), ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--smga-root", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--finance-dir", type=Path)
    parser.add_argument("--frozen-dir", type=Path)
    parser.add_argument("--fused-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=["gatv2", "rgcn"], default=["gatv2", "rgcn"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 23, 42])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=.3)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.0001)
    parser.add_argument("--device", default="cuda:0", help="A real CUDA device is required; no CPU fallback")
    parser.add_argument("--minimum-free-gib", type=float, default=4.)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Two train-only updates/model; no test evaluation")
    mode.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if (args.epochs < 1 or args.hidden < 1 or args.heads < 1 or args.hidden % args.heads
            or not 0 <= args.dropout < 1 or not np.isfinite(args.lr) or args.lr <= 0
            or not np.isfinite(args.weight_decay) or args.weight_decay < 0
            or not np.isfinite(args.minimum_free_gib) or args.minimum_free_gib < 0
            or len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds)
            or any(not 0 <= seed < 2**32 for seed in args.seeds)):
        parser.error("Invalid training settings or duplicate models/seeds")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output is nonempty; use mktemp -d to choose a fresh directory")
    import torch
    from gnn_models import GraphRegressor, message_weights, train_step
    if metadata.version("torch-geometric") != "2.7.0":
        raise ValueError("Use the reviewed torch-geometric==2.7.0 version")
    device = torch.device(args.device)
    gpu = None
    if not args.validate_only:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("CUDA computation unavailable; do not report a CPU fallback as GPU")
        torch.cuda.set_device(device)
        free, total = torch.cuda.mem_get_info(device)
        gpu = dict(name=torch.cuda.get_device_name(device), free_gib=free / 2**30, total_gib=total / 2**30,
                   device=str(device), visible_device_environment=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"))
        log("gpu_checked", **gpu)
        if free < args.minimum_free_gib * 2**30:
            raise ValueError("Insufficient free GPU memory for this full-graph run")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    # CPU normalization must not consume every core on this shared server.
    torch.set_num_threads(4)
    root = args.root.resolve()
    code = (args.smga_root or Path(__file__).resolve().parents[3]).resolve()
    dataset = (args.dataset or root / "data/prepared/exploratory_2024_2025/dataset_exploratory.json").resolve()
    finance = (args.finance_dir or root / "runs/baseline-finance").resolve()
    frozen = (args.frozen_dir or root / "runs/baseline-frozen").resolve()
    fused = (args.fused_dir or root / "runs/baseline-fused").resolve()
    log("checking_cached_inputs")
    data = prepare_graph_inputs(root, code, dataset, finance, frozen, fused)
    from smga.data import RELATION_NAMES
    from smga.regression import regression_metrics
    graph = data["graph"]
    edge_weight_cpu = message_weights(graph.edge_type, graph.edge_similarity)
    parameters = dict(epochs=args.epochs, optimizer="AdamW", learning_rate=args.lr, weight_decay=args.weight_decay,
        hidden=args.hidden, graph_layers=2, dropout=args.dropout, gat_heads=args.heads,
        feature_projection="7258 -> hidden; LayerNorm/ReLU/dropout",
        layer_postprocess="LayerNorm/ReLU/dropout after each graph layer", head="hidden -> scalar",
        loss="mean squared error of train-only normalized ZChina", batch="one full graph per update",
        updates_per_epoch=1, max_grad_norm=1., precision="float32, TF32 disabled",
        test_evaluation="once after fixed final epoch", early_stopping=False)
    manifest = dict(**data["provenance"], target_task="regression", target_name="zchina_2025",
        data_mode="exploratory", historical_evaluation=False, modalities="Fin+TV", use_graph=True,
        feature_shape=list(data["features"].shape), model_seeds=args.seeds, models=args.models,
        package_versions={name: metadata.version(name) for name in ["torch", "numpy", "torch-geometric"]},
        mode="validate" if args.validate_only else "smoke" if args.smoke else "full",
        training_kind="from_scratch_fixed_budget", training_status="validation_only" if args.validate_only else "prepared", gpu=gpu,
        settings=parameters, checkpoint_selection="fixed final epoch; no validation or test selection",
        comparison_neural_epochs=15,
        reproducibility="fixed random seeds; CUDA scatter reductions may not be bitwise deterministic",
        source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                       ["run_gnn.py", "gnn_models.py", "gnn_inputs.py", "fusion_inputs.py", "embedding_features.py",
                        "financial_features.py", "experiment_outputs.py", "run_financial.py", "checkpoint_state.py"]},
        graph_policy=dict(nodes=graph.num_companies, directed_edges=len(graph.edge_type),
            direction="original sender -> receiver, no resymmetrization or neighbor sampling",
            relation_names=list(RELATION_NAMES), relation_counts={RELATION_NAMES[k]: v for k, v in Counter(graph.edge_type.tolist()).items()},
            original_self_edges=int((graph.edge_index[:, 0] == graph.edge_index[:, 1]).sum()),
            visibility="all 5680 nodes transductive; labels absent from messages; only 4135 train labels supervise",
            weights="competition similarity in [0.3,1]; investment/supply and reverses weight=1",
            gatv2="relation-blind, original parallel directed edges retained; weight as scalar attention edge feature; one unit self-loop/node",
            rgcn="five original relation channels; separate root transform; incoming relation edge-count mean of weighted messages",
            rgcn_adaptation="competition multiplies sender messages; matches standard mean R-GCN when all weights are 1"))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "manifest.json", manifest)
    log("validated", features=manifest["feature_shape"], split_counts=manifest["split_counts"],
        relations=manifest["graph_policy"]["relation_counts"], planned_epochs=args.epochs,
        mode=manifest["mode"], out=str(out))
    if args.validate_only:
        return
    manifest["training_status"] = "started"
    write_json(out / "manifest.json", manifest)
    measured = []
    try:
        features = torch.from_numpy(data["features"]).to(device)
        edges = graph.edge_index.T.contiguous().to(device)
        types = graph.edge_type.to(device)
        weights = edge_weight_cpu.to(device)
        train_rows = torch.from_numpy(data["train_rows"]).to(device)
        # No full label vector is moved to GPU; test labels are only used below, after training.
        train_target = torch.from_numpy(data["train_target"].astype(np.float32)).to(device)
        tasks = [(name, seed) for name in args.models for seed in (args.seeds[:1] if args.smoke else args.seeds)]
        for name, seed in tasks:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats(device)
            model = GraphRegressor(name, features.shape[1], args.hidden, args.dropout, args.heads).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            run = out / f"{name}-seed{seed}"
            run.mkdir()
            epochs = 2 if args.smoke else args.epochs
            log("training", model=name, seed=seed, epochs=epochs,
                parameters=sum(p.numel() for p in model.parameters()))
            started = time.perf_counter()
            history = []
            initial_head = model.head.weight.detach().clone() if args.smoke else None
            with (run / "training.csv").open("w") as stream:
                stream.write("epoch,train_normalized_mse,gradient_norm_before_clip\n")
                for epoch in range(1, epochs + 1):
                    loss, gradient = train_step(model, optimizer, features, edges, types, weights,
                                               train_rows, train_target)
                    history.append(dict(epoch=epoch, train_normalized_mse=loss, gradient_norm_before_clip=gradient))
                    stream.write(f"{epoch},{loss:.10g},{gradient:.10g}\n")
                    stream.flush()
                    if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                        log("train_progress", model=name, seed=seed, epoch=epoch, total_epochs=epochs,
                            train_normalized_mse=loss, elapsed_seconds=time.perf_counter() - started)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            model.eval()
            with torch.inference_mode():
                output = model(features, edges, types, weights)
            if output.shape != (graph.num_companies,) or not torch.isfinite(output).all():
                raise FloatingPointError("Non-finite or misaligned final predictions")
            peak = torch.cuda.max_memory_allocated(device)
            if args.smoke:
                if torch.equal(initial_head, model.head.weight):
                    raise RuntimeError("Smoke optimizer did not update regression weights")
                write_json(run / "smoke.json", dict(model=name, seed=seed, updates=epochs,
                    prediction_shape=list(output.shape), peak_cuda_memory_bytes=peak,
                    finite_gradients=True, parameters_updated=True, test_evaluated=False, history=history))
                log("model_smoke_passed", model=name, peak_cuda_memory_bytes=peak, test_evaluated=False)
            else:
                prediction = output.cpu().numpy()[data["test_rows"]].astype(np.float64)
                prediction = prediction * data["target_scale"] + data["target_mean"]
                metrics = regression_metrics(torch.from_numpy(data["targets"][data["test_rows"]].copy()), torch.from_numpy(prediction))
                checkpoint = run / "final_epoch.pt"
                torch.save(dict(**resumable_state(model, optimizer),
                    model_name=name, seed=seed, completed_epochs=epochs, settings=parameters,
                    dataset_sha256=manifest["dataset_sha256"], fused_feature_source=manifest["fused_feature_source"],
                    target_normalizer=manifest["target_normalizer"]), checkpoint)
                result = dict(model=name, seed=seed, modality="Fin+TV", use_graph=True, test=metrics,
                    completed_epochs=epochs, effective_device=str(device), elapsed_fit_seconds=elapsed,
                    peak_cuda_memory_bytes=peak, parameters=parameters, checkpoint_sha256=sha256(checkpoint))
                write_json(run / "metrics.json", result)
                save_predictions(run / "predictions.csv", graph.company_ids, data["test_rows"], data["targets"], prediction)
                measured.append(result)
                write_json(out / "completed_runs.json", dict(training_status="in_progress", runs=measured))
                log("completed", **result)
            del model, optimizer, output
            torch.cuda.empty_cache()
        if args.smoke:
            manifest.update(training_status="smoke_passed", test_evaluated=False)
            write_json(out / "manifest.json", manifest)
            log("smoke_passed", models=args.models, out=str(out), test_evaluated=False)
        else:
            rows = save_summary(out, manifest, measured)
            log("all_completed", rows=rows, out=str(out))
    except Exception as exc:
        manifest.update(training_status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(out / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
