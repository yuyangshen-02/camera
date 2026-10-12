"""Fixed-budget KT-GNN corporate ZChina adaptation on shared cached inputs."""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from checkpoint_state import resumable_state
from experiment_outputs import save_predictions, save_summary
from fusion_inputs import sha256
from gnn_inputs import prepare_graph_inputs
from run_financial import write_json
from run_gnn import log


SETTINGS = dict(epochs=15, optimizer="AdamW", learning_rate=.001, weight_decay=.0001,
    hidden=128, dropout=.3, completion_steps=4, message_layers=2, updates_per_epoch=1,
    batch="one full graph per update", max_grad_norm=1., precision="float32; TF32 disabled",
    loss="mean of source/target/transferred train MSE + Gaussian KL + distribution consistency",
    gaussian_variance=1., kl_weight=1., consistency_weight=1., early_stopping=False,
    test_evaluation="once from reloaded fixed final checkpoint",
    head="source scalar head for text-rich nodes; transferred scalar head for text-missing nodes")

ADAPTATION = dict(paper="https://arxiv.org/html/2302.00873v3",
    official_code="https://github.com/wendongbi/KT-GNN",
    reference_commit="4bf8eda900bdca69f69d89a5d7f763b9ebc8f820",
    core="DAFC iterative completion, DAMP bidirectional domain calibration, DTC parameter transfer",
    domains="vocal=text presence 1 (673 companies); silent=text presence 0 (5007); no label/split dependence",
    attributes="common: Fin88 + vision3584 + both original presence flags; missing block: text3584",
    projection="common and text each projected to 64 dimensions before DAFC, concatenated width128",
    graph="original directed parallel company relations; competition weights retained; no resampling",
    completion="breadth-first incoming completion for four iterations, first-hop domain calibration; unreachable text remains zero",
    message_passing="two DAMP layers; one unit self-loop/node; LayerNorm/ReLU/dropout",
    DTC="MLP transforms source weight+bias into a generated target regression head",
    classification_replacement="scalar regression heads; train normalized MSE replaces BCE",
    KL_replacement="KL between unit-variance Gaussians equals half squared mean difference; source/generated on train vocal and target/generated on train silent",
    supervision="all original 4135 train labels retained; no artificial label scarcity",
    visibility="all 5680 input nodes transductive; no test label used for completion, domain assignment, or auxiliary loss",
    missing_assumption="text-rich/text-missing adaptation differs from original listed/unlisted and rare-label setup",
    differs_from_original_task=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--smga-root", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--finance-dir", type=Path, required=True)
    p.add_argument("--frozen-dir", type=Path, required=True)
    p.add_argument("--fused-dir", type=Path, required=True)
    args = p.parse_args()
    if args.epochs < 1: p.error("--epochs must be positive")
    global SETTINGS
    SETTINGS = dict(SETTINGS, epochs=args.epochs)
    out = args.out.resolve()
    if out.exists():
        raise ValueError("Require a new output path; keep all existing files")
    out.mkdir(parents=True)
    import torch
    from gnn_models import message_weights
    from ktgnn_risk import KTGNNRisk, train_step
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Actual CUDA is required; no CPU fallback")
    torch.cuda.set_device(device)
    free, total = torch.cuda.mem_get_info(device)
    if free < 8 * 2**30:
        raise ValueError("Require at least 8 GiB free GPU memory")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    gpu = dict(device=str(device), name=torch.cuda.get_device_name(device), free_gib=free/2**30,
               total_gib=total/2**30, visible_device_environment=os.environ.get("CUDA_VISIBLE_DEVICES"))
    log("gpu_checked", **gpu)
    root = args.root.resolve()
    log("checking_cached_inputs")
    data = prepare_graph_inputs(root,
        (args.smga_root or Path(__file__).resolve().parents[3]).resolve(),
        (args.dataset or root / "data/prepared/exploratory_2024_2025/dataset_exploratory.json").resolve(),
        args.finance_dir.resolve(), args.frozen_dir.resolve(), args.fused_dir.resolve())
    from smga.regression import regression_metrics
    graph = data["graph"]
    features_cpu = torch.from_numpy(data["features"])
    edges_cpu = graph.edge_index.T.contiguous()
    weights_cpu = message_weights(graph.edge_type, graph.edge_similarity)

    def new_model():
        return KTGNNRisk(features_cpu, edges_cpu, weights_cpu,
            hidden=SETTINGS["hidden"], dropout=SETTINGS["dropout"], steps=SETTINGS["completion_steps"])


    manifest = dict(**data["provenance"], target_task="regression", target_name="zchina_2025",
        data_mode="exploratory", historical_evaluation=False, modalities="Fin+TV", use_graph=True,
        feature_shape=list(data["features"].shape), models=["ktgnn_risk"], model_seeds=[17,23,42],
        training_kind="from_scratch_fixed_budget", training_status="prepared", mode="smoke" if args.smoke else "full", gpu=gpu, settings=SETTINGS,
        method_display_name="KT-GNN (risk adaptation)",
        package_versions={name:metadata.version(name) for name in ["torch","numpy","torch-geometric"]},
        checkpoint_selection=f"fixed epoch {args.epochs}; no validation/test selection",
        comparison_neural_epochs=15,
        source_sha256={name:sha256(Path(__file__).with_name(name)) for name in
            ["run_ktgnn_risk.py","ktgnn_risk.py","gnn_models.py","gnn_inputs.py",
             "fusion_inputs.py","embedding_features.py","financial_features.py","experiment_outputs.py","run_financial.py", "checkpoint_state.py"]},
        adaptation=ADAPTATION)
    write_json(out/"manifest.json", manifest)
    log("validated", features=manifest["feature_shape"], split_counts=manifest["split_counts"],
        planned_epochs=args.epochs, out=str(out), mode=manifest["mode"])
    features = features_cpu.to(device)
    train_rows = torch.from_numpy(data["train_rows"]).to(device)
    train_target = torch.from_numpy(data["train_target"].astype(np.float32)).to(device)
    measured = []
    try:
        manifest["training_status"] = "started"
        write_json(out/"manifest.json",manifest)
        for seed in ([17] if args.smoke else [17,23,42]):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            model = new_model().to(device)
            optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            run = out/f"ktgnn_risk-seed{seed}"
            run.mkdir()
            torch.cuda.reset_peak_memory_stats(device)
            epochs = 2 if args.smoke else args.epochs
            initial = model.heads.source.weight.detach().clone()
            manifest["context_statistics"] = model.context_statistics
            write_json(out/"manifest.json",manifest)
            log("training",model="ktgnn_risk",seed=seed,epochs=epochs,
                parameters=sum(x.numel() for x in model.parameters()),context=model.context_statistics)
            started = time.perf_counter()
            with (run/"training.csv").open("x") as f:
                f.write("epoch,total_objective,train_normalized_mse,supervised_mse,gaussian_kl,distribution_consistency,gradient_norm_before_clip\n")
                for epoch in range(1,epochs+1):
                    loss,gradient,parts=train_step(model,optimizer,features,train_rows,train_target)
                    f.write(f"{epoch},{loss:.10g},{parts['train_normalized_mse']:.10g},{parts['supervised_mse']:.10g},{parts['gaussian_kl']:.10g},{parts['distribution_consistency']:.10g},{gradient:.10g}\n");f.flush()
                    if epoch==1 or epoch%10==0 or epoch==epochs:
                        log("train_progress",model="ktgnn_risk",seed=seed,epoch=epoch,
                            total_epochs=epochs,total_objective=loss,**parts,elapsed_seconds=time.perf_counter()-started)
            torch.cuda.synchronize(device)
            elapsed=time.perf_counter()-started
            model.eval()
            with torch.inference_mode():
                reference=model(features)
            if reference.shape!=(5680,) or not torch.isfinite(reference).all():
                raise FloatingPointError("Invalid full-company predictions")
            peak=torch.cuda.max_memory_allocated(device)
            if args.smoke:
                modules={"common_projection":model.complementor.input_o,"text_projection":model.complementor.input_u,
                    "DAFC_domain_map":model.complementor.domain_map,"DAFC_gate":model.complementor.gate,
                    "DAMP_vocal_gate":model.layers[0].gate_vocal,"DAMP_silent_gate":model.layers[0].gate_silent,
                    "DTC_transform":model.heads.transform}

                norms={name:sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
                       for name,module in modules.items()}
                if not all(value>0 for value in norms.values()) or torch.equal(initial,model.heads.source.weight):
                    raise RuntimeError("A required KT-GNN component did not receive a training gradient")
                write_json(run/"smoke.json",dict(updates=2,component_gradient_l1=norms,
                    prediction_shape=[5680],finite_gradients=True,parameters_updated=True,
                    peak_cuda_memory_bytes=peak,test_evaluated=False))
                manifest.update(training_status="smoke_passed",test_evaluated=False)
                log("smoke_passed",peak_cuda_memory_bytes=peak,component_gradient_l1=norms,test_evaluated=False)
            else:
                checkpoint=run/"final_epoch.pt"
                torch.save(dict(**resumable_state(model, optimizer),
                    model_name="ktgnn_risk",seed=seed,completed_epochs=epochs,settings=SETTINGS,
                    dataset_sha256=manifest["dataset_sha256"],target_normalizer=manifest["target_normalizer"],
                    fused_feature_source=manifest["fused_feature_source"],
                    architecture_sha256=manifest["source_sha256"]["ktgnn_risk.py"]),checkpoint)
                reloaded=new_model().to(device)
                reloaded.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"],strict=True)
                reloaded.eval()
                with torch.inference_mode():
                    output=reloaded(features)
                torch.testing.assert_close(output,reference,rtol=1e-5,atol=1e-6)
                prediction=output.cpu().numpy()[data["test_rows"]].astype(np.float64)
                prediction=prediction*data["target_scale"]+data["target_mean"]
                metrics=regression_metrics(torch.from_numpy(data["targets"][data["test_rows"]].copy()),torch.from_numpy(prediction))
                result=dict(model="ktgnn_risk",seed=seed,modality="Fin+TV",use_graph=True,test=metrics,
                    completed_epochs=epochs,effective_device=str(device),elapsed_fit_seconds=elapsed,
                    peak_cuda_memory_bytes=peak,parameters=SETTINGS,checkpoint_sha256=sha256(checkpoint),
                    checkpoint_reloaded=True,reload_max_abs_difference=float((output-reference).abs().max()))
                write_json(run/"metrics.json",result)
                save_predictions(run/"predictions.csv",graph.company_ids,data["test_rows"],data["targets"],prediction)
                measured.append(result)
                write_json(out/"completed_runs.json",dict(training_status="in_progress",runs=measured))
                log("completed",**result)
                del reloaded,output
            del model,optimizer,reference
            torch.cuda.empty_cache()
        if args.smoke:
            write_json(out/"manifest.json",manifest)
        else:
            rows=save_summary(out,manifest,measured)
            log("all_completed",rows=rows,out=str(out))
    except Exception as exc:
        manifest.update(training_status="failed",error=f"{type(exc).__name__}: {exc}")
        write_json(out/"manifest.json",manifest)
        raise


if __name__=="__main__":
    main()
