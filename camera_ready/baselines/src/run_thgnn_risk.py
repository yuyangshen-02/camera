"""GPU TH-GNN corporate investment tribes and explicit Wikipedia text-proxy graph."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from checkpoint_state import resumable_state
from experiment_outputs import save_predictions,save_summary
from fusion_inputs import sha256
from gnn_inputs import prepare_graph_inputs
from neural_checkpoint import cpu_state
from run_financial import write_json
from run_gnn import log
from thgnn_risk import THGNNRisk,train_step
from tribe_inputs import build_tribes,graph_content_sha

SETTINGS=dict(epochs=15,hidden=64,dropout=.5,local_gin_layers_including_input=2,
    global_message_layers=2,investment_neighborhood_hops=2,optimizer='AdamW',learning_rate=.003,
    weight_decay=.005,contrastive_weight=.01,contrastive_temperature=.07,max_grad_norm=1.,
    batch='one full graph per update',updates_per_epoch=1,precision='float32, TF32 disabled',
    loss='train-only normalized ZChina MSE + .01 * symmetric local-tribe contrastive loss',
    early_stopping=False,test_evaluation='once from reloaded fixed final epoch15')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument("--smga-root", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--finance-dir", type=Path, required=True)
    p.add_argument("--frozen-dir", type=Path, required=True)
    p.add_argument("--fused-dir", type=Path, required=True)
    args=p.parse_args()
    if args.epochs < 1: p.error("--epochs must be positive")
    global SETTINGS
    SETTINGS=dict(SETTINGS,epochs=args.epochs,test_evaluation=f"once from reloaded fixed final epoch{args.epochs}")
    root=args.root.resolve();out=args.out.resolve()
    if out.exists():raise ValueError('Use a new output path; preserve every original file')
    device=torch.device(args.device)
    if device.type!='cuda' or not torch.cuda.is_available():raise ValueError('Actual CUDA required')
    torch.cuda.set_device(device)
    free,total=torch.cuda.mem_get_info(device)
    if free<8*2**30:raise ValueError('Require 8 GiB free memory')
    if metadata.version('torch-geometric')!='2.7.0':raise ValueError('Use reviewed PyG 2.7.0')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    log('gpu_checked',gpu=torch.cuda.get_device_name(device),free_gib=free/2**30)
    dataset=(args.dataset or root/'data/prepared/exploratory_2024_2025/dataset_exploratory.json').resolve()
    data = prepare_graph_inputs(root,
        (args.smga_root or Path(__file__).resolve().parents[3]).resolve(),
        (args.dataset or root / "data/prepared/exploratory_2024_2025/dataset_exploratory.json").resolve(),
        args.finance_dir.resolve(), args.frozen_dir.resolve(), args.fused_dir.resolve())
    log('building_investment_tribes')
    arrays,graph_policy,audit=build_tribes(json.loads(dataset.read_text()),data['graph'].company_ids)
    out.mkdir(parents=True)
    graph_path=out/'tribe_graph.npz';np.savez_compressed(graph_path,**arrays)
    with (out/'text_association_audit.jsonl').open('x') as f:
        for record in audit:f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    manifest=dict(**data['provenance'],target_task='regression',target_name='zchina_2025',
        data_mode='exploratory',historical_evaluation=False,modalities='Fin+TV',use_graph=True,
        feature_shape=list(data['features'].shape),models=['thgnn_risk'],model_seeds=[17,23,42],
        training_kind='from_scratch_fixed_budget',training_status='prepared',mode='smoke' if args.smoke else 'full',settings=SETTINGS,
        method_display_name='TH-GNN (investment / text-proxy adaptation)',
        checkpoint_selection=f'fixed final epoch{args.epochs}; no validation/test selection',
        comparison_neural_epochs=15,
        gpu=dict(device=str(device),name=torch.cuda.get_device_name(device),free_gib=free/2**30,
            total_gib=total/2**30,visible_device_environment=os.environ.get('CUDA_VISIBLE_DEVICES')),
        package_versions={name:metadata.version(name) for name in ['torch','numpy','torch-geometric']},
        source_sha256={name:sha256(Path(__file__).with_name(name)) for name in
            ['run_thgnn_risk.py','thgnn_risk.py','tribe_inputs.py','neural_checkpoint.py','gnn_models.py',
             'gnn_inputs.py','fusion_inputs.py','embedding_features.py','financial_features.py',
             'experiment_outputs.py','run_financial.py', "checkpoint_state.py"]},
        tribe_graph_source=dict(path=str(graph_path),sha256=sha256(graph_path),content_sha256=graph_content_sha(arrays)),
        graph_policy=graph_policy,
        adaptation=dict(official_code='https://github.com/wendongbi/TH-GNN',
            reference_commit='89d045d00c73a910f7949386cc82b70a94072db9',
            paper='https://dl.acm.org/doi/10.1145/3534678.3539129',
            core='investment tribe GIN + local contrastive learning; featurewise attribute/tribe attention; global two-layer propagation + JK concatenation',
            task='original categorical head replaced by scalar ZChina; exact original train/test split',
            investment='original corporate investor -> investee; two-hop weak neighborhood, directed induced local graph',
            global_graph='actual Wikipedia owner/company co-mentions, explicitly a text proxy; not real news',
            local_port='PyTorch/PyG implementation instead of legacy DGL; company node type only; no invented natural-person shareholders',
            positions='symmetric degree-normalized investment adjacency spectral32 with fixed signs; directed shortest paths retained',
            contrast='two independent dropout views of same tribe, symmetric InfoNCE; exclude singleton tribes from contrastive negatives',
            global_weights='actual document count; weighted incoming mean plus unit self-loop to preserve isolated nodes',
            inputs='same exact normalized Fin+TV7258 cache; all nodes transductive; only train labels used',
            differs_from_original_task=True,true_news_graph=False))
    write_json(out/'manifest.json',manifest)
    log('validated',features=manifest['feature_shape'],graph=graph_policy,planned_epochs=args.epochs)
    features=torch.from_numpy(data['features']).to(device)
    train_rows=torch.from_numpy(data['train_rows']).to(device)
    train_target=torch.from_numpy(data['train_target'].astype(np.float32)).to(device)
    from smga.regression import regression_metrics
    def new_model():return THGNNRisk(features.shape[1],arrays,SETTINGS['hidden'],SETTINGS['dropout'],SETTINGS['contrastive_temperature']).to(device)
    measured=[]
    try:
        for seed in ([17] if args.smoke else [17,23,42]):
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=new_model();optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005)
            run=out/f'thgnn_risk-seed{seed}';run.mkdir()
            torch.cuda.reset_peak_memory_stats(device)
            started=time.perf_counter();epochs=2 if args.smoke else args.epochs
            log('training',model='thgnn_risk',seed=seed,epochs=epochs)
            with (run/'training.csv').open('x') as f:
                f.write('epoch,total_objective,train_normalized_mse,contrastive_loss,gradient_norm_before_clip\n')
                for epoch in range(1,epochs+1):
                    loss,gradient,parts=train_step(model,optimizer,features,train_rows,train_target,.01)
                    f.write(f"{epoch},{loss:.10g},{parts['train_normalized_mse']:.10g},{parts['contrastive_loss']:.10g},{gradient:.10g}\n");f.flush()
                    if epoch==1 or epoch%10==0 or epoch==epochs:
                        log('train_progress',model='thgnn_risk',seed=seed,epoch=epoch,total_objective=loss,**parts)
            torch.cuda.synchronize(device);elapsed=time.perf_counter()-started
            model.eval()
            with torch.inference_mode():reference=model(features)
            if reference.shape!=(5680,) or not torch.isfinite(reference).all():raise FloatingPointError('Invalid predictions')
            peak=torch.cuda.max_memory_allocated(device)
            if args.smoke:
                modules=dict(tribe_GIN=model.local_gin,attribute=model.attribute_projection,
                    fusion=model.fusion,global_propagation=model.global_hidden,tribe_attention=model.tribe_attention)
                norms={name:sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)
                    for name,module in modules.items()}
                if not all(v>0 for v in norms.values()):raise RuntimeError('A TH-GNN core component has no gradient')
                write_json(run/'smoke.json',dict(updates=2,component_gradient_l1=norms,finite_gradients=True,
                    test_evaluated=False,peak_cuda_memory_bytes=peak))
                log('smoke_passed',component_gradient_l1=norms,test_evaluated=False)
            else:
                checkpoint=run/'final_epoch.pt'
                torch.save(dict(**resumable_state(model, optimizer),
                    model_name='thgnn_risk',seed=seed,completed_epochs=epochs,settings=SETTINGS,
                    dataset_sha256=manifest['dataset_sha256'],target_normalizer=manifest['target_normalizer'],
                    fused_feature_source=manifest['fused_feature_source'],
                    architecture_sha256=manifest['source_sha256']['thgnn_risk.py'],
                    tribe_graph_sha256=manifest['tribe_graph_source']['sha256']),checkpoint)
                reloaded=new_model();reloaded.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model'],strict=True)
                reloaded.eval()
                with torch.inference_mode():output=reloaded(features)
                torch.testing.assert_close(output,reference,rtol=1e-5,atol=1e-6)
                prediction=output.cpu().numpy()[data['test_rows']].astype(np.float64)*data['target_scale']+data['target_mean']
                metrics=regression_metrics(torch.from_numpy(data['targets'][data['test_rows']].copy()),torch.from_numpy(prediction))
                result=dict(model='thgnn_risk',seed=seed,modality='Fin+TV',use_graph=True,test=metrics,
                    completed_epochs=epochs,effective_device=str(device),elapsed_fit_seconds=elapsed,
                    peak_cuda_memory_bytes=peak,parameters=SETTINGS,checkpoint_sha256=sha256(checkpoint),
                    checkpoint_reloaded=True,reload_max_abs_difference=float((output-reference).abs().max()))
                write_json(run/'metrics.json',result)
                save_predictions(run/'predictions.csv',data['graph'].company_ids,data['test_rows'],data['targets'],prediction)
                measured.append(result);write_json(out/'completed_runs.json',dict(runs=measured))
                log('completed',model='thgnn_risk',seed=seed,test=metrics)
                del reloaded,output
            del model,optimizer,reference
            torch.cuda.empty_cache()
        if args.smoke:
            manifest.update(training_status='smoke_passed',test_evaluated=False);write_json(out/'manifest.json',manifest)
        else:
            save_summary(out,manifest,measured);log('all_completed',out=str(out))
    except Exception as exc:
        manifest.update(training_status='failed',error=f'{type(exc).__name__}: {exc}');write_json(out/'manifest.json',manifest)
        raise


if __name__=='__main__':main()
