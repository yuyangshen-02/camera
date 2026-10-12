"""Train genuine fixed-final-epoch15 classification baselines, never reuse ZChina weights."""
import argparse
import csv
from importlib import metadata
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from risk_inputs import load_inputs,save_predictions,sha,source_hashes,write_json
from risk_models import Classifier,cpu_state,training_loss


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def inference(model,features,rows):
    model.eval()
    with torch.inference_mode():
        return torch.softmax(model(features),dim=1)[rows,1].cpu().numpy().astype(np.float64)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--task',choices=['audit','financial_risk'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.out.exists():raise ValueError('Require a fresh neural output directory')
    data=load_inputs(a.context,a.task);a.out.mkdir(parents=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda:0'
    free,total=torch.cuda.mem_get_info()
    if free<8*2**30:raise RuntimeError('Not enough free GPU memory; preserve peer processes')
    versions={name:metadata.version(name) for name in ['torch','torch-geometric','numpy']}
    manifest=dict(**data['provenance'],model_family='neural',modality='Fin+TV',use_graph=True,
        settings=data['policy']['models'],model_seeds=[17] if a.smoke else data['policy']['seeds'],
        training_kind='from_scratch_classification_fixed_budget',checkpoint_selection='final_epoch',
        epochs=1 if a.smoke else 15,smoke=a.smoke,source_sha256=source_hashes(),package_versions=versions,
        gpu_name=torch.cuda.get_device_name(0),early_stopping=False,training_status='started',
        adaptation='same reviewed corporate graph bodies; scalar regression heads replaced by two-class heads; weighted CE replaces MSE; KT-GNN categorical KL replaces Gaussian KL',
        graph_adaptations='Graph4MM/KT-GNN corporate adaptations; TH-GNN investment tribe / Wikipedia text-proxy adaptation, not real news')
    write_json(a.out/'manifest_started.json',manifest)
    features=torch.from_numpy(data['features']['Fin+TV']).to(device)
    rows=torch.from_numpy(data['train_rows']).to(device)
    train_labels=torch.from_numpy(data['labels'][data['train_rows']]).to(device)
    weights=torch.tensor([data['class_weights'][str(i)] for i in [0,1]],device=device,dtype=torch.float32)
    records=[]
    for name,settings in data['policy']['models'].items():
        for seed in manifest['model_seeds']:
            run=a.out/f'{name}-seed{seed}';run.mkdir()
            seed_all(seed);torch.cuda.reset_peak_memory_stats()
            model=Classifier(name,data,settings).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
            started=time.perf_counter()
            history=[]
            print(json.dumps(dict(stage='training_started',task=a.task,model=name,seed=seed,epochs=manifest['epochs'])),flush=True)
            for epoch in range(1,manifest['epochs']+1):
                model.train();optimizer.zero_grad(set_to_none=True)
                loss,parts=training_loss(model,features,rows,train_labels,weights,settings)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite classification objective')
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),settings['max_grad_norm'],error_if_nonfinite=True)
                if epoch==1:
                    if not any('head' in key and parameter.grad is not None and torch.isfinite(parameter.grad).all()
                        for key,parameter in model.named_parameters()):raise RuntimeError('Classification head received no gradient')
                    if name=='ktgnn_risk':
                        for group in ['model.heads.source','model.heads.target','model.heads.transform','model.complementor','model.layers']:
                            gradients=[v.grad for k,v in model.named_parameters() if k.startswith(group) and v.grad is not None]
                            if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(g.abs().sum()>0 for g in gradients):
                                raise RuntimeError('Required KT-GNN classification component lacks finite nonzero gradients: '+group)
                optimizer.step()
                history.append(dict(epoch=epoch,objective=float(loss.detach()),gradient_norm=float(grad),
                                    **{key:float(value.detach()) for key,value in parts.items()}))
                print(json.dumps(dict(stage='epoch',task=a.task,model=name,seed=seed,**history[-1])),flush=True)
            with (run/'training.csv').open('x',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
            np_rng=np.random.get_state()
            state=dict(model=cpu_state(model.state_dict()),optimizer_state=cpu_state(optimizer.state_dict()),
                rng_state=dict(torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),
                    numpy=dict(algorithm=np_rng[0],keys=np_rng[1].tolist(),position=np_rng[2],has_gauss=np_rng[3],cached_gaussian=np_rng[4])),
                model_name=name,seed=seed,task=a.task,completed_epochs=manifest['epochs'],settings=settings,
                task_contract=data['provenance'],source_sha256=manifest['source_sha256'],num_classes=2,positive_class=1)
            checkpoint=run/'final_epoch.pt';torch.save(state,checkpoint)
            probability=inference(model,features,data['test_rows']);identity=sha(checkpoint)
            elapsed=time.perf_counter()-started;peak=torch.cuda.max_memory_allocated()
            del model,optimizer,state;torch.cuda.empty_cache()
            reloaded=Classifier(name,data,settings).to(device)
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            reloaded.load_state_dict(saved['model'],strict=True)
            again=inference(reloaded,features,data['test_rows'])
            if not np.allclose(probability,again,rtol=1e-5,atol=1e-6) or not np.array_equal(probability>=.5,again>=.5):
                raise RuntimeError('Immediate checkpoint probability/class agreement failed')
            save_predictions(run/'predictions.csv',data,again)
            steps=[int(value['step'].item()) for value in saved['optimizer_state']['state'].values() if 'step' in value]
            if not steps or max(steps)!=manifest['epochs']:raise RuntimeError('Optimizer update count differs')
            record=dict(model=name,seed=seed,task=a.task,modality='Fin+TV',use_graph=True,
                completed_epochs=manifest['epochs'],checkpoint_sha256=identity,test_count=len(again),
                elapsed_fit_seconds=elapsed,peak_cuda_memory_bytes=peak,optimizer_max_step=max(steps),
                immediate_reload_max_abs_diff=float(np.max(np.abs(probability-again))),
                predictions=str((run/'predictions.csv').resolve()))
            write_json(run/'metrics.json',record);records.append(record)
            print(json.dumps(dict(stage='model_completed',**record)),flush=True)
            del reloaded,saved;torch.cuda.empty_cache()
    manifest['training_status']='smoke_passed' if a.smoke else 'completed'
    write_json(a.out/'manifest.json',manifest)
    write_json(a.out/'summary.json',dict(manifest=manifest,runs=records))
    print(json.dumps(dict(stage=manifest['training_status'],task=a.task,models=len(records),out=str(a.out))),flush=True)


if __name__=='__main__':main()
