"""Train fresh fixed-budget Zdoubleprime regressors over audited, unchanged inputs."""
import argparse,csv,json,random,time,warnings
from importlib import metadata
from pathlib import Path
import numpy as np
from zdoubleprime_inputs import load,source_hashes
from zdoubleprime_prediction_io import predictions
from prepare_zdoubleprime import sha,save


def neural(data,out,names,smoke):
    import torch
    from zdoubleprime_models import Regressor,objective,infer,cpu_state
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    free,_=torch.cuda.mem_get_info()
    if free<8*2**30:raise RuntimeError('Insufficient free GPU; preserve other jobs')
    manifest=dict(**data['provenance'],family='neural_regression',source_sha256=source_hashes(),settings=data['policy']['models'],epochs=1 if smoke else 15,smoke=smoke,training_kind='from_scratch_fixed_budget',checkpoint_selection='final_epoch',package_versions={k:metadata.version(k) for k in ['torch','torch-geometric','numpy']},gpu=torch.cuda.get_device_name(0),no_test_tuning=True)
    save(out/'manifest_started.json',manifest)
    device='cuda:0';features=torch.from_numpy(data['features']['Fin+TV']).to(device);rows=torch.from_numpy(data['train_rows']).to(device);target=torch.from_numpy(data['train_target'].astype(np.float32)).to(device)
    records=[]
    for name in names:
        settings=data['policy']['models'][name]
        for seed in ([17] if smoke else data['policy']['seeds']):
            run=out/f'{name}-seed{seed}';run.mkdir();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=Regressor(name,data,settings).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay']);started=time.perf_counter();history=[];torch.cuda.reset_peak_memory_stats()
            print(json.dumps(dict(stage='training_started',model=name,seed=seed,epochs=manifest['epochs'])),flush=True)
            for epoch in range(1,manifest['epochs']+1):
                model.train();optimizer.zero_grad(set_to_none=True);loss,parts=objective(model,features,rows,target,settings)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite train loss')
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if epoch==1:
                    if not any('head' in k and v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for k,v in model.named_parameters()):raise RuntimeError('No finite nonzero head gradient')
                    if name=='ktgnn_risk':
                        for group in ['model.heads.source','model.heads.target','model.heads.transform','model.complementor','model.layers']:
                            gradients=[v.grad for k,v in model.named_parameters() if k.startswith(group) and v.grad is not None]
                            if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(g.abs().sum()>0 for g in gradients):raise RuntimeError('KT component lacks gradients '+group)
                optimizer.step();history.append(dict(epoch=epoch,objective=float(loss.detach()),gradient_norm=float(grad),**{k:float(v.detach()) for k,v in parts.items()}));print(json.dumps(dict(stage='epoch',model=name,seed=seed,**history[-1])),flush=True)
            with (run/'training.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
            rng=np.random.get_state();checkpoint=run/'final_epoch.pt'
            state=dict(model=cpu_state(model.state_dict()),optimizer_state=cpu_state(optimizer.state_dict()),rng_state=dict(torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),numpy=dict(algorithm=rng[0],keys=rng[1].tolist(),position=rng[2],has_gauss=rng[3],cached_gaussian=rng[4])),model_name=name,seed=seed,completed_epochs=manifest['epochs'],target_name='zdoubleprime_2025',task_contract=data['provenance'],settings=settings,source_sha256=manifest['source_sha256'])
            torch.save(state,checkpoint);values=infer(model,features,data);peak=torch.cuda.max_memory_allocated();del model,optimizer,state;torch.cuda.empty_cache()
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True);model=Regressor(name,data,settings).to(device);model.load_state_dict(saved['model'],strict=True);again=infer(model,features,data)
            if not np.allclose(values,again,rtol=1e-5,atol=1e-6) or not np.array_equal(values<1.1,again<1.1):raise RuntimeError('Immediate reload differs')
            steps=[int(v['step'].item()) for v in saved['optimizer_state']['state'].values() if 'step' in v]
            if not steps or max(steps)!=manifest['epochs']:raise RuntimeError('Wrong measured update count')
            predictions(run/'predictions.csv',data,again)
            record=dict(model=name,seed=seed,modality='Fin+TV',use_graph=True,epochs=manifest['epochs'],checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),optimizer_max_step=max(steps),elapsed_fit_seconds=time.perf_counter()-started,peak_cuda_memory_bytes=peak,immediate_reload_max_abs_diff=float(np.abs(values-again).max()),test_count=len(again))
            save(run/'fit_metadata.json',record);records.append(record);print(json.dumps(dict(stage='model_completed',**record)),flush=True);del model,saved;torch.cuda.empty_cache()
    manifest['training_status']='smoke_passed' if smoke else 'completed';save(out/'manifest.json',manifest);save(out/'summary.json',dict(manifest=manifest,runs=records))


def trees(data,out,smoke):
    import joblib,xgboost
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from threadpoolctl import threadpool_limits
    versions={k:metadata.version(k) for k in ['numpy','scikit-learn','joblib']}
    try:versions['xgboost']=metadata.version('xgboost')
    except metadata.PackageNotFoundError:versions['xgboost-cpu']=metadata.version('xgboost-cpu')
    manifest=dict(**data['provenance'],family='traditional_regression',source_sha256=source_hashes(),tree_parameters=data['policy']['tree_parameters'],package_versions=versions,smoke=smoke,epochs=None,no_test_tuning=True,checkpoint_selection='complete_fixed_fit')
    save(out/'manifest_started.json',manifest);records=[]
    with threadpool_limits(limits=4,user_api='blas'):
        for modality in ['Fin','Fin+TV']:
            for name in ['lr','rf','xgb']:
                for seed in ([17] if name=='lr' or smoke else data['policy']['seeds']):
                    params=data['policy']['tree_parameters'][name].copy()
                    if name=='lr':model=LinearRegression(fit_intercept=True,n_jobs=4)
                    else:
                        if smoke:params['n_estimators']=2
                        model=(RandomForestRegressor if name=='rf' else xgboost.XGBRegressor)(**params,random_state=seed,n_jobs=4)
                    run=out/f'{modality.replace("+","")}-{name}-seed{seed}';run.mkdir();started=time.perf_counter();x=data['features'][modality]
                    print(json.dumps(dict(stage='fitting',model=name,modality=modality,seed=seed)),flush=True)
                    model.fit(x[data['train_rows']],data['train_target']);checkpoint=run/('model.ubj' if name=='xgb' else 'model.joblib')
                    if name=='xgb':model.save_model(checkpoint);loaded=xgboost.XGBRegressor();loaded.load_model(checkpoint);loaded.set_params(device='cpu',n_jobs=4)
                    else:joblib.dump(model,checkpoint,compress=3);loaded=joblib.load(checkpoint)
                    values=np.asarray(model.predict(x[data['test_rows']]),dtype=np.float64)*data['target_scale']+data['target_mean'];again=np.asarray(loaded.predict(x[data['test_rows']]),dtype=np.float64)*data['target_scale']+data['target_mean']
                    if not np.allclose(values,again,rtol=1e-10,atol=1e-12) or not np.array_equal(values<1.1,again<1.1):raise RuntimeError('Tree reload differs')
                    predictions(run/'predictions.csv',data,again);record=dict(model=name,modality=modality,seed=seed,use_graph=False,epochs=None,checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),elapsed_fit_seconds=time.perf_counter()-started,parameters=params,test_count=len(again),effective_device='cpu',immediate_reload_max_abs_diff=float(np.abs(values-again).max()))
                    save(run/'fit_metadata.json',record);records.append(record);print(json.dumps(dict(stage='model_completed',**record)),flush=True);del model,loaded
    manifest['training_status']='smoke_passed' if smoke else 'completed';save(out/'manifest.json',manifest);save(out/'summary.json',dict(manifest=manifest,runs=records))


def main():
    p=argparse.ArgumentParser();p.add_argument('--context',type=Path,required=True);p.add_argument('--kind',choices=['trees','neural'],required=True);p.add_argument('--models',nargs='+');p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    data=load(a.context);a.out.mkdir()
    (trees(data,a.out,a.smoke) if a.kind=='trees' else neural(data,a.out,a.models or list(data['policy']['models']),a.smoke))
    print(json.dumps(dict(stage='completed',kind=a.kind,out=str(a.out))),flush=True)


if __name__=='__main__':main()
