"""Independent process inference from final Zdoubleprime checkpoints, with no fitting."""
import argparse,csv,json
from importlib import metadata
from pathlib import Path
import numpy as np
from zdoubleprime_inputs import load
from zdoubleprime_prediction_io import predictions,read_predictions
from prepare_zdoubleprime import sha,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--context',type=Path,required=True);p.add_argument('--experiment',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    data=load(a.context);source=json.loads((a.experiment/'summary.json').read_text());m=source['manifest'];a.out.mkdir()
    if m.get('training_status')!='completed' or m['smoke'] or any(m[k]!=v for k,v in data['provenance'].items()):raise ValueError('Require exact completed task contract')
    for name,identity in m['source_sha256'].items():
        if sha(Path(__file__).with_name(name))!=identity:raise ValueError('Training source changed '+name)
    for package,version in m['package_versions'].items():
        if metadata.version(package)!=version:raise ValueError('Package version differs '+package)
    if m['family']=='neural_regression':
        import torch
        from zdoubleprime_models import Regressor,infer
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        if not torch.cuda.is_available():raise ValueError('GPU retest unavailable')
        features=torch.from_numpy(data['features']['Fin+TV']).to('cuda:0')
    else:
        import joblib,xgboost
        from threadpoolctl import threadpool_limits
        limits=threadpool_limits(limits=4,user_api='blas')
    records=[]
    for run in source['runs']:
        checkpoint=Path(run['checkpoint']);key=checkpoint.parent.name;dest=a.out/key;dest.mkdir();identity=sha(checkpoint)
        if identity!=run['checkpoint_sha256']:raise ValueError('Checkpoint changed')
        previous=read_predictions(checkpoint.parent/'predictions.csv',data)
        if run['use_graph']:
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            for k,value in dict(model_name=run['model'],seed=run['seed'],completed_epochs=15,target_name='zdoubleprime_2025',task_contract=data['provenance'],settings=m['settings'][run['model']],source_sha256=m['source_sha256']).items():
                if state.get(k)!=value:raise ValueError('Checkpoint contract mismatch '+k)
            steps=[int(v['step'].item()) for v in state['optimizer_state']['state'].values() if 'step' in v]
            if max(steps)!=15 or 'rng_state' not in state:raise ValueError('Not resumable epoch15 checkpoint')
            with (checkpoint.parent/'training.csv').open(newline='') as f:history=list(csv.DictReader(f))
            if [int(r['epoch']) for r in history]!=list(range(1,16)):raise ValueError('Actual epoch history differs')
            model=Regressor(run['model'],data,m['settings'][run['model']]).to('cuda:0');model.load_state_dict(state['model'],strict=True);values=infer(model,features,data);del model,state;torch.cuda.empty_cache()
            agree=np.allclose(values,previous,rtol=1e-5,atol=1e-6)
        else:
            if run['model']=='xgb':model=xgboost.XGBRegressor();model.load_model(checkpoint);model.set_params(device='cpu',n_jobs=4)
            else:model=joblib.load(checkpoint)
            values=np.asarray(model.predict(data['features'][run['modality']][data['test_rows']]),dtype=np.float64)*data['target_scale']+data['target_mean'];del model
            agree=np.allclose(values,previous,rtol=1e-10,atol=1e-12)
        if not agree or not np.array_equal(values<1.1,previous<1.1) or sha(checkpoint)!=identity:raise ValueError('Checkpoint retest differs')
        predictions(dest/'predictions.csv',data,values)
        record=dict(**run,checkpoint_reloaded=True,training_performed=False,prediction_max_abs_diff=float(np.abs(values-previous).max()),predicted_classes_identical=True,predictions=str((dest/'predictions.csv').resolve()))
        save(dest/'verification.json',record);records.append(record);print(json.dumps(dict(stage='retest_passed',model=run['model'],modality=run['modality'],seed=run['seed'],max_abs_diff=record['prediction_max_abs_diff'])),flush=True)
    save(a.out/'summary.json',dict(manifest=m,runs=records));save(a.out/'verification.json',dict(status='passed',checkpoint_count=len(records),all_checkpoints_reloaded=True,training_performed=False,max_abs_diff=max(r['prediction_max_abs_diff'] for r in records)))


if __name__=='__main__':main()
