"""Independent checkpoint-only probability retests with actual epoch/state checks."""
import argparse
import csv
from importlib import metadata
import json
from pathlib import Path
import numpy as np
from risk_inputs import load_inputs,read_csv,save_predictions,sha,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--task',choices=['audit','financial_risk'],required=True)
    p.add_argument('--experiment',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    if a.out.exists():raise ValueError('Require a new retest directory')
    data=load_inputs(a.context,a.task)
    source=json.loads((a.experiment/'summary.json').read_text());manifest=source['manifest']
    if manifest['training_status']!='completed' or manifest['smoke']:
        raise ValueError('Retest only complete full experiments')
    for key,value in data['provenance'].items():
        if manifest[key]!=value:raise ValueError('Retest input contract differs: '+key)
    for name in ['risk_inputs.py','risk_models.py','gnn_models.py','graph4mm_risk.py','ktgnn_risk.py','thgnn_risk.py']:
        if sha(Path(__file__).with_name(name))!=manifest['source_sha256'][name]:
            raise ValueError('Critical source changed: '+name)
    for package,version in manifest['package_versions'].items():
        if metadata.version(package)!=version:raise ValueError('Package version changed: '+package)
    a.out.mkdir(parents=True)
    neural=manifest['model_family']=='neural'
    if neural:
        import torch
        from risk_models import Classifier
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        features=torch.from_numpy(data['features']['Fin+TV']).to(a.device)
    else:
        import joblib
        import xgboost
        from threadpoolctl import threadpool_limits
    measured=[]
    for run in source['runs']:
        if neural:
            directory=a.experiment/f"{run['model']}-seed{run['seed']}"
            path=directory/'final_epoch.pt'
        else:
            modality='Fin' if run['modality']=='Fin' else 'FinTV'
            directory=a.experiment/f"{modality}-{run['model']}-seed{run['seed']}"
            path=directory/('model.ubj' if run['model']=='xgb' else 'model.joblib')
        identity=sha(path)
        if identity!=run['checkpoint_sha256']:raise ValueError('Checkpoint differs from completed run')
        if neural:
            state=torch.load(path,map_location='cpu',weights_only=True)
            if state['task_contract']!=data['provenance'] or state['completed_epochs']!=15 or state['num_classes']!=2 or state['seed']!=run['seed'] or state['task']!=a.task:
                raise ValueError('Checkpoint task, seed or actual epochs differ')
            if state['settings']!=data['policy']['models'][run['model']]:raise ValueError('Neural hyperparameters changed')
            if 'rng_state' not in state or 'optimizer_state' not in state:raise ValueError('Missing resumable state')
            steps=[int(v['step'].item()) for v in state['optimizer_state']['state'].values() if 'step' in v]
            if not steps or max(steps)!=15 or min(steps)<1:raise ValueError('Optimizer updates differ from epoch15')
            history=read_csv(directory/'training.csv')
            if [int(r['epoch']) for r in history]!=list(range(1,16)) or any(not np.isfinite(float(v)) for r in history for v in r.values()):
                raise ValueError('Training history differs from 15 finite updates')
            model=Classifier(run['model'],data,state['settings']).to(a.device)
            model.load_state_dict(state['model'],strict=True);model.eval()
            with torch.inference_mode():
                probability=torch.softmax(model(features),dim=1)[data['test_rows'],1].cpu().numpy().astype(np.float64)
            checkpoint_report=dict(path=str(path),sha256=identity,completed_epochs=15,optimizer_max_step=max(steps),optimizer_min_step=min(steps),optimizer_and_rng_saved=True)
            del model,state;torch.cuda.empty_cache()
        else:
            if run['model']=='xgb':
                model=xgboost.XGBClassifier();model.load_model(path);model.set_params(device='cpu',n_jobs=4)
            else:model=joblib.load(path)
            if model.classes_.tolist()!=[0,1]:raise ValueError('Wrong probability class order')
            with threadpool_limits(limits=4,user_api='blas'):
                probability=model.predict_proba(data['features'][run['modality']][data['test_rows']])[:,1].astype(np.float64)
            checkpoint_report=dict(path=str(path),sha256=identity,epochs=None)
            del model
        saved=read_csv(directory/'predictions.csv')
        if [r['company_id'] for r in saved]!=[data['company_ids'][i] for i in data['test_rows']] or [int(r['label']) for r in saved]!=data['labels'][data['test_rows']].tolist():
            raise ValueError('Prediction IDs or labels changed')
        reference=np.array([float(r['risk_probability']) for r in saved])
        if not np.allclose(reference,probability,rtol=1e-5 if neural else 1e-10,atol=1e-6 if neural else 1e-12):
            raise ValueError('Independent checkpoint probabilities differ')
        if not np.array_equal(reference>=.5,probability>=.5):raise ValueError('Independent predicted classes differ')
        if sha(path)!=identity:raise ValueError('Checkpoint changed during inference')
        target=a.out/directory.name;target.mkdir()
        save_predictions(target/'predictions.csv',data,probability)
        measured.append(dict(model=run['model'],seed=run['seed'],modality=run['modality'],use_graph=run['use_graph'],
            task=a.task,checkpoint=checkpoint_report,checkpoint_reloaded=True,training_performed=False,
            predictions=str((target/'predictions.csv').resolve()),test_count=len(probability),
            probability_max_abs_diff=float(np.max(np.abs(probability-reference))),predicted_class_agreement=True,
            solver_converged=run.get('solver_converged')))
        print(json.dumps(dict(stage='retest_passed',model=run['model'],seed=run['seed'],task=a.task,
                             probability_max_abs_diff=measured[-1]['probability_max_abs_diff'])),flush=True)
    expected=15 if neural else 14
    if len(measured)!=expected:raise ValueError('Incomplete checkpoint retests')
    write_json(a.out/'summary.json',dict(manifest=manifest,runs=measured,status='passed'))


if __name__=='__main__':main()
