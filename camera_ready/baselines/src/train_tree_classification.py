"""Fixed predeclared weighted LR/RF/XGBoost classification, Fin and Fin+TV."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import time
import warnings
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import xgboost
from risk_inputs import load_inputs,save_predictions,sha,source_hashes,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--task',choices=['audit','financial_risk'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.out.exists():raise ValueError('Require a new tree output directory')
    data=load_inputs(a.context,a.task);a.out.mkdir(parents=True)
    class_weights={int(k):v for k,v in data['class_weights'].items()}
    y=data['labels'][data['train_rows']]
    seeds=[17] if a.smoke else data['policy']['seeds']
    tasks=[]
    for modality in ['Fin','Fin+TV']:
        for name in ['lr','rf','xgb']:
            for seed in ([17] if name=='lr' else seeds):
                params=data['policy']['tree_parameters'][name].copy()
                if a.smoke and name!='lr':params['n_estimators']=2
                if name=='lr':model=LogisticRegression(**params,class_weight=class_weights,random_state=seed)
                elif name=='rf':model=RandomForestClassifier(**params,class_weight=class_weights,random_state=seed,n_jobs=4)
                else:model=xgboost.XGBClassifier(**params,random_state=seed,n_jobs=4)
                tasks.append((modality,name,seed,model,params))
    versions={name:metadata.version(name) for name in ['numpy','scikit-learn','joblib']}
    try:
        versions['xgboost']=metadata.version('xgboost')
    except metadata.PackageNotFoundError:
        versions['xgboost-cpu']=metadata.version('xgboost-cpu')
    manifest=dict(**data['provenance'],model_family='traditional_classification',model_seeds=seeds,
        parameters_predeclared=[dict(modality=m,model=n,seed=s,parameters=p) for m,n,s,_,p in tasks],
        class_weighting='training-only balanced; sklearn class_weight and XGBoost sample_weight, no double weighting',
        regularization='LogisticRegression C=1; RF max_features=sqrt classification default fixed before evaluation',
        epoch=None,checkpoint_selection='complete_fixed_fit',smoke=a.smoke,source_sha256=source_hashes(),
        package_versions=versions,early_stopping=False,training_status='started',no_test_tuning=True)
    write_json(a.out/'manifest_started.json',manifest)
    measured=[]
    with threadpool_limits(limits=4,user_api='blas'):
        for modality,name,seed,model,params in tasks:
            label='Fin' if modality=='Fin' else 'FinTV'
            run=a.out/f'{label}-{name}-seed{seed}';run.mkdir()
            x=data['features'][modality]
            print(json.dumps(dict(stage='fitting',task=a.task,modality=modality,model=name,seed=seed)),flush=True)
            started=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                if name=='xgb':model.fit(x[data['train_rows']],y,sample_weight=np.array([class_weights[int(v)] for v in y]))
                else:model.fit(x[data['train_rows']],y)
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
            # The predeclared iteration cap is kept; no test-driven solver/parameter changes.
            checkpoint=run/('model.ubj' if name=='xgb' else 'model.joblib')
            if name=='xgb':model.save_model(checkpoint)
            else:joblib.dump(model,checkpoint,compress=3)
            if model.classes_.tolist()!=[0,1]:raise ValueError('Risk probability class order changed')
            prediction=model.predict_proba(x[data['test_rows']])[:,1].astype(np.float64)
            if name=='xgb':loaded=xgboost.XGBClassifier();loaded.load_model(checkpoint);loaded.set_params(device='cpu',n_jobs=4)
            else:loaded=joblib.load(checkpoint)
            again=loaded.predict_proba(x[data['test_rows']])[:,1].astype(np.float64)
            if not np.allclose(prediction,again,rtol=1e-10,atol=1e-12):raise RuntimeError('Immediate tree checkpoint probability agreement failed')
            save_predictions(run/'predictions.csv',data,again)
            record=dict(task=a.task,modality=modality,model=name,seed=seed,use_graph=False,epochs=None,
                test_count=len(again),checkpoint_sha256=sha(checkpoint),effective_device='cpu',
                elapsed_fit_seconds=time.perf_counter()-started,solver_converged=converged,
                warnings=[str(w.message) for w in caught],parameters=params,
                n_iter=model.n_iter_.tolist() if name=='lr' else None,
                immediate_reload_max_abs_diff=float(np.max(np.abs(prediction-again))),predictions=str((run/'predictions.csv').resolve()))
            write_json(run/'metrics.json',record);measured.append(record)
            print(json.dumps(dict(stage='model_completed',**record)),flush=True)
            del model,loaded
    manifest['training_status']='smoke_passed' if a.smoke else 'completed'
    write_json(a.out/'manifest.json',manifest);write_json(a.out/'summary.json',dict(manifest=manifest,runs=measured))
    print(json.dumps(dict(stage=manifest['training_status'],task=a.task,models=len(measured),out=str(a.out))),flush=True)


if __name__=='__main__':main()
