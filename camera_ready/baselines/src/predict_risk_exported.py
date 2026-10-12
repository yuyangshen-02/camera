"""Portable checkpoint-only risk inference using the supplied sync and previous input bundle."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import numpy as np
from risk_inputs import load_inputs,sha,save_predictions,write_json


def checked(root,inventory,relative):
    path=root/relative;entry=inventory[relative]
    if path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
        raise ValueError('Delivered file differs: '+relative)
    return path


def binary_metrics(y,p):
    predicted=p>=.5;positive=y==1;negative=~positive
    tp=int((predicted&positive).sum());tn=int((~predicted&negative).sum())
    fp=int((predicted&negative).sum());fn=int((~predicted&positive).sum())
    risk_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    nonrisk_f1=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0.
    order=np.argsort(p,kind='stable');sorted_p=p[order]
    _,start,count=np.unique(sorted_p,return_index=True,return_counts=True)
    ranks=np.repeat((2*start+count+1)/2,count)
    npos=int(positive.sum());nneg=int(negative.sum())
    auc=(ranks[y[order]==1].sum()-npos*(npos+1)/2)/(npos*nneg)
    order=np.argsort(-p,kind='stable');ordered_y=y[order]
    ends=np.r_[np.flatnonzero(np.diff(p[order])!=0),len(p)-1]
    cumulative=np.cumsum(ordered_y)[ends];recall=cumulative/npos
    ap=np.sum(np.diff(np.r_[0.,recall])*(cumulative/(ends+1)))
    return dict(count=len(y),positive=npos,negative=nneg,accuracy=(tp+tn)/len(y),auc=float(auc),
        f1=risk_f1,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/npos,pr_auc=float(ap),
        macro_f1=(risk_f1+nonrisk_f1)/2,confusion_matrix=[[tn,fp],[fn,tp]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--input-bundle',type=Path,required=True)
    p.add_argument('--sync',type=Path,required=True,help='Unpacked supplied comparison_sync_20261011 directory')
    p.add_argument('--task',choices=['audit','financial_risk'],required=True)
    p.add_argument('--model',choices=['lr','rf','xgb','gatv2','rgcn','graph4mm_risk','ktgnn_risk','thgnn_risk'],required=True)
    p.add_argument('--modality',choices=['Fin','Fin+TV'],default='Fin+TV')
    p.add_argument('--seed',type=int,choices=[17,23,42],default=17);p.add_argument('--device',default='cpu')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--save-predictions',action='store_true')
    a=p.parse_args()
    if a.out.exists():raise ValueError('Choose a fresh inference output directory')
    root=a.bundle.resolve();old=a.input_bundle.resolve()
    inventories=[{e['path']:e for e in json.loads((r/'file_manifest.json').read_text())['files']} for r in [root,old]]
    policy=checked(root,inventories[0],'metadata/policy.json')
    cache_paths={}
    for name,relative in dict(finance='inputs/financial_features.npz',fused='inputs/company_features.npz',
        frozen='inputs/frozen_features.npz',old_dataset='inputs/dataset_snapshot.json',tribe='THGNN/tribe_graph.npz').items():
        cache_paths[name]=str(checked(old,inventories[1],relative))
    tree=a.model in {'lr','rf','xgb'}
    if not tree and a.modality!='Fin+TV':raise ValueError('These graph classifiers use Fin+TV')
    group=a.task+('/trees' if tree else '/neural')
    manifest=json.loads(checked(root,inventories[0],group+'/manifest.json').read_text())
    if manifest['training_status']!='completed' or manifest['smoke']:raise ValueError('Require final full training')
    if a.seed not in manifest['model_seeds'] or (a.model=='lr' and a.seed!=17):raise ValueError('Missing fixed seed')
    directory_name=('Fin' if a.modality=='Fin' else 'FinTV')+'-' if tree else ''
    directory_name+=f'{a.model}-seed{a.seed}'
    relative=group+'/'+directory_name+'/'+('model.ubj' if a.model=='xgb' else 'model.joblib' if tree else 'final_epoch.pt')
    checkpoint=checked(root,inventories[0],relative)
    final=json.loads(checked(root,inventories[0],a.task+'/results/summary.json').read_text())
    reference=[r for r in final['runs'] if r['model']==a.model and r['modality']==a.modality and r['seed']==a.seed]
    if len(reference)!=1 or reference[0]['checkpoint']['sha256']!=sha(checkpoint):raise ValueError('Checkpoint not present in final verified table')
    for filename in ['risk_inputs.py','risk_models.py','gnn_models.py','graph4mm_risk.py','ktgnn_risk.py','thgnn_risk.py']:
        if sha(Path(__file__).with_name(filename))!=manifest['source_sha256'][filename]:raise ValueError('Critical model/input source differs')
    a.out.mkdir(parents=True)
    context=dict(sync=str(a.sync.resolve()),policy=str(policy),caches=cache_paths)
    write_json(a.out/'portable_context.json',context)
    data=load_inputs(a.out/'portable_context.json',a.task)
    for key,value in data['provenance'].items():
        if key!='dataset' and manifest[key]!=value:raise ValueError('Task/input contract differs: '+key)
    if tree:
        if a.device!='cpu':raise ValueError('Use the original CPU environment for these tree checkpoints')
        for package,version in manifest['package_versions'].items():
            if metadata.version(package)!=version:raise ValueError('Use recorded tree package version: '+package)
        import joblib
        import xgboost
        from threadpoolctl import threadpool_limits
        if a.model=='xgb':
            model=xgboost.XGBClassifier();model.load_model(checkpoint);model.set_params(device='cpu',n_jobs=4)
        else:model=joblib.load(checkpoint)
        if model.classes_.tolist()!=[0,1]:raise ValueError('Wrong class probability order')
        with threadpool_limits(limits=4,user_api='blas'):
            probability=model.predict_proba(data['features'][a.modality][data['test_rows']])[:,1].astype(np.float64)
        epochs=None
    else:
        import torch
        from risk_models import Classifier
        for package,version in manifest['package_versions'].items():
            if metadata.version(package)!=version:raise ValueError('Use recorded neural package version: '+package)
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['completed_epochs']!=15 or state['task']!=a.task or state['seed']!=a.seed or state['num_classes']!=2:
            raise ValueError('Wrong final task/epoch/seed')
        for key,value in data['provenance'].items():
            if key!='dataset' and state['task_contract'][key]!=value:raise ValueError('Saved task contract differs: '+key)
        steps=[int(v['step'].item()) for v in state['optimizer_state']['state'].values() if 'step' in v]
        if not steps or max(steps)!=15 or 'rng_state' not in state:raise ValueError('Wrong or missing resumable epoch15 state')
        model=Classifier(a.model,data,state['settings']).to(a.device)
        model.load_state_dict(state['model'],strict=True);model.eval()
        with torch.inference_mode():
            features=torch.from_numpy(data['features']['Fin+TV']).to(a.device)
            probability=torch.softmax(model(features),dim=1)[data['test_rows'],1].cpu().numpy().astype(np.float64)
        epochs=15
    if not np.isfinite(probability).all() or ((probability<0)|(probability>1)).any():raise ValueError('Invalid risk probabilities')
    metrics=binary_metrics(data['labels'][data['test_rows']],probability)
    differences={k:abs(metrics[k]-reference[0]['test'][k]) for k in ['accuracy','auc','f1','precision','recall','pr_auc','macro_f1']}
    # GPU scatter rounding may perturb almost tied rankings; class decisions must match exactly.
    if metrics['confusion_matrix']!=reference[0]['test']['confusion_matrix'] or any(v>1e-4 for v in differences.values()):
        raise ValueError('Portable metrics differ beyond the recorded tolerance')
    report=dict(status='passed',task=a.task,model=a.model,seed=a.seed,modality=a.modality,epochs=epochs,
        checkpoint_sha256=sha(checkpoint),training_performed=False,classification=metrics,metric_differences=differences,
        max_ranking_metric_tolerance=1e-4,exact_confusion_matrix_required=True,
        explicit_dataset_location_remap=dict(original=manifest['dataset'],portable=data['provenance']['dataset']))
    if a.save_predictions:save_predictions(a.out/'predictions.csv',data,probability)
    write_json(a.out/'metrics.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
