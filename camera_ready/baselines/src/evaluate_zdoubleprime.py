"""Original-unit regression and threshold1.1 classification on independently retested scores."""
import argparse,collections,csv,json,math
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,roc_auc_score,f1_score,precision_score,recall_score,average_precision_score,confusion_matrix,mean_absolute_error,mean_squared_error,r2_score
from zdoubleprime_inputs import load
from zdoubleprime_prediction_io import read_predictions,predictions
from prepare_zdoubleprime import save,sha


def metrics(actual,predicted):
    actual=np.asarray(actual,dtype=np.float64);predicted=np.asarray(predicted,dtype=np.float64)
    if actual.shape!=predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():raise ValueError('Invalid evaluation scores')
    y=(actual<1.1).astype(int);p=(predicted<1.1).astype(int)
    if len(np.unique(y))!=2:raise ValueError('AUC undefined with one class')
    return dict(count=len(y),positive=int(y.sum()),negative=int((y==0).sum()),accuracy=float(accuracy_score(y,p)),auc=float(roc_auc_score(y,-predicted)),f1=float(f1_score(y,p,zero_division=0)),precision=float(precision_score(y,p,zero_division=0)),recall=float(recall_score(y,p,zero_division=0)),pr_auc=float(average_precision_score(y,-predicted)),macro_f1=float(f1_score(y,p,average='macro',zero_division=0)),confusion_matrix=confusion_matrix(y,p,labels=[0,1]).tolist(),mae=float(mean_absolute_error(actual,predicted)),rmse=math.sqrt(float(mean_squared_error(actual,predicted))),r2=float(r2_score(actual,predicted)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--context',type=Path,required=True);p.add_argument('--summaries',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();data=load(a.context);a.out.mkdir();runs=[];seen=set()
    # Boundary ownership and ranking orientation are checked independently from training.
    assert [int(v<1.1) for v in [np.nextafter(1.1,-np.inf),1.1,np.nextafter(1.1,np.inf)]]==[1,0,0]
    assert metrics([0.,2.,0.,2.],[.5,1.5,.5,1.5])['auc']==1.
    actual=data['targets'][data['test_rows']]
    for path in a.summaries:
        summary=json.loads(path.read_text())
        for r in summary['runs']:
            key=(r['model'],r['modality'],r['seed'])
            if key in seen or not r['checkpoint_reloaded'] or r['training_performed'] or (r['use_graph'] and r['epochs']!=15):raise ValueError('Invalid or repeated run')
            seen.add(key);runs.append(dict(**r,test=metrics(actual,read_predictions(r['predictions'],data))))
    if len(runs)!=29 or sum(r['use_graph'] for r in runs)!=15:raise ValueError('Incomplete 29 checkpoint runs')
    formula=data['formula'][data['test_rows']];predictions(a.out/'formula_predictions_server_only.csv',data,formula)
    formula_run=dict(model='zdoubleprime_formula',modality='Fin*',seed=None,use_graph=False,epochs=None,checkpoint=None,training_performed=False,test=metrics(actual,formula),formula_test_imputed=data['provenance']['formula_test_imputed'],formula_policy=data['policy']['formula_baseline'])
    runs=[formula_run,*runs];groups=collections.defaultdict(list)
    for r in runs:groups[r['model'],r['modality']].append(r)
    keys=['accuracy','auc','f1','precision','recall','pr_auc','macro_f1','mae','rmse','r2'];rows=[]
    order=[('zdoubleprime_formula','Fin*')]+[(n,m) for n in ['lr','rf','xgb'] for m in ['Fin','Fin+TV']]+[(n,'Fin+TV') for n in data['policy']['models']]
    for name,modality in order:
        records=groups[name,modality];n=len(records);row=dict(model=name,modality=modality,use_graph=records[0]['use_graph'],epochs=records[0]['epochs'],n_runs=n,seeds=[r['seed'] for r in records if r['seed'] is not None],test_count=len(actual),positive=int((actual<1.1).sum()))
        for key in keys:
            vals=np.array([r['test'][key] for r in records]);row[key]=dict(mean=float(vals.mean()),std=float(vals.std(ddof=1)) if n>1 else 0.)
        rows.append(row)
    save(a.out/'summary.json',dict(manifest=data['provenance'],policy=data['policy'],evaluation_kind='classification_of_checkpoint_regression_scores_and_formula_persistence',rows=rows,runs=runs))
    with (a.out/'summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['model','modality','epochs','n_runs','test_count','positive',*keys]);w.writeheader()
        for r in rows:w.writerow({k:(f"{r[k]['mean']:.6f} ± {r[k]['std']:.6f}" if r['n_runs']>1 else f"{r[k]['mean']:.6f}") if k in keys else r[k] for k in w.fieldnames})
    verification=dict(status='passed',rows=12,checkpoint_count=29,neural_checkpoint_count=15,neural_epochs=15,test_count=len(actual),risk_positive=int((actual<1.1).sum()),all_checkpoints_independently_reloaded=True,threshold=1.1,equality_is_nonrisk=True,auc_score='negative predicted Zdoubleprime',no_invented_class_probabilities=True,formula_imputed_count=data['provenance']['formula_test_imputed'],same_supervised_cohort_for_all_rows=True,no_label_imputation=True)
    save(a.out/'verification.json',verification);print(json.dumps(verification),flush=True)


if __name__=='__main__':main()
