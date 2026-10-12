"""Fixed-cohort binary metrics from independent checkpoint-only retests."""
import argparse
import csv
from importlib import metadata
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,average_precision_score,confusion_matrix,f1_score,precision_score,recall_score,roc_auc_score
from risk_inputs import load_inputs,read_csv,sha,source_hashes,write_json

METRICS=['accuracy','auc','f1','precision','recall','pr_auc','macro_f1']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--task',choices=['audit','financial_risk'],required=True)
    p.add_argument('--summaries',type=Path,nargs=2,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise ValueError('Use a fresh evaluation output directory')
    data=load_inputs(a.context,a.task);actual=data['labels'][data['test_rows']]
    expected_ids=[data['company_ids'][i] for i in data['test_rows']]
    measured=[];sources=[];identities=set()
    for path in a.summaries:
        summary=json.loads(path.read_text())
        if summary['status']!='passed' or summary['manifest']['task']!=a.task:
            raise ValueError('Require matching completed independent retests')
        sources.append(dict(path=str(path),sha256=sha(path)))
        for run in summary['runs']:
            key=(run['modality'],run['model'],run['seed'])
            if key in identities:raise ValueError('Duplicate model/seed')
            identities.add(key)
            rows=read_csv(run['predictions'])
            if [r['company_id'] for r in rows]!=expected_ids or [int(r['label']) for r in rows]!=actual.tolist():
                raise ValueError('Prediction CSV does not match the frozen task cohort')
            probability=np.array([float(r['risk_probability']) for r in rows]);predicted=probability>=.5
            if not np.isfinite(probability).all() or ((probability<0)|(probability>1)).any() or [int(r['prediction']) for r in rows]!=predicted.astype(int).tolist():
                raise ValueError('Invalid probability or fixed threshold')
            metric=dict(count=len(actual),positive=int(actual.sum()),negative=int((actual==0).sum()),
                accuracy=float(accuracy_score(actual,predicted)),auc=float(roc_auc_score(actual,probability)),
                f1=float(f1_score(actual,predicted,pos_label=1,zero_division=0)),
                precision=float(precision_score(actual,predicted,pos_label=1,zero_division=0)),
                recall=float(recall_score(actual,predicted,pos_label=1,zero_division=0)),
                pr_auc=float(average_precision_score(actual,probability)),macro_f1=float(f1_score(actual,predicted,average='macro',zero_division=0)),
                confusion_matrix=confusion_matrix(actual,predicted,labels=[0,1]).tolist())
            measured.append(dict(**run,test=metric,prediction_csv_sha256=sha(run['predictions'])))
    if len(measured)!=29:raise ValueError('Require all 29 fitted classifiers per task')
    rows=[]
    order=[('lr','Fin'),('lr','Fin+TV'),('rf','Fin'),('rf','Fin+TV'),('xgb','Fin'),('xgb','Fin+TV'),
           ('gatv2','Fin+TV'),('rgcn','Fin+TV'),('graph4mm_risk','Fin+TV'),('ktgnn_risk','Fin+TV'),('thgnn_risk','Fin+TV')]
    for model,modality in order:
        runs=[r for r in measured if r['model']==model and r['modality']==modality]
        if sorted(r['seed'] for r in runs)!=([17] if model=='lr' else [17,23,42]):raise ValueError('Missing fixed seeds')
        row=dict(model=model,modality=modality,use_graph=runs[0]['use_graph'],epochs=15 if runs[0]['use_graph'] else None,
                 n_runs=len(runs),seeds=[r['seed'] for r in runs],test_count=len(actual),positive=int(actual.sum()),negative=int((actual==0).sum()))
        for key in METRICS:
            values=np.array([r['test'][key] for r in runs]);row[key]=dict(mean=float(values.mean()),std=float(values.std(ddof=1)) if len(values)>1 else 0.)
        rows.append(row)
    manifest=dict(**data['provenance'],training_status='completed',neural_epochs=15,source_summaries=sources,
        class_probability_column=1,positive_class_metric=1,pr_auc_definition='average_precision_score (AP)',
        confusion_matrix_label_order=[0,1],seed_aggregation='mean and sample standard deviation ddof=1',
        epoch_selection='fixed final epoch15, no validation/test selection',source_sha256=source_hashes(),
        metric_package_version=metadata.version('scikit-learn'),report_scope='classification only; no ZChina regression metrics')
    a.out.mkdir(parents=True)
    write_json(a.out/'summary.json',dict(manifest=manifest,rows=rows,runs=measured,std_ddof=1))
    with (a.out/'summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['model','modality','epochs','n_runs','test_count','positive','negative',*METRICS])
        for row in rows:
            writer.writerow([row[k] if row[k] is not None else '' for k in ['model','modality','epochs','n_runs','test_count','positive','negative']]+[
                f"{row[k]['mean']:.6f}"+(f" ± {row[k]['std']:.6f}" if row['n_runs']>1 else '') for k in METRICS])
    baseline=dict(accuracy=float((actual==0).mean()),f1=0.,recall=0.,pr_auc=float(actual.mean()))
    write_json(a.out/'verification.json',dict(status='passed',rows=11,checkpoint_runs=29,test_count=len(actual),positive=int(actual.sum()),
        all_checkpoints_independently_reloaded=True,threshold=.5,positive_class=1,neural_epochs=15,all_negative_reference=baseline))
    print(json.dumps(dict(stage='evaluated',task=a.task,rows=11,runs=29,test_count=len(actual),out=str(a.out))),flush=True)


if __name__=='__main__':main()
