"""Separate verified input caches from newly audited Zdoubleprime targets."""
import collections,csv,json
from pathlib import Path
import numpy as np
from prepare_zdoubleprime import sha,save


def source_hashes():return {p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def load(context_path):
    ctx=json.loads(Path(context_path).read_text());policy=json.loads(Path(ctx['policy']).read_text())
    prepared=Path(ctx['campaign'])/'prepared';audit=json.loads((prepared/'audit.json').read_text())
    if audit['policy_sha256']!=sha(ctx['policy']) or sha(prepared/'ingredients_server_only.json')!=audit['ingredients_sha256']:raise ValueError('Audited target contract changed')
    if audit['raw_zip_sha256_before']!=audit['raw_zip_sha256_after']:raise ValueError('Source audit failed')
    for key,path in ctx['caches'].items():
        if sha(path)!=policy['expected_cache_sha256'][key]:raise ValueError('Input cache changed '+key)
    old=json.loads(Path(ctx['caches']['old_dataset']).read_text());records=json.loads((prepared/'ingredients_server_only.json').read_text())
    ids=[c['company_id'] for c in old['companies']];splits=np.array([c['split'] for c in old['companies']])
    if len(ids)!=5680 or len(set(ids))!=5680 or any(r['company_id']!=c['company_id'] or r['split']!=c['split'] for r,c in zip(records,old['companies'])) or len(records)!=len(ids):raise ValueError('Company/order/split mismatch')
    inherited={s:np.flatnonzero(splits==s) for s in ['train','test','unlabeled']}
    if {s:len(rows) for s,rows in inherited.items()}!={'train':4135,'test':1034,'unlabeled':511}:raise ValueError('Frozen cohort changed')
    targets=np.array([r['outcome_score'] if r['supervised'] else np.nan for r in records],dtype=np.float64)
    train=np.flatnonzero((splits=='train')&np.isfinite(targets));test=np.flatnonzero((splits=='test')&np.isfinite(targets))
    if len(train)<100 or len(test)<100 or len(np.unique(targets[test]<1.1))!=2:raise ValueError('Insufficient verified outcomes/classes')
    mean=float(targets[train].mean());scale=float(targets[train].std(ddof=1))
    if not np.isfinite(scale) or scale<=1e-6:raise ValueError('Degenerate train target')
    features={}
    for key,modality,width in [('finance','Fin',88),('fused','Fin+TV',7258)]:
        with np.load(ctx['caches'][key],allow_pickle=False) as c:
            if c['company_ids'].tolist()!=ids or not np.array_equal(c['train_rows'],inherited['train']) or not np.array_equal(c['test_rows'],inherited['test']):raise ValueError('Cache identity changed')
            features[modality]=c['features'].copy()
        if features[modality].shape!=(5680,width) or features[modality].dtype!=np.float32 or not np.isfinite(features[modality]).all():raise ValueError('Invalid input matrix')
    if not np.array_equal(features['Fin'],features['Fin+TV'][:,:88]):raise ValueError('Finance block differs')
    with np.load(ctx['caches']['frozen'],allow_pickle=False) as c:
        if c['company_ids'].tolist()!=ids:raise ValueError('Graph order changed')
        graph={k:c[k].copy() for k in ['edge_index','edge_type','edge_similarity']}
    with np.load(ctx['caches']['tribe'],allow_pickle=False) as c:tribe={k:c[k].copy() for k in c.files}
    if tribe['company_ids'].tolist()!=ids:raise ValueError('Tribe order changed')
    observed=[r['input_score'] for r in records if r['split']=='train' and r['input_score'] is not None]
    if not observed:raise ValueError('No input formula train values')
    fallback=float(np.median(observed));formula=np.array([r['input_score'] if r['input_score'] is not None else fallback for r in records],dtype=np.float64)
    source=dict(target_name='zdoubleprime_2025',target_task='regression',classification='derived from original-unit regression scores',threshold=1.1,risk_positive_class=1,risk_score='negative predicted Zdoubleprime',policy_sha256=sha(ctx['policy']),audit_sha256=sha(prepared/'audit.json'),ingredients_sha256=audit['ingredients_sha256'],raw_source_sha256=audit['raw_zip_sha256_after'],cache_sha256=policy['expected_cache_sha256'],company_count=5680,inherited_split_counts=audit['inherited_split_counts'],supervised_counts={s:dict(count=len(rows),risk=int((targets[rows]<1.1).sum()),nonrisk=int((targets[rows]>=1.1).sum())) for s,rows in [('train',train),('test',test)]},target_normalizer=dict(mean=mean,scale=scale,ddof=1,scope='known inherited training Zdoubleprime only'),feature_normalization='unchanged cache; all 4135 original training companies only',target_imputation=False,input_imputation='existing missing feature masks; input formula missing score uses train input-only median',formula_fallback_value=fallback,formula_train_computable=len(observed),formula_test_imputed=sum(records[i]['input_score'] is None for i in test),graph_visibility='all 5680 original nodes; label fields absent from messages',temporal_limitation=policy['temporal_limitation'])
    return dict(context=ctx,policy=policy,provenance=source,company_ids=ids,records=records,features=features,graph=graph,tribe=tribe,targets=targets,train_rows=train,test_rows=test,train_target=((targets[train]-mean)/scale).astype(np.float64),target_mean=mean,target_scale=scale,formula=formula)
