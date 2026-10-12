"""Frozen task labels over the exactly verified existing feature/graph caches."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def verify_sync(bundle):
    root = Path(bundle)
    manifest = json.loads((root/'manifest.json').read_text())
    for name, identity in manifest['files_sha256'].items():
        if sha(root/name) != identity:
            raise ValueError('Sync file hash differs: '+name)
    return manifest


def load_inputs(context_path, task):
    context = json.loads(Path(context_path).read_text())
    policy = json.loads(Path(context['policy']).read_text())
    if task not in policy['tasks']:
        raise ValueError('Unknown frozen classification task')
    bundle = Path(context['sync'])
    supplied = verify_sync(bundle)
    for name, path in context['caches'].items():
        if sha(path) != policy['expected_cache_sha256'][name]:
            raise ValueError('Original cache bytes changed: '+name)
    old = json.loads(Path(context['caches']['old_dataset']).read_text())
    snapshot = bundle/supplied['tasks'][task]['input_snapshot']
    raw = json.loads(snapshot.read_text())
    if raw['data']['target_task'] != 'classification' or raw['data']['target_name'] != supplied['tasks'][task]['target_name']:
        raise ValueError('Wrong task snapshot')
    if raw['data']['mode'] != 'exploratory' or raw['data']['historical_evaluation'] is not False:
        raise ValueError('Require the declared exploratory dataset')
    company_ids = [c['company_id'] for c in raw['companies']]
    splits = [c['split'] for c in raw['companies']]
    if len(company_ids) != 5680 or len(set(company_ids)) != 5680:
        raise ValueError('Company cohort changed')
    if company_ids != [c['company_id'] for c in old['companies']] or splits != [c['split'] for c in old['companies']]:
        raise ValueError('Original company order/split changed')
    if raw['data']['financial_field_names'] != old['data']['financial_field_names']:
        raise ValueError('Financial input order changed')
    for key in ['relations', 'pairs']:
        if raw[key] != old[key]:
            raise ValueError('Original graph/pairs changed')
    if len(raw['evidence']) != len(old['evidence']):
        raise ValueError('Evidence count changed')
    image_path_changes = 0
    for a, b in zip(raw['evidence'], old['evidence']):
        if {k:v for k,v in a.items() if k != 'image_path'} != {k:v for k,v in b.items() if k != 'image_path'}:
            raise ValueError('An evidence field other than image location changed')
        if a.get('image_path') != b.get('image_path'):
            image_path_changes += 1
    rows = read_csv(bundle/supplied['tasks'][task]['labels'])
    if len(rows) != 5680 or any(c['company_id'] != r['company_id'] or c['split'] != r['split']
            or c['label'] != int(r['label']) for c,r in zip(raw['companies'], rows)):
        raise ValueError('Snapshot labels differ from frozen CSV')
    labels = np.array([int(r['label']) for r in rows], dtype=np.int64)
    if not np.isin(labels, [-1,0,1]).all() or any(labels[i] != -1 for i,s in enumerate(splits) if s == 'unlabeled'):
        raise ValueError('Unknown/context labels changed')
    inherited_train = np.flatnonzero(np.array(splits) == 'train')
    inherited_test = np.flatnonzero(np.array(splits) == 'test')
    selected = {}
    for split in ['train', 'test']:
        selected[split] = np.flatnonzero((np.array(splits) == split) & (labels >= 0))
        if [company_ids[i] for i in selected[split]] != [r['company_id'] for r in read_csv(bundle/task/(split+'_ids.csv'))]:
            raise ValueError('Frozen supervised cohort changed')
        count = supplied['tasks'][task]['counts'][split]
        y = labels[selected[split]]
        if len(y) != count['companies'] or int(y.sum()) != count['positive'] or int((y==0).sum()) != count['negative']:
            raise ValueError('Task class counts changed')
    weights = {str(c): len(selected['train'])/(2*int((labels[selected['train']]==c).sum())) for c in [0,1]}
    if weights != supplied['tasks'][task]['class_weights_training_only']:
        raise ValueError('Training-only class weights changed')
    features = {}
    for key, modality in [('finance','Fin'), ('fused','Fin+TV')]:
        with np.load(context['caches'][key], allow_pickle=False) as cached:
            if cached['company_ids'].tolist() != company_ids or not np.array_equal(cached['train_rows'], inherited_train) or not np.array_equal(cached['test_rows'], inherited_test):
                raise ValueError('Feature cohort/split changed')
            features[modality] = cached['features'].copy()
        if features[modality].dtype != np.float32 or not np.isfinite(features[modality]).all():
            raise ValueError('Invalid original feature matrix')
    if features['Fin'].shape != (5680,88) or features['Fin+TV'].shape != (5680,7258) or not np.array_equal(features['Fin'], features['Fin+TV'][:,:88]):
        raise ValueError('Feature blocks changed')
    with np.load(context['caches']['frozen'], allow_pickle=False) as cached:
        if cached['company_ids'].tolist() != company_ids:
            raise ValueError('Frozen graph order changed')
        graph = {k:cached[k].copy() for k in ['edge_index','edge_type','edge_similarity']}
    with np.load(context['caches']['tribe'], allow_pickle=False) as cached:
        tribe = {k:cached[k].copy() for k in cached.files}
    if tribe['company_ids'].tolist() != company_ids:
        raise ValueError('TH-GNN graph order changed')
    source = dict(target_task='classification', target_name=supplied['tasks'][task]['target_name'], task=task,
        data_mode='exploratory', historical_evaluation=False, dataset=str(snapshot), dataset_sha256=sha(snapshot),
        definition_sha256=sha(bundle/task/'definition.json'), labels_sha256=sha(bundle/supplied['tasks'][task]['labels']),
        sync_manifest_sha256=sha(bundle/'manifest.json'), input_year=2024, outcome_year=2025,
        graph_companies=5680, inherited_split_counts=supplied['original_split_counts'], split_seed=17,
        supervised_counts=supplied['tasks'][task]['counts'], positive_class=1, decision_threshold=.5,
        class_weights_training_only=weights, normalization_scope='all 4135 inherited original train companies',
        task_unknown_labels_excluded_from_loss_and_metrics=True, original_input_evidence_equal_except_image_paths=True,
        image_location_changes=image_path_changes, cache_sha256=policy['expected_cache_sha256'],
        feature_shape={k:list(v.shape) for k,v in features.items()}, financial_field_names=raw['data']['financial_field_names'],
        fixed_cohort=True, label_fields_not_used_as_features=True, temporal_limitations='same exploratory Wikipedia and financial-version limitations',
        financial_negative_evidence_complete=False if task=='financial_risk' else None)
    del old,raw
    return dict(context=context, policy=policy, provenance=source, company_ids=company_ids,
                labels=labels, train_rows=selected['train'], test_rows=selected['test'],
                features=features, graph=graph, tribe=tribe, class_weights=weights)


def save_predictions(path, data, probability):
    rows = data['test_rows']
    values = np.asarray(probability,dtype=np.float64)
    if values.shape != (len(rows),) or not np.isfinite(values).all() or ((values<0)|(values>1)).any():
        raise ValueError('Invalid one-probability-per-test-company output')
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['company_id','label','risk_probability','prediction','split'])
        for i,p in zip(rows,values):
            writer.writerow([data['company_ids'][i],int(data['labels'][i]),repr(float(p)),int(p>=.5),'test'])


def source_hashes():
    return {p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
