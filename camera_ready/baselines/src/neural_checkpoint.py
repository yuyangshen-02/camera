"""Strict reconstruction of final baseline checkpoints."""
from pathlib import Path


from importlib import metadata


import numpy as np


import torch


from fusion_inputs import sha256


from gnn_models import GraphRegressor, message_weights


NAMES = {'gatv2', 'rgcn', 'graph4mm_risk', 'ktgnn_risk'}


def architecture_file(name):
    if name not in NAMES:
        raise ValueError('Only the four completed neural baselines have epochs')
    return 'gnn_models.py' if name in {'gatv2', 'rgcn'} else name + '.py'


def construct(name, data, settings, device):
    x = torch.from_numpy(data['features'])
    graph = data['graph']
    edges = graph.edge_index.T.contiguous()
    weights = message_weights(graph.edge_type, graph.edge_similarity)
    if name in {'gatv2', 'rgcn'}:
        model = GraphRegressor(name, x.shape[1], settings['hidden'], settings['dropout'], settings['gat_heads'])
    elif name == 'graph4mm_risk':
        from graph4mm_risk import Graph4MMRisk
        model = Graph4MMRisk(x, edges, weights, hidden=settings['hidden'], heads=settings['heads'],
            dropout=settings['dropout'], alpha=settings['alpha'], steps=settings['diffusion_steps'],
            query_tokens_per_node=settings['query_tokens_per_node'], chunk_size=settings['compute_chunk_size'])
    elif name == 'ktgnn_risk':
        from ktgnn_risk import KTGNNRisk
        model = KTGNNRisk(x, edges, weights, hidden=settings['hidden'], dropout=settings['dropout'],
            steps=settings['completion_steps'])
    else:
        raise ValueError('Unsupported neural architecture')
    return model.to(device)


def checked_state(path, name, seed, data, manifest, expected_hash):
    path = Path(path)
    actual = sha256(path)
    if actual != expected_hash:
        raise ValueError('Checkpoint differs from its completed source run')
    arch = architecture_file(name)
    if sha256(Path(__file__).with_name(arch)) != manifest['source_sha256'][arch]:
        raise ValueError('Architecture changed; do not continue under the old method name')
    if metadata.version('torch-geometric') != manifest['package_versions']['torch-geometric']:
        raise ValueError('Require the recorded PyG version')
    state = torch.load(path, map_location='cpu', weights_only=True)
    required = dict(model_name=name, seed=seed, completed_epochs=manifest['settings']['epochs'],
        settings=manifest['settings'], dataset_sha256=manifest['dataset_sha256'],
        fused_feature_source=manifest['fused_feature_source'], target_normalizer=manifest['target_normalizer'])
    for key, value in required.items():
        if state.get(key) != value:
            raise ValueError('Saved neural metadata differs: ' + key)
    if name in {'graph4mm_risk', 'ktgnn_risk'} and state.get('architecture_sha256') != manifest['source_sha256'][arch]:
        raise ValueError('Checkpoint architecture hash differs')
    for key in ['dataset_sha256', 'split_counts', 'financial_field_names', 'target_normalizer', 'financial_normalizer']:
        if data['provenance'][key] != manifest[key]:
            raise ValueError('Continuation uses different input provenance: ' + key)
    for key in ['feature_file_sha256', 'manifest_content_sha256']:
        if data['provenance']['fused_feature_source'][key] != manifest['fused_feature_source'][key]:
            raise ValueError('Continuation uses a different cached feature matrix')
    if sha256(path) != actual:
        raise ValueError('Source checkpoint changed while loading')
    return state


def forward(model, name, features, graph, device):
    if name in {'gatv2', 'rgcn'}:
        return model(features, graph.edge_index.T.contiguous().to(device), graph.edge_type.to(device),
                     message_weights(graph.edge_type, graph.edge_similarity).to(device))
    return model(features)


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_state(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(v) for v in value)
    return value
