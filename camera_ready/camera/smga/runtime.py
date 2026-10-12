"""Portable command-line entry points for local training and prediction."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from .adapter import SMGAAdapter, SMGAConfig
from .data import incoming_k_hop_subgraph
from .engine import apply_financial_normalizer, seed_everything
from .processor import EvidenceProcessor
from .qwen import QwenSMGA
from .qwen_engine import load_qwen_adapter_checkpoint, train_qwen
from .store import load_graph_json


def read_config(path):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    with Path(path).open('rb') as handle:
        return tomllib.load(handle)


def resolve(base, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def create_model(backbone_path, config, layers, budget, device, training=False):
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        str(backbone_path), local_files_only=True, use_fast=False,
        min_pixels=int(budget.get('min_visual_tokens', 64)) * 28 * 28,
        max_pixels=int(budget.get('max_visual_tokens', 64)) * 28 * 28,
    )
    provider = EvidenceProcessor(
        processor, max_sequence_tokens=int(budget.get('max_sequence_tokens', 8192)),
        max_batch_tokens=int(budget.get('max_batch_tokens', 131072)),
        chunk_token_budget=int(budget.get('chunk_token_budget', 8192)),
    )
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    backbone = Qwen2VLForConditionalGeneration.from_pretrained(
        str(backbone_path), torch_dtype=dtype, attn_implementation='sdpa',
        local_files_only=True, low_cpu_mem_usage=True,
    ).to(device)
    if backbone.config.text_config.hidden_size != config.hidden_size:
        raise ValueError('Backbone hidden size does not match the configuration.')
    model = QwenSMGA(backbone, SMGAAdapter(config), layers,
                     gradient_checkpointing=training).to(device)
    model.set_marker_token_ids(provider.marker_token_ids)
    return model, provider


def train(args):
    path = Path(args.config).resolve()
    config = read_config(path)
    model_config = dict(config['model'])
    backbone = resolve(path.parent, model_config.pop('backbone_path'))
    layers = model_config.pop('insert_layers', [14])
    model_config.pop('torch_dtype', None)
    model_config['num_insertions'] = len(layers)
    cfg = SMGAConfig(**model_config)
    dataset = resolve(path.parent, config['data']['path'])
    graph = load_graph_json(dataset, cfg.hidden_size, cfg.num_classes)
    if graph.target_task != cfg.prediction_task:
        raise ValueError('Dataset and configuration tasks do not match.')
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    seed_everything(int(config['training'].get('seed', 17)))
    model, provider = create_model(backbone, cfg, layers, config.get('processor', {}), device, True)
    output = resolve(path.parent, config['training']['run_dir'])
    if output.exists() and any(output.iterdir()):
        model.close()
        raise FileExistsError('Training output directory must be empty: ' + str(output))
    try:
        train_qwen(model, graph, provider, config['training'], output, device,
                   model_metadata={'target_name': config['data']['target_name']})
    finally:
        model.close()
    print(str(output))


def predict(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Prediction output already exists: ' + str(output))
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = SMGAConfig(**checkpoint['adapter_config'])
    layers = checkpoint.get('insert_layers', [14])
    graph = load_graph_json(args.dataset, cfg.hidden_size, cfg.num_classes)
    if graph.target_task != cfg.prediction_task:
        raise ValueError('Dataset and checkpoint tasks do not match.')
    ids = args.companies or list(graph.company_ids)
    index = {name: i for i, name in enumerate(graph.company_ids)}
    if len(ids) != len(set(ids)) or any(name not in index for name in ids):
        raise ValueError('Requested company IDs must be unique and present in the dataset.')
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    seed_everything(int(checkpoint.get('seed', 17)))
    model, provider = create_model(Path(args.backbone).resolve(), cfg, layers, {}, device)
    try:
        load_qwen_adapter_checkpoint(model, args.checkpoint, device)
        graph = apply_financial_normalizer(graph, model.financial_normalizer)
        requested = torch.zeros_like(graph.test_mask)
        requested[[index[name] for name in ids]] = True
        graph = replace(graph, train_mask=torch.zeros_like(graph.train_mask),
                        val_mask=torch.zeros_like(graph.val_mask), test_mask=requested)
        model.eval()
        records = []
        with torch.no_grad():
            for company in ids:
                sub, mask = incoming_k_hop_subgraph(graph, [index[company]], cfg.graph_depth, 'test')
                sub = sub.to(device)
                result = model(graph_batch=sub, **provider(sub))
                selected = mask.to(result['logits'].device)
                if cfg.prediction_task == 'classification':
                    risk = float(result['probabilities'][selected][0, 1])
                    threshold = float(checkpoint.get('training_config', {}).get('decision_threshold', .5))
                    record = {'company_id': company, 'risk_probability': risk,
                              'predicted_class': int(risk >= threshold)}
                else:
                    normalizer = model.target_normalizer
                    if normalizer is None:
                        raise ValueError('Regression checkpoint is missing target normalization.')
                    value = float(result['predictions'][selected][0])
                    record = {'company_id': company,
                              'prediction': value * float(normalizer['scale']) + float(normalizer['mean'])}
                records.append(record)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    finally:
        model.close()
    print(str(output))


def main():
    parser = argparse.ArgumentParser(prog='camera')
    commands = parser.add_subparsers(dest='command', required=True)
    train_parser = commands.add_parser('train')
    train_parser.add_argument('--config', required=True)
    train_parser.add_argument('--device')
    train_parser.set_defaults(func=train)
    predict_parser = commands.add_parser('predict')
    for name in ['dataset', 'backbone', 'checkpoint', 'output']:
        predict_parser.add_argument('--' + name, required=True)
    predict_parser.add_argument('--companies', nargs='+')
    predict_parser.add_argument('--device')
    predict_parser.set_defaults(func=predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
