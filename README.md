# SMGA corporate-risk implementation

Final fixed-budget baseline reproduction for ZChina, Z″, audit risk and
comprehensive financial risk is documented in
[camera_ready/baselines](camera_ready/baselines/README.md). It provides the
15-epoch neural comparison, classical baselines, formula audits, independent
checkpoint retests and unified table generation; data and weights are supplied
separately.

This is a separate Python package for the SMGA method in Section 4 of the manuscript `Multimodal_Graph_Adaptation_for_Corporate_Risk.pdf`. The manuscript, data, downloaded Qwen weights and experiment outputs are kept outside version control. The graph adapter and synthetic training loop run without Qwen; `smga.qwen.QwenSMGA` adds a frozen Qwen2-VL decoder bridge when the optional Transformers dependency is installed.

## Install and run

```bash
git clone https://github.com/yuyangshen-02/selective_gnn_lora_risk_prediction.git
cd selective_gnn_lora_risk_prediction
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,qwen]'
.venv/bin/smga doctor --config configs/demo.toml
.venv/bin/smga train --config configs/demo.toml
.venv/bin/smga evaluate --config configs/demo.toml --checkpoint runs/demo/best.pt --split test
.venv/bin/smga ablate --config configs/demo.toml
.venv/bin/python -m unittest discover -s tests -v
```

Set `model.backbone_path` in TOML to the local Qwen2-VL-7B-Instruct directory. Run `smga doctor --config your.toml --load-model` on the server to validate that the local processor and checkpoint load offline. That option loads all 7B weights and therefore needs enough host memory. The Qwen bridge is pinned to Transformers 4.57.1 and uses the native Qwen2-VL decoder and visual merger.

The demo deliberately trains the graph adapter with synthetic vectors. It validates tensor dimensions, missing-modality behavior, exact K-hop graph minibatching, optimization, metrics, and checkpoints. It does not claim risk-prediction quality and does not load the Qwen weights.

## Dataset interchange contract

For real data, set `data.synthetic=false`, `data.path="dataset.json"`, and `data.financial_fields=P` in the run config. Paths are relative to the config file. JSON uses these top-level records:

```json
{
  "data": {
    "input_start": "2022-01-01T00:00:00+08:00",
    "input_end": "2024-12-31T23:59:59+08:00",
    "financial_fields": 2
  },
  "companies": [
    {"company_id": "000001.SZ", "label": 0, "split": "train", "company_position": 12, "decision_position": 13}
  ],
  "evidence": [
    {"evidence_id": "fin-000001-2024", "company_id": "000001.SZ", "modality": "finance", "available_at": "2024-04-30T10:00:00+08:00", "financial_values": [1.2, null], "financial_mask": [true, false]},
    {"evidence_id": "news-1", "company_id": "000001.SZ", "modality": "text", "available_at": "2024-07-01T09:00:00+08:00", "source_id": "article-1", "text": "source text", "token_span": [2, 6]},
    {"evidence_id": "image-1", "company_id": "000001.SZ", "modality": "vision", "available_at": "2024-07-01T09:00:00+08:00", "source_id": "commons-file-1", "image_path": "/data/images/commons-file-1.jpg", "token_span": [7, 11], "image_index": 0}
  ],
  "pairs": [{"left_evidence_id": "news-1", "right_evidence_id": "image-1", "weight": 1.0, "event_id": "event-1", "justification": "same filing event"}],
  "relations": [{"record_id": "relation-1", "source_company_id": "000001.SZ", "target_company_id": "000002.SZ", "type": "supply", "available_at": "2024-08-01T09:00:00+08:00"}]
}
```

When supplying precomputed Web `early_feature` vectors, use exactly `hidden_size` numbers. Rows may mix precomputed and Qwen-derived features; the availability mask preserves this distinction. `token_span` is a half-open range in each company's processor-produced sequence, after image placeholders have been expanded to merged visual-token positions. `image_index` refers to the source image order; exact graph subbatches remap retained images to packed `image_grid_thw` order. `company_position` is the company marker position and `decision_position` must equal `company_position + 1`. Every evidence span must end before the company marker. Financial rows must have the same fixed width; null values are distinguished by the observation mask. Pair justifications, evidence payloads, and evidence/relation source IDs stay attached to graph rows, including computational inverse edges.

Evidence `available_at` must be timezone-aware and fall inside the configured three-year input window; the loader rejects missing or out-of-window dates. Supply/competition relation dates must also fall in this window; investment records need to be known by the cutoff. Labels use `-1` or omission for unknown; they are never read by a model forward pass. Provide company-level disjoint stratified splits, or omit `split` on every company to generate a repeatable 60/20/20 split using `data.split_seed` (default 17). Synthetic data has separate `data.seed` and `data.split_seed` values. A no-risk label requires complete outcome coverage under the project's prespecified risk definition. Finance normalization is fitted on training-company evidence only and stored in the checkpoint.

Canonical relation inputs are `investment`, `supply` and `competition`, with source-to-target meaning investor-to-investee or supplier-to-customer. Every relation needs `available_at`; set `record_id` or `source_document_id` to retain provenance (otherwise a row ID is generated). The loader creates inverse channels for investment and supply, and both directions for competition; duplicate directed edges are coalesced while preserving source IDs and maximum competition similarity. Out-of-roster counterparties are skipped. Competition rows must provide similarity in `[0.3, 1]`.

## Qwen training integration

On the server, load `AutoConfig` and `AutoProcessor` from the local model directory. Build `SMGAConfig` with `config.text_config.hidden_size`, the prepared finance width, and `num_insertions=len(insert_layers)`. The Qwen bridge inserts after layer 14 by default, freezes the full Qwen model, gathers evidence spans, computes company graph states, and writes only to company marker positions. Bind the fixed, distinct vocabulary tokens using `model.bind_marker_tokens(processor.tokenizer, company_marker, decision_marker)`; the wrapper checks the actual input IDs at both saved positions and does not resize the vocabulary. The callback must produce one independent processor sequence per company in exactly the `GraphBatch` row order, place evidence before the adjacent company/decision markers, and exclude labels and generated text.

`train_qwen` accepts a `batch_provider(subgraph)` callback that reads the retained rows' `evidence_content`, prepares `pixel_values`/`image_grid_thw` and token spans, and returns matching processor tensors. Example experiment setup:

```python
from pathlib import Path
import torch
from transformers import AutoConfig, AutoProcessor, Qwen2VLForConditionalGeneration
from smga.adapter import SMGAConfig
from smga.qwen import validate_marker_tokens
from smga.qwen_engine import run_qwen_comparison_suite

model_path = "/models/Qwen2-VL-7B-Instruct"
hf_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
marker_ids = validate_marker_tokens(processor.tokenizer, company_marker, decision_marker)
smga_config = SMGAConfig(financial_fields=P, hidden_size=hf_config.text_config.hidden_size)

def backbone_factory():
    return Qwen2VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
    )

results = run_qwen_comparison_suite(
    backbone_factory, graph, batch_provider, smga_config, [14], training_config,
    Path("runs/qwen-comparisons"), torch.device("cuda"),
    model_metadata={"dataset_version": dataset_version, "split_seed": split_seed},
    marker_token_ids=marker_ids, gradient_checkpointing=True,
)
```

`batch_provider` is the project-specific part because sequence construction depends on your evidence formatting. `training_config` accepts `gradient_accumulation_steps`; keep `batch_size` small and accumulate gradients if VRAM is limited. Decoder activation checkpointing is supported and preserves graph context during backward recomputation. All insertion layers, decoder layers, and the vision tower must fit on one device for this first implementation; sharded/multi-GPU execution remains unvalidated.

`smga ablate` runs the full adapter, the same-interface MLP branch and component ablations with the same model seed. `run_qwen_comparison_suite` runs Qwen-SMGA, its read/write MLP, attention q/v LoRA and output-level graph fusion sequentially with the same processor callback, split and evaluation code; each run releases its backbone before loading the next. These model comparisons require the actual Qwen checkpoint and prepared evidence data. Message-mask explanations and generated summaries remain outside this first implementation.

## Outputs

Each run writes its best checkpoint, `metrics.json` and `predictions.csv`. Metrics include macro one-vs-rest AUROC/AUPRC, Macro-F1 and positive-class recall, with counts and metrics grouped by modality and incoming relation coverage. Checkpoints retain trainable weights, model settings, normalizer, model seed, split seed and dataset/config provenance. CUDA peak memory, elapsed fit time and test classification latency are recorded where available.

## Real-source preparation for the 2024-only experiment

`python -m smga.preparation --root WORKSPACE` reads the actual Eastmoney finance CSVs,
three relationship XLSX schemas, Wikipedia year manifests and Commons crawler
exports. It preserves source records and writes normalized records plus two model
datasets: historically verified `dataset_strict.json` and an explicitly
`dataset_interface.json` for candidate-data probes and isolated pilots. The active
2025 target is continuous ZChina, imported from `data/labels/zchina_scores_2025.csv`
with every score recomputed from its financial ingredients. Negative scores are
valid; missing scores stay unknown. Regression uses one output, training-only
target standardization, MSE plus alignment, and original-unit MAE/RMSE/R².
Wikipedia is excluded from the main historical experiment by default.

`smga.processor.EvidenceProcessor` is the concrete label-free Qwen batch callback.
It opens retained image files, expands visual tokens, computes exact per-item spans,
remaps image indices, and records adjacent company/decision positions. Fixed
evidence boundary markers use existing vocabulary tokens, so byte-pair tokenization
cannot silently shift the saved spans. Processor truncation is disabled; budget
violations fail with actual sequence/neighborhood sizes.

`python -m smga.server validate|smoke|pilot|train --root WORKSPACE` uses the workspace
configuration and frozen Qwen2-VL-7B. `smoke` checks actual inputs and backward
connectivity. `pilot` executes one epoch on six real scored companies plus exact
neighbors, saves and reloads the adapter, and compares restored predictions. Its
current Wikipedia text and unreviewed inputs are isolated from formal datasets.
`train` checks historical eligibility,
roster dates, complete labels and required source types first. The added
`SMGAConfig.use_evidence_time=False` disables both the evidence-age encoder and age
in evidence attention while retaining metadata dates for eligibility and provenance.

Workspace layout, commands and the continuous-score and news/review contracts are
documented in [deployment/README.md](deployment/README.md), with ordinary and
dense-neighborhood configurations and workspace scripts in the same directory.
