<h1 align="center">CAMERA</h1>

<p align="center"><strong>Coverage-Aware Multimodal Enterprise Risk Assessment</strong></p>

<p align="center">
  Yuyang Shen<sup>1,2,*</sup>, Dingcheng Liu<sup>1,2,*</sup>, Peng Wang<sup>1</sup>,
  Pan Wei<sup>1</sup>, Shan Dai<sup>1,2,†</sup><br>
  <sup>1</sup>The Chinese University of Hong Kong, Shenzhen &nbsp;·&nbsp;
  <sup>2</sup>Shenzhen Research Institute of Big Data<br>
  <sub>* Equal contribution &nbsp;·&nbsp; † Corresponding author</sub>
</p>

<p align="center">
  <a href="https://huggingface.co/w90q8j/CAMERA-Llama-3.2">Checkpoints</a> &nbsp;·&nbsp;
  <a href="docs/data.md">Data format</a> &nbsp;·&nbsp;
  <a href="docs/reproduce.md">Reproduction</a>
</p>

## Overview

CAMERA estimates enterprise risk from financial statements, news, images, and directed relationships between firms. It adds a low-rank graph adapter to a pretrained vision–language model so that firms with limited evidence can draw on information from their neighbors. This release covers FY2025 going-concern classification and Altman Z-score regression on U.S.-listed firms.

## Framework

<p align="center">
  <img src="assets/framework.png" width="100%" alt="CAMERA paper architecture showing the frozen vision–language backbone, selective fusion, hierarchical pooling, and directed graph propagation">
</p>

- **Selective fusion** uses verified text–image correspondences for alignment and retains unpaired evidence.
- **Hierarchical pooling** pools evidence within each observed modality before combining modalities. Availability and item counts inform the aggregation.
- **Directed propagation** pools incoming messages within each relation channel and combines channels using coverage features. The adapter writes the update to the company token, and the task head reads the final decision token.

## Model zoo

| Task | Checkpoint | Output |
| --- | --- | --- |
| FY2025 going-concern classification | [Epoch 3](https://huggingface.co/w90q8j/CAMERA-Llama-3.2/blob/ea8d0bcc1a124d6eae3d5a462053705335fe7dd7/camera-going-concern-fy2025-epoch3.pt) · [Epoch 2](https://huggingface.co/w90q8j/CAMERA-Llama-3.2/blob/ea8d0bcc1a124d6eae3d5a462053705335fe7dd7/camera-going-concern-fy2025-epoch2.pt) | Risk probability |
| FY2025 Altman Z-score regression | [Epoch 3](https://huggingface.co/w90q8j/CAMERA-Llama-3.2/blob/ea8d0bcc1a124d6eae3d5a462053705335fe7dd7/camera-altman-zscore-fy2025-epoch3.pt) | Z-score on its original scale |

Both tasks use a local 4-bit NF4 copy of [Llama 3.2 11B Vision Instruct](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct). The CAMERA files contain the adapter, QLoRA parameters, and task head. See the [backbone and checkpoint setup](docs/reproduce.md#environment-and-weights).

## Installation

Python 3.10 or later. The paper environment used PyTorch 2.7.1 with CUDA 12.6 and Transformers 4.57.1. Install the core package to run the CPU example and tests.

```bash
git clone https://github.com/yuyangshen-02/camera.git
cd camera
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python examples/smoke_test.py
```

## Quick start

The CPU example reads a fictional dataset and runs the graph adapter with random weights. For checkpoint inference and evaluation, use a CUDA environment and a [prepared snapshot](docs/data.md).

```bash
camera-evaluate data/snapshot.json checkpoints/camera-going-concern-fy2025-epoch3.pt \
  --model-path models/Llama-3.2-11B-Vision-Instruct-bnb-4bit \
  --evidence-pairs data/verified_pairs.json \
  --output runs/going-concern-evaluation.json
```

The output includes per-company scores and held-out metrics. For Altman Z-score, add `--continuous-targets` and use the regression checkpoint. The [reproduction guide](docs/reproduce.md) includes commands for both tasks, pre-encoding, and training.

## Data and evaluation

The experiments use 2023–2024 evidence and fixed, company-level 70/10/20 splits. The archived evidence and outcome labels require authorized data access. The [data guide](docs/data.md) describes the input formats and includes a synthetic snapshot.

| FY2025 task | Held-out firms | CAMERA in the manuscript |
| --- | ---: | --- |
| Going concern | 699 (74 positives) | P@60% recall **0.6430 ± 0.019** · ROC–AUC **0.9337 ± 0.002** |
| Altman Z-score | 565 | MAE **9.4719 ± 0.003** · MedAE **2.9334 ± 0.025** |

The table reports the manuscript’s three-seed aggregates. The checkpoint card gives the metrics for the individual published runs.

## Repository structure

```text
assets/      Architecture panel from the paper
camera/      Llama bridge, graph adapter, training and evaluation
docs/        Data format, reproduction and source provenance
examples/    Synthetic snapshot and CPU example
licenses/    Backbone license and attribution
scripts/     Prepared-snapshot ablation utility
tests/       Published workflow checks
```

## Citation

```bibtex
@unpublished{shen2026camera,
  title  = {CAMERA: Coverage-Aware Multimodal Enterprise Risk Assessment},
  author = {Shen, Yuyang and Liu, Dingcheng and Wang, Peng and Wei, Pan and Dai, Shan},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and acknowledgements

**Built with Llama.** See the [Llama 3.2 Community License](licenses/LLAMA-3.2.txt) and [attribution notice](licenses/LLAMA-3.2-NOTICE.txt) for the backbone and corresponding model artifacts. A license for the CAMERA source code is pending author confirmation. [Source and data acknowledgements](docs/provenance.md) record the inputs and the experimental implementation.
