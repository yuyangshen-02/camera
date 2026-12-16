# Reproducing the FY2025 experiments

## Environment and weights

The paper runtime used Linux, Python 3.10, PyTorch 2.7.1 with CUDA 12.6, torchvision 0.22.1, Transformers 4.57.1, bitsandbytes 0.49.1, and an NVIDIA A100. Use a compatible CUDA driver and a matching PyTorch/torchvision build. The Llama bridge reads a locally stored, pre-quantized bitsandbytes NF4 backbone. Use the [pinned NF4 build](https://huggingface.co/unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit/tree/25bca24a9e42116fe4a687fba648124be4af45f6). Its model shards, tokenizer and model configuration match the archived training checksums. Pass the downloaded directory through `--model-path`.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[llama,dev]'
hf download unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit \
  --revision 25bca24a9e42116fe4a687fba648124be4af45f6 \
  --local-dir models/Llama-3.2-11B-Vision-Instruct-bnb-4bit
hf download w90q8j/CAMERA-Llama-3.2 --revision ea8d0bcc1a124d6eae3d5a462053705335fe7dd7 \
  --include '*.pt' --local-dir checkpoints
```

## Evaluate the published checkpoints

```bash
MODEL=models/Llama-3.2-11B-Vision-Instruct-bnb-4bit
SNAPSHOT=data/snapshot.json
PAIRS=data/verified_pairs.json

camera-evaluate "$SNAPSHOT" checkpoints/camera-going-concern-fy2025-epoch3.pt \
  --model-path "$MODEL" --evidence-pairs "$PAIRS" \
  --output runs/going-concern.json

camera-evaluate "$SNAPSHOT" checkpoints/camera-altman-zscore-fy2025-epoch3.pt \
  --model-path "$MODEL" --evidence-pairs "$PAIRS" \
  --continuous-targets data/altman_zscore_2025.json --output runs/altman.json
```

The evaluator uses the fixed seed-17 split, graph depth 1, write-back after layer 20, a 16,384-token window, batch size 1 and no summary generation. It accepts a matching `--decision-archive` or encodes evidence as needed. The published regressor uses the original training-set target normalization. Paper evaluation requires the original evidence and labels, financial field order, and matching NF4 backbone.

## Train and evaluate a local run

Prepare the evidence cache once. The original archive planner expects a shared archive directory and node-local scratch on separate mounted volumes. Run both shards sequentially on one GPU or on separate GPUs with access to the same paths.

```bash
ARCHIVE=archives/fy2025
SCRATCH=/path/on/node-local-disk/camera
python -m paper_decision_archive plan "$SNAPSHOT" "$ARCHIVE" "$SCRATCH" --model-path "$MODEL"
python -m paper_decision_archive encode "$SNAPSHOT" "$ARCHIVE" 0 --model-path "$MODEL"
python -m paper_decision_archive encode "$SNAPSHOT" "$ARCHIVE" 1 --model-path "$MODEL"
python -m paper_decision_archive verify "$ARCHIVE"

camera-train "$SNAPSHOT" runs/going-concern-seed17 \
  --model-path "$MODEL" --decision-archive "$ARCHIVE" --evidence-pairs "$PAIRS" \
  --seed 17 --split-seed 17 --epochs 3 --context-budget 16384 --tail-qlora

camera-train "$SNAPSHOT" runs/altman-seed17 \
  --model-path "$MODEL" --decision-archive "$ARCHIVE" --evidence-pairs "$PAIRS" \
  --continuous-targets data/altman_zscore_2025.json \
  --seed 17 --split-seed 17 --epochs 3 --context-budget 16384 --tail-qlora
```

Re-run the same command with `--evaluate-test` to score its validation-selected checkpoint. For the published models use their explicit checkpoint files as shown above. Repeat with `--seed 23` and `--seed 42` and distinct output directories to run the other training seeds on the same split.

## Ablations and comparisons

Use [`scripts/ablate_snapshot.py`](../scripts/ablate_snapshot.py) to prepare no-image or no-text snapshots from the authorized input and re-encode the resulting evidence. The script retains the company roster, labels and graph and removes pairs that use deleted items. Keep the paper’s split and run seeds fixed between variants. Exact runs depend on the archived checkpoints and scripts. The unpaired variant also requires the original archive without the evidence supplement. Flat evidence pooling and standalone graph require their experiment implementations.

The paper compares logistic/linear regression, random forests, XGBoost, GATv2, R-GCN, Graph4MM, KT-GNN and TH-GNN on the same task-specific splits. Reproducing that table requires the original FY2025 baseline code and model-specific inputs. The older experiment archives serve a different comparison protocol.
