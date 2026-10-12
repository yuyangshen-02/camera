# Camera ready baseline reproduction

Final code for **ZChina, Z″, audit risk and comprehensive financial risk**. Neural
baselines use fresh initialization, seeds `17/23/42`, and the **final checkpoint
after 15 full-graph updates**, with no early stopping or test-based selection.
Classical baselines and formulas have no epoch. The existing `smga/` main-model
implementation is used by the ZChina feature pipeline; its training budget is not
changed by this baseline release.

Only final training, input audit, independent checkpoint retest and table code is
included. Prototypes, old continuation campaigns, transfer/packaging scripts,
private data, feature caches, logs, experiment results and weights are excluded.

## Comparison protocol

| Task | Objective | Risk | Effective train / test |
| --- | --- | --- | --- |
| ZChina | Standardized continuous regression | ZChina `<0.5`; equality non-risk | 4,135 / 1,034 |
| Z″ | Standardized continuous regression | Z″ `<1.1`; equality non-risk | 4,038 / 1,014 |
| Audit | Training-only balanced binary classification | Frozen label `1` | Frozen sync snapshot / 1,029 test |
| Financial | Training-only balanced binary classification | Frozen label `1` | Frozen sync snapshot / 1,034 test |

All tasks inherit the same 5,680-company order and seed-17 outer split (4,135
train, 1,034 test, 511 unlabeled/context). Unknown task outcomes are excluded from
supervision/metrics, while their graph nodes remain. Tables retain the effective
task-specific cohorts. Fin has 88 columns and Fin+TV 7,258. Input normalization
uses the original 4,135 train companies; each index target uses its own known
training mean and sample SD. Test labels never enter features, graph construction,
losses, normalization or parameter selection.

Index classification is derived from saved continuous predictions: ROC-AUC/AP
rank **negative predicted index scores**, and F1 uses the lower-score risk class.
Scalar regression outputs are not treated as probabilities. Binary classifiers
use class-1 probability and threshold `>=0.5`. Reports use sample SD (`ddof=1`).
`lr` means ordinary least-squares linear regression for indices and logistic
regression for the binary tasks. RF/XGBoost use 500 trees/rounds and three seeds;
LR/formulas have one run. Fixed parameters are in the source and `configs/`.
Ill-conditioned high-dimensional OLS results are retained without test tuning.

Z″ has **no intercept**:

```text
Z″ = 6.56 (CA−CL)/TA + 3.26 RE/TA + 6.72 EBIT/TA + 1.05 E/TL
RE   = SURPLUS_RESERVE + UNASSIGN_RPOFIT
EBIT = TOTAL_PROFIT + FE_INTEREST_EXPENSE
E    = TOTAL_EQUITY (consolidated book equity)
```

Amounts must be CNY, statement periods match, and TA/TL be positive. Missing
interest expense is unknown, never zero or a replacement profit field: 97 train
and 20 test outcomes are excluded. Formulas carry forward the available 2024
score to predict FY2025. Missing *input* scores use the median of computable
training input scores; outcomes are never imputed. These remain **exploratory**
experiments with inherited financial-version and Wikipedia historical-version
limitations, rather than a point-in-time historical evaluation.

There are six classical rows (LR/RF/XGBoost × Fin/Fin+TV), five graph rows
(GATv2, weighted R-GCN, Graph4MM, KT-GNN, TH-GNN), and the applicable index formula.
Each task saves 14 classical and 15 neural weights. Shared model implementations
are byte-identical to the final experiments; `SOURCE_PROVENANCE.json` records
the experiment and curated source hashes. Corporate adaptations are explicit:

- [Graph4MM](https://proceedings.mlr.press/v267/ning25a.html): HDA diffusion and
  multimodal query fusion with a task head.
- [KT-GNN](https://github.com/wendongbi/KT-GNN): DAFC/DAMP/DTC; text presence defines
  vocal/silent independently of labels. Index tasks use scalar heads/Gaussian KL,
  while binary tasks use categorical heads/KL.
- [TH-GNN](https://github.com/wendongbi/TH-GNN): corporate investment tribes and a
  Wikipedia company co-occurrence **text proxy**, not real news or natural-person shareholders.

## Environment and external inputs

Recorded Linux/Python 3.11 versions: CPU NumPy 2.4.6, scikit-learn 1.9.1,
joblib 1.6.0, xgboost-cpu 3.2.0; ZChina CPU feature pipeline Torch 2.14.1+cpu;
GPU Torch 2.8.0+cu128, PyG 2.7.0, NumPy 2.4.6; frozen Qwen transformers 4.57.1
and accelerate 1.15.0. Install the matching Torch build separately, then
`requirements-cpu.txt` or `requirements-gpu.txt`, and `requirements-qwen.txt`
only for frozen export. Install SMGA from the repository root with
`pip install --no-deps -e .`. Keep CPU/GPU interpreters separate for exact old
checkpoint version checks. CUDA training uses float32 with TF32 disabled and
does not silently fall back to CPU.

Supply data separately. The canonical earlier input handoff contains:

```text
baseline_checkpoints41_20261010/
  inputs/dataset_snapshot.json
  inputs/financial_features.npz
  inputs/company_features.npz
  inputs/frozen_features.npz
  THGNN/tribe_graph.npz
```

Classification additionally needs the unpacked `comparison_sync_20261011/`
manifest, labels, ID lists, definitions and snapshots. Z″ preparation needs the
original financial-statement ZIP and FY2025 ZChina target CSV to align sources.
The context builder verifies canonical cache hashes; it does not silently adopt
different inputs. Request these fixed inputs from the data owner when needed.

All commands below run from the repository root with the appropriate interpreter.
Select a physical GPU with `CUDA_VISIBLE_DEVICES=0`. Outputs must use fresh paths;
earlier experiments are preserved. Paths are resolved at runtime, without
hardcoded personal server accounts. `run.py` forwards arguments to the selected
final script and sets the repository/source import paths.

```bash
python camera_ready/baselines/run.py list
python camera_ready/baselines/run.py zchina-gnn --help
```

## ZChina pipeline

CPU actions `zchina-finance` and `zchina-fused` fit the six classical rows; GPU
action `zchina-frozen` exports frozen, label-free Qwen evidence. Supply `--root`,
`--dataset`, and a fresh `--out`; default SMGA source is this repository. Fused
fits additionally need `--finance-dir` and `--frozen-dir`. Frozen export accepts
`--model` and `--config` for the local Qwen weights and processor configuration.
The original completed feature runs can be reused without another Qwen pass.

```bash
python camera_ready/baselines/run.py zchina-finance --root /path/workspace \
  --dataset /path/dataset.json --jobs 4 --xgb-device cpu --out /path/new/finance
python camera_ready/baselines/run.py zchina-frozen --root /path/workspace \
  --dataset /path/dataset.json --config /path/workspace/configs/exploratory_80_20.toml \
  --model /path/Qwen2-VL-7B-Instruct --out /path/new/frozen
python camera_ready/baselines/run.py zchina-fused --root /path/workspace \
  --dataset /path/dataset.json --finance-dir /path/new/finance \
  --frozen-dir /path/new/frozen --jobs 4 --xgb-device cpu --out /path/new/fused
python camera_ready/baselines/run.py zchina-gnn --root /path/workspace \
  --dataset /path/dataset.json --finance-dir /path/new/finance \
  --frozen-dir /path/new/frozen --fused-dir /path/new/fused --out /path/new/gnn15
```

Repeat the graph command with `zchina-graph4mm`, `zchina-ktgnn` and `zchina-thgnn`
and separate output directories. The GNN action trains both GATv2/R-GCN; all
graph actions default to 15 epochs and support isolated `--smoke` runs.

```bash
# CPU: classical checkpoints; preserve the original BLAS reduction thread count.
python camera_ready/baselines/run.py zchina-retest --root /path/workspace \
  --experiments /path/finance /path/fused --device cpu --blas-threads 4 \
  --out /path/new/trees-retest
# GPU: graph checkpoints.
python camera_ready/baselines/run.py zchina-retest --root /path/workspace \
  --experiments /path/gnn15 /path/graph4mm15 /path/ktgnn15 /path/thgnn15 \
  --device cuda:0 --out /path/new/neural-retest
python camera_ready/baselines/run.py zchina-classify \
  --summaries /path/trees-retest/summary.json /path/neural-retest/summary.json \
  --rule camera_ready/baselines/configs/zchina_rule.json --neural-epochs 15 \
  --out /path/new/zchina-eleven-rows
python camera_ready/baselines/run.py zchina-formula-inputs --dataset /path/dataset.json \
  --raw-zip /path/statements.zip --out /path/new/zchina-formula-audit
python camera_ready/baselines/run.py zchina-formula --dataset /path/dataset.json \
  --audit-dir /path/zchina-formula-audit --rule camera_ready/baselines/configs/zchina_rule.json \
  --source-summary /path/zchina-eleven-rows/summary.json \
  --missing-policy training_formula_median --out /path/new/zchina-results
```

## Audit and comprehensive financial risk

Create one context, then run each task (`audit` and `financial_risk`) separately:

```bash
python camera_ready/baselines/run.py context --task classification \
  --input-bundle /path/baseline_checkpoints41_20261010 \
  --sync /path/comparison_sync_20261011 --out /path/new/classification
# CPU
python camera_ready/baselines/run.py classification-trees \
  --context /path/new/classification/context.json --task audit --out /path/new/audit-trees
# GPU
python camera_ready/baselines/run.py classification-neural \
  --context /path/new/classification/context.json --task audit --out /path/new/audit-neural
```

Run `classification-retest` independently for each output with the same context,
task, `--experiment`, and fresh `--out`; add `--device cuda:0` for the neural lane.
On CPU, run `classification-evaluate --context ... --task audit --summaries
/path/trees-retest/summary.json /path/neural-retest/summary.json --out ...`.
Repeat with `--task financial_risk` and new paths. `classification-render
/path/results/summary.json` makes the result image. Full retests require all
14 classical or 15 neural checkpoints, including the recorded solver status.

## Z″ pipeline

```bash
python camera_ready/baselines/run.py context --task zdoubleprime \
  --input-bundle /path/baseline_checkpoints41_20261010 --raw-zip /path/statements.zip \
  --old-target-csv /path/zchina_scores_2025.csv --out /path/new/zdoubleprime
python camera_ready/baselines/run.py zdoubleprime-prepare --context /path/new/zdoubleprime/context.json
# CPU
python camera_ready/baselines/run.py zdoubleprime-train \
  --context /path/new/zdoubleprime/context.json --kind trees --out /path/new/zdoubleprime/trees
# GPU
python camera_ready/baselines/run.py zdoubleprime-train \
  --context /path/new/zdoubleprime/context.json --kind neural --out /path/new/zdoubleprime/neural
```

Run `zdoubleprime-retest --context ... --experiment ... --out ...` independently
with the appropriate CPU/GPU interpreter for each lane. Then on CPU run
`zdoubleprime-evaluate --context ... --summaries /path/trees-retest/summary.json
/path/neural-retest/summary.json --out ...`. `zdoubleprime-render
/path/results/summary.json` makes both result images. New CSVs write plain floats;
the final reader also accepts preserved NumPy scalar representations without `eval`.

## Existing handoff checkpoints

Old handoffs pin original code filenames/hashes. `bundle-infer` verifies their
code inventory and executes their own final inference entry, preserving the
strict source contract instead of mixing original and curated modules:

```bash
python camera_ready/baselines/run.py bundle-infer --family zdoubleprime \
  --bundle /path/zdoubleprime_epoch15_checkpoints_20261011 \
  --input-bundle /path/baseline_checkpoints41_20261010 \
  --model rgcn --modality Fin+TV --seed 17 --device cuda:0 --out /path/new/inference
```

ZChina uses `--family zchina`, its epoch-15 handoff, `--group GNN15` (or the
corresponding group), and `--classification`. Audit/financial use `--family
classification`, the two-task handoff, `--task audit` or `financial_risk`, and
`--sync /path/comparison_sync_20261011`. No inference action trains a model.
Z″ metrics additionally require external `--target-audit`; without it only
aggregate inference status is reported. Its v2 entry preserves the original
effective test batch for ill-conditioned Fin+TV OLS.

## Main tables and tests

```bash
python camera_ready/baselines/run.py tables --zchina /path/zchina-results/summary.json \
  --zdoubleprime /path/zdoubleprime-results/summary.json --audit /path/audit-results/summary.json \
  --financial /path/financial-results/summary.json --out /path/new/main-table
python -m unittest discover -s camera_ready/baselines/tests -v
```

Tables validate complete model/seed coverage, thresholds, effective cohorts and
the 15-epoch graph budget, and copy aggregate values exactly without recomputing
metrics. Outputs are JSON, CSV, `classification_four_targets.png` and
`regression_two_indices.png`; `--no-images` writes only JSON/CSV.
