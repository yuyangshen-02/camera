"""Evaluate a published CAMERA checkpoint on a labeled FY2025 snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import torch

from paper_decision_archive import DecisionArchive
from paper_llama import DEFAULT_MODEL, PaperLlama
from paper_snapshot import LABEL_YEAR, load_snapshot
from paper_train import PaperCamera, evaluate, restore_trainable

# Original training-target normalization for the published Altman checkpoint.
ALTMAN_NORMALIZER = (-0.2831501601010097, 30.66470152265999)


class SnapshotEvidence:
    """Encode the same decision prefix on demand when no archive is supplied."""

    def __init__(self, bridge, items):
        self.bridge = bridge
        self.items = items
        self.item_features = {}

    def features(self, company):
        if company not in self.item_features:
            self.item_features[company] = self.bridge.capture(
                self.items[company], features_only=True
            )
        return self.item_features[company]

    def __call__(self, company):
        encoded = self.bridge.capture(self.items[company], archive_decision=True)
        self.item_features[company] = (encoded.pop("early"), encoded.pop("middle"))
        return self.bridge.prepare_decision_tail(encoded)


def load_inputs(snapshot_path, pairs_path=None, targets_path=None):
    digest = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    pairs = None
    if pairs_path is not None:
        data = json.loads(pairs_path.read_text())
        if data["snapshot_sha256"] != digest or not data["pairs"]:
            raise ValueError("The pair manifest must contain pairs for the supplied snapshot")
        pairs = data["pairs"]
    targets = None
    if targets_path is not None:
        data = json.loads(targets_path.read_text())
        if data["year"] != LABEL_YEAR:
            raise ValueError("Continuous targets must use the FY2025 outcome year")
        targets = data["values"]
    snapshot = load_snapshot(snapshot_path, 17, continuous_targets=targets, evidence_pairs=pairs)
    if pairs is not None and len(snapshot.graph.pairs) != len(pairs):
        raise ValueError("Some pairs were excluded while loading the snapshot")
    return snapshot, digest


def load_checkpoint(path, financial_fields, regression):
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = state["trainable"]
    outputs = 1 if regression else 2
    if tuple(weights["head.weight"].shape) != (outputs, 4096):
        raise ValueError("Checkpoint head does not match the selected FY2025 task")
    if weights["adapter.financial_encoder.0.weight"].shape[1] != 2 * financial_fields:
        raise ValueError("Checkpoint and snapshot have different financial widths")
    return state


def paper_metrics(metrics, predictions, regression):
    metrics = dict(metrics)
    if regression:
        metrics["medae"] = median(abs(row["prediction"] - row["target"]) for row in predictions)
    else:
        from sklearn.metrics import precision_recall_curve

        labels = [row["label"] for row in predictions]
        scores = [row["risk_probability"] for row in predictions]
        if not 0 < sum(labels) < len(labels):
            raise ValueError("Classification evaluation requires both held-out classes")
        precision, recall, _ = precision_recall_curve(labels, scores)
        metrics["precision_at_60pct_recall"] = float(precision[recall >= 0.60].max())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--evidence-pairs", type=Path)
    parser.add_argument("--continuous-targets", type=Path, help="Select the Altman Z-score task")
    parser.add_argument("--decision-archive", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("the output file already exists")

    regression = args.continuous_targets is not None
    snapshot, digest = load_inputs(args.snapshot, args.evidence_pairs, args.continuous_targets)
    state = load_checkpoint(args.checkpoint, len(snapshot.financial_fields), regression)
    if not torch.cuda.is_available():
        parser.error("the pre-quantized Llama 3.2 Vision backbone requires CUDA")

    bridge = PaperLlama(args.model_path, insert_layer=20, tail_qlora=True, token_budget=16384)
    if args.decision_archive is None:
        evidence = SnapshotEvidence(bridge, snapshot.items)
    else:
        evidence = DecisionArchive(bridge, args.decision_archive, hot_bytes=2**30)
        if evidence.manifest["snapshot_sha256"] != digest:
            raise ValueError("The decision archive belongs to a different snapshot")
    model = PaperCamera(
        bridge, len(snapshot.financial_fields), graph_depth=1, alignment_weight=0.1,
        summary_weight=0.0, archived_decision=True,
        target_normalizer=ALTMAN_NORMALIZER if regression else None,
    )
    restore_trainable(model, state["trainable"])
    metrics, predictions = evaluate(model, snapshot, "test", evidence, batch_size=1)
    metrics = paper_metrics(metrics, predictions, regression)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump({"selected_epoch": state["epoch"], "test": metrics, "predictions": predictions},
                  stream, indent=2, allow_nan=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
