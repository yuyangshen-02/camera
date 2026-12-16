"""Train or evaluate the paper's CAMERA sequence with the Llama NF4 backbone."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from paper_llama import DEFAULT_MODEL, PaperLlama, PrefixBank
from paper_snapshot import END, LABEL_YEAR, RATIOS, SPLITS, START, load_snapshot
from smga.adapter import SMGAAdapter, SMGAConfig
from smga.data import FINANCE, incoming_k_hop_subgraph


def atomic_save(value, path):
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def trainable_state(model):
    return {name: tensor.detach().cpu() for name, tensor in model.named_parameters() if tensor.requires_grad}


def restore_trainable(model, state):
    parameters = {name: tensor for name, tensor in model.named_parameters() if tensor.requires_grad}
    if state.keys() != parameters.keys():
        raise ValueError("Checkpoint trainable parameters do not match this model")
    with torch.no_grad():
        for name, tensor in parameters.items():
            tensor.copy_(state[name])


def prefix_identity(bridge, model_path):
    h = hashlib.sha256()
    for path in (
        Path(__file__).with_name("paper_llama.py"),
        Path(model_path) / "config.json", Path(model_path) / "model.safetensors.index.json",
        Path(model_path) / "tokenizer.json", Path(model_path) / "chat_template.json",
    ):
        h.update(path.read_bytes())
    for path in sorted(Path(model_path).glob("*.safetensors")):
        stat = path.stat()
        h.update(repr((path.name, stat.st_size, stat.st_mtime_ns)).encode())
    dtype = bridge.base.model.vision_model.patch_embedding.weight.dtype
    h.update(repr((bridge.insert, bridge.token_budget, bridge.summary_tokens, bridge.dtype, dtype)).encode())
    return h.hexdigest()


class PrefixStore:
    def __init__(self, bridge, snapshot, directory, identity, resident_bytes=2**30, persist_full=True):
        self.bridge, self.items = bridge, snapshot.items
        self.directory = directory / identity
        self.directory.mkdir(parents=True, exist_ok=True)
        self.resident = OrderedDict()
        self.size, self.limit = 0, resident_bytes
        self.evidence = {}
        self.paths = {}
        self.persist_full = persist_full

    def _path(self, cid):
        if cid in self.paths:
            return self.paths[cid]
        items = [item for item in self.items[cid] if item["modality"] != "finance"]
        identity = hashlib.sha256(json.dumps([cid, items], sort_keys=True).encode())
        for item in items:
            if item["modality"] == "image":
                stat = Path(item["path"]).stat()
                identity.update(repr((stat.st_size, stat.st_mtime_ns)).encode())
        entry = self.directory / f"{identity.hexdigest()}.pt", items
        self.paths[cid] = entry
        return entry

    def features(self, cid):
        if cid not in self.evidence:
            path, _ = self._path(cid)
            features = path.with_suffix(".features.pt")
            if features.is_file():
                self.evidence[cid] = torch.load(features, map_location="cpu", weights_only=True)
            elif not self.persist_full:
                self._save_features(cid, features, self.bridge.capture(self._path(cid)[1], features_only=True))
            else:
                self(cid)
        return self.evidence[cid]

    def _save_features(self, cid, path, groups):
        # Pooled views can share a larger tensor's storage.
        features = tuple({key: value.clone() for key, value in group.items()} for group in groups)
        self.evidence[cid] = features
        if not path.exists():
            atomic_save(features, path)

    def __call__(self, cid):
        if cid in self.resident:
            self.resident.move_to_end(cid)
            return self.resident[cid][0]
        path, items = self._path(cid)
        if self.persist_full and path.is_file():
            bank = PrefixBank(**torch.load(path, map_location="cpu", weights_only=True))
        else:
            bank = self.bridge.capture(items)
            if self.persist_full:
                atomic_save(vars(bank), path)
        if cid not in self.evidence:
            self._save_features(cid, path.with_suffix(".features.pt"), (bank.early, bank.middle))
        size = sum(k.nbytes + v.nbytes for k, v in bank.kv.values())
        while self.resident and self.size + size > self.limit:
            _, (_, removed) = self.resident.popitem(last=False)
            self.size -= removed
        if size <= self.limit:
            self.resident[cid] = (bank, size)
            self.size += size
        return bank


class PaperCamera(nn.Module):
    def __init__(self, llama, financial_fields, graph_depth, alignment_weight, summary_weight,
                 *, archived_decision=False, target_normalizer=None, use_selective_fusion=True):
        super().__init__()
        self.llama = llama
        self.graph_depth = graph_depth
        self.alignment_weight = alignment_weight
        self.summary_weight = summary_weight
        self.archived_decision = archived_decision
        self.target_normalizer = target_normalizer
        self.adapter = SMGAAdapter(SMGAConfig(
            financial_fields=financial_fields, hidden_size=llama.width, graph_width=128,
            relation_rank=8, graph_depth=graph_depth, num_insertions=1,
            num_relations=5, use_evidence_time=True, use_selective_fusion=use_selective_fusion,
        )).to(llama.device)
        self.adapter.classifier.requires_grad_(False)
        self.head = nn.Linear(llama.width, 1 if target_normalizer is not None else 2).to(llama.device)
        if llama.qlora is not None:
            self.lora_parameters = llama.qlora.parameters_only()

    def _neighborhood(self, graph, targets, split, banks):
        batch, mask = incoming_k_hop_subgraph(
            graph, targets, self.graph_depth, split, allow_financial_pairs=True,
        )
        requested = set(torch.where(mask)[0].tolist())
        visual_or_text = batch.item_modality.ne(FINANCE)
        source_banks = {batch.company_ids[i]: banks(batch.company_ids[i]) for i in sorted(requested)}
        feature_loader = getattr(banks, "features", None)
        company_features = {}
        for index in set(batch.item_company[visual_or_text].tolist()):
            cid = batch.company_ids[index]
            if feature_loader is not None:
                company_features[cid] = feature_loader(cid)
            else:
                bank = source_banks[cid] if cid in source_banks else banks(cid)
                company_features[cid] = bank.early, bank.middle
        zero = torch.zeros(self.llama.width)
        early, pooled = [], []
        for company, key, modality in zip(batch.item_company.tolist(), batch.evidence_ids, batch.item_modality.tolist()):
            if modality == FINANCE:
                early.append(zero)
                pooled.append(zero)
            else:
                own_early, own_pooled = company_features[batch.company_ids[company]]
                early.append(own_early[key])
                pooled.append(own_pooled[key])
        early = torch.stack(early) if early else zero.new_empty((0, self.llama.width))
        pooled = torch.stack(pooled) if pooled else early
        batch = replace(batch, early_features=early).to(self.llama.device)
        return batch, mask, source_banks, pooled.to(self.llama.device)

    def forward(self, graph, targets, split, banks, references=None, contribution_sets=(), *, collect_outputs=True):
        batch, target_mask, source_banks, pooled = self._neighborhood(graph, targets, split, banks)
        adapted = self.adapter(batch, pooled_hidden=pooled, allow_financial_pairs=True)
        updates = self.adapter.layer_up[0](adapted.company_states[target_mask.to(adapted.company_states.device)])
        logits, outputs, reference_losses = [], [], []
        target_rows = torch.where(target_mask)[0].tolist()
        for row, delta in zip(target_rows, updates):
            cid = batch.company_ids[row]
            bank = source_banks[cid]
            if self.archived_decision:
                summary = []
                decision_state = self.llama.replay_archived_decision(bank, delta)
            else:
                summary = self.llama.generate_summary(bank, delta)
                decision_state = self.llama.replay(bank, delta, summary)
            logit = self.head(decision_state)[0]
            logits.append(logit)
            if self.target_normalizer is not None:
                if collect_outputs:
                    mean, scale = self.target_normalizer
                    outputs.append({"company_id": cid, "prediction": float(logit.detach().squeeze()) * scale + mean})
                continue
            if references and self.summary_weight and cid in references:
                ref = self.llama._encode(references[cid])[:self.llama.summary_tokens]
                if ref:
                    scores = self.llama.replay(bank, delta, ref, summary_logits=True, decision=False)
                    reference_losses.append(F.cross_entropy(scores[0], torch.tensor(ref, device=scores.device)))
            if collect_outputs:
                risk = int(logit.detach().argmax())
                risk_id = self.llama.marker["risk" if risk else "no_risk"]
                outputs.append({
                    "company_id": cid, "risk": risk, "risk_probability": float(logit.detach().softmax(-1)[1]),
                    "summary": self.llama.tokenizer.decode(summary, skip_special_tokens=True),
                    "output_token_ids": summary + [risk_id],
                })

        if contribution_sets:
            if not collect_outputs or self.training or torch.is_grad_enabled() or len(target_rows) != 1:
                raise ValueError("Run contribution analysis on one target in evaluation with gradients disabled")
            row = target_rows[0]
            result = outputs[0]
            summary = result["output_token_ids"][:-1]
            risk = result["risk"]
            base_probability = logits[0].softmax(-1)[risk]
            records = []
            for sources in contribution_sets:
                sources = set(sources)
                mask = torch.tensor(
                    [sources.isdisjoint(ids) for ids in batch.relation_source_ids],
                    device=self.llama.device, dtype=torch.float32,
                )
                masked = self.adapter(batch, pooled_hidden=pooled, edge_mask=mask, allow_financial_pairs=True)
                delta = self.adapter.layer_up[0](masked.company_states[row])
                bank = source_banks[result["company_id"]]
                changed = self.head(self.llama.replay_archived_decision(bank, delta) if self.archived_decision
                                    else self.llama.replay(bank, delta, summary))
                effect = float(base_probability - changed[0].softmax(-1)[risk])
                records.append({"relation_source_ids": sorted(sources), "probability_difference": effect})
            result["relation_contributions"] = records

        logits = torch.stack(logits)
        if self.target_normalizer is not None:
            mean, scale = self.target_normalizer
            target = batch.target_values[target_mask.to(batch.target_values.device)]
            standardized = ((target - mean) / scale).to(logits.dtype)
            mse = F.mse_loss(logits.squeeze(-1), standardized)
            loss = mse + self.alignment_weight * adapted.alignment_loss
            return loss, outputs, {"mse": mse, "alignment": adapted.alignment_loss}
        gold = batch.labels[target_mask.to(batch.labels.device)]
        classification = F.cross_entropy(logits, gold)
        summary_loss = torch.stack(reference_losses).mean() if reference_losses else classification.new_zeros(())
        loss = classification + self.alignment_weight * adapted.alignment_loss + self.summary_weight * summary_loss
        return loss, outputs, {"classification": classification, "alignment": adapted.alignment_loss, "summary": summary_loss}


@torch.no_grad()
def evaluate(model, snapshot, split, store, batch_size):
    model.eval()
    graph = snapshot.graph
    targets = torch.where(getattr(graph, f"{split}_mask"))[0]
    if graph.target_task == "regression":
        actual_by_company = dict(zip(graph.company_ids, graph.target_values.tolist()))
        predictions = []
        for chunk in targets.split(batch_size):
            _, outputs, _ = model(graph, chunk, split, store)
            predictions.extend(outputs)
        for row in predictions:
            row["target"] = actual_by_company[row["company_id"]]
        actual = torch.tensor([row["target"] for row in predictions], dtype=torch.float64)
        estimate = torch.tensor([row["prediction"] for row in predictions], dtype=torch.float64)
        if not torch.isfinite(estimate).all():
            raise FloatingPointError("Nonfinite regression predictions")
        error = estimate - actual
        mse = error.square().mean().item()
        variance = actual.var(unbiased=False).item()
        metrics = {"rmse": math.sqrt(mse), "mae": error.abs().mean().item(),
                   "r2": 1 - mse / variance if variance > 0 else None,
                   "normalized_mse": mse / model.target_normalizer[1] ** 2, "count": len(predictions)}
        return metrics, predictions
    labels = dict(zip(graph.company_ids, graph.labels.tolist()))
    predictions, classification_nll = [], 0.0
    for chunk in targets.split(batch_size):
        _, outputs, losses = model(graph, chunk, split, store)
        predictions.extend(outputs)
        classification_nll += float(losses["classification"]) * len(outputs)
    for prediction in predictions:
        prediction["label"] = labels[prediction["company_id"]]
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
    truth = [row["label"] for row in predictions]
    prediction = [row["risk"] for row in predictions]
    probabilities = [row["risk_probability"] for row in predictions]
    metrics = {
        "classification_nll": classification_nll / len(predictions),
        "accuracy": accuracy_score(truth, prediction), "f1": f1_score(truth, prediction, zero_division=0),
        "roc_auc": roc_auc_score(truth, probabilities), "average_precision": average_precision_score(truth, probabilities),
    }
    return {name: float(value) for name, value in metrics.items()} | {"count": len(predictions)}, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=17, help="model and minibatch seed")
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--graph-depth", type=int, default=1)
    parser.add_argument("--insert-layer", type=int, default=20)
    parser.add_argument("--context-budget", type=int, default=8192)
    parser.add_argument("--summary-tokens", type=int, default=64)
    parser.add_argument("--alignment-weight", type=float, default=0.1)
    parser.add_argument("--no-selective-alignment", action="store_true",
                        help="Disable both pair-based fusion and the contrastive alignment loss")
    parser.add_argument("--summary-weight", type=float, default=0.0)
    parser.add_argument("--tail-qlora", action="store_true")
    parser.add_argument("--decision-archive", type=Path, help="Read pre-encoded evidence and classify without summaries")
    parser.add_argument("--continuous-targets", type=Path, help="Use a 2025 company-to-score file and train a scalar regressor")
    parser.add_argument("--evidence-pairs", type=Path, help="Use verified article-image pairs for this evidence snapshot")
    parser.add_argument("--prefix-cache-dir", type=Path, help="Share frozen company prefixes across tasks")
    parser.add_argument("--log-every", type=int, default=0, help="Log the first training step and every N steps")
    parser.add_argument("--resume", action="store_true", help="Continue from the last saved optimizer step")
    parser.add_argument("--save-every", type=int, default=100, help="Save recovery state every N optimizer steps")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate the saved validation-selected checkpoint")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.graph_depth, args.save_every) < 1 or args.log_every < 0:
        parser.error("epochs, batch size, graph depth, and save interval must be positive")
    if args.resume and args.evaluate_test:
        parser.error("resume and test evaluation are separate operations")
    if args.decision_archive is not None and args.summary_weight:
        parser.error("The pre-encoded decision path cannot use a summary loss")
    if args.continuous_targets is not None and args.decision_archive is None:
        parser.error("Continuous prediction requires the pre-encoded decision path")
    if args.evidence_pairs is not None and args.no_selective_alignment:
        parser.error("This paired training path requires selective alignment")
    ram_cache_gib = int(os.environ.get("CAMERA_PREFIX_RAM_GIB", "1"))
    if ram_cache_gib < 0:
        parser.error("CAMERA_PREFIX_RAM_GIB must be nonnegative")

    torch.manual_seed(args.seed)
    target_bytes = args.continuous_targets.read_bytes() if args.continuous_targets is not None else None
    targets_data = json.loads(target_bytes) if target_bytes is not None else None
    if targets_data is not None and targets_data["year"] != LABEL_YEAR:
        raise ValueError("Continuous targets must match the outcome year")
    snapshot_sha256 = hashlib.sha256(args.snapshot.read_bytes()).hexdigest()
    pair_bytes = args.evidence_pairs.read_bytes() if args.evidence_pairs is not None else None
    pair_data = json.loads(pair_bytes) if pair_bytes is not None else None
    if pair_data is not None and (pair_data["snapshot_sha256"] != snapshot_sha256 or not pair_data["pairs"]):
        raise ValueError("Paired training requires nonempty verified pairs for the exact evidence snapshot")
    snapshot = load_snapshot(args.snapshot, args.split_seed,
                             continuous_targets=targets_data["values"] if targets_data is not None else None,
                             evidence_pairs=pair_data["pairs"] if pair_data is not None else None)
    runner = dict(vars(args))
    if not args.no_selective_alignment:
        runner.pop("no_selective_alignment")
    for key in ("snapshot", "run_dir", "evaluate_test", "prefix_cache_dir", "log_every", "resume", "save_every"):
        runner.pop(key)
    decision_archive = runner.pop("decision_archive")
    runner.pop("continuous_targets")
    runner.pop("evidence_pairs")
    if decision_archive is not None:
        runner["decision_archive_sha256"] = hashlib.sha256((decision_archive / "manifest.json").read_bytes()).hexdigest()
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    graph = snapshot.graph
    if pair_data is not None:
        if len(graph.pairs) != len(pair_data["pairs"]):
            raise ValueError("Some verified pairs were dropped when loading the evidence")
        owners = graph.item_company[graph.pairs[:, 0]]
        visible = graph.train_mask.clone()
        sender, receiver = graph.edge_index.unbind(1)
        for _ in range(args.graph_depth):
            visible[sender[visible[receiver]]] = True
        if not visible[owners].any():
            raise ValueError("No pair can reach any training target")
        runner["evidence_pairs"] = {"sha256": hashlib.sha256(pair_bytes).hexdigest(), "count": len(graph.pairs),
                                    "train_visible_count": int(visible[owners].sum())}
    validation_objective = "classification_nll"
    target_normalizer = None
    if targets_data is not None:
        scored_train = graph.target_values[graph.train_mask]
        mean = scored_train.mean().item()
        scale = scored_train.std(unbiased=False).item()
        target_normalizer = mean, scale if scale > 1e-8 else 1.0
        validation_objective = "rmse"
        runner["continuous_target"] = {"name": targets_data["name"], "sha256": hashlib.sha256(target_bytes).hexdigest(),
                                       "loss": "training_standardized_mse", "validation_metric": validation_objective,
                                       "training_mean": target_normalizer[0], "training_scale": target_normalizer[1]}
    splits = {
        name: [graph.company_ids[i] for i in torch.where(getattr(graph, f"{name}_mask"))[0]]
        for name in SPLITS
    }
    contract = {
        "input_start": START.isoformat(), "input_end_exclusive": END.isoformat(),
        "label_year": LABEL_YEAR, "split_ratios": RATIOS, "companies": splits,
        "snapshot_sha256": snapshot_sha256,
        "code_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                        for name in ("paper_train.py", "paper_snapshot.py", "paper_llama.py",
                                     "smga/data.py", "smga/adapter.py", "qlora.py")},
        "normalizer": snapshot.normalizer, "settings": runner,
    }
    contract = json.loads(json.dumps(contract))
    contract_path = run_dir / "contract.json"
    if args.evaluate_test or args.resume:
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError("Test evaluation settings and snapshot must match the saved training contract")
    elif contract_path.exists():
        raise FileExistsError(f"Training run already exists at {run_dir}; use a new run directory")
    else:
        with contract_path.open("x") as stream:
            json.dump(contract, stream, indent=2)

    llama = PaperLlama(args.model_path, args.insert_layer, args.tail_qlora, args.summary_tokens,
                       token_budget=args.context_budget)
    prefix_hash = prefix_identity(llama, args.model_path)
    cache_dir = args.prefix_cache_dir or run_dir / "prefix_cache"
    if decision_archive is not None:
        from paper_decision_archive import DecisionArchive
        store = DecisionArchive(llama, decision_archive, hot_bytes=ram_cache_gib * 2**30)
    else:
        store = PrefixStore(
            llama, snapshot, cache_dir, prefix_hash, resident_bytes=ram_cache_gib * 2**30,
            persist_full=os.environ.get("CAMERA_SKIP_FULL_PREFIX_FILES") != "1",
        )
    model = PaperCamera(llama, len(snapshot.financial_fields), args.graph_depth, args.alignment_weight,
                        args.summary_weight, archived_decision=decision_archive is not None,
                        target_normalizer=target_normalizer, use_selective_fusion=not args.no_selective_alignment)
    best_path = run_dir / "best.pt"
    if args.evaluate_test:
        state = torch.load(best_path, map_location="cpu", weights_only=True)
        if state["prefix_hash"] != prefix_hash:
            raise ValueError("Backbone, precision, or prefix implementation has changed since training")
        if "trainable" in state:
            restore_trainable(model, state["trainable"])
        else:
            model.load_state_dict(state["model"])
        metrics, predictions = evaluate(model, snapshot, "test", store, args.batch_size)
        result = {"selected_epoch": state["epoch"], "test": metrics, "predictions": predictions}
        (run_dir / "test.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({"selected_epoch": state["epoch"], "test": metrics}), flush=True)
        return

    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    targets = torch.where(graph.train_mask)[0]
    best = float("inf")
    start_epoch, previous_step, previous_loss = 1, 0, 0.0
    order = None
    recovery = run_dir / "recovery.pt"
    if args.resume and recovery.exists():
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        restore_trainable(model, state["trainable"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, previous_step, previous_loss, best = (
            state["epoch"], state["step"], state["train_total"], state["best"],
        )
        order = state["order"]
        torch.random.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], llama.device)
    print(json.dumps({"stage": "training_start", "epoch": start_epoch, "completed_steps": previous_step,
                      "resume_checkpoint": recovery.is_file() and args.resume}), flush=True)

    def save_recovery(epoch, step, train_total, epoch_order):
        atomic_save({
            "trainable": trainable_state(model), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "step": step, "train_total": train_total, "best": best, "order": epoch_order,
            "cpu_rng": torch.random.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(llama.device),
        }, recovery)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        if order is None:
            order = targets[torch.randperm(len(targets))]
        train_total = previous_loss
        for step, chunk in enumerate(order.split(args.batch_size), 1):
            if step <= previous_step:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = model(graph, chunk, "train", store, snapshot.references, collect_outputs=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            train_total += float(loss.detach()) * len(chunk)
            if args.log_every and (step == previous_step + 1 or step % args.log_every == 0):
                print(json.dumps({"stage": "training", "epoch": epoch, "step": step,
                                  "steps_per_epoch": (len(targets) + args.batch_size - 1) // args.batch_size,
                                  "loss": float(loss.detach())}), flush=True)
            if step % args.save_every == 0 or step == (len(targets) + args.batch_size - 1) // args.batch_size:
                save_recovery(epoch, step, train_total, order)
        metrics, _ = evaluate(model, snapshot, "val", store, args.batch_size)
        if metrics[validation_objective] < best:
            best = metrics[validation_objective]
            atomic_save({"trainable": trainable_state(model), "epoch": epoch, "validation": metrics,
                         "prefix_hash": prefix_hash}, best_path)
        row = {"epoch": epoch, "train_loss": train_total / len(targets), "validation": metrics}
        with (run_dir / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        order, previous_step, previous_loss = None, 0, 0.0
        save_recovery(epoch + 1, 0, 0.0, None)


if __name__ == "__main__":
    main()
