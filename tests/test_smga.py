import sys
import tempfile
import unittest
import json
import copy
from types import SimpleNamespace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smga.adapter import SMGAAdapter, SMGAConfig
from smga.baselines import QwenLoRAClassifier, QwenOutputGraph
from smga.data import FINANCE, TEXT, VISION, check_cutoff, incoming_k_hop_subgraph, make_synthetic_batch
from smga.engine import apply_financial_normalizer, fit_financial_normalizer, load_checkpoint, train_adapter
from smga.metrics import classification_metrics
from smga.qwen import QwenSMGA, validate_sequence_layout
from smga.qwen_engine import load_qwen_adapter_checkpoint, run_qwen_comparison_suite, train_qwen
from smga.store import load_graph_json


class SMGATests(unittest.TestCase):
    def setUp(self):
        self.batch = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=7)
        self.config = SMGAConfig(
            financial_fields=4,
            hidden_size=16,
            graph_width=8,
            relation_rank=2,
            graph_depth=1,
            num_insertions=1,
        )

    def test_missing_modalities_and_sparse_graph_are_finite(self):
        model = SMGAAdapter(self.config)
        logits, output = model.classify_graph(self.batch)
        self.assertEqual(tuple(logits.shape), (12, 2))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(output.company_states).all())
        self.assertTrue(torch.isfinite(output.alignment_loss))

    def test_all_evidence_missing_is_finite(self):
        batch = self.batch
        for name in ("financial", "financial_mask", "item_company", "item_modality", "item_spans", "item_age", "duplicate_count", "image_indices"):
            setattr(batch, name, getattr(batch, name)[:0])
        batch.early_features = None
        batch.evidence_ids = []
        batch.evidence_sources = []
        batch.evidence_content = []
        batch.early_feature_mask = torch.empty(0, dtype=torch.bool)
        batch.pairs = torch.empty((0, 2), dtype=torch.long)
        batch.pair_weights = torch.empty(0)
        batch.pair_event_ids = []
        batch.pair_justifications = []
        logits, output = SMGAAdapter(self.config).classify_graph(batch)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(output.company_states).all())

    def test_direction_and_empty_relations_keep_residual_state(self):
        model = SMGAAdapter(self.config).eval()
        no_edges = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=9)
        no_edges.edge_index = torch.empty((0, 2), dtype=torch.long)
        no_edges.edge_type = torch.empty(0, dtype=torch.long)
        no_edges.edge_similarity = torch.empty(0)
        no_edges.relation_source_ids = []
        logits, result = model.classify_graph(no_edges)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(result.company_states.shape[0], no_edges.num_companies)

    def test_no_pair_loss_is_exactly_zero_and_differentiable(self):
        model = SMGAAdapter(self.config)
        self.batch.pairs = torch.empty((0, 2), dtype=torch.long)
        self.batch.pair_weights = torch.empty(0)
        self.batch.pair_event_ids = []
        self.batch.pair_justifications = []
        logits, output = model.classify_graph(self.batch)
        self.assertEqual(float(output.alignment_loss.detach()), 0.0)
        (logits[self.batch.train_mask].sum() + output.alignment_loss).backward()

    def test_zero_up_projection_preserves_native_hidden_and_writeback_is_local(self):
        model = SMGAAdapter(self.config)
        hidden = torch.randn(3, 7, 16)
        positions = torch.tensor([1, 3, 5])
        graph = torch.randn(3, 8)
        unchanged = model.write_back(hidden, positions, graph, 0)
        self.assertTrue(torch.equal(unchanged, hidden))
        with torch.no_grad():
            model.layer_up[0].weight.fill_(0.1)
        updated = model.write_back(hidden, positions, graph, 0)
        untouched = torch.ones(3, 7, dtype=torch.bool)
        untouched[torch.arange(3), positions] = False
        self.assertTrue(torch.equal(updated[untouched], hidden[untouched]))
        self.assertFalse(torch.equal(updated[torch.arange(3), positions], hidden[torch.arange(3), positions]))

    def test_incoming_neighborhood_preserves_exact_one_hop_target(self):
        model = SMGAAdapter(self.config).eval()
        target = int(torch.nonzero(self.batch.test_mask, as_tuple=False)[0])
        with torch.no_grad():
            full, _ = model.classify_graph(self.batch)
            sub, target_mask = incoming_k_hop_subgraph(self.batch, [target], 1, "test")
            cropped, _ = model.classify_graph(sub)
        target_row = int(torch.nonzero(target_mask, as_tuple=False)[0])
        self.assertTrue(torch.allclose(full[target], cropped[target_row], atol=1e-6, rtol=1e-6))
        image_rows = sub.item_modality == VISION
        image_ids = sorted(set(sub.image_indices[image_rows].tolist()))
        self.assertEqual(image_ids, list(range(len(image_ids))))

    def test_two_hop_minibatch_and_company_permutation_are_consistent(self):
        config = SMGAConfig(**{**self.config.__dict__, "graph_depth": 2})
        model = SMGAAdapter(config).eval()
        target = int(torch.nonzero(self.batch.test_mask, as_tuple=False)[0])
        with torch.no_grad():
            full, _ = model.classify_graph(self.batch)
            sub, target_mask = incoming_k_hop_subgraph(self.batch, [target], 2, "test")
            cropped, _ = model.classify_graph(sub)
        target_row = int(torch.nonzero(target_mask, as_tuple=False)[0])
        self.assertTrue(torch.allclose(full[target], cropped[target_row], atol=1e-6, rtol=1e-6))

        permutation = torch.arange(self.batch.num_companies - 1, -1, -1)
        inverse = torch.empty_like(permutation)
        inverse[permutation] = torch.arange(self.batch.num_companies)
        reordered = copy.deepcopy(self.batch)
        reordered.company_ids = [self.batch.company_ids[int(i)] for i in permutation]
        reordered.item_company = inverse[self.batch.item_company]
        reordered.edge_index = inverse[self.batch.edge_index]
        for name in ("labels", "train_mask", "val_mask", "test_mask", "company_positions", "decision_positions"):
            value = getattr(self.batch, name)
            if value is not None:
                setattr(reordered, name, value[permutation])
        with torch.no_grad():
            reordered_logits, _ = model.classify_graph(reordered)
        self.assertTrue(torch.allclose(reordered_logits, full[permutation], atol=1e-6, rtol=1e-6))

    def test_direction_ablation_collapses_reverse_channels_consistently(self):
        config = SMGAConfig(**{**self.config.__dict__, "preserve_relation_direction": False})
        model = SMGAAdapter(config).eval()
        reversed_types = copy.deepcopy(self.batch)
        mapping = torch.tensor([1, 0, 3, 2, 4])
        reversed_types.edge_type = mapping[reversed_types.edge_type]
        with torch.no_grad():
            original, _ = model.classify_graph(self.batch)
            flipped, _ = model.classify_graph(reversed_types)
        self.assertTrue(torch.allclose(original, flipped, atol=1e-6, rtol=1e-6))

    def test_cutoff_requires_timezone_and_valid_window(self):
        check_cutoff("2024-12-31T23:59:59+08:00", "2022-01-01T00:00:00+08:00", "2024-12-31T23:59:59+08:00")
        with self.assertRaises(ValueError):
            check_cutoff("2025-01-01T00:00:00+08:00", "2022-01-01T00:00:00+08:00", "2024-12-31T23:59:59+08:00")
        with self.assertRaises(ValueError):
            check_cutoff("2024-06-01", "2022-01-01T00:00:00+08:00", "2024-12-31T23:59:59+08:00")

    def test_json_loader_stratifies_and_deduplicates_typed_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.json"
            companies = [
                {"company_id": f"C{i}", "label": int(i >= 10)} for i in range(20)
            ]
            evidence = [
                {
                    "evidence_id": f"fin-{i}",
                    "company_id": f"C{i}",
                    "modality": "finance",
                    "available_at": "2024-04-30T10:00:00+08:00",
                    "financial_values": [float(i)],
                    "financial_mask": [True],
                }
                for i in range(20)
            ]
            evidence.append({
                "evidence_id": "text-0", "company_id": "C0", "modality": "text",
                "available_at": "2024-07-01T09:00:00+08:00", "source_id": "article-0",
                "token_span": [2, 4], "text": "verified source text", "early_feature": [0.1] * 16,
            })
            evidence.append({
                "evidence_id": "image-0", "company_id": "C0", "modality": "vision",
                "available_at": "2024-07-01T09:00:00+08:00", "source_id": "commons-0",
                "token_span": [4, 6], "image_index": 0, "image_path": "/images/commons-0.jpg",
            })
            payload = {
                "data": {"financial_fields": 1},
                "companies": companies,
                "evidence": evidence,
                "pairs": [{
                    "left_evidence_id": "text-0", "right_evidence_id": "image-0",
                    "weight": 0.8, "event_id": "event-c0", "justification": "same filing event",
                }],
                "relations": [
                    {"source_company_id": "C0", "target_company_id": "C1", "type": "investment", "available_at": "2021-12-31T12:00:00+08:00"},
                    {"source_company_id": "C1", "target_company_id": "C2", "type": "supply", "available_at": "2023-02-01T12:00:00+08:00"},
                    {"source_company_id": "C2", "target_company_id": "C3", "type": "competition", "available_at": "2024-02-01T12:00:00+08:00", "similarity": 0.5},
                    {"source_company_id": "C2", "target_company_id": "C3", "type": "competition", "available_at": "2024-09-01T12:00:00+08:00", "similarity": 0.9},
                ],
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            batch = load_graph_json(path, hidden_size=16)
            self.assertEqual(int(batch.train_mask.sum()), 12)
            self.assertEqual(int(batch.val_mask.sum()), 4)
            self.assertEqual(int(batch.test_mask.sum()), 4)
            self.assertEqual(batch.edge_index.shape[0], 6)
            self.assertEqual(batch.evidence_content[-2]["text"], "verified source text")
            self.assertEqual(batch.evidence_sources[-2], "article-0")
            self.assertEqual(batch.evidence_content[-1]["image_path"], "/images/commons-0.jpg")
            self.assertEqual(batch.pair_justifications, ["same filing event"])
            self.assertEqual(batch.early_feature_mask[-2:].tolist(), [True, False])
            target_split = "train" if batch.train_mask[0] else "val" if batch.val_mask[0] else "test"
            company_graph, _ = incoming_k_hop_subgraph(batch, [0], 0, target_split)
            self.assertEqual(company_graph.pair_justifications, ["same filing event"])
            self.assertEqual(company_graph.image_indices[company_graph.item_modality == VISION].tolist(), [0])
            competition_row = torch.nonzero(batch.edge_type == 4, as_tuple=False)[0, 0]
            self.assertAlmostEqual(float(batch.edge_similarity[competition_row]), 0.9)
            payload["relations"].append(
                {"source_company_id": "C3", "target_company_id": "C4", "type": "supply", "available_at": "2025-02-01T12:00:00+08:00"}
            )
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_graph_json(path, hidden_size=16)

    def test_masks_and_pairs_are_valid_for_each_modality(self):
        modalities = self.batch.item_modality
        self.assertTrue((modalities == FINANCE).any())
        self.assertTrue((modalities == TEXT).any())
        self.assertTrue((modalities == VISION).any())
        self.assertEqual(set(self.batch.edge_type.tolist()), {0, 1, 2, 3, 4})
        self.assertFalse((self.batch.train_mask & self.batch.val_mask).any())

    def test_financial_normalizer_uses_training_companies_only(self):
        batch = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=31)
        test_row = int(torch.nonzero(batch.test_mask, as_tuple=False)[0])
        finance_row = torch.nonzero((batch.item_company == test_row) & (batch.item_modality == FINANCE), as_tuple=False)[0, 0]
        batch.financial[finance_row] = 1_000_000
        batch.financial_mask[finance_row] = True
        stats = fit_financial_normalizer(batch)
        self.assertLess(float(stats["mean"].abs().max()), 10.0)
        original = batch.financial.clone()
        normalized = apply_financial_normalizer(batch, stats)
        self.assertTrue(torch.allclose(batch.financial, original, equal_nan=True))
        self.assertFalse(torch.allclose(normalized.financial, original, equal_nan=True))

    def test_qwen_decoder_hook_runs_classifier_and_keeps_backbone_frozen(self):
        batch = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=13)
        keep = batch.item_modality != VISION
        batch.financial = batch.financial[keep]
        batch.financial_mask = batch.financial_mask[keep]
        batch.item_company = batch.item_company[keep]
        batch.item_modality = batch.item_modality[keep]
        batch.item_spans = batch.item_spans[keep]
        batch.item_age = batch.item_age[keep]
        batch.duplicate_count = batch.duplicate_count[keep]
        batch.early_features = None
        batch.early_feature_mask = torch.zeros(int(keep.sum()), dtype=torch.bool)
        batch.image_indices = batch.image_indices[keep]
        batch.evidence_ids = [item for item, retained in zip(batch.evidence_ids, keep.tolist()) if retained]
        batch.evidence_sources = [item for item, retained in zip(batch.evidence_sources, keep.tolist()) if retained]
        batch.pairs = torch.empty((0, 2), dtype=torch.long)
        batch.pair_weights = torch.empty(0)
        batch.pair_event_ids = []
        batch.pair_justifications = []
        batch.company_positions = torch.full((batch.num_companies,), 6, dtype=torch.long)
        batch.decision_positions = torch.full((batch.num_companies,), 7, dtype=torch.long)
        validate_sequence_layout(batch, torch.zeros((batch.num_companies, 12), dtype=torch.long))
        invalid = copy.deepcopy(batch)
        invalid.decision_positions = torch.full((invalid.num_companies,), 8, dtype=torch.long)
        with self.assertRaises(ValueError):
            validate_sequence_layout(invalid, torch.zeros((invalid.num_companies, 12), dtype=torch.long))

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.q_proj = torch.nn.Linear(16, 16, bias=False)
                self.self_attn.v_proj = torch.nn.Linear(16, 16, bias=False)

            def forward(self, hidden, **kwargs):
                return (hidden + torch.tanh(self.self_attn.q_proj(hidden) + self.self_attn.v_proj(hidden)),)

        class Visual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed = SimpleNamespace(proj=torch.nn.Conv2d(3, 3, 1))
                self.merger = torch.nn.Linear(16, 16)

        class Language(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(64, 16)
                self.layers = torch.nn.ModuleList([Layer() for _ in range(3)])
                self.norm = torch.nn.LayerNorm(16)

        class BackboneCore(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.language_model = Language()
                self.visual = Visual()
                self.config = SimpleNamespace(hidden_size=16, vision_config=SimpleNamespace(spatial_merge_size=2))

            def get_input_embeddings(self):
                return self.language_model.embed_tokens

            def forward(self, input_ids, **kwargs):
                hidden = self.get_input_embeddings()(input_ids)
                hidden_states = []
                for layer in self.language_model.layers:
                    hidden = layer(hidden)[0]
                    hidden_states.append(hidden)
                final_hidden = self.language_model.norm(hidden)
                return SimpleNamespace(last_hidden_state=final_hidden, hidden_states=tuple(hidden_states[:-1] + [final_hidden]))

        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = BackboneCore()
                self.config = self.model.config

            def gradient_checkpointing_enable(self, **kwargs):
                self.gradient_checkpointing_kwargs = kwargs

        backbone = Backbone()
        model = QwenSMGA(backbone, SMGAAdapter(self.config), insert_layers=[2])
        class Tokenizer:
            def get_vocab(self):
                return {"<|company|>": 62, "<|decision|>": 63}

            def convert_ids_to_tokens(self, token_id):
                return {62: "<|company|>", 63: "<|decision|>"}.get(token_id)

        self.assertEqual(model.bind_marker_tokens(Tokenizer(), "<|company|>", "<|decision|>"), (62, 63))
        marked_ids = torch.randint(0, 60, (12, 12))
        marked_ids[:, 6] = 62
        marked_ids[:, 7] = 63
        output = model(graph_batch=batch, input_ids=marked_ids)
        self.assertEqual(tuple(output["logits"].shape), (12, 2))
        output["logits"][batch.train_mask].sum().backward()
        self.assertTrue(all(parameter.grad is None for parameter in model.backbone.parameters()))
        self.assertIsNotNone(model.classifier.weight.grad)
        self.assertIsNotNone(model.adapter.layer_up[0].weight.grad)

        mixed = copy.deepcopy(batch)
        mixed.early_features = torch.zeros(mixed.num_items, 16)
        mixed.early_feature_mask = torch.zeros(mixed.num_items, dtype=torch.bool)
        text_rows = torch.nonzero(mixed.item_modality == TEXT, as_tuple=False).flatten()
        known_row, derived_row = int(text_rows[0]), int(text_rows[1])
        mixed.early_features[known_row] = 5.0
        mixed.early_feature_mask[known_row] = True
        mixed_ids = torch.randint(0, 60, (12, 12))
        model._input_embeddings = model.backbone.model.get_input_embeddings()(mixed_ids)
        model._prepare_early_features(mixed, mixed_ids, None)
        self.assertTrue(torch.equal(mixed.early_features[known_row], torch.full((16,), 5.0)))
        expected = model._input_embeddings[int(mixed.item_company[derived_row]), 2:6].mean(0)
        self.assertTrue(torch.allclose(mixed.early_features[derived_row], expected))
        model._input_embeddings = None
        lora = QwenLoRAClassifier(Backbone(), num_classes=2, rank=2)
        lora_output = lora(graph_batch=batch, input_ids=torch.randint(0, 64, (12, 12)))
        self.assertEqual(tuple(lora_output["logits"].shape), (12, 2))
        lora_output["logits"][batch.train_mask].sum().backward()
        lora_params = [p for name, p in lora.named_parameters() if "lora_" in name]
        self.assertTrue(lora_params and all(p.grad is not None for p in lora_params))
        output_graph = QwenOutputGraph(Backbone(), SMGAAdapter(self.config))
        output_output = output_graph(graph_batch=batch, input_ids=torch.randint(0, 64, (12, 12)))
        self.assertEqual(tuple(output_output["logits"].shape), (12, 2))
        with tempfile.TemporaryDirectory() as tmp:
            def marked_provider(sub):
                ids = torch.arange(sub.num_companies * 12).reshape(sub.num_companies, 12) % 60
                ids[:, 6] = 62
                ids[:, 7] = 63
                return {"input_ids": ids}

            summary = train_qwen(
                model,
                batch,
                marked_provider,
                {"epochs": 1, "batch_size": 3, "patience": 1, "seed": 3, "alignment_weight": 0.1},
                Path(tmp),
                torch.device("cpu"),
            )
            self.assertEqual(summary["best_epoch"], 1)
            load_qwen_adapter_checkpoint(model, Path(tmp) / "best_qwen_adapter.pt", torch.device("cpu"))
        with tempfile.TemporaryDirectory() as tmp:
            provider = lambda sub: {
                "input_ids": torch.arange(sub.num_companies * 12).reshape(sub.num_companies, 12) % 64
            }
            comparison = run_qwen_comparison_suite(
                Backbone,
                batch,
                provider,
                self.config,
                [2],
                {"epochs": 1, "batch_size": 4, "gradient_accumulation_steps": 2, "patience": 1, "seed": 3, "alignment_weight": 0.1},
                Path(tmp),
                torch.device("cpu"),
            )
            self.assertEqual(set(comparison), {"qwen_smga", "read_write_mlp", "qwen_lora", "output_graph"})
            self.assertTrue((Path(tmp) / "comparison_summary.json").exists())
        checkpointed = QwenSMGA(
            Backbone(), SMGAAdapter(self.config), insert_layers=[2], gradient_checkpointing=True
        )
        checkpointed.train()
        self.assertTrue(checkpointed.backbone.gradient_checkpointing_kwargs["gradient_checkpointing_kwargs"]["use_reentrant"] is False)
        self.assertTrue(checkpointed.backbone.model.language_model.layers[1].training)
        checkpoint_batch = copy.deepcopy(batch)
        checkpoint_batch.early_features = torch.zeros(checkpoint_batch.num_items, 16)
        checkpoint_batch.early_feature_mask = checkpoint_batch.item_modality != FINANCE
        checkpointed._checkpoint_batch = checkpoint_batch
        recomputed = checkpointed.backbone.model.language_model.layers[1](torch.randn(12, 12, 16))[0]
        self.assertEqual(tuple(recomputed.shape), (12, 12, 16))
        checkpointed.finish_backward()
        self.assertIsNone(checkpointed._checkpoint_batch)
        checkpointed.close()
        model.close()

    def test_metrics_report_risk_recall_and_rank_metrics(self):
        labels = torch.tensor([0, 1, 0, 1])
        probabilities = torch.tensor([[.9, .1], [.2, .8], [.8, .2], [.1, .9]])
        metrics = classification_metrics(labels, probabilities)
        self.assertEqual(metrics["auroc"], 1.0)
        self.assertEqual(metrics["auprc"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["risk_recall"], 1.0)

    def test_small_synthetic_training_writes_reloadable_checkpoint(self):
        batch = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=11)
        with tempfile.TemporaryDirectory() as tmp:
            model = SMGAAdapter(self.config)
            summary = train_adapter(
                model,
                batch,
                {"epochs": 4, "batch_size": 4, "patience": 4, "learning_rate": 0.001, "seed": 5},
                Path(tmp),
                torch.device("cpu"),
            )
            self.assertGreaterEqual(summary["best_epoch"], 1)
            self.assertTrue(summary["test_by_relation_coverage"])
            self.assertLess(summary["history"][-1]["train_loss"], summary["history"][0]["train_loss"])
            self.assertTrue((Path(tmp) / "best.pt").exists())
            restored = load_checkpoint(Path(tmp) / "best.pt", torch.device("cpu"))
            normalized = apply_financial_normalizer(batch, restored.financial_normalizer)
            self.assertTrue(torch.isfinite(restored.classify_graph(normalized)[0]).all())
            with torch.no_grad():
                trained_logits, _ = model.classify_graph(normalized)
                restored_logits, _ = restored.classify_graph(normalized)
            self.assertTrue(torch.allclose(trained_logits, restored_logits, atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
