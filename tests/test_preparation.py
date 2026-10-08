import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from smga.adapter import SMGAAdapter, SMGAConfig
from smga.data import FINANCE, make_synthetic_batch
from smga.preparation import code, in_window, risk_labels, select_model_evidence
from smga.store import load_graph_json


class PreparationTests(unittest.TestCase):
    def test_preparation_keeps_all_images_unless_limit_is_explicit(self):
        rows = [
            {"company_id": "c1", "modality": "vision", "available_at": f"2024-0{i}-01", "evidence_id": f"i{i}"}
            for i in range(1, 4)
        ]
        self.assertEqual(len(select_model_evidence(rows)), 3)
        self.assertEqual(len(select_model_evidence(rows, max_images=2)), 2)

    def test_identifiers_preserve_zeros_and_market(self):
        self.assertEqual(code(1), "000001.SZ")
        self.assertEqual(code("A600519"), "600519.SH")
        self.assertEqual(code("920001.BJ"), "920001.BJ")
        self.assertIsNone(code("证券代码"))

    def test_china_timezone_and_disclosure_window(self):
        self.assertTrue(in_window("2024-01-01"))
        self.assertFalse(in_window("2025-01-01"))
        self.assertFalse(in_window("2024-12-31T18:00:00Z"))

    def test_disabled_time_feature_ignores_both_encoder_and_attention_age(self):
        graph = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=11)
        model = SMGAAdapter(SMGAConfig(financial_fields=4, hidden_size=16, graph_width=8,
                                      relation_rank=2, use_evidence_time=False)).eval()
        changed = copy.deepcopy(graph)
        changed.item_age = 1.0 - graph.item_age
        with torch.no_grad():
            original, _ = model.classify_graph(graph)
            new, _ = model.classify_graph(changed)
        torch.testing.assert_close(original, new, rtol=0, atol=0)
        self.assertFalse(any(p.requires_grad for p in model.time_encoder.parameters()))

    def test_outcome_unknown_is_not_a_negative(self):
        class Registry:
            companies = {"000001.SZ": {}, "000002.SZ": {}}
            def resolve(self, value):
                return value if value in self.companies else None
        from collections import Counter
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "risk_events_2025.jsonl").write_text(json.dumps({
                "company_id": "000001.SZ", "event_date": "2025-05-01", "event_type": "new_st",
                "verified": True, "source_url": "https://example.test/announcement", "new_designation_verified": True}) + "\n")
            labels = risk_labels(path, Registry(), Counter())
            self.assertEqual(labels["000001.SZ"]["label"], 1)
            self.assertEqual(labels["000002.SZ"]["label"], -1)

    def test_current_st_name_does_not_construct_an_event_label(self):
        class Registry:
            companies = {"000001.SZ": {"name": "*ST某公司"}}
            def resolve(self, value):
                return value
        from collections import Counter
        with tempfile.TemporaryDirectory() as folder:
            labels = risk_labels(Path(folder), Registry(), Counter())
            self.assertEqual(labels["000001.SZ"]["label"], -1)

    def test_unpaired_same_event_evidence_is_not_a_contrastive_negative(self):
        graph = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=11)
        graph.pairs = graph.pairs[:1]
        graph.pair_weights = graph.pair_weights[:1]
        graph.pair_event_ids = ["event-2024"]
        graph.pair_justifications = graph.pair_justifications[:1]
        graph.evidence_content = [None if int(m) == FINANCE else {"event_id": "event-2024"}
                                  for m in graph.item_modality]
        model = SMGAAdapter(SMGAConfig(financial_fields=4, hidden_size=16, graph_width=8, relation_rank=2))
        shared = torch.randn(graph.num_items, 8, requires_grad=True)
        loss = model._alignment_loss(shared, graph)
        self.assertEqual(float(loss), 0.0)
        paired_rows = set(graph.pairs[0].tolist())
        for row, payload in enumerate(graph.evidence_content):
            if payload and row not in paired_rows:
                payload["event_id"] = "different-event"
        self.assertGreater(float(model._alignment_loss(shared, graph)), 0.0)


if __name__ == "__main__":
    unittest.main()
