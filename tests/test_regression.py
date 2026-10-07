import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image

import torch

from smga.adapter import SMGAConfig
from smga.data import make_synthetic_batch, incoming_k_hop_subgraph
from smga.qwen_engine import train_qwen, load_qwen_adapter_checkpoint
from smga.regression import fit_target_normalizer, regression_metrics, targets, predict
from smga.store import load_graph_json
from smga.targets import read_zchina_scores, regression_splits
from smga.pilot import prepare_pilot


class ToyRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Linear(4, 1)
        self.graph_depth = 1
        self.insert_layers = []
        self.adapter = None
        self.smga_config = None
        self.marker_token_ids = None
        self.backbone_identifier = "synthetic-test-only"

    def forward(self, graph_batch, **kwargs):
        x = torch.zeros(graph_batch.num_companies, 4)
        rows = graph_batch.item_modality == 0
        x.index_add_(0, graph_batch.item_company[rows], torch.nan_to_num(graph_batch.financial[rows]))
        predictions = self.classifier(x).squeeze(-1)
        return {"predictions": predictions, "alignment_loss": predictions.sum() * 0}


class RegressionTests(unittest.TestCase):
    def graph(self):
        g = make_synthetic_batch(12, financial_fields=4, hidden_size=16, seed=12)
        g.target_task = "regression"
        g.labels.fill_(-1)
        g.target_values = torch.arange(-6, 6, dtype=torch.float64)
        return g

    def test_negative_minus_one_is_observed_and_nan_is_missing(self):
        g = self.graph()
        g.target_values[0] = float("nan")
        self.assertFalse(g.known_target_mask()[0])
        self.assertTrue(g.known_target_mask()[5])
        self.assertEqual(float(g.target_values[5]), -1.)
        g.validate(num_classes=1)
        sub, mask = incoming_k_hop_subgraph(g, [5], 1, "train" if g.train_mask[5] else "val" if g.val_mask[5] else "test")
        self.assertEqual(float(sub.target_values[mask][0]), -1.)

    def test_target_normalizer_uses_only_training_companies(self):
        g = self.graph()
        original = fit_target_normalizer(g)
        g.target_values[~g.train_mask] = 1e8
        changed = fit_target_normalizer(g)
        torch.testing.assert_close(original["mean"], changed["mean"])
        torch.testing.assert_close(original["scale"], changed["scale"])
        self.assertEqual(original["count"], int(g.train_mask.sum()))

    def test_split_is_reproducible_and_keeps_unscored_companies_unlabeled(self):
        ids = [f"company-{i}" for i in range(101)]
        values = [float(i - 50) for i in range(100)] + [None]
        a = regression_splits(ids, values)
        self.assertEqual(a, regression_splits(ids, values))
        self.assertNotEqual(a, regression_splits(ids, values, seed=18))
        self.assertEqual(a[-1], "unlabeled")
        self.assertEqual([a.count(s) for s in ["train", "val", "test"]], [60, 20, 20])

    def test_loader_preserves_float_targets_without_putting_them_in_evidence(self):
        data = {"data": {"target_task": "regression", "financial_fields": 1, "input_start": "2024-01-01T00:00:00+08:00", "input_end": "2024-12-31T23:59:59+08:00"},
                "companies": [{"company_id": f"c{i}", "target_value": v} for i, v in enumerate([-1., -2.5, 0., 2., None])],
                "evidence": [{"evidence_id": "f0", "company_id": "c0", "modality": "finance", "financial_values": [7.],
                              "financial_mask": [True], "available_at": "2024-10-01T00:00:00+08:00"}]}
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"input.json"
            p.write_text(json.dumps(data))
            g = load_graph_json(p, hidden_size=16)
            self.assertEqual(g.target_values.dtype, torch.float64)
            self.assertEqual(g.known_target_mask().tolist(), [True, True, True, True, False])
            data["companies"][0]["target_value"] = 1234.
            p.write_text(json.dumps(data))
            changed = load_graph_json(p, hidden_size=16)
            torch.testing.assert_close(g.financial, changed.financial)
            self.assertEqual(g.evidence_content, changed.evidence_content)

    def test_score_import_recomputes_formula_and_rejects_modified_score(self):
        row = {"company_id": "000001.SZ", "report_period": "2025-12-31", "assets_2024": 100., "assets_2025": 100.,
               "liabilities_2025": 50., "net_profit_2025": -10., "current_assets_2025": 20., "current_liabilities_2025": 10.,
               "surplus_reserve_2025": 5., "undistributed_profit_2025": 5.}
        row["zchina_2025"] = .517-.460*.5+9.320*(-.1)+.388*.1+1.158*.1
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"scores.csv"
            def write():
                with p.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
            write()
            self.assertLess(read_zchina_scores(p)["000001.SZ"]["target_value"], 0.)
            row["zchina_2025"] += 1
            write()
            with self.assertRaises(ValueError): read_zchina_scores(p)

    def test_regression_split_ignores_legacy_classification_labels(self):
        data = {"data": {"target_task": "regression", "financial_fields": 1},
                "companies": [{"company_id": f"c{i}", "target_value": i / 10,
                               "label": 0 if i == 0 else -1} for i in range(6)], "evidence": []}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.json"
            path.write_text(json.dumps(data))
            g = load_graph_json(path, 16)
            self.assertTrue(g.train_mask.any() and g.val_mask.any() and g.test_mask.any())

    def test_pilot_is_isolated_and_preserves_real_dates_and_exact_neighbors(self):
        g = self.graph()
        g.company_ids = [f"{i + 1:06d}.SZ" for i in range(g.num_companies)]
        raw = {"data": {"target_task": "regression", "financial_fields": 4,
                        "input_start": "2024-01-01T00:00:00+08:00", "input_end": "2024-12-31T23:59:59+08:00"},
               "companies": [{"company_id": c, "target_value": float(g.target_values[i]),
                              "split": "train" if g.train_mask[i] else "val" if g.val_mask[i] else "test"}
                             for i, c in enumerate(g.company_ids)],
               "evidence": [{"evidence_id": f"f{i}", "company_id": c, "modality": "finance",
                             "financial_values": [1.] * 4, "available_at": "2024-09-01T00:00:00+08:00"}
                            for i, c in enumerate(g.company_ids)],
               "relations": [{"source_company_id": g.company_ids[int(s)], "target_company_id": g.company_ids[int(t)],
                              "type": "competition", "similarity": .5, "available_at": "2024-12-31T00:00:00+08:00"}
                             for s, t in g.edge_index.tolist()], "pairs": []}
        original = copy.deepcopy(raw)
        train_id = g.company_ids[int(g.train_mask.nonzero()[0])]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); wiki = root / "data/raw/wikipedia"
            (wiki / "manifests").mkdir(parents=True); (wiki / "by_year/2024").mkdir(parents=True)
            body = wiki / "body.txt"; body.write_text("现有百科正文")
            image = wiki / "image.png"; Image.new("RGB", (10, 10)).save(image)
            page = {"page_id": 1, "seed_company_id": train_id, "rendered_body_path": str(body),
                    "retrieved_at": "2026-09-01T00:00:00+00:00"}
            im = {"image_record_id": "image-1", "local_path": str(image), "retrieved_at": page["retrieved_at"]}
            pair = {"article_page_id": 1, "image_record_id": "image-1", "caption": "真实图注", "pair_id": "pair-1"}
            for path, row in [(wiki / "manifests/pages.jsonl", page), (wiki / "manifests/images.jsonl", im),
                              (wiki / "by_year/2024/pairs.jsonl", pair)]:
                path.write_text(json.dumps(row))
            out = prepare_pilot(root, raw, g, root / "runs/pilot")
            snapshot = json.loads(out.read_text())
            self.assertEqual(raw, original)
            self.assertFalse(snapshot["data"]["training_allowed"])
            self.assertEqual(snapshot["data"]["source_input_end"], raw["data"]["input_end"])
            self.assertEqual(snapshot["data"]["input_end"], page["retrieved_at"])
            self.assertEqual(len(snapshot["pairs"]), 1)
            train = [c["company_id"] for c in snapshot["companies"] if c["split"] == "train"]
            val = [c["company_id"] for c in snapshot["companies"] if c["split"] == "val"]
            test = [c["company_id"] for c in snapshot["companies"] if c["split"] == "test"]
            self.assertEqual([len(train), len(val), len(test)], [2, 2, 2])
            selected = {g.company_ids.index(c) for c in train + val + test}
            expected = selected | {int(s) for s, t in g.edge_index.tolist() if int(t) in selected}
            self.assertEqual({c["company_id"] for c in snapshot["companies"]}, {g.company_ids[i] for i in expected})

    def test_regression_metrics_have_original_units_and_no_classification(self):
        m = regression_metrics(torch.tensor([-1., 1.]), torch.tensor([0., 2.]))
        self.assertEqual(m["mae"], 1.)
        self.assertEqual(m["rmse"], 1.)
        self.assertEqual(m["r2"], 0.)
        self.assertIsNone(regression_metrics(torch.ones(2), torch.ones(2))["r2"])
        SMGAConfig(financial_fields=4, num_classes=1, prediction_task="regression")

    def test_checkpoint_normalizer_device_does_not_change_report_predictions(self):
        g, model = self.graph(), ToyRegressor()
        stats = fit_target_normalizer(g)
        first, _, _ = predict(model, g, lambda _: {}, "test", 1, 1, torch.device("cpu"), stats)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        restored_stats = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in stats.items()}
        second, _, _ = predict(model, g, lambda _: {}, "test", 1, 1, torch.device("cpu"), restored_stats)
        torch.testing.assert_close(first, second)

    def test_synthetic_regression_training_saves_scaling_and_continuous_predictions(self):
        g = self.graph()
        model = ToyRegressor()
        with tempfile.TemporaryDirectory() as folder:
            result = train_qwen(model, g, lambda _: {}, {"epochs": 2, "batch_size": 2, "gradient_accumulation_steps": 2},
                                Path(folder), torch.device("cpu"))
            self.assertEqual(result["target_task"], "regression")
            self.assertEqual(len(result["predictions"]), 12)
            self.assertTrue(any(r["target_zchina"] < 0 for r in result["predictions"]))
            checkpoint = torch.load(Path(folder)/"best_qwen_adapter.pt", weights_only=True)
            self.assertEqual(checkpoint["target_normalizer"]["count"], int(g.train_mask.sum()))
            restored = load_qwen_adapter_checkpoint(ToyRegressor(), Path(folder)/"best_qwen_adapter.pt", torch.device("cpu"))
            torch.testing.assert_close(restored.target_normalizer["mean"], fit_target_normalizer(g)["mean"])
            self.assertIn("predicted_zchina", (Path(folder)/"predictions.csv").read_text())


if __name__ == "__main__":
    unittest.main()
