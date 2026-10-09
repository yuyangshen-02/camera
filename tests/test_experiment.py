import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from smga.experiment import build_experiment
from smga.pilot import prepare_connected_pilot
from smga.regression import evaluate, train_qwen_regression
from smga.store import load_graph_json
from smga.targets import regression_splits
import test_regression as helpers


class ExperimentTests(unittest.TestCase):
    def test_80_20_is_exact_reproducible_and_order_independent(self):
        for count in [2, 3, 4, 5, 6, 11, 20, 101, 5169]:
            ids = [f"c{i:05d}" for i in range(count)] + ["missing"]
            values = [float(i // 3) for i in range(count)] + [None]
            a = regression_splits(ids, values, scheme="80_20")
            train_count = min(count - 1, max(1, round(.8 * count)))
            self.assertEqual([a.count(s) for s in ["train", "val", "test", "unlabeled"]], [train_count, 0, count-train_count, 1])
            b = regression_splits(list(reversed(ids)), list(reversed(values)), scheme="80_20")
            self.assertEqual(dict(zip(ids, a)), dict(zip(reversed(ids), b)))
            self.assertEqual(a, regression_splits(ids, values, scheme="80_20"))

    def test_no_validation_runs_fixed_epochs_and_only_selects_final_checkpoint(self):
        graph = helpers.RegressionTests().graph()
        graph.train_mask |= graph.val_mask
        graph.val_mask.zero_()
        model = helpers.ToyRegressor()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            def check_evaluation(*args, **kwargs):
                self.assertEqual(args[3], "test")
                self.assertTrue((output / "final_qwen_adapter.pt").is_file())
                checkpoint = torch.load(output / "final_qwen_adapter.pt", weights_only=True)
                self.assertEqual(checkpoint["epoch"], 3)
                return evaluate(*args, **kwargs)
            with patch("smga.regression.evaluate", side_effect=check_evaluation) as calls:
                result = train_qwen_regression(model, graph, lambda _: {},
                                              {"epochs": 3, "patience": 1, "batch_size": 2}, output, torch.device("cpu"))
            self.assertEqual(calls.call_count, 1)
            self.assertEqual(result["selected_epoch"], 3)
            self.assertIsNone(result["best_validation_rmse"])
            self.assertEqual(result["checkpoint_selection"], "final_epoch")
            self.assertTrue(all(r["validation"] is None for r in result["history"]))
            self.assertFalse((output / "best_qwen_adapter.pt").exists())
            self.assertEqual({r["split"] for r in result["predictions"]}, {"train", "test"})

    def fixture(self, root):
        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, ensure_ascii=False))
        def write_rows(path, values):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in values))
        ids = [f"{i+1:06d}.SZ" for i in range(10)]
        values = [.4416 + .0932 * (i-5) for i in range(10)]
        base = {"data": {"input_year": 2024, "outcome_year": 2025, "input_start": "2024-01-01T00:00:00+08:00",
                         "input_end": "2024-12-31T23:59:59+08:00", "financial_fields": 4, "target_task": "regression"},
                "companies": [{"company_id": c, "target_value": v, "split": "val"} for c,v in zip(ids,values)],
                "evidence": [{"evidence_id": f"f{i}", "company_id": c, "modality": "finance", "financial_values": [1.,2.,3.,4.],
                              "financial_mask": [True]*4, "available_at": "2024-10-01T00:00:00+08:00", "report_date": "2024-09-30"}
                             for i,c in enumerate(ids)], "relations": [], "pairs": []}
        write(root / "data/prepared/image_screened/dataset_interface_image_screened.json", base)
        labels=root / "data/labels/zchina_scores_2025.csv"
        labels.parent.mkdir(parents=True)
        with labels.open("w", newline="") as f:
            rows = [{"company_id": c, "report_period": "2025-12-31", "assets_2024": 100, "assets_2025": 100,
                     "liabilities_2025": 50, "net_profit_2025": i-5, "current_assets_2025": 20, "current_liabilities_2025": 10,
                     "surplus_reserve_2025": 5, "undistributed_profit_2025": 5, "zchina_2025": values[i]} for i,c in enumerate(ids)]
            writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        photos=root / "photos"; photos.mkdir()
        Image.new("RGB",(20,20),"red").save(photos / "kept.png")
        Image.new("RGB",(20,20),"blue").save(photos / "reject.png")
        candidates=[]
        for eid, company, kind, source, filename in [("commons1",ids[0],"commons_supplement","commons1","kept.png"),
              ("wiki1",ids[0],"wikipedia_image","image1","kept.png"),
              ("commons2",ids[1],"commons_supplement","commons2","kept.png"),
              ("rejected",ids[0],"wikipedia_image","bad-image","reject.png")]:
            candidates.append({"evidence_id":eid,"company_id":company,"modality":"vision","source_kind":kind,"source_id":source,
                               "image_path":str(photos/filename),"available_at":"2024-06-01T00:00:00+08:00","token_span":[0,1],
                               "historical_verified":False,"provenance":{"page_id":"1"}})
        write_rows(root / "data/normalized/evidence_candidates.jsonl",candidates)
        run=root / "reports/image_screen/20261008-v1"
        entries=[{"evidence_id":r["evidence_id"],"source_kind":r["source_kind"],"original_sha256":hashlib.sha256(Path(r["image_path"]).read_bytes()).hexdigest()} for r in candidates]
        write(run / "manifest.json",{"entries":entries})
        write_rows(run / "results.jsonl",[{"evidence_id":r["evidence_id"],"decision":"reject" if r["evidence_id"]=="rejected" else "keep"} for r in candidates])
        wiki=root / "data/raw/wikipedia"
        body=wiki / "pages/1/body.txt"; body.parent.mkdir(parents=True); body.write_text("原始百科正文"*400)
        write_rows(wiki / "manifests/pages.jsonl",[{"page_id":"1","seed_company_id":"A000001","rendered_body_path":str(body),
                                                   "latest_revision_timestamp":"2026-09-01T00:00:00Z","latest_revid":2,"retrieved_at":"2026-09-02T00:00:00Z"}])
        write_rows(wiki / "by_year/2024/pages.jsonl",[{"page_id":"1","year_end_revid":1}])
        write_rows(wiki / "by_year/2024/pairs.jsonl",[{"article_page_id":"1","image_record_id":"image1","caption":"","pair_id":"pair1"}])
        return base

    def test_merged_dataset_deduplicates_same_company_and_keeps_cross_company_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); before=self.fixture(root)
            report=build_experiment(root)
            raw=json.loads(Path(report["dataset_path"]).read_text())
            self.assertEqual(report["split_counts"],{"train":8,"test":2})
            self.assertEqual(report["evidence_counts"],{"finance":10,"vision":2,"text":1})
            self.assertEqual(report["pairs"],1)
            self.assertEqual(report["stats"]["same_company_image_duplicates_removed"],1)
            self.assertEqual(raw["pairs"][0]["right_evidence_id"],"commons1")
            self.assertEqual(raw["pairs"][0]["caption"],"")
            text=[e for e in raw["evidence"] if e["modality"]=="text"][0]
            self.assertEqual(len(text["text"]),1000)
            self.assertEqual(text["available_at"],"2026-09-01T00:00:00Z")
            self.assertFalse(text["historical_verified"])
            graph=load_graph_json(report["dataset_path"],16,num_classes=1)
            self.assertFalse(graph.val_mask.any())
            self.assertFalse(any("target_value" in (e or {}) for e in graph.evidence_content))
            base_path=root / "data/prepared/image_screened/dataset_interface_image_screened.json"
            self.assertEqual(json.loads(base_path.read_text()),before)
            self.assertEqual([c["target_value"] for c in raw["companies"]],[c["target_value"] for c in before["companies"]])
            pilot=prepare_connected_pilot(raw,graph,root / "pilot",depth=0)
            snapshot=json.loads(pilot.read_text())
            original_splits={c["company_id"]:c["split"] for c in raw["companies"]}
            self.assertTrue(all(c["split"]==original_splits[c["company_id"]] for c in snapshot["companies"]))
            self.assertTrue({e["evidence_id"] for e in snapshot["evidence"]} <= {e["evidence_id"] for e in raw["evidence"]})
            self.assertEqual(snapshot["data"]["input_end"],raw["data"]["input_end"])

    def test_changed_image_rejected_without_reusing_old_screening(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); self.fixture(root)
            Image.new("RGB",(20,20),"green").save(root / "photos/kept.png")
            with self.assertRaisesRegex(ValueError,"changed since screening"):
                build_experiment(root)

    def test_legacy_company_id_uses_existing_registry_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); self.fixture(root)
            profile=root / "data/raw/finance/公司概况.csv"; profile.parent.mkdir(parents=True)
            profile.write_text("secucode,ORG_NAME,secName,LISTING_DATE\n000001.SZ,公司一,公司一,2020-01-01\n")
            registry=root / "data/raw/companies/a_share_companies.jsonl"; registry.parent.mkdir(parents=True)
            registry.write_text(json.dumps({"company_id":"A000999","stock_code":"000999","legal_name":"公司一"}))
            pages=root / "data/raw/wikipedia/manifests/pages.jsonl"
            page=json.loads(pages.read_text()); page["seed_company_id"]="A000999"; pages.write_text(json.dumps(page))
            report=build_experiment(root)
            self.assertEqual(report["pairs"],1)
            self.assertEqual(report["evidence_counts"]["text"],1)

    def test_temporal_exception_cannot_admit_future_finance_or_strict_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); self.fixture(root)
            report=build_experiment(root)
            path=Path(report["dataset_path"]); raw=json.loads(path.read_text())
            future=copy.deepcopy(raw)
            future["evidence"][0]["available_at"]="2025-01-01T00:00:00Z"
            future["data"]["temporal_exceptions"][future["evidence"][0]["evidence_id"]]="latest_wikipedia_version_deferred"
            path.write_text(json.dumps(future))
            with self.assertRaisesRegex(ValueError,"invalid temporal exception"):
                load_graph_json(path,16,num_classes=1)
            raw["data"]["mode"]="strict"; path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError,"invalid temporal exception"):
                load_graph_json(path,16,num_classes=1)


if __name__ == "__main__":
    unittest.main()
