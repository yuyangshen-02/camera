import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from smga.image_screen import (ApiError, PauseRun, QwenImageScreen, export_datasets, image_payload,
                               make_manifest, price_usage, safe_context, screen_entries, select_pilot,
                               validate_judgment, render_html, write_review_csv)


class FakeClient:
    model = "qwen3.7-flash-2026-07-15"

    def __init__(self):
        self.calls = 0
        self.cache_generation = "a"
        self.errors = []

    def prepare(self, item, company):
        key = hashlib.sha256((item["evidence_id"] + self.cache_generation).encode()).hexdigest()
        return {"cache_key": key}, {}

    def inspect(self, item, company, prepared, body):
        self.calls += 1
        if self.errors:
            error = self.errors.pop(0)
            raise error
        return {"evidence_id": item["evidence_id"], "company_id": item["company_id"],
                "source_kind": item["source_kind"], "source_id": item.get("source_id"),
                "original_image_sha256": item["original_sha256"], "prompt_version": "company-image-screen-v2",
                "cache_key": prepared["cache_key"], "decision": "keep", "judgment": {"company_relation": "related"},
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100}, "attempts": 1}


def sample_entry(path: Path, evidence_id="e1", company_id="c1", source="commons_supplement"):
    return {"evidence_id": evidence_id, "company_id": company_id, "company_name": "Example Co",
            "source_kind": source, "source_id": evidence_id, "available_at": "2024-10-01",
            "historical_verified": False, "image_path": str(path)}


class ImageScreenTests(unittest.TestCase):
    def judgment(self, **changes):
        return {"company_relation": "related", "image_type": "building", "image_use": "useful_photo",
                "content_legibility": "clear", "event_relation": "not_provided",
                "visible_evidence": "visible company sign", "reason": "clear match", "needs_review": False,
                **changes}

    def test_prompt_context_only_contains_company_name(self):
        context = safe_context({"company_id": "c1", "target_value": 2025, "label": 1, "split": "test",
                                "provenance": {"relevance_review": "old result"}},
                               {"legal_name": "Example Co", "target_value": 2025, "split": "test"})
        self.assertEqual(context, {"company_name": "Example Co"})

    def test_screen_decisions_keep_photos_reject_bad_and_hold_uncertain(self):
        self.assertEqual(validate_judgment(self.judgment())["company_relation"], "related")
        from smga.image_screen import decide
        self.assertEqual(decide(self.judgment()), ("keep", "related_usable_photo"))
        self.assertEqual(decide(self.judgment(company_relation="unrelated"))[0], "reject")
        self.assertEqual(decide(self.judgment(image_use="standalone_logo", image_type="logo"))[0], "reject")
        self.assertEqual(decide(self.judgment(image_use="advertisement"))[0], "reject")
        self.assertEqual(decide(self.judgment(image_use="chart_diagram", image_type="chart"))[0], "review")
        self.assertEqual(decide(self.judgment(company_relation="uncertain", needs_review=True))[0], "review")

    def test_structured_judgment_rejects_bad_fields_and_event_inference(self):
        with self.assertRaises(ValueError):
            validate_judgment(self.judgment(event_relation="direct"))
        with self.assertRaises(ValueError):
            validate_judgment(self.judgment(needs_review="false"))
        with self.assertRaises(ValueError):
            validate_judgment(self.judgment(company_relation="probably"))

    def test_image_upload_resizes_without_changing_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.png"
            Image.new("RGBA", (2000, 1000), "red").save(path)
            before = path.read_bytes()
            uri, digest = image_payload(path, 1024)
            self.assertTrue(uri.startswith("data:image/jpeg;base64,"))
            self.assertEqual(len(digest), 64)
            self.assertEqual(path.read_bytes(), before)

    def test_manifest_deduplicates_within_company_but_keeps_cross_company_links(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "photo.jpg"
            Image.new("RGB", (32, 20), "blue").save(image)
            companies = {x: {"legal_name": x} for x in ["c1", "c2"]}
            rows = [sample_entry(image, "e1"), sample_entry(image, "e2"), sample_entry(image, "e3", "c2")]
            manifest = make_manifest(root, companies, rows)
            self.assertEqual(manifest["candidate_count"], 3)
            self.assertIsNone(manifest["entries"][0].get("duplicate_of"))
            self.assertEqual(manifest["entries"][1]["duplicate_of"], "e1")
            self.assertIsNone(manifest["entries"][2].get("duplicate_of"))
            self.assertEqual(manifest["entries"][0]["original_sha256"], hashlib.sha256(image.read_bytes()).hexdigest())

    def test_pilot_is_source_stratified_and_limits_each_company(self):
        rows = []
        for source, n in [("commons_supplement", 90), ("wikipedia_image", 30)]:
            for i in range(n):
                company = f"co-{i//2}" if source == "commons_supplement" else f"wiki-co-{i//2}"
                rows.append({"evidence_id": f"{source}-{i}", "company_id": company,
                             "source_kind": source, "preflight_status": "ok"})
        selected = select_pilot(rows)
        self.assertEqual(len(selected), 100)
        self.assertEqual(sum(r["source_kind"] == "commons_supplement" for r in selected), 80)
        self.assertEqual(sum(r["source_kind"] == "wikipedia_image" for r in selected), 20)
        from collections import Counter
        self.assertLessEqual(max(Counter(r["company_id"] for r in selected).values()), 2)
        self.assertEqual([r["evidence_id"] for r in selected], [r["evidence_id"] for r in select_pilot(rows)])

    def test_cache_reuses_exact_request_but_invalidates_changed_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "image.jpg"
            Image.new("RGB", (20, 20), "white").save(path)
            entry = make_manifest(root, {"c1": {"legal_name": "Example Co"}}, [sample_entry(path)])["entries"][0]
            result_path = root / "results.jsonl"
            client = FakeClient()
            companies = {"c1": {"legal_name": "Example Co"}}
            first = screen_entries(client, [entry], companies, result_path, workers=1, requests_per_second=100,
                                   max_rmb=1., reserve_per_call=.01)
            self.assertEqual(first["new_results"], 1)
            self.assertEqual(client.calls, 1)
            resumed = screen_entries(client, [entry], companies, result_path, workers=1, requests_per_second=100,
                                     max_rmb=1., reserve_per_call=.01)
            self.assertEqual(resumed["cache_reused"], 1)
            self.assertEqual(client.calls, 1)
            client.cache_generation = "b"
            screen_entries(client, [entry], companies, result_path, workers=1, requests_per_second=100,
                           max_rmb=1., reserve_per_call=.01)
            self.assertEqual(client.calls, 2)
            rows = [json.loads(line) for line in result_path.read_text().splitlines()]
            self.assertEqual(len(rows), 3)

    def test_retry_limit_and_rate_limit_pause(self):
        with tempfile.TemporaryDirectory() as folder, patch("smga.image_screen.time.sleep"):
            root = Path(folder)
            path = root / "image.jpg"
            Image.new("RGB", (20, 20), "white").save(path)
            entry = make_manifest(root, {"c1": {}}, [sample_entry(path)])["entries"][0]
            client = FakeClient()
            client.errors = [ApiError("rate limited", 429, True), ApiError("rate limited", 429, True)]
            result = screen_entries(client, [entry], {"c1": {}}, root / "retry.jsonl", workers=1,
                                    requests_per_second=100, max_rmb=1, reserve_per_call=.01)
            self.assertEqual(client.calls, 3)
            self.assertEqual(result["decisions"].get("keep"), 1)
            client = FakeClient()
            client.errors = [ApiError("rate limited", 429, True)] * 3
            result = screen_entries(client, [entry], {"c1": {}}, root / "pause.jsonl", workers=1,
                                    requests_per_second=100, max_rmb=1, reserve_per_call=.01)
            self.assertTrue(result["paused"])
            self.assertFalse(result["full_coverage"])

    def test_budget_prevents_new_api_calls_and_usage_price_is_accounted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "image.jpg"
            Image.new("RGB", (20, 20), "white").save(path)
            entry = make_manifest(root, {"c1": {}}, [sample_entry(path)])["entries"][0]
            client = FakeClient()
            result = screen_entries(client, [entry], {"c1": {}}, root / "results.jsonl", workers=1,
                                    max_rmb=.001, reserve_per_call=.002)
            self.assertTrue(result["paused"])
            self.assertEqual(client.calls, 0)
        self.assertAlmostEqual(price_usage({"prompt_tokens": 1000, "completion_tokens": 100}), .00028)

    def test_api_prompt_never_contains_targets_or_provenance(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {"DASHSCOPE_API_KEY": "test-key"}):
            root = Path(folder)
            image = root / "image.jpg"
            Image.new("RGB", (20, 20), "white").save(image)
            client = QwenImageScreen(root, {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                                            "model": "qwen3.7-flash-2026-07-15"})
            item = sample_entry(image)
            item.update(target_value=2025, split="test", provenance={"file_title": "secret future"})
            _, body = client.prepare(item, {"legal_name": "Example Co", "target_value": 2025})
            prompt = body["messages"][0]["content"][1]["text"]
            self.assertIn("Example Co", prompt)
            self.assertNotIn('"target_value"', prompt)
            self.assertNotIn("secret future", prompt)
            self.assertFalse(body["enable_search"])
            self.assertFalse(body["enable_thinking"])

    def test_review_artifacts_include_company_names_and_match_sheet_row_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "image.jpg"
            Image.new("RGB", (20, 20), "white").save(image)
            entry = {**sample_entry(image), "company_name": "Readable Example Ltd"}
            result = {"e1": {"decision": "keep", "event_relation": "not_provided",
                     "judgment": {"company_relation": "related", "image_type": "building",
                         "image_use": "useful_photo", "content_legibility": "clear",
                         "needs_review": False, "visible_evidence": "visible sign", "reason": "match"}}}
            page = root / "review.html"
            render_html([entry], result, page, "pilot")
            self.assertIn("Readable Example Ltd", page.read_text())
            csv_path = root / "review.csv"
            write_review_csv([entry], result, csv_path)
            content = csv_path.read_text(encoding="utf-8-sig")
            self.assertIn("Readable Example Ltd", content)
            self.assertIn("e1", content)
            self.assertEqual(len(list((root / "thumbnails").glob("*.jpg"))), 1)

    def test_export_preserves_companies_targets_splits_and_historical_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data/normalized").mkdir(parents=True)
            (root / "data/prepared").mkdir(parents=True)
            (root / "reports").mkdir()
            companies = [{"company_id": "c1", "target_value": -1.25, "split": "train"},
                         {"company_id": "c2", "target_value": None, "split": "unlabeled"}]
            evidence = [{"evidence_id": "finance-1", "company_id": "c1", "modality": "finance", "financial_values": [1]}]
            base = {"data": {"mode": "interface", "training_allowed": False}, "companies": companies,
                    "evidence": evidence, "relations": [], "pairs": []}
            strict = {**base, "data": {"mode": "strict", "training_allowed": True}, "companies": companies}
            (root / "data/prepared/dataset_interface.json").write_text(json.dumps(base))
            (root / "data/prepared/dataset_strict.json").write_text(json.dumps(strict))
            candidates = [
                {"evidence_id": "img-keep", "company_id": "c1", "source_kind": "commons_supplement",
                 "modality": "vision", "image_path": "/unused", "historical_verified": False, "available_at": "2024-05-01"},
                {"evidence_id": "img-keep2", "company_id": "c1", "source_kind": "commons_supplement",
                 "modality": "vision", "image_path": "/unused", "historical_verified": False, "available_at": "2024-06-01"},
                {"evidence_id": "img-keep3", "company_id": "c1", "source_kind": "commons_supplement",
                 "modality": "vision", "image_path": "/unused", "historical_verified": False, "available_at": "2024-07-01"},
                {"evidence_id": "img-wiki", "company_id": "c1", "source_kind": "wikipedia_image",
                 "modality": "vision", "image_path": "/unused", "historical_verified": True, "available_at": "2024-05-01"},
                {"evidence_id": "img-error", "company_id": "c2", "source_kind": "commons_supplement",
                 "modality": "vision", "image_path": "/unused", "historical_verified": False, "available_at": "2024-06-01"},
            ]
            (root / "data/normalized/evidence_candidates.jsonl").write_text("".join(json.dumps(r)+"\n" for r in candidates))
            digest = "a" * 64
            manifest = {"entries": [{"evidence_id": r["evidence_id"]} for r in candidates]}
            result_path = root / "results.jsonl"
            rows = [{"evidence_id": "img-keep", "decision": "keep", "original_image_sha256": digest},
                    {"evidence_id": "img-keep2", "decision": "keep", "original_image_sha256": "b" * 64},
                    {"evidence_id": "img-keep3", "decision": "keep", "original_image_sha256": "c" * 64},
                    {"evidence_id": "img-wiki", "decision": "keep", "original_image_sha256": digest},
                    {"evidence_id": "img-error", "decision": "error", "error": "provider blocked image"}]
            result_path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            out = root / "out"
            with self.assertRaisesRegex(ValueError, "1 image records have screening errors"):
                export_datasets(root, result_path, manifest, out)
            report = export_datasets(root, result_path, manifest, out, exclude_errors=True)
            interface_out = json.loads((out / "dataset_interface_image_screened.json").read_text())
            strict_out = json.loads((out / "dataset_strict_image_screened.json").read_text())
            exported_images = [r for r in interface_out["evidence"] if r.get("modality") == "vision"]
            self.assertEqual([r["evidence_id"] for r in exported_images], ["img-keep", "img-keep2", "img-keep3"])
            self.assertEqual([r["image_index"] for r in exported_images], [0, 1, 2])
            self.assertFalse(interface_out["evidence"][1]["historical_verified"])
            self.assertEqual(len(strict_out["evidence"]), 1)
            self.assertEqual(interface_out["companies"], companies)
            self.assertIsNone(report["per_company_image_cap"])
            self.assertEqual(report["max_images_per_company"], 3)
            self.assertEqual(report["excluded_error_count"], 1)
            self.assertEqual(report["excluded_error_evidence_ids"], ["img-error"])


if __name__ == "__main__":
    unittest.main()
