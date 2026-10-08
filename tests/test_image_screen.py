import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from smga.image_screen import QwenImageScreen, image_payload, safe_context, validate_judgment


class ImageScreenTests(unittest.TestCase):
    def judgment(self, **changes):
        return {"company_relation": "related", "event_relation": "not_provided",
                "image_type": "building", "visible_evidence": "公司名称标识",
                "reason": "名称一致", "needs_review": False, **changes}

    def item(self, path):
        return {"evidence_id": "image-1", "company_id": "000001.SZ", "image_path": str(path),
                "source_kind": "commons_supplement", "historical_verified": False,
                "provenance": {"file_title": "Example.jpg", "relevance_review": "old judgment"}}

    def test_context_excludes_targets_splits_and_previous_judgments(self):
        item = self.item("unused")
        item.update(target_value=2025., label=1, split="test", relevance_review="keep")
        item["screen_event"] = {"event_id": "event-1", "text": "2024 supplied event",
                                "target_value": 2025., "relevance_review": "keep"}
        context = safe_context(item, {"legal_name": "示例公司", "target_value": 2025., "split": "test"})
        self.assertEqual(context["company_name"], "示例公司")
        self.assertEqual(context["event"], {"event_id": "event-1", "text": "2024 supplied event"})
        for forbidden in ["target_value", "label", "split", "old judgment", "relevance_review"]:
            self.assertNotIn(forbidden, json.dumps(context))

    def test_missing_event_cannot_be_invented(self):
        context = safe_context(self.item("unused"), {})
        self.assertIsNone(context["event"])
        with self.assertRaisesRegex(ValueError, "no event was supplied"):
            validate_judgment(self.judgment(event_relation="direct"), context)
        item = self.item("unused")
        item["screen_event"] = {"event_id": "bare-id"}
        self.assertIsNone(safe_context(item, {})["event"])

    def test_strict_json_fields_and_uncertainty_review(self):
        context = {"event": None}
        for change in [{"needs_review": "false"}, {"company_relation": "probably"}, {"reason": ""}]:
            with self.assertRaises(ValueError):
                validate_judgment(self.judgment(**change), context)
        result = validate_judgment(self.judgment(company_relation="uncertain", historical_verified=True), context)
        self.assertTrue(result["needs_review"])
        self.assertNotIn("historical_verified", result)

    def test_image_upload_resizes_without_changing_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.png"
            Image.new("RGBA", (2000, 1000), "red").save(path)
            before = path.read_bytes()
            uri, digest = image_payload(path, 1024)
            with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
                self.assertEqual(image.size, (1024, 512))
                self.assertEqual(image.format, "JPEG")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(digest), 64)

    def test_credentials_permissions_and_endpoint_validation(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {}, clear=True):
            root = Path(folder)
            path = root / "secret.json"
            path.write_text(json.dumps({"api_key": "test-key-only"}))
            config = {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "fixed-model",
                      "credentials_file": "secret.json"}
            path.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "permissions"):
                QwenImageScreen(root, config)
            path.chmod(0o600)
            self.assertEqual(QwenImageScreen(root, config).model, "fixed-model")
            with self.assertRaisesRegex(ValueError, "official HTTPS"):
                QwenImageScreen(root, {**config, "base_url": "https://example.com/v1"})

    def test_success_does_not_promote_unverified_source(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {"DASHSCOPE_API_KEY": "test-key-only"}):
            root = Path(folder)
            path = root / "image.jpg"
            Image.new("RGB", (10, 10), "white").save(path)
            client = QwenImageScreen(root, {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "fixed-model"})
            response = {"model": "fixed-model", "id": "request-1", "usage": {"total_tokens": 100},
                        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(self.judgment())}}]}
            with patch.object(client, "request", return_value=response) as request:
                result = client.inspect(self.item(path), {"name": "示例公司", "target_value": -100.})
            self.assertTrue(result["semantic_company_related"])
            self.assertFalse(result["source_historical_verified"])
            self.assertFalse(result["semantic_event_match_candidate"])
            self.assertIsNone(result["event_id"])
            payload = request.call_args.args[1]
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            self.assertFalse(payload["enable_search"])
            self.assertNotIn("target_value", json.dumps(payload))
            self.assertNotIn("test-key-only", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
