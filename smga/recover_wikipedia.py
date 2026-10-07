"""Recover exact historical Wikipedia revisions without rendering current templates."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

from .preparation import jsonl, in_window


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--proxy")
    args = parser.parse_args()
    root = args.root.resolve()
    wiki = root / "data/raw/wikipedia"
    records = list(jsonl(wiki / "by_year/2024/pages.jsonl"))
    by_revid = {int(r["year_end_revid"]): r for r in records}
    historical_root = root / "data/normalized/wikipedia_historical"
    remaining = [i for i, r in by_revid.items() if not (historical_root / str(r["page_id"]) / f"rev_{i}.source.json").exists()]
    session = requests.Session()
    session.headers["User-Agent"] = "CorporateRiskSMGA/0.1 (research; https://github.com/yuyangshen-02/selective_gnn_lora_risk_prediction)"
    if args.proxy:
        session.proxies.update(http=args.proxy, https=args.proxy)
    stats = {"requested": len(remaining), "recovered": 0, "errors": []}
    for offset in range(0, len(remaining), 50):
        ids = remaining[offset:offset + 50]
        response = session.get("https://zh.wikipedia.org/w/api.php", params={"action": "query", "format": "json",
                               "formatversion": 2, "prop": "revisions", "revids": "|".join(map(str, ids)),
                               "rvprop": "ids|timestamp|content|sha1", "rvslots": "main", "maxlag": 5}, timeout=45)
        if response.status_code == 429:
            pause = min(60, max(1, int(response.headers.get("Retry-After", "30"))))
            print(f"WIKIPEDIA_RATE_LIMIT wait={pause}", flush=True)
            time.sleep(pause)
            response = session.get(response.url, timeout=45)
        response.raise_for_status()
        payload = response.json()
        if "error" in payload:
            raise RuntimeError(payload["error"])
        archive = root / "data/normalized/wiki_api_responses" / f"revisions_{offset:04d}.json"
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_text(json.dumps(payload, ensure_ascii=False))
        for page in payload.get("query", {}).get("pages", []):
            for revision in page.get("revisions", []):
                revid = int(revision["revid"])
                expected = by_revid.get(revid)
                content = revision.get("slots", {}).get("main", {}).get("content")
                if not expected or str(page.get("pageid")) != str(expected["page_id"]) or not in_window(revision.get("timestamp")) or not isinstance(content, str):
                    stats["errors"].append({"revid": revid, "reason": "revision_identity_date_or_content_mismatch"})
                    continue
                folder = historical_root / str(expected["page_id"])
                folder.mkdir(parents=True, exist_ok=True)
                body = folder / f"rev_{revid}.txt"
                body.write_text(content, encoding="utf-8")
                proof = {"revision_id": revid, "page_id": page["pageid"], "timestamp": revision["timestamp"],
                         "source_url": f"https://zh.wikipedia.org/w/index.php?oldid={revid}",
                         "api_response_path": str(archive), "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
                         "content_format": "historical_wikitext", "verified": True}
                body.with_suffix(".source.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2))
                stats["recovered"] += 1
        print("WIKIPEDIA_RECOVERED", stats["recovered"], "requested", len(remaining), flush=True)
        time.sleep(1)
    (root / "reports/wikipedia_recovery.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
