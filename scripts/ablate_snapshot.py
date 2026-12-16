"""Make a no-image or no-text copy of a prepared CAMERA snapshot."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def filter_snapshot(source, output, modality, pair_manifest=None):
    raw = source.read_bytes()
    snapshot = json.loads(raw)
    pairs = snapshot.get("pairs", [])
    if pair_manifest is not None:
        external = json.loads(pair_manifest.read_text())
        if external["snapshot_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("Pair manifest and snapshot do not match")
        pairs = external["pairs"]

    removed_ids = set()
    for company in snapshot["companies"]:
        kept = []
        for item in company["evidence"]:
            if item["modality"] == modality:
                removed_ids.add(item["id"])
            else:
                if item["modality"] == "image" and not Path(item["path"]).is_absolute():
                    image = (source.parent / item["path"]).resolve()
                    item["path"] = os.path.relpath(image, output.parent.resolve())
                kept.append(item)
        company["evidence"] = kept
    snapshot["pairs"] = [pair for pair in pairs if removed_ids.isdisjoint(pair["items"])]
    with output.open("x") as stream:
        json.dump(snapshot, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return len(removed_ids), len(snapshot["pairs"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--remove", choices=("image", "text"), required=True)
    parser.add_argument("--evidence-pairs", type=Path)
    args = parser.parse_args()
    removed, pairs = filter_snapshot(args.snapshot, args.output, args.remove, args.evidence_pairs)
    print(f"Removed {removed} evidence items. Retained {pairs} verified pairs.")


if __name__ == "__main__":
    main()
