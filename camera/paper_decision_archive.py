"""Resume-safe archive of frozen image and text encodings for direct C/D replay."""

import argparse
import hashlib
import json
import os
import shutil
from collections import OrderedDict
from pathlib import Path

import torch

from paper_llama import DEFAULT_MODEL, PaperLlama
from paper_snapshot import load_snapshot


def writer(path, value):
    from paper_train import atomic_save

    atomic_save(value, path)


def encode_size(archived):
    size = archived["hidden"].nbytes
    if archived["vision"] is not None:
        size += archived["vision"].nbytes
        size += sum(x.nbytes for _, _, x in archived["vision_spans"] if x is not None)
    return size


def compress_tensor(tensor):
    """Shuffle the bytes before Zstandard so shared exponent bits compress together."""
    import pyarrow as pa

    tensor = tensor.contiguous()
    width = tensor.element_size()
    view = tensor.view(torch.uint8).reshape(-1, width).transpose(0, 1).contiguous()
    compressed = pa.Codec("zstd", compression_level=1).compress(view.numpy())
    return {
        "bytes": torch.frombuffer(bytearray(compressed), dtype=torch.uint8),
        "shape": tuple(tensor.shape), "width": width, "dtype": str(tensor.dtype).removeprefix("torch."),
        "raw_size": tensor.nbytes,
    }


def decompress_tensor(packed):
    import pyarrow as pa

    raw = pa.Codec("zstd").decompress(packed["bytes"].numpy(), packed["raw_size"])
    unshuffled = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(packed["width"], -1)
    dtype = getattr(torch, packed["dtype"])
    return unshuffled.transpose(0, 1).contiguous().view(dtype).reshape(packed["shape"])


class DecisionArchive:
    """Read only committed pre-encoded evidence; the only on-demand work is upper-layer replay."""

    def __init__(self, bridge, root, hot_bytes=48 * 2**30, require_complete=True):
        self.bridge = bridge
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.staging = Path(self.manifest["local_scratch"])
        self.evidence = {}
        self.hot = OrderedDict()
        self.hot_bytes, self.used = hot_bytes, 0
        if require_complete and not (self.root / "encoding_complete.json").is_file():
            raise RuntimeError("Pre-encoding must finish before training")
        self.tail_archive = None
        if require_complete and (directory := os.environ.get("CAMERA_DECISION_KV_ARCHIVE")):
            from paper_tail_kv_archive import TailKVArchive

            self.tail_archive = TailKVArchive.open(self, Path(directory), bridge)

    def feature_path(self, cid):
        return self.root / "features" / f"{cid}.pt"

    def archive_path(self, cid):
        return (self.staging if self.manifest["companies"][cid]["local"] else self.root / "encoded") / f"{cid}.pt"

    def features(self, cid):
        if cid not in self.evidence:
            self.evidence[cid] = torch.load(self.feature_path(cid), map_location="cpu", weights_only=True)
        return self.evidence[cid]

    def load_encoded(self, cid):
        path = self.archive_path(cid)
        encoded = torch.load(path, map_location="cpu", weights_only=True, mmap=path.is_relative_to(self.staging))
        for field in ("hidden", "vision"):
            if isinstance(encoded[field], dict):
                encoded[field] = decompress_tensor(encoded[field])
        return encoded

    def __call__(self, cid):
        if cid in self.hot:
            self.hot.move_to_end(cid)
            return self.hot[cid][0]
        if self.tail_archive is None:
            bank = self.bridge.prepare_decision_tail(self.load_encoded(cid))
        else:
            bank = self.tail_archive.load(cid)
        size = sum(k.nbytes + v.nbytes for k, v in bank[1].values())
        while self.hot and self.used + size > self.hot_bytes:
            _, (_, freed) = self.hot.popitem(last=False)
            self.used -= freed
        if size <= self.hot_bytes:
            self.hot[cid] = bank, size
            self.used += size
        return bank


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def make_manifest(args):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(args.model_path) / "tokenizer.json"))
    source = json.loads(args.snapshot.read_text())
    if args.comparison_snapshot is not None:
        other = json.loads(args.comparison_snapshot.read_text())
        left = {row["id"]: row["evidence"] for row in source["companies"]}
        right = {row["id"]: row["evidence"] for row in other["companies"]}
        if left != right:
            raise ValueError("The two tasks do not have the same company evidence")
        del left, right, other
    company = {}
    for row in source["companies"]:
        evidence = [a for a in row["evidence"] if a["modality"] != "finance"]
        text_parts = [f"\n[Source {a['source_id']}] " for a in evidence]
        text_parts.extend(a["text"] for a in evidence if a["modality"] == "text")
        images = sum(a["modality"] == "image" for a in evidence)
        tokens = sum(len(p.ids) for p in tokenizer.encode_batch(text_parts, add_special_tokens=False)) + images + 85
        # Four native 560-pixel tiles, each with 1025 visual tokens.
        company[row["id"]] = {"estimate": tokens * 4096 * 4 + images * 4 * 1025 * 4096 * 2 + 2**20,
                              "images": images}
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.root.mkdir(parents=True, exist_ok=True)
    for name in ("features", "encoded"):
        (args.root/name).mkdir(exist_ok=True)
    local_room = max(0, shutil.disk_usage(args.scratch).free - 40*2**30)
    if args.root.stat().st_dev == args.scratch.stat().st_dev:
        raise ValueError("Use node-local scratch for the bulky portion of the archive")
    local_used = 0
    loads = [0, 0]
    for cid in sorted(company, key=lambda cid: (-company[cid]["estimate"], cid)):
        current = company[cid]
        estimate = current["estimate"]
        local = local_used + estimate <= local_room
        if local:
            local_used += estimate
        rank = min(range(2), key=loads.__getitem__)
        loads[rank] += estimate
        current.update(rank=rank, local=local)
    manifest = {"schema": 1, "snapshot_sha256": hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
                "local_scratch": str(args.scratch.resolve()), "local_estimated_bytes": local_used,
                "shared_estimated_bytes": sum(loads)-local_used, "companies": company}
    write_json(args.root / "manifest.json", manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k!="companies"} | {"company_count": len(company)}), flush=True)


def encode_worker(args):
    torch.set_num_threads(4)
    snapshot = load_snapshot(args.snapshot)
    archive = DecisionArchive(None, args.root, require_complete=False)
    confirmed = hashlib.sha256(args.snapshot.read_bytes()).hexdigest()
    assert archive.manifest["snapshot_sha256"] == confirmed
    assert set(archive.manifest["companies"]) == set(snapshot.items)
    bridge = PaperLlama(args.model_path, tail_qlora=True, token_budget=16384)
    selected = [(cid, plan) for cid, plan in archive.manifest["companies"].items() if plan["rank"] == args.rank]
    # The largest inputs are checked first so capacity errors surface early.
    selected.sort(key=lambda row:(-row[1]["estimate"],row[0]))
    for i, (cid, plan) in enumerate(selected, 1):
        features = archive.feature_path(cid)
        path = archive.archive_path(cid)
        if not (path.is_file() and features.is_file()):
            encoded = bridge.capture(snapshot.items[cid], archive_decision=True)
            if path.is_relative_to(archive.staging) and shutil.disk_usage(path.parent).free < encode_size(encoded) + 16 * 2**30:
                raise OSError("Node-local scratch has insufficient space for the next company")
            groups = encoded.pop("early"), encoded.pop("middle")
            writer(features, tuple({k:v.clone() for k,v in group.items()} for group in groups))
            for field in ("hidden", "vision"):
                if encoded[field] is not None:
                    encoded[field] = compress_tensor(encoded[field])
            writer(path, encoded)
        if i == 1 or i % 10 == 0 or i == len(selected):
            print(json.dumps(dict(stage="preencoding", rank=args.rank, done=i, total=len(selected),
                                  cache_company=cid, bytes=path.stat().st_size)),flush=True)


def verify(args):
    archive = DecisionArchive(None, args.root, require_complete=False)
    count = 0
    local = 0
    shared = 0
    for cid in archive.manifest["companies"]:
        paths = (archive.archive_path(cid), archive.feature_path(cid))
        if any(not p.is_file() or not p.stat().st_size for p in paths):
            raise ValueError(f"Incomplete cache for {cid}")
        value = paths[0].stat().st_size
        local += value if paths[0].is_relative_to(archive.staging) else 0
        shared += paths[1].stat().st_size + (0 if paths[0].is_relative_to(archive.staging) else value)
        count += 1
    result = dict(ready=True, companies=count, local_bytes=local, shared_bytes=shared)
    write_json(args.root / "encoding_complete.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("snapshot", type=Path)
    plan.add_argument("root", type=Path)
    plan.add_argument("scratch", type=Path)
    plan.add_argument("--comparison-snapshot", type=Path)
    plan.add_argument("--model-path", default=DEFAULT_MODEL)
    plan.set_defaults(run=make_manifest)
    encode = commands.add_parser("encode")
    encode.add_argument("snapshot", type=Path)
    encode.add_argument("root", type=Path)
    encode.add_argument("rank", type=int, choices=(0,1))
    encode.add_argument("--model-path", default=DEFAULT_MODEL)
    encode.set_defaults(run=encode_worker)
    check = commands.add_parser("verify")
    check.add_argument("root", type=Path)
    check.set_defaults(run=verify)
    args = parser.parse_args()
    args.run(args)
