"""Materialize and reuse the exact frozen upper-layer evidence KV for each company."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from paper_decision_archive import DecisionArchive, write_json, writer
from paper_llama import DEFAULT_MODEL, PaperLlama
from paper_train import prefix_identity


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload_bytes(bank):
    tail, pairs, mask, _ = bank
    size = tail.nbytes + sum(k.nbytes + v.nbytes for k, v in pairs.values())
    return size + (mask.nbytes if mask is not None else 0)


def estimate(source, model_path):
    from torch._subclasses.fake_tensor import FakeTensorMode

    config = json.loads((model_path / "config.json").read_text())["text_config"]
    width = config["hidden_size"]
    cross_layers = sum(index >= 20 for index in config["cross_attention_layers"])
    self_layers = config["num_hidden_layers"] - 20 - cross_layers
    pair_bytes = 2 * config["num_key_value_heads"] * (width // config["num_attention_heads"]) * 4
    sizes = {}
    with FakeTensorMode():
        for cid in source.manifest["companies"]:
            item = torch.load(source.archive_path(cid), weights_only=True, map_location="cpu")
            visible = item["vision_spans"][-1][2].numel() if item["vision"] is not None else 0
            sizes[cid] = (item["position"] * self_layers + visible * cross_layers) * pair_bytes
            sizes[cid] += (2 * width + visible) * 4
    return sizes


class TailKVArchive:
    def __init__(self, source, root):
        self.root = root
        self.plan_path = root / "plan.json"
        self.plan = json.loads(self.plan_path.read_text())
        if self.plan["encoding_sha256"] != digest(source.root / "manifest.json"):
            raise ValueError("KV archive belongs to a different evidence archive")
        self.sizes = self.plan["bytes_by_company"]
        if self.sizes.keys() != source.manifest["companies"].keys():
            raise ValueError("KV archive company set differs from pre-encoding")

    @classmethod
    def open(cls, source, root, bridge):
        archive = cls(source, root)
        ready = json.loads((root / "ready.json").read_text())
        if ready["plan_sha256"] != digest(archive.plan_path):
            raise ValueError("KV archive plan differs from the verified copy")
        signature = prefix_identity(bridge, bridge.base.name_or_path)
        if ready["prefix_sha256"] != signature:
            raise ValueError("KV archive requires the original backbone and precision")
        return archive

    def path(self, cid):
        return self.root / "companies" / f"{cid}.pt"

    def committed(self, cid):
        path = self.path(cid)
        return path.is_file() and path.stat().st_size >= self.sizes[cid]

    def load(self, cid):
        return torch.load(self.path(cid), weights_only=True, map_location="cpu")


def plan(source, args):
    sizes = estimate(source, args.model)
    required = sum(sizes.values()) + len(sizes) * 64 * 1024
    print(json.dumps({"companies": len(sizes), "required_bytes": required,
                      "required_tib": required / 2**40}), flush=True)
    if args.root is None:
        return
    root = args.root.resolve()
    path = root / "plan.json"
    data = {"encoding_sha256": digest(source.root / "manifest.json"),
            "model_path": str(args.model.resolve()), "bytes_by_company": sizes}
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError("Existing KV archive plan differs from the requested plan")
        return
    volume = next(parent for parent in (root, *root.parents) if parent.exists())
    if shutil.disk_usage(volume).free < required:
        raise OSError(f"Insufficient disk space at {volume} for the complete FP32 KV archive")
    (root / "companies").mkdir(parents=True, exist_ok=True)
    write_json(path, data)


def build(source, args):
    archive = TailKVArchive(source, args.root)
    companies = [cid for cid in archive.sizes if source.manifest["companies"][cid]["rank"] == args.rank]
    missing = [cid for cid in companies if not archive.committed(cid)]
    if shutil.disk_usage(args.root).free < sum(archive.sizes[cid] + 64 * 1024 for cid in missing):
        raise OSError("Insufficient remaining space for this KV shard")
    bridge = PaperLlama(archive.plan["model_path"], tail_qlora=True, token_budget=16384)
    identity = {"prefix_sha256": prefix_identity(bridge, archive.plan["model_path"])}
    stamp = args.root / f"worker-{args.rank}.json"
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        raise ValueError("Existing KV shard was built with a different backbone or precision")
    write_json(stamp, identity)
    for i, cid in enumerate(missing, 1):
        tail, pairs, mask, position = bridge.prepare_decision_tail(source.load_encoded(cid))
        # The two-marker view can share the storage of the full insertion state.
        bank = tail.clone(), pairs, mask, position
        if payload_bytes(bank) != archive.sizes[cid]:
            raise ValueError(f"Unexpected KV geometry or precision for {cid}")
        writer(archive.path(cid), bank)
        if i == 1 or i % 25 == 0 or i == len(missing):
            print(json.dumps({"rank": args.rank, "written": i, "remaining_at_start": len(missing)}), flush=True)


def verify(source, args):
    from torch._subclasses.fake_tensor import FakeTensorMode

    archive = TailKVArchive(source, args.root)
    stamps = [json.loads((args.root / f"worker-{rank}.json").read_text()) for rank in (0, 1)]
    if stamps[0] != stamps[1]:
        raise ValueError("KV shards were built with different backbones or precision")
    missing = [cid for cid in archive.sizes if not archive.committed(cid)]
    if missing:
        raise ValueError(f"Incomplete KV archive. Missing {len(missing)} companies, starting with {missing[0]}")
    with FakeTensorMode():
        for cid, size in archive.sizes.items():
            if payload_bytes(archive.load(cid)) != size:
                raise ValueError(f"Unexpected stored KV size for {cid}")
    ready = {**stamps[0], "plan_sha256": digest(archive.plan_path), "companies": len(archive.sizes)}
    write_json(args.root / "ready.json", ready)
    print(json.dumps(ready), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoding", type=Path)
    commands = parser.add_subparsers(required=True)
    planning = commands.add_parser("plan")
    planning.add_argument("--root", type=Path)
    planning.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    planning.set_defaults(run=plan)
    building = commands.add_parser("build")
    building.add_argument("root", type=Path)
    building.add_argument("rank", choices=(0, 1), type=int)
    building.set_defaults(run=build)
    checking = commands.add_parser("verify")
    checking.add_argument("root", type=Path)
    checking.set_defaults(run=verify)
    args = parser.parse_args()
    if not (args.encoding / "encoding_complete.json").is_file():
        parser.error("The 20-layer evidence archive must be complete")
    torch.set_num_threads(4)
    args.run(DecisionArchive(None, args.encoding, require_complete=False), args)
