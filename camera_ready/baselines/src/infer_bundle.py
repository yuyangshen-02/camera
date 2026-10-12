"""Run an existing handoff's pinned inference code, preserving its source contract."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SCRIPTS = {"zchina": "predict_epoch15_checkpoints.py",
           "classification": "predict_risk_exported.py",
           "zdoubleprime": "predict_zdoubleprime_exported_v2.py"}


def verify_code(bundle, task):
    root = Path(bundle).resolve()
    manifest = json.loads((root / "file_manifest.json").read_text())
    inventory = {entry["path"]: entry for entry in manifest["files"]}
    code = root / "code"
    script = code / SCRIPTS[task]
    if not script.is_file():
        raise ValueError("Missing final inference entry in this handoff")
    for path in code.rglob("*.py"):
        relative = str(path.relative_to(root))
        entry = inventory.get(relative)
        if entry is None or not path.resolve().is_relative_to(root):
            raise ValueError("Uncatalogued code file: " + relative)
        content = path.read_bytes()
        if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError("Handoff source changed: " + relative)
    return script


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=list(SCRIPTS), required=True)
    p.add_argument("--bundle", type=Path, required=True)
    a, rest = p.parse_known_args()
    if rest[:1] == ["--"]:
        rest = rest[1:]
    script = verify_code(a.bundle, a.family)
    env = dict(os.environ)
    # Match the handoff's source namespace rather than mixing in curated modules.
    env.pop("PYTHONPATH", None)
    raise SystemExit(subprocess.run([sys.executable, str(script), "--bundle", str(a.bundle.resolve()),
                                     *rest], env=env).returncode)


if __name__ == "__main__":
    main()
