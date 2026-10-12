"""One entry point for the fixed-budget baseline reproduction scripts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
REPOSITORY = BASE.parents[1]
ACTIONS = {
    "context": "prepare_context.py",
    "bundle-infer": "infer_bundle.py",
    "tables": "make_main_tables.py",
    "zchina-finance": "run_financial.py",
    "zchina-frozen": "export_frozen_qwen.py",
    "zchina-fused": "run_fused_trees.py",
    "zchina-gnn": "run_gnn.py",
    "zchina-graph4mm": "run_graph4mm_risk.py",
    "zchina-ktgnn": "run_ktgnn_risk.py",
    "zchina-thgnn": "run_thgnn_risk.py",
    "zchina-retest": "retest_zchina.py",
    "zchina-classify": "classify_zchina.py",
    "zchina-formula-inputs": "audit_formula_inputs.py",
    "zchina-formula": "run_zchina_formula.py",
    "classification-trees": "train_tree_classification.py",
    "classification-neural": "train_neural_classification.py",
    "classification-retest": "retest_classification.py",
    "classification-evaluate": "evaluate_classification.py",
    "classification-render": "render_risk_tables.py",
    "zdoubleprime-prepare": "prepare_zdoubleprime.py",
    "zdoubleprime-train": "train_zdoubleprime.py",
    "zdoubleprime-retest": "retest_zdoubleprime.py",
    "zdoubleprime-evaluate": "evaluate_zdoubleprime.py",
    "zdoubleprime-render": "render_zdoubleprime.py",
}


def command(action, arguments):
    if action not in ACTIONS:
        raise ValueError("Unknown action: " + action)
    script = BASE / "src" / ACTIONS[action]
    if not script.is_file():
        raise FileNotFoundError(script)
    rest = arguments[1:] if arguments[:1] == ["--"] else arguments
    env = dict(os.environ)
    paths = [str(BASE / "src"), str(REPOSITORY)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return [sys.executable, str(script), *rest], env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", *ACTIONS])
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "list":
        print(json.dumps(ACTIONS, indent=2))
        return
    argv, env = command(args.action, args.arguments)
    raise SystemExit(subprocess.run(argv, env=env).returncode)


if __name__ == "__main__":
    main()
