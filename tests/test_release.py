import json
from pathlib import Path
import subprocess
import sys

import pytest

from evaluate_checkpoint import load_inputs, paper_metrics

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "examples" / "snapshot.json"


def test_snapshot_loads_with_fixed_splits():
    snapshot, _ = load_inputs(SNAPSHOT)
    graph = snapshot.graph
    assert [int(mask.sum()) for mask in (graph.train_mask, graph.val_mask, graph.test_mask)] == [14, 2, 4]
    assert len(snapshot.financial_fields) == 10
    assert graph.num_companies == 20


def test_filter_keeps_splits_and_relations(tmp_path):
    target = tmp_path / "no-text.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "ablate_snapshot.py"),
                    str(SNAPSHOT), str(target), "--remove", "text"], check=True)
    original = json.loads(SNAPSHOT.read_text())
    filtered = json.loads(target.read_text())
    assert original["relations"] == filtered["relations"]
    assert [c["outcome"] for c in original["companies"]] == [c["outcome"] for c in filtered["companies"]]
    assert all(i["modality"] == "finance" for c in filtered["companies"] for i in c["evidence"])
    before, _ = load_inputs(SNAPSHOT)
    after, _ = load_inputs(target)
    assert before.graph.test_mask.equal(after.graph.test_mask)


def test_paper_metrics():
    pytest.importorskip("sklearn")
    result = paper_metrics({}, [{"label": 1, "risk_probability": .9},
                                {"label": 0, "risk_probability": .8},
                                {"label": 1, "risk_probability": .7}], regression=False)
    assert result["precision_at_60pct_recall"] == pytest.approx(2 / 3)
    result = paper_metrics({}, [{"target": 1., "prediction": 2.},
                                {"target": 1., "prediction": 5.}], regression=True)
    assert result["medae"] == pytest.approx(2.5)
