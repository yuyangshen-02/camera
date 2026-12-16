"""Load fictional evidence and run the graph adapter on CPU."""

from dataclasses import replace
from pathlib import Path

import torch

from paper_snapshot import load_snapshot
from smga.adapter import SMGAAdapter, SMGAConfig


def main():
    torch.manual_seed(17)
    input_path = Path(__file__).with_name("snapshot.json")
    snapshot = load_snapshot(input_path, seed=17)
    graph = snapshot.graph
    width = 16
    adapter = SMGAAdapter(SMGAConfig(
        financial_fields=len(snapshot.financial_fields), hidden_size=width,
        graph_width=8, relation_rank=2,
    )).eval()
    graph = replace(graph, early_features=torch.randn(graph.num_items, width))
    pooled_hidden = torch.randn(graph.num_items, width)
    with torch.inference_mode():
        result = adapter(graph, pooled_hidden=pooled_hidden)
    assert result.company_states.shape == (graph.num_companies, 8)
    assert torch.isfinite(result.company_states).all()
    print(f"Loaded {graph.num_companies} fictional firms")
    print(f"Graph adapter output: {list(result.company_states.shape)}")


if __name__ == "__main__":
    main()
