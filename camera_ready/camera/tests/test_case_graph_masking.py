from __future__ import annotations

import unittest

import torch

from smga.adapter import SMGAAdapter, SMGAConfig
from smga.data import make_synthetic_batch


class GraphMaskReplayTests(unittest.TestCase):
    def test_mask_keeps_edge_softmax_domain_and_all_one_result(self) -> None:
        batch = make_synthetic_batch(num_companies=12, financial_fields=8, hidden_size=32, seed=21)
        model = SMGAAdapter(SMGAConfig(
            financial_fields=8,
            hidden_size=32,
            graph_width=16,
            relation_rank=4,
            graph_depth=1,
            use_evidence_time=False,
        )).eval()
        with torch.no_grad():
            base_trace: dict = {}
            base = model(batch, trace=base_trace)
            one_trace: dict = {}
            all_ones = model(batch, edge_mask=torch.ones(batch.edge_index.shape[0]), trace=one_trace)
            self.assertTrue(torch.equal(base.company_states, all_ones.company_states))
            self.assertTrue(torch.equal(base_trace["graph_layers"][0]["edge_groups"], one_trace["graph_layers"][0]["edge_groups"]))
            self.assertTrue(torch.equal(base_trace["graph_layers"][0]["edge_weights"], one_trace["graph_layers"][0]["edge_weights"]))

            receiver = int(batch.edge_index[0, 1])
            selected = torch.nonzero(batch.edge_index[:, 1] == receiver).flatten()
            mask = torch.ones(batch.edge_index.shape[0])
            mask[selected[0]] = 0
            masked_trace: dict = {}
            masked = model(batch, edge_mask=mask, trace=masked_trace)
            self.assertEqual(mask.numel(), batch.edge_index.shape[0])
            self.assertTrue(torch.equal(base_trace["graph_layers"][0]["edge_groups"], masked_trace["graph_layers"][0]["edge_groups"]))
            self.assertTrue(torch.equal(base_trace["graph_layers"][0]["edge_weights"], masked_trace["graph_layers"][0]["edge_weights"]))
            self.assertFalse(torch.equal(base.company_states[receiver], masked.company_states[receiver]))


if __name__ == "__main__":
    unittest.main()
